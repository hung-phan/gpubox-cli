# Instance types: opening the catalog for the published tool (2026-10-22)

Verified 2026-10-22: two adversarial verifiers checked 61 load-bearing claims: 46 correct, 7 wrong (fixed below), 8 unverifiable (section 10).

Five research lenses fed this report: code inventory, the AWS catalog, engine support by GPU, the selection design, and ops and publishing. No lens changed the repo. The only AWS calls were pricing:GetProducts reads and public price-list files. This report merges their findings, settles where they disagree, and drops claims that had no evidence.

The synthesis re-checked these facts itself, offline or from public docs:
- The botocore 1.43.111 counts and families (with `uv run python` on the installed model).
- The operator policy's size, measured with `tests/unit/test_template.py`'s own `render`.
- AWS's GPU driver and AMI table: https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html
- AWS's vLLM build config (its arch list): https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/vllm/sagemaker-amzn2023.yml
- AWS's TEI GPU entrypoint (how it picks an arch): https://github.com/aws/deep-learning-containers/blob/main/docker/tei/gpu/entrypoint.sh
- CloudFormation's parameter limit: https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/cloudformation-limits.md
- AWS's IAM example with StringLike: https://docs.aws.amazon.com/sagemaker/latest/dg/security_iam_id-based-policy-examples.html
- Every repo `file:line` in section 2.

A fact marked **(lens)** was checked by one lens and not again here. One marked **unverified** has no source yet.

## 1. What the human asked, and what it changes

- **The words (2026-10-22):** "also can you audit instace type. atm, it is a bit restricted in our current testing but when we publish this, we should assume user has all the infra or instance type fore their works. not only g6 or p4".
- **Recorded:** `docs/product-decisions.md`, "Any instance type when published (human, 2026-10-22)".
- **What it changes:**
  - The 3 serving types (ml.c6i.xlarge, ml.g6.xlarge, and ml.p4d.24xlarge as named-only) and the 2 training types (ml.c5.xlarge, ml.g6.xlarge) are limits of the shared test account. They are not limits of the product.
  - The published tool assumes any SageMaker type the user's account, stack and quotas allow.
- **What it does not change:**
  - Tests keep to the test account's types and caps (`docs/working-rules.md:29`).
  - Still no model-specific code. Compute capability and CPU arch are hardware facts, so rules keyed on them are allowed.
  - Still one instance type per consent (`docs/product-decisions.md:135`).
  - A better type that plan can't use is still shown as "recommended, not enabled" (`docs/product-decisions.md:134`).
  - Consent and the IAM caps are still a security boundary.
  - D4 and D5 (`docs/product-decisions.md:336-337`) still stand. D4 gets real data (section 5). D5 stays refused (section 9, decision C).
- **The good news:** most of gpubox already runs on catalog data. Opening the catalog is mostly a data job, plus about 20 small code changes (section 2).

## 2. Today: where gpubox limits or assumes types

Each item says where it is, what breaks once any type is allowed, and the smallest change.

1. **The catalog is 3 + 2 hand-written rows** (`src/gpubox/targets/sagemaker/instances.json:4-6, :59-82, :87-139`). `allowlist.py:1` says "Users can't add types in v1".
   - Breaks: every other type is "not in the allowlist".
   - Smallest change: generate the rows (section 6, phase plan T7). Fix the docstring.

2. **Plan reads quotas before it checks fit** (`target.py:1382-1398`, then `check_fit` at `:1426-1428`). `preflight.choose` at `preflight.py:222-232` takes the first type with quota and never tries another.
   - Breaks: with many types, plan picks a small type that has quota, then refuses with model-too-large. It never tries the next type that fits. It also makes one GetServiceQuota call per candidate.
   - Smallest change: filter the candidates with `check_fit`'s own `fit_on` (`target.py:118-120`) before `allowed_by_stack` and the quota reads. Then read quotas lazily (section 5).

3. **The recommender reads a quota for every default type on every render** (`target.py:1553-1580` `row_quotas`). `recommend.py:89-93` calls fit and price for each default type. `target.py:1612` runs `select_engine` per type.
   - Breaks: dozens of Service Quotas calls per plan, approve, ui and apply, plus throttling.
   - Smallest change: rank only the filtered candidates from item 2. The 4-row cap (`recommend.py:134`) already exists.

4. **Missing data raises KeyError**:
   - A row with no quota code breaks `load()` for every command (`allowlist.py:39`).
   - A type with no rate in the region breaks `price()` (`allowlist.py:88`). Its callers are `target.py:387, :790, :1716`, `recommend.py:93`, `cli.py:952, :958`, `select.py:860`, `idle.py:115` and `train.py:330` (lens).
   - Breaks: a generated catalog has types that some regions don't offer (section 3.6).
   - Smallest change: at prepare and in the candidate filter, refuse a type with no rate in the plan's region, with "not offered in <region>". After that check, every later `price()` call is safe. Read quota codes with `.get()`.

5. **`arch` is loaded but never read** (`allowlist.py:37` is its only read). `images.py:92-94` `for_instance` picks the image only by "has a GPU".
   - Every pinned image is x86_64 (`engines.lock.json:10, :14` platform `x86_64-manylinux_2_34`). Own images must be linux/amd64 (`own_image.py:136-153, :281-283`).
   - Breaks: a Graviton type, or p6e-gb200 with its Grace host, gets an image it can't run. That happens after the human approved and paid.
   - Smallest change: the generator leaves arm64 types out. Add one `arch == "amd64"` guard in `for_instance`.

6. **A row with no GPU counts as a CPU type** (`allowlist.py:96-100` `of_accelerator`).
   - Breaks: an inf1, inf2, trn1, trn2 or dl1 row would have `gpu: null`. It would get a CPU image on an expensive accelerator host. It runs, but it wastes money.
   - Smallest change: the generator leaves out Neuron and Habana types, with a reason (section 5, step 1).

7. **One AMI per image, not per instance family** (`engines.lock.json:16` pins ray-cuda to `al2-ami-sagemaker-inference-gpu-3-1`). `render.py:504` copies it. `own_image.py:37` tries gpu-3-1 first for own CUDA 12 images.
   - Breaks: AWS does not list gpu-3-1 for p6, g7 or g7e (section 3.4). So Ray CUDA, and own CUDA 12 images, ask for an AMI those families don't take.
   - vLLM and TEI CUDA are already on gpu-4-1 (`engines.lock.json:19, :27`). gpu-4-1 is listed for every NVIDIA family SageMaker documents.
   - Smallest change: decision D (section 9). Either move ray-cuda to gpu-4-1 after one T2, or refuse Ray CUDA on p6, g7 and g7e. In `own_image.cuda_ami` (`own_image.py:329-345`), skip gpu-3-1 on those families.

8. **No check of GPU generation per engine** (`select.py:265-268` `_gpu_cc` reads only the first default GPU type). The comment at `select.py:60-63` assumes the L4. `select.py:78` `SCHEME_MIN_CC` covers only the FP4 schemes.
   - Breaks:
     - vLLM can't run on V100.
     - TEI can't run on V100 or B300.
     - On a T4, a bf16 checkpoint is quietly served as fp16. That is a quality change, and `sizing.vllm_dtype` (`sizing.py:281-299`) says gpubox never makes one silently.
     - The FP4 check runs against a type plan may not pick.
   - Smallest change: a per-engine compute-capability rule (section 4), a bf16 rule below 8.0, and a per-candidate check (section 5, step 3).

9. **The CPU-or-GPU choice grows with the catalog** (`detect/rules.py:159-170`: `accelerator` picks CPU whenever `cpu_fits` finds any CPU type that holds the weights).
   - Today the limit is, in effect, ml.c6i.xlarge's 8 GiB x 0.75 (`allowlist.py:16`).
   - Breaks: with r-family types of up to hundreds of GiB in the catalog, almost any model "fits a CPU" and quietly leaves the GPU.
   - Smallest change: freeze the limit as a named constant at today's value (section 5, step 4).

10. **The IAM caps are exact-match lists** (`bootstrap/gpubox.yaml:9, :12` defaults, `:204` `ForAllValues:StringEquals`, `:213` `ForAnyValue:StringNotEquals`, `:363-364` training). gpubox matches the same exact strings in `target.py:275-294` (`allowed_by_stack`) and `train.py:162-163` (`check_caps`).
    - Breaks: a full list can't fit (section 6.3).
    - Smallest change: StringLike and StringNotLike with family patterns, matched in gpubox with `fnmatch.fnmatchcase`. Decision A sets the default.

11. **A missing quota value reads as 0** (`preflight.py:25-33`, with a "shortcut" comment that assumes every allowlisted type's default is 0). The fix text says "new AWS accounts default to 0 for every x86 endpoint instance type" (`preflight.py:207`).
    - Breaks: AWS gives some types a nonzero default. `preflight.py`'s own docstring at `:192` names ml.t2.medium at 2. Plan would then refuse a type AWS allows.
    - Smallest change: on NoSuchResourceException, read GetAWSDefaultServiceQuota, which IAM already grants (`gpubox.yaml:273`). `account_quota_value` (`preflight.py:155`) already does this. Soften the text.

12. **Fix texts list the whole catalog**:
    - `cli.py:568`, `config.py:754, :756` and `target.py:1309` list every type.
    - `target.py:125-133` (check_fit) lists every type the model fits.
    - `select.py:483` lists every CPU type, `:697` every GPU type, and `:898` every type.
    - `images.py:87` hard-codes "set instance_type to ml.g6.xlarge".
    - Breaks: errors, plan JSON and consent fill with hundreds of names.
    - Smallest change: name at most the 3 cheapest types that fit. For an unknown name, suggest the closest real names with `difflib.get_close_matches` (stdlib). `allowed_by_stack`'s `others` (`target.py:285`) is bounded by the stack's list, so it can stay.

13. **The named-only path and the admin step** (`allowlist.py:50-61` `named_only` and `defaults`, `target.py:138-151` `admin_step` and `named_only_warning`). `bootstrap.py:129` prints one quota command per default type. `bootstrap.py:161` says "Endpoint quotas default to 0 in new accounts".
    - Breaks: with an open catalog, "named only" is either the whole long tail or nothing, and bootstrap print would print hundreds of quota commands.
    - Smallest change: decision B (section 9).

14. **D4's row is hard-coded** (`target.py:161-169` `RECOMMENDED_OFF_LIST`: ml.g6.2xlarge at an estimated $1.37/h, with no quota code). `cores_warning` treats `vcpu // 2` as the physical core count (`target.py:535`).
    - Breaks:
      - The real ml.g6.2xlarge rate is $1.222/h in us-east-1 and us-west-2 (lens: aws-catalog and ops-publish). The estimate is about 12% high.
      - `vcpu // 2` is wrong on families with 1 thread per core: g7 and Graviton (lens, from https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html).
    - Smallest change: delete the constant. Look up the cheapest catalog type with the same GPU model and at least `CORES_FOR_VLLM` (`target.py:154`) cores. Store `cores` per row (EC2's DefaultCores).

15. **The CPU copy size is fixed** (`render.py:51` `CPU_IC` = 2 cores and 4096 MB, measured on ml.c6i.xlarge). `engine_env.py:49` sets `CPU_THREADS = "2"`.
    - Breaks:
      - On a big CPU type, the copy uses 2 vCPUs of an instance billed whole.
      - On a 2 vCPU, 4 GiB type it likely won't place (likely, not tested).
      - `gpu_ic` is already sized from the instance (`render.py:65-79`).
    - Smallest change: leave out CPU types below 4 vCPU or 8 GiB, which is the measured shape. A `cpu_ic` that grows with the instance waits for a spike on one bigger CPU type.

16. **Measured numbers are labelled "measured" for every type** (`target.py:61-70` `IDLE_TAIL_*` and `idle_tail_for`, and the cold-start, update-downtime and surge tables near `target.py:178-195`).
    - These were measured on ml.c6i.xlarge and ml.g6.xlarge only.
    - Smallest change: label them "estimate, carried over from <type>" on any other type, as `recommend.py:117` already does.

17. **Training gaps**:
    - The default type is defined twice (`allowlist.py:17` and `cli.py:806`).
    - The plan's `price()` raises on a type with no rate in the region (`train.py:330`).
    - The job-status price checks the type but not the region (`train.py:473`).
    - Smallest change: delete `cli.TRAIN_DEFAULT_TYPE`, add the same "not offered in <region>" refusal, and guard `:473` on the region too.

18. **Deployed-type lookups use plain subscripts** (`apply.py:1985`, `src/gpubox/bench.py:167`, `idle.py:115`).
    - Breaks: a deployment on a type a later catalog drops raises KeyError.
    - Smallest change: use `.get()` and treat the type as unknown, as `idle_tail_for` (`target.py:65-70`) does.

19. **The rates script fails on a type a region doesn't offer** (`scripts/sagemaker_rates.py:34-35` raises unless it finds exactly 1 price). It makes one query per type per region (`:42-53`).
    - Smallest change: with 0 prices, leave the type out of that region. Still raise on 2 or more.

20. **The test harness widens the test stack to the whole catalog** (`tests/spike/conftest.py:76` sets AllowedInstanceTypes to every `allowlist.load()` type). `tests/integration/aws/t2.py:97-108` accepts any catalog GPU type.
    - Breaks: an open catalog would give the test stack every type. That breaks the test-account rules, and IAM's size limit too (section 6.3).
    - Unit tests that pin the catalog (lens): `test_config.py:104`, `test_multi_gpu.py:57-58`, `test_template.py:602-613`, `test_config_train.py:74`, `test_images.py:72-74`, `test_sagemaker_rates.py:61-66`. `test_sagemaker_preflight.py:180-191` uses ml.p5.48xlarge as its off-list example.
    - Smallest change: one test-only constant (section 7).

21. **The text an agent reads names only the test types**:
    - `skills/gpubox-deploy/references/deploy-details.md:48-58` names c6i, g6, and p4d with an admin step.
    - `skills/gpubox-deploy/references/setup.md:26` says "Quotas start at 0 in each region".
    - `docs/specs/2026-10-11-gpubox-interfaces.md:343` (5.8) has the 3-type table.
    - Smallest change: a short plain procedure (phase plan T11).

22. **Already generic, no logic change** (lens code-inventory, spot-checked):
    - `fit`, `run_bytes`, `gpu_count` and `max_gpus` (`allowlist.py:63-133`).
    - `gpu_ic` (`render.py:65-79`).
    - `vllm_gpus`'s tensor-parallel sizes (`target.py:693`).
    - The billed-whole note in `price` (`allowlist.py:91-93`).
    - The stack and quota checks themselves (`preflight.py:94-232`).
    - `own_image.cuda_ami`'s clause logic.
    - recommend's measured or estimate labels.
    - sizing's off-L4 decode fallback.

## 3. The catalog facts

### 3.1 How many types exist (botocore 1.43.111, checked here)
- **Hosting:** 277 types in 50 families (`ProductionVariantInstanceType`).
  - 113 x86 CPU types.
  - 94 Graviton (arm64) types.
  - 57 NVIDIA GPU types.
  - 13 Neuron and Habana types.
- **The IC field uses the same list:** `InferenceComponentSpecification.InstanceType` is `ProductionVariantInstanceType`.
- **Training:** 225 types (`TrainingInstanceType`).
- **botocore doesn't check list values on the client** (lens: offline `ParamValidator` accepted `ml.zz9.huge`). So gpubox must check type names itself.
- **The list says what may exist, not what works.** The server still refuses some types (3.5).

### 3.2 Families, GPUs, arch
NVIDIA families (all have x86_64 hosts except p6e-gb200). Sources:
- EC2 specs: https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html (lens).
- Compute capability (CC): https://developer.nvidia.com/cuda-gpus (lens). AWS's vLLM config comment says "10.3 == B300 (SM103)" (checked).
- Rates: the public us-east-1 bulk price list, read 2026-10-22 (lens).

| Family | GPU | CC | Memory per GPU | GPUs per size | Sample us-east-1 Host rate |
| --- | --- | --- | --- | --- | --- |
| g4dn | T4 | 7.5 | 16 GiB | 1 (xlarge to 8xlarge, 16xlarge), 4 (12xlarge) | $0.736 to $5.44/h |
| g5 | A10G | 8.6 | 24 GB | 1, 4 (12x, 24xlarge), 8 (48xlarge) | $1.408 to $20.36/h |
| g6 | L4 | 8.9 | 24 GB | as g5 | $1.127 to $16.688/h, g6.2xlarge $1.222/h |
| g6e | L40S | 8.9 | 48 GB | as g5 | $2.605 to $37.664/h |
| g7 | RTX PRO 4500 Blackwell Server | 12.0 | 32 GB | 1 (2x, 4x, 8xlarge), 2 (12xlarge), 4 (24xlarge), 8 (48xlarge) | $3.15 to $35.642/h |
| g7e | RTX PRO 6000 Blackwell Server | 12.0 | 96 GB | as g7 | $4.204 to $41.43/h |
| p4d | A100 | 8.0 | 40 GB | 8 | $25.2513/h |
| p4de | A100 | 8.0 | 80 GB | 8 | $31.564/h |
| p5 | H100 | 9.0 | 80 GB | 1 (4xlarge), 8 (48xlarge) | $7.912/h, $63.296/h |
| p5e | H200 | 9.0 | 141 GB | 8 | no on-demand Host rate (3.6) |
| p5en | H200 | 9.0 | 141 GB | 8 | $72.795/h |
| p6-b200 | B200 | 10.0 | 179 GiB | 8 | $131.023/h |
| p6-b300 | B300 | 10.3 | 268 GiB | 8 | $163.778/h (us-east-1, pricing:GetProducts, `USE1-Host:ml.p6-b300.48xlarge`, read 2026-10-22) |
| p6e-gb200 | GB200, arm64 Grace host | 10.0 | (lens) | 4 | no Host rate, Flexible Training Plans only |
| p2, p3 | older, V100 (CC 7.0) on p3 | | | | no Host rate in the 3 regions read |

Verified: every GPU model, GPU count and memory figure above matches the EC2 table, and every sample rate matches pricing:GetProducts (us-east-1, read 2026-10-22).
- Memory units: EC2 lists the L4 at 22,888 MiB, which is 24.0e9 bytes. The vendor's 24 GB is the same amount. "22 GiB" is that amount floored to whole GiB. The L40S's 45,776 MiB is 48.0e9 bytes (44.7 GiB).
- For fit math, compare bytes: EC2's SizeInMiB x 2**20 (24.0e9 on g6, 48.0e9 on g6e), never whole GiB read as GB (final review I1).

More families:
- **x86 CPU (hosting):** c4, c5, c5d, c6i, c6in, c7i, m4, m5, m5d, m6i, m7i, r5, r5d, r6i, r7i, t2 (checked here).
  - Memory per vCPU is about 2 GiB for c, 4 GiB for m, and 8 GiB for r (lens).
  - "d" variants have local NVMe. The rest use EBS only (lens).
  - Sample rates: c6i.xlarge $0.204/h, c7i.xlarge $0.214/h, m7i.xlarge $0.242/h (lens).
- **Graviton arm64 (hosting):** c6g, c6gd, c6gn, c7g, c8g, m6g, m6gd, m8g, r6g, r6gd, r7gd, r8g (checked here). No Graviton family is a training type.
- **Neuron:** inf1, inf2, trn1, trn1n, trn2. **Habana:** dl1 (checked here).
  - The only Neuron AMI is `al2-ami-sagemaker-inference-neuron-2`. The botocore doc calls it "Accelerator: Inferentia2 and Trainium" (checked here), so it doesn't cover inf1.
  - Neuron types need Neuron images and compiled models (lens: https://docs.aws.amazon.com/sagemaker/latest/dg/neo-supported-cloud.html).
- **Threads per core:** 2 on most x86 families, 1 on g7 and on Graviton (lens, EC2 performance table). For example, g6.2xlarge has 8 vCPU and 4 cores, and g7.2xlarge has 8 vCPU and 8 cores.

### 3.3 Where hardware facts come from
- **The Price List is good for which types exist, their rates, vCPU and memory** (lens, checked against the bulk file):
  - Attributes include `instanceName`, `vCpu`, `memory`, `gpu`, `gpuMemory`, `physicalCpu` and `usagetype`.
  - Pick hosting rows by `usagetype` `<region code>-Host:ml.X`, not by `instanceType`. The `instanceType` field's "-Hosting" suffix also tags one ml.p4d.24xlarge row whose usagetype is `USE1-Optimization:...` (component "Optimization"). Verified: a `component` = "Hosting" query in us-east-1 returns the same 229 rows as the `Host:ml.` usagetype query.
- **The Price List is not a hardware source** (lens, and two lenses agree):
  - `processorArchitecture` is "64-bit" for Graviton too.
  - inf2 and trn1 show gpu "N/A", so they look like CPU types.
  - g4dn's gpuMemory is "0".
  - `gpuMemory` is sometimes the total and sometimes per GPU.
  - It has no GPU model, bandwidth or compute capability.
- **Use three sources** (lens code-inventory and selection-design, and SkyPilot does the same in `oss-study/skypilot sky/catalog/data_fetchers/fetch_aws.py:88-97, :350-370`):
  1. The Price List: which types exist, and the rate per region.
  2. EC2 DescribeInstanceTypes on the name without `ml.`: `ProcessorInfo.SupportedArchitectures`, `VCpuInfo.DefaultCores`, `GpuInfo.Gpus[].Name/Count/MemoryInfo`, `NeuronInfo` and `InstanceStorageInfo`. All of them are in botocore's EC2 model (lens).
  3. A hand table of about 10 GPU models for `bandwidth_gbs` and `compute_capability`. The models: T4, A10G, L4, L40S, A100 40/80, H100, H200, B200, B300, RTX PRO 4500, RTX PRO 6000.
- **Copy SkyPilot's known fixes:** the p5e/p5en GPU name and the p5.4xlarge GPU count (lens).

### 3.4 AMIs per family (real-time and async, checked here)
From https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html, "Current versions and supported instance families":

| InferenceAmiVersion | Driver / CUDA | Default for | Also works on |
| --- | --- | --- | --- |
| (none set) | 470 / 11.4 | p4d, p4de, g4dn, g5 | |
| al2-ami-sagemaker-inference-gpu-2, gpu-2-1 | 535 / 12.2 | p5, g6, g6e | p4d, p4de, g4dn, g5 |
| al2-ami-sagemaker-inference-gpu-3-1 | 550 / 12.4 | p5e, p5en | p4d, p4de, p5, g4dn, g5, g6, g6e |
| al2023-ami-sagemaker-inference-gpu-4-1 | 580 / 13.0 | ml.p6.*, g7, g7e | p4d, p4de, p5, p5e, p5en, g4dn, g5, g6, g6e |

What this means:
- p6, g7 and g7e take only gpu-4-1.
- p5e and p5en don't take gpu-2.
- p2 and p3 appear in no row.
- The page says: when the container's driver is lower than the instance's, "No action is required. NVIDIA provides backwards compatibility". So a CUDA 12 image should run on gpu-4-1 (driver 580). That is likely, but not tested for Ray (section 4).
- **Unverified:** whether "ml.p6.*" covers the dash names p6-b200, p6-b300 and p6e-gb200. The AWS page says only "ml.p6.*", which as a glob would not match "ml.p6-b200". No other AWS doc maps it. Decision E's $0 endpoint-config probe can answer it. Listed in section 10.

### 3.5 Inference-component (IC) support
- **No AWS doc, API model or price list says which types take IC endpoints** (all lenses agree).
- **The one known fact:** SageMaker refused ml.c7i.xlarge at CreateEndpointConfig: "The instance type ml.c7i.xlarge is not supported for an inference component supported endpoint" (`docs/progress.md:114`).
- **The refusal is harmless:** it comes at CreateEndpointConfig, before any delete (`docs/verification.md:342`). It does come after the weights are staged (lens ops-publish).
- **So:** an open catalog will hold some types that fail at apply. Section 5 handles that. Decision E offers a $0 probe that finds them.

### 3.6 Regions and on-demand availability (lens aws-catalog and ops-publish, from the public bulk files read 2026-10-22)
- **us-east-1:** 229 Host rates. 222 of them are in botocore's list. The other 7 are 6 ml.eia sizes and ml.c7g.medium (verified by pricing:GetProducts, 2026-10-22).
  - So 55 of botocore's 277 hosting types have no us-east-1 Host rate: c6in, m6i, r6i, m8g, r7gd, p2, p3, p5e, p6e-gb200, trn2 and dl1. 277 - 222 = 55. The family list is right.
- **us-west-2:** 227 Host rates. It also lacks ml.p6-b200.48xlarge and ml.trn1n.32xlarge.
- **Training:** 156 rates in us-east-1 and 160 in us-west-2.
- **Regions differ a lot:** priced hosting types run from 45 (af-south-1) to 229 (us-east-1). us-west-1 has only g4dn and p5en for GPUs (lens ops-publish).
- **Taken as the rule:** a Host rate in a region's price list is the best sign the type can host there. Whether "no rate" always means "not offered" is unverified.

### 3.7 Training types
- **Training adds:** t3, c5n, c7i-flex, c8i, c8i-flex, m7i-flex, m8i, m8i-flex, r8i, r8i-flex and p3dn (checked here).
- **Training drops:** every Graviton family, inf1, inf2, t2, c5d, m5d, c6in and dl1 (checked here).
- **Most flex and 8i types have no Train rate** in us-east-1 or us-west-2 (lens).
- **Training has its own quotas:** "<type> for training job usage" and "<type> for spot training job usage" (lens, `train.py:189-193`).
- **Training jobs take no InferenceAmiVersion.** Which driver each training host runs is unverified.

## 4. Engine support by GPU architecture

Pins: vLLM v2.7 (vLLM 0.31.1, CUDA 13.0.2, AMI gpu-4-1), TEI CUDA 1.9.4 (cu129, AMI gpu-4-1), Ray CUDA v1.5.2 (CUDA 12.9.1, torch 2.10.0 cu128, AMI gpu-3-1). Source: `engines.lock.json`.

Tested-on labels name the pin they ran with. The vLLM v2.7 bump (6df19c6) has one GPU T2, on one ml.g6.xlarge (`docs/progress.md:16-19`). The p4d and TP tests ran on 2026-10-16 with the earlier v2.6 pin (vLLM 0.30, `docs/progress.md:482, :488`). The TEI pin has not changed since 2026-10-14, so its tests hold. Ray spike E ran on v1.5.0 (2026-10-16, `docs/spikes/m1b/e.json:3`). v1.5.2 (2026-10-21) has the same Ray 2.59.0, torch and CUDA, and its T2 passed on g6.

| Arch (CC) | Families | vLLM v2.7 | TEI CUDA 1.9.4 | Ray CUDA v1.5.2 |
| --- | --- | --- | --- | --- |
| Volta (7.0) | p3 | does not run | does not run | does not run (no AMI) |
| Turing (7.5) | g4dn | runs per vendor docs, untested, caveats (a) | runs, caveats (b) | runs, bf16 stubs unverified (c) |
| Ampere (8.0) | p4d, p4de | runs, tested on p4d with TP on the earlier v2.6 (vLLM 0.30) pin. v2.7 tested on g6 only | runs, tested on p4d (current TEI pin) | runs (gpu-3-1 allowed), untested |
| Ampere (8.6) | g5 | likely runs (d) | runs (router 80), untested | runs, tested on g5 with v1.5.0 (spike E). v1.5.2 has the same torch and CUDA |
| Ada (8.9) | g6, g6e | runs, tested on g6 (v2.7) | runs, tested on g6 | runs, tested on g6 (v1.5.2) |
| Hopper (9.0) | p5, p5e, p5en | runs, untested | runs (router 90), untested | runs (gpu-3-1 allowed), untested |
| Blackwell (10.0) | p6-b200 | likely runs, untested | runs (router 100), experimental upstream | does not run as pinned (e) |
| Blackwell Ultra (10.3) | p6-b300 | likely runs, untested | does not run (f) | does not run as pinned (e) |
| RTX Blackwell (12.0) | g7, g7e | likely runs, driver doubt on g7 (g) | runs (router 120), experimental upstream | does not run as pinned (e) |
| GB200, arm64 host | p6e-gb200 | does not run (h) | does not run (h) | does not run (h) |
| x86 CPU | c, m, r, t | no CPU pin (D5) | TEI CPU runs | Ray CPU runs |
| Graviton, arm64 | c6g and the rest | does not run (h) | does not run (h) | does not run (h) |
| Neuron, Habana | inf, trn, dl1 | does not run | does not run | does not run |

Notes and citations:
- **Volta.**
  - CUDA 13 removed offline compilation and library support for Maxwell, Pascal and Volta: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html (lens).
  - vLLM's CMake at commit 1a3a7a8, lines 122-126, keeps only 7.5 and up under CUDA 13 (lens).
  - vLLM's docs say "compute capability 7.5 or higher": https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html (lens).
  - TEI's docs say it does not support CC below 7.5: https://huggingface.co/docs/text-embeddings-inference/supported_models (lens).
  - p3 has no AMI row (3.4).
- **(a) vLLM on T4** (lens, from vLLM source at 1a3a7a8):
  - Below CC 8.0, `vllm/platforms/cuda.py` supports only float16 and float32. A bf16 checkpoint is served as fp16, with only a log warning. This holds only for dtype auto. An explicit `dtype=bfloat16` below CC 8.0 is a hard ValueError at start (`cuda.py:656-675`).
  - `vllm/config/model.py`'s `_FLOAT16_NOT_SUPPORTED_MODELS` (gemma2, gemma3, gemma3_text, glm4) fall back to float32 under dtype auto. An explicit float16 for those types raises ValueError "does not support float16" (`model.py:2369-2391`). float32 doubles the memory gpubox sized at 2 bytes (`sizing.py:28`).
  - No FlashAttention or FlashInfer. It falls back to Triton attention: https://docs.vllm.ai/en/latest/design/attention_backends.html
    - The FlashInfer floor (SM80, `flashinfer.py:572-580`) is marked temporary upstream (flashinfer issue 3620). A later vLLM pin may change it.
  - No FP8 W8A8: https://docs.vllm.ai/en/latest/features/quantization/
    - FP8 checkpoints still load weight-only through Marlin at the pinned commit (`fp8.py:146-147` min CC 75, `marlin_utils_fp8.py:30-31`). So do not refuse FP8 on g4dn.
- **(b) TEI on T4:**
  - The entrypoint runs `text-embeddings-router-75` (checked here).
  - TEI marks its Turing build experimental. It ships with flash attention off, because it "suffers from precision issues" (lens, TEI supported_models page).
  - AWS's TEI Dockerfile sets `USE_FLASH_ATTENTION=True` (lens). gpubox never sets it (`engine_env.py:44-108`, lens).
  - TEI CUDA never serves bf16 on any GPU. Its candle backend has only float16 and float32 (TEI v1.9.4 `backends/src/dtype.rs`, and the CLI docs "possible values: float16, float32"). gpubox renders `DTYPE=float32` for any non-fp16 checkpoint on every GPU (`engine_env.py:207-219`). So a T4 changes nothing for TEI's dtype, and the Turing flash-attention precision risk mostly hits fp16 checkpoints.
- **(c) Ray on T4:** gpubox's GPU stubs load weights at the checkpoint's own dtype (`serve_runtime/stubs.py:260-268`). Whether torch 2.10 bf16 kernels work, or how fast, on sm_75 is **unverified**. It is not a hard "does not run". Listed in section 10.
- **(d) vLLM on A10G:**
  - AWS's build arch list is "7.0 7.5 8.0 8.9 9.0 10.0 10.3 12.0" (checked here). It has no 8.6.
  - The A10G runs the sm_80 code (same-major binary compatibility, likely). Some kernels may be slower.
  - FP8 runs weight-only (Marlin).
- **(e) Ray on Blackwell:**
  - torch 2.10.0 cu128 has kernels for 7.0 to 12.0 (`engines/freeze/ray-cuda.txt:121`, and PyTorch v2.10.0 `.ci/manywheel/build_cuda.sh:107,111`). So the image itself covers every GPU.
  - 8.9 and 10.3 have no native build. They run the 8.6 and 10.0 code through same-major compatibility. Likely, not tested.
  - The block is the AMI. gpu-3-1 is not allowed on p6, g7 or g7e (3.4).
  - Moving to gpu-4-1 should work, since a newer driver runs CUDA 12 code (3.4). **Untested**. No gpubox Ray run exists on gpu-4-1. Decision D's g6 T2 settles it.
- **(f) TEI on B300:** the entrypoint accepts only `compute_cap -eq 100`, and anything else exits "cuda compute cap ... is not supported" (checked here on `main`). The pinned image's entrypoint is matched by date to that file's single commit (lens), so this is likely, not checked in the image.
- **(g) g7 driver:**
  - EC2 says G7 needs driver 595 (CUDA 13.2), and G7e needs 575: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/gpu-instances-started.html (lens).
  - SageMaker's table makes gpu-4-1 (driver 580) the default for g7.
  - The two disagree. Whether vLLM, TEI or Ray work on g7 with driver 580 is **unverified**. Open question.
- **(h) arm64:**
  - AWS's configs give `arch_type: "x86"` for the vLLM SageMaker image (checked here) and for TEI and Ray (lens).
  - AWS ships an arm64 vLLM CPU SageMaker image (vLLM 0.30.0, one minor behind). AWS ships no Ray or TEI arm64 DLC, and no arm64 CUDA config for any of the three. So "does not run" for Graviton means no gpubox pin (D5), not that no image exists.
- **Engine rules this gives (hardware facts, not model rules):**
  - Every engine: the host must be amd64.
  - vLLM: CC 7.5 or more.
  - An explicit `dtype=bfloat16` below CC 8.0 is a hard error in vLLM, so the dtype fix in section 5 must not set it.
  - TEI CUDA: CC is one of 7.5, 8.0 to 8.9, 9.0, 10.0 or 12.0 (a set, not a minimum, because of 10.3).
  - Ray CUDA: only where its AMI is allowed (3.4).
  - vLLM only: a bf16 checkpoint needs CC 8.0 or more. Below that, a dtype change is opt-in only (`docs/product-decisions.md:131`).
  - Not TEI: it never serves bf16, and gpubox already renders float32 for it (see (b)). Applying the rule to TEI would drop g4dn for TEI for no reason.
  - Ray: no bf16 rule until (c) is settled.

## 5. How plan should choose a type

The design keeps today's structure: candidates, then stack, then quota, then choose. It changes the order and puts a static filter in front. Every step reuses an existing pure helper.

1. **Static filter, done once in the generator.** The generator leaves these types out of `instances.json`. It writes each family it leaves out into an `excluded` map with the reason, so a named one gets a clear refusal:
   - arm64 hosts: Graviton and p6e-gb200 (D5, and every pin is x86).
   - Neuron and Habana: no gpubox engine.
   - p2 and p3: no AMI row, and CUDA 13 dropped Volta.
   - c7i: SageMaker refused it for ICs.
   - CPU types below 4 vCPU or 8 GiB: the measured CPU copy shape (`render.py:51`). This floor is an opinion.
   - t2: burstable. Opinion.

   With the table sorted cheapest first (us-east-1), `of_accelerator` order becomes price order.
2. **Region filter at plan:** a type with no rate in the plan's region is not a candidate. A named one is refused with "not offered in <region>" (item 4).
3. **Per-candidate engine checks.** Run the existing `engine_problem` (`target.py:1612`, which is `select_engine` with `instance_type=t`) on each candidate and drop the ones with a problem:
   - The section 4 rules: arch, CC rule per engine key, and AMI by family.
   - The new bf16 rule, for the vLLM engine only: a bf16 checkpoint with CC below 8.0 and no `[engine_args] dtype` is a problem. The fix is to set `dtype = "float16"`, or `"float32"` when vLLM refuses float16 for the checkpoint's type. It is an opt-in. float32 doubles the bytes gpubox sizes (`sizing.py:28`), so sizing must use the dtype it serves. Or pick a type with CC 8.0 or more. Keep the wording generic, with no model names in src. Never set `bfloat16` below CC 8.0 (hard error).
   - No bf16 rule for TEI. FP8 is not refused on g4dn (Marlin, weight-only).
   - `SCHEME_MIN_CC` as today.
   - For the selection call with no type, `_gpu_cc` (`select.py:265-268`) should read the highest CC among the candidate GPU types, not the first. Then select refuses only when no type can run the scheme, and step 3 drops the types that can't.
4. **Freeze the CPU-or-GPU limit.** `rules.accelerator` picks CPU only when the weights fit today's limit (ml.c6i.xlarge's 8 GiB x `CPU_USABLE`), as a named constant. A user who names a bigger CPU type still gets it. This keeps today's CPU-or-GPU choices the same after the catalog opens (lens selection-design).
5. **Fit on each candidate.** Use `fit_on` (`target.py:118-120`), or `vllm_gpus` (`target.py:693`) for vLLM, which already takes the fewest GPUs as a power of two. Prefer one-GPU fits: under cheapest-first, a single-GPU type that fits is almost always cheaper, and only vLLM shards (`allowlist.py:18`). Fit reads GPU memory, so plan never steps up a size in the same family to fix a GPU memory shortfall.
6. **Rank with today's key** (`recommend.py:121-123`): feasible first, then the goal's accelerator (`GPU_GOALS`, `select.py:29`), then $/h. Ties go to a measured (type, engine) pair. A per-type speed rank for the latency and throughput goals, using the accepted goal table (`docs/research/2026-10-12-performance-and-scaling.md:88-96`), is a later step. It is not needed to open the catalog.
7. **Stack split, not a refusal.** `allowed_by_stack` (`target.py:275-294`) splits the candidates into allowed and blocked. A blocked type that ranks above the pick becomes the one "recommended, not enabled" row, with the admin step. If every candidate is blocked, refuse and name the 3 best.
8. **Lazy quotas.** Walk the ranked candidates and call GetServiceQuota, which is already granted. Stop at the pick plus up to 2 blocked or better alternatives, about 6 reads at most. The order is a pure function of the inputs, so every render reads the same quotas. This keeps the promise in `target.py:1401-1402`.
9. **The deployed type goes first** (`preflight.choose`, `preflight.py:222-232`), as today. Switching replaces the endpoint. A cheaper new type shows only as an alternative.
10. **Label the unknowns.**
    - A family gpubox has not run gets "gpubox has not run <engine> on <GPU>".
    - A family whose IC support is untested gets "inference components not tested on <family>".
    - At apply, map the ValidationException "not supported for an inference component supported endpoint" to a refusal. Map InsufficientCapacity the same way. The refusal names the next alternative from the plan. Nothing is deleted at that point (3.5).

What this means for today's types:
- **GPU.** In us-east-1, the cheapest GPU type is g4dn.xlarge at $0.736/h. If decision B keeps CC below 8.0 out of the automatic pick, the cheapest type plan picks on its own is ml.g6.xlarge at $1.1267/h (`instances.json`). That is cheaper than g6.2xlarge ($1.222/h) and g5.xlarge ($1.408/h). So the GPU default stays the same. Likely: it rests on the lens rates.
- **CPU.** Whether some other x86 xlarge type is cheaper than ml.c6i.xlarge ($0.204/h) is unverified. If one is, the CPU pick moves to a family whose IC support is untested. Decision E's probe settles it.
- **D4.** ml.g6.2xlarge becomes a normal row with its real rate and quota code. `cores_warning` names it as enabled when the stack and quota allow it, else as "recommended, not enabled". D4's built default holds: ml.g6.xlarge stays the cost pick, since the core penalty is unmeasured (`target.py:170-172` `V_DECODE`).
- **Training.** Open the list, so any training type in the catalog works when named, and keep `DEFAULT_TRAINING` (`allowlist.py:17`). No automatic training pick: train.py is the user's own code, so gpubox can't size it. A heuristic pick (lens selection-design) is a later slice. Training on families gpubox has not run gets the same "not run" label.
- **Left out on purpose:** instance pools (`ProductionVariant.InstancePools`, 1 to 5 types) conflict with one type per consent (`docs/product-decisions.md:135`).

## 6. Rates, quotas, the stack's caps and IAM, regions

### 6.1 Rates
- **Keep a static table, read by a maintainer script.** At plan, the operator role has `pricing:GetProducts` only when Bedrock is on (`gpubox.yaml:449`). A live price read would need a new grant.
- **Read in bulk.** Use one GetProducts query per region and kind: `TERM_MATCH` on `regionCode`, plus `CONTAINS` on `usagetype` with "Host:ml." or "Train:ml.". This replaces one query per type (`sagemaker_rates.py:42-53`).
  - Measured by lens ops-publish: 34 regions gave 7,026 rates in 104 calls. Every type had exactly one product. **Partly unverified:** the verifier confirmed 34 regions and 3,858 hosting rates in 54 calls. The verifier did not re-run the training half, so the 7,026 total is unchecked (section 10).
  - Keep `rate_of`'s single-price check, but leave out a type with 0 prices (item 19).
- **Store one `as_of` per region and kind**, not one per rate.
- **Only write rates for `REGIONS`** (`aws.py:51`). Other regions open later (6.4).
- **Show big rates plainly.** p6-b200.48xlarge is $131.023/h. Consent already shows the rate and "billed whole" (`allowlist.py:91-93`).

### 6.2 Quotas
- **Quota names follow a pattern:** "<type> for endpoint usage", "<type> for training job usage" and "<type> for spot training job usage" (https://docs.aws.amazon.com/general/latest/gr/sagemaker.html; `preflight.py:104`, `train.py:189-193`).
- **Fill the codes offline.** A maintainer script next to `sagemaker_rates.py` reads ListAWSDefaultServiceQuotas (read-only), matches the names, and stores each type's code. It also stores the default where it isn't 0.
  - The operator role has only GetServiceQuota and GetAWSDefaultServiceQuota (`gpubox.yaml:272-273`), so a lookup by name at plan time would need a new grant. That is why the codes go in a table.
- **Check that codes are the same in every region.** The repo says they are (`docs/research/2026-10-20-m2c-pricing-regions.md:18`). No AWS doc says so, so it is **unverified** (checking needs Service Quotas calls, section 10). The script should fail if regions disagree.
- **Per-type reads become "applied, else AWS default"** (item 11).
- **A type with no recorded code** gets a `quota-unread` warning, never a refusal. That pattern already exists for account quotas (`preflight.py:173-187`).
- **bootstrap print** stops printing one quota command per type. It prints the ones for `--instance-type` (repeatable), with today's two as the example. The plan's own quota fix names the code and URL for the type it picked (`preflight.py:21-22`).

### 6.3 The stack's AllowedInstanceTypes, TrainInstanceTypes and IAM
- **An explicit full list can't fit:**
  - The 277 hosting names joined are 4,185 bytes, and the 225 training names 3,547 (checked here). CloudFormation caps one parameter value at 4,096 bytes (checked here).
  - The operator's inline policy is 10,166 characters with 11 Bedrock ARNs and the test stack's 3 types. IAM's limit is 10,240 (`test_template.py:446-463`). So it is 74 under the limit today (checked here).
  - With every type listed, it would be 23,516 characters (checked here, with 11 ARNs and both full lists). Lens ops-publish measured 22,439 with a different parameter set. Both are more than twice the limit.
- **Patterns work.** AWS's own example caps training with `"ForAllValues:StringLike": {"sagemaker:InstanceTypes": ["ml.c5.*"]}` (checked here). The `sagemaker:InstanceTypes` key is on CreateEndpointConfig and CreateTrainingJob: https://docs.aws.amazon.com/service-authorization/latest/reference/list_sagemaker.html (lens).
- **The smallest template change:**
  - `gpubox.yaml:204`: `ForAllValues:StringEquals` becomes `ForAllValues:StringLike`.
  - `:213`: `ForAnyValue:StringNotEquals` becomes `ForAnyValue:StringNotLike`.
  - `:364`: the same change for training.
  - Keep the `Null` guards (`:205, :218, :363`).
  - With patterns, lens ops-publish measured the policy at 9,002 characters.
- **gpubox's own matching:** `allowed_by_stack` and `check_caps` match with `fnmatch.fnmatchcase`. IAM's StringLike knows only `*` and `?`, so escape `[` first. `test_template.py`'s evaluator needs StringLike and StringNotLike.
- **Pin the approved type in the apply's session policy.** Add a Deny on CreateEndpointConfig and CreateTrainingJob with `ForAnyValue:StringNotEquals` on the approved type (lens ops-publish).
  - It fits: 1,713 characters in us-east-1 and 1,783 in ap-southeast-2 for deploy, and 1,651 for training. The limit is 2,048 (`session_policy.py:18`).
  - Then "one type per approval" holds in IAM even on a wide stack.
- **The gap that stays.** Read and invoke sessions carry no session policy (`aws.py:491-504`). On a wide stack, a read session could create an endpoint config of any type the stack allows. Per-type quotas, mostly 0 by default, then limit what can start. Document this. This is why decision A matters.
- **Unverified:** whether `sagemaker:InstanceTypes` also covers `InstancePools` (endpoints) and `InstancePreferences` or `InstanceGroups` (training). botocore has all three fields. No AWS doc says the key includes them. gpubox never sends them. A $0 AccessDenied check answers it (section 7). Also: `InferenceComponentSpecification` now has its own `InstanceType` (multi-type endpoints), and CreateInferenceComponent has no `InstanceTypes` key. Listed in section 10.

### 6.4 Regions
- **`REGIONS` is fixed** at us-east-1 and us-west-2 (`aws.py:51`). Each region needs image registries (`engines.lock.json:5`) and rates.
- **Keep it.** Opening the catalog doesn't need new regions.
- **Later:** a region is supported when the rate table and the lock both have it (lens ops-publish). GPU families differ a lot per region (3.6). `session_policy` builds `arn:aws:` ARNs (lens), so China and GovCloud stay out.

## 7. Testing

### 7.1 Offline invariants (pure unit tests on the generated catalog; the 95% coverage rule applies)
- Every type is in botocore's `ProductionVariantInstanceType` (or `TrainingInstanceType` for training rows).
- Every row has `arch == "amd64"`. No family from `excluded` appears.
- Every GPU row has a count, model, memory_gb, bandwidth_gbs and compute_capability. Every row has vcpu, cores and memory_gib.
- Quota codes are unique and look like `L-[0-9A-F]{8}`.
- Rates: every rate is positive. A type may lack a rate in a region. The rates test (`test_sagemaker_rates.py:61-66`) must accept that.
- Rows are sorted by the us-east-1 rate.
- Engine rules, over every row:
  - Ray CUDA is refused on p6, g7 and g7e while it is on gpu-3-1.
  - TEI CUDA is refused on p6-b300.
  - vLLM is never offered below CC 7.5.
  - For vLLM only: a bf16 checkpoint below CC 8.0 without a dtype is refused. TEI on g4dn is not refused for bf16. FP8 on g4dn is not refused.
  - Sizing uses 4 bytes per weight when the fix is float32.
- Selection on a fixture catalog:
  - A too-big model skips the small type that has quota and lands on the cheapest type that fits.
  - Quota reads stop after the pick plus 2.
  - A blocked better type is one "recommended, not enabled" row.
  - Fix lists hold at most 3 names.
  - The deployed type wins.
- A golden test: today's fixtures still pick ml.g6.xlarge for GPU. For CPU, ml.c6i.xlarge, or the cheapest x86 xlarge type, once decision E settles IC support.
- The frozen CPU limit: a model above today's limit goes to the GPU even though r-family types are in the catalog.
- IAM: the evaluator checks that a pattern allows `ml.g6.12xlarge` and denies `ml.p5.48xlarge`. The session pin denies a second type.

### 7.2 Test-account limits (`docs/working-rules.md:29`)
- **The quotas on 2026-10-11:** g6.xlarge 1, g6.4xlarge 50, g6e.xlarge 10, g5.xlarge 4, p4d.24xlarge 61, c6i.xlarge 8.
- **Add one test-only constant:** ml.c6i.xlarge, ml.g6.xlarge and ml.p4d.24xlarge, plus ml.c5.xlarge for training.
  - Use it in `tests/spike/conftest.py:76` (`wanted_parameters`) and `tests/integration/aws/t2.py:97-108` (`llm_instance`).
  - The test stack keeps an explicit narrow list, whatever the template default becomes.
- **Point the catalog-shape unit tests at a sample row**, not at the full list. Change `test_sagemaker_preflight.py:180-191`'s off-list example to a type in `excluded` (for example ml.inf2.xlarge) or to a made-up name.

### 7.3 The smallest real-AWS set (within the caps; human 2026-10-21: skip GPU T2s once the code works)
- **$0, no instance starts:**
  1. The StringLike caps allow a pattern-matched type and deny another, for the endpoint config and the training job. Re-run spike D's deny and `test_t2_train_iam` with the new operators (lens ops-publish).
  2. The session pin denies a second type.
  3. An `InstancePools` type the cap leaves out is denied. This settles the open question in 6.3.
  4. Optional (decision E): one IC-style CreateEndpointConfig per hosting family, tagged and deleted right away, to learn which families SageMaker refuses.
     - Make it with the admin role, because the stack cap blocks the operator role on types it leaves out.
     - Endpoint configs cost nothing.
- **Paid, optional (decision D):** one Ray CUDA T2 on ml.g6.xlarge with gpu-4-1. That is $1.1267/h, and the existing `test_t2_ray_cuda` took 11 min on g6 (`docs/progress.md:395`). So about $0.25 (estimate).
- **Not reachable in the test account:** Turing (g4dn), Hopper (p5 family) and Blackwell (p6, g7, g7e) have no quota there (lens). They ship with the "not run by gpubox" label.
- **After every real test:** tear down and run the verify sweep, as today.

## 8. Phased plan (smallest first)

Each task lists its files and its acceptance test. T1 to T6 change no behaviour for today's 3 types. They can merge on unit tests before the catalog grows.

- **T1. Missing data never crashes.**
  - Files: `allowlist.py` (`price`, `load`), `target.py` (prepare and the candidate filter), `train.py:330, :473`, `apply.py:1985`, `src/gpubox/bench.py:167`, `idle.py:115`, `scripts/sagemaker_rates.py:34-35`.
  - Acceptance: a fixture type with no us-west-2 rate is refused "not offered in us-west-2" at plan, with no KeyError anywhere. The rates script leaves a 0-price type out.
- **T2. Short fix texts.**
  - Files: `cli.py:568`, `config.py:754, :756`, `target.py:125-133, :1309`, `select.py:483, :697, :898`, `images.py:87`.
  - Acceptance: with a 200-row fixture, no error names more than 3 types. A typo gets a close-match suggestion.
- **T3. Quota defaults.**
  - Files: `preflight.py:25-33, :207`, `bootstrap.py:161`.
  - Acceptance: NoSuchResource with a default of 2 reads 2. AccessDenied on the applied read still raises.
- **T4. Freeze the CPU-or-GPU limit.**
  - Files: `detect/rules.py:159-170`, `select.py` (`_tei_accelerator`, `cpu_ok`).
  - Acceptance: the golden test in 7.1. Today's fixtures choose the same accelerator.
- **T5. Fit before quota, lazy quotas, stack split.**
  - Files: `target.py:1382-1428, :275-294, :1553-1620`, `preflight.py:222-232`, `recommend.py:84-134`.
  - Acceptance: the selection tests in 7.1. Plan and approve render the same quota reads.
- **T6. Engine rules by hardware.**
  - Files:
    - `engines.lock.json`: a CC rule per GPU key, which `scripts/bump_engines.py` must carry over.
    - `images.py` (`for_instance`: arch, CC, AMI by family).
    - `select.py:265-268` (`_gpu_cc` takes the highest CC).
    - `sizing.py` or `select.py` (the bf16 rule for vLLM only, and the float32 case that sizes at 4 bytes).
    - `engine_env.py` (`USE_FLASH_ATTENTION=false` for TEI on CC 7.5).
    - `own_image.py:329-345` (skip gpu-3-1 on p6, g7 and g7e).
  - Acceptance: the engine rules in 7.1, over a fixture catalog with g4dn, g5, p5, p6-b300 and g7e rows.
- **T7. The generated catalog.**
  - Files: a new `scripts/sagemaker_catalog.py` with `write` and `check`, or a grown `scripts/sagemaker_rates.py`. Then `instances.json`, `allowlist.py` (docstring, `cores` field, `defaults` and `named_only` per decision B), the test constant (7.2) and the unit-test pins (item 20).
  - Inputs: the Price List, EC2 DescribeInstanceTypes, the hand GPU table and ListAWSDefaultServiceQuotas, all read-only.
  - Acceptance: the invariants in 7.1. `check` reports no drift. The test stack still allows only the test types.
- **T8. D4 and the labels.**
  - Files: `target.py:154-172, :532-552, :61-70, :178-195`.
  - Acceptance: `RECOMMENDED_OFF_LIST` is gone. The vllm-cpu-cores warning names ml.g6.2xlarge with its real rate and quota code. Idle-tail numbers on g5 say "estimate, carried over from ml.g6.xlarge".
- **T9. Stack caps and the session pin** (after decision A).
  - Files: `bootstrap/gpubox.yaml:9, :12, :204, :213, :364`, `target.py:275-294`, `train.py:162-163`, `session_policy.py:79-117`, `bootstrap.py` (`--instance-type`), `cli.py:2606-2624`, `tests/unit/test_template.py` (evaluator, `:602-604`), plus a new S8-style evidence record.
  - Acceptance: the IAM unit tests in 7.1, then the $0 checks in 7.3.
- **T10. The apply-time refusal map.**
  - Files: `apply.py`, at the CreateEndpointConfig error handling.
  - Acceptance: a unit test turns the c7i ValidationException text into a refusal that names the plan's next alternative.
- **T11. Docs and skill text, in the same change as the code they describe.**
  - Files: `skills/gpubox-deploy/references/deploy-details.md:48-58`, `skills/gpubox-deploy/references/setup.md:26`, `docs/specs/2026-10-11-gpubox-interfaces.md:343` (5.8), `README.md`, `docs/verification.md`.
  - The new skill steps, plain:
    1. Let plan pick, or name any `ml.*` type.
    2. Relay plan's fit, rate, quota and "not run by gpubox" lines.
    3. Approve one type at a time.
    4. On instance-not-allowed, an admin widens the stack's list.
    5. On a quota refusal, relay the code and URL, and don't file it yourself.
  - Acceptance: try it with a real agent by hand (human 2026-10-21, plain procedural skills).
- **T12. Optional real runs** (decisions D and E): the Ray CUDA gpu-4-1 T2 and the IC probe. Acceptance: the results are recorded in `docs/progress.md`, `instances.json` is updated, and the sweep shows nothing left.

## 9. Decisions for the human

**A. The stack template's default AllowedInstanceTypes and TrainInstanceTypes** (a security boundary).
- Options:
  - (a) Keep a narrow default (`ml.c6i.xlarge,ml.g6.xlarge`), now taking patterns, so an admin widens it with `ml.g6e.*` and similar.
  - (b) Ship `ml.*`, add the session pin (6.3), and document that per-type quotas are the remaining cost ceiling for read sessions.
  - (c) Ship `ml.*` but leave out the most expensive families (p5, p6), for example as a second StringNotLike list.
- Recommendation: (b). It is what "assume the user has all the infra" means. Most per-type quotas default to 0, so a fresh account still starts nothing big. The pin makes "one type per approval" hold in IAM. (a) would make almost every type "recommended, not enabled" until an admin acts.
- Either way: the test stack keeps its explicit narrow list.

**B. What plan picks on its own.**
- Options:
  - (a) Every catalog type the stack and quotas allow, cheapest that fits. Delete `named_only`, `admin_step` and `named_only_warning`.
  - (b) Keep a short `defaults` list. Every other type works only when named.
- Recommendation: (a), with one hardware rule. GPUs below CC 8.0 (g4dn) stay out of the automatic pick, because of vLLM's bf16 rule and TEI's experimental Turing build. They are allowed when named, under the bf16 rule. Consent shows the price, and quotas and the stack still cap it.
- Note: under cheapest-first, p4d wins only when nothing cheaper fits.

**C. Neuron (inf, trn) and Graviton (arm64).**
- Options:
  - (a) Leave both out, with a clear reason ("no Neuron engine in gpubox", "gpubox images are x86").
  - (b) Add Graviton through AWS's arm64 vLLM CPU SageMaker image (vLLM 0.30.0, lens). That revisits D5.
  - (c) A Neuron engine: Neuron DLCs, the neuron-2 AMI, and models compiled ahead of time. That is a large slice.
- Recommendation: (a) now. Revisit (b) only if a user without GPU quota asks.

**D. The Ray CUDA AMI.**
- Options:
  - (a) Keep gpu-3-1 and refuse Ray CUDA (and own CUDA 12 images) on p6, g7 and g7e. $0.
  - (b) Move ray-cuda to gpu-4-1 after one Ray CUDA T2 on ml.g6.xlarge (about $0.25, estimate). Every gpubox GPU image would then use one AMI, which AWS lists for every NVIDIA family. The per-family AMI rule shrinks to "the family is in AWS's table".
- Recommendation: (b). TEI CUDA's CUDA 12.9 image already runs on gpu-4-1 (`engines.lock.json:27`). If the T2 fails, fall back to (a).

**E. The $0 inference-component probe.**
- Options:
  - (a) In the test account, with the admin role, create one IC-style endpoint config per hosting family. Tag it and delete it right away. Record the families SageMaker refuses.
  - (b) No probe. Ship the c7i refusal and the apply-time refusal map (T10), and learn from users.
- Recommendation: (a). These are write calls, so they need your approval, but no instance starts and nothing is billed.

**F. Real GPU tests for new families.**
- Options:
  - (a) None beyond D. Label every arch gpubox has not run.
  - (b) Add vLLM and TEI smokes on ml.g5.xlarge (A10G, the one new arch the test account can reach, $1.408/h). About $1 to $2 (estimate).
  - (c) Ask for test-account quota for g4dn, p5 or g7. That takes days and costs far more per hour (3.2).
- Recommendation: (a), per your 2026-10-21 rule. vLLM on 8.6 runs the sm_80 code, which is a low risk.

## 10. Unverified claims and open questions

- **IC support:** which families besides c7i refuse inference components. No AWS list exists (3.5). Decision E answers it.
- **"No rate":** whether a missing on-demand rate (p5e, p6e-gb200, trn2 in us-east-1) means "not sold on demand there" or only that the price list lags.
- **"ml.p6.*":** whether the AMI table's "ml.p6.*" covers p6-b200, p6-b300 and p6e-gb200 (3.4, 4). Decision E's $0 probe can answer it.
- **Rate counts:** the 7,026 rates in 104 calls across 34 regions (6.1). Only 34 regions and 3,858 hosting rates in 54 calls were re-checked.
- **vLLM on g4dn:** no T4 run exists on any pin, so "runs" rests on vendor docs.
- **Ray bf16 on T4:** whether torch 2.10 bf16 kernels work, and how fast, on sm_75 (4(c)).
- **The g7 driver:** EC2 says 595 (CUDA 13.2). SageMaker's gpu-4-1 is 580 (CUDA 13.0). Would vLLM (CUDA 13.0) start on ml.g7 under gpu-4-1? Untested.
- **Ray on gpu-4-1:** whether Ray CUDA (CUDA 12.9 base, cu128 torch) starts on gpu-4-1. Expected yes, untested (decision D).
- **The arch lists inside the pinned images:**
  - vLLM's comes from AWS's build config at the same vLLM commit and CUDA version (checked).
  - TEI's comes from AWS's entrypoint on `main`, matched by date to the pinned digest (lens).
  - Neither was read from the images themselves.
- **vLLM on sm120:** which FlashAttention version vLLM picks on CC 12.0, and whether it starts without optional extras.
- **gemma2/gemma3/glm4 on a T4:** verified: an explicit float16 raises ValueError for these types (`model.py:2369-2391`). Under dtype auto they run as float32. So the fix is float32 for them, which doubles sizing bytes. gpubox must not branch on these model types. It may only size for what vLLM really serves.
- **Training-host drivers:** which drivers SageMaker training hosts run per family. This matters for the Ray DLC as the training image on g4dn and Blackwell. No AWS doc was found.
- **Quota codes:** whether they are the same in every region (6.2). Whether a quota exists only where the type is offered.
- **The IAM key and pools:** whether `sagemaker:InstanceTypes` covers InstancePools, InstancePreferences and InstanceGroups (6.3).
- **Disks:** whether CreateEndpointConfig refuses `VolumeSizeInGB` on types with local NVMe, and the default EBS size on EBS-only types. The frozen CPU limit (step 4) keeps CPU models small, so this matters only for a named large CPU type.
- **The CPU copy limit:** whether the IC's 4096 MB reservation caps the container's memory (`docs/verification.md:343`). And how to size a CPU copy on bigger CPU types (item 15).
- **The cheapest CPU type:** whether another x86 xlarge type is cheaper than ml.c6i.xlarge in us-east-1 or us-west-2 (section 5).
- **Inferentia:** whether `NumberOfAcceleratorDevicesRequired` counts chips or NeuronCores on inf2, and trn2's real accelerator memory. These matter only if decision C becomes (c).
- **How lens disagreements were settled:**
  - The policy sizes: re-measured here (6.3).
  - 55 vs 56 types with no rate: 277 - 222 = 55, the code lens was right (3.6).
  - Keeping `named_only` vs deleting it, and the stack default: left to the human as decisions A and B.
  - Quota codes looked up at run time vs stored: stored, because a run-time lookup needs a new IAM grant (6.2).
  - An accelerator-kind field vs leaving types out: leave them out in the generator, with an `excluded` reason map (section 5, step 1). That needs no new field and no new code path.

# Deployment-spec spikes A–D: results (2026-10-12)

These are the spikes of [`research/2026-10-12-deployment-spec.md`](../research/2026-10-12-deployment-spec.md) section 9, rows A–D (human: "Run spikes A-D now"). A ran on this host only. B, C and D ran in the SageMaker test account (<test-account>, us-east-1) as plain boto3 tests in `tests/spike/ds/`. Evidence for each item is in `docs/spikes/ds/*.json`, and the failed attempt is kept as `a-attempt1.json`. Every AWS run tore down in `finally`, and the reaper plus a read-only sweep confirmed nothing was left. That covers endpoints, configs, models, ICs, log groups, lineage, the S3 prefixes, both ECR repos and the `gpubox-ds-spike` stack with its two roles. The shared `gpubox` stack was used as it was and never updated.

**Result: A, B, C and D passed. Total cost about $0.11** (B $0.055 and C $0.049 of ml.c6i.xlarge endpoint time; A and D $0; ECR and S3 under $0.01). The design holds, with three corrections. Isolated containers **do** get role credentials, though they have no egress. The 6 MiB payload limit isn't enforced on an IC. And operator reads on AWS DLC repos aren't in 0.7.

**Setup:**
- **Draft 0.7 IAM:** a separate stack, `gpubox-ds-spike` (`tests/spike/ds/ds-spike.yaml`). It carries the 0.6 operator and runtime statements, scoped to `gpubox-ds-*` names because the account is shared. On top of those it has `PullOwnImages`, `ReadOwnImages`, `RequireNetworkIsolation` = true and `AllowedInstanceTypes` = c6i, c7i, g6.
- **Stack lifecycle:** it was created in 63 s and deleted in 32 s, once per session, three times (`spike-stack.json`).
- **Staged data:** every object went under run-scoped prefixes, `weights/test-ds-<run>/` and `bundles/test-ds-<run>/`. The weights came by server-side copy of the shared cache (6 s), because another session's `down` had emptied that cache earlier in the day.

## (A) What is inside the pinned Ray images (local, $0): passed
- **Digests:** the manifests fetched anonymously from public ECR hash to exactly the `engines.lock.json` pins. Compressed sizes are 4,708,791,664 B (CPU) and 6,888,297,771 B (CUDA).
- **Platform:** both images run Python 3.13.12 on Amazon Linux 2023 with glibc 2.34. The vendoring platform tag is therefore `manylinux_2_34_x86_64` (uv: `x86_64-manylinux_2_34`).
- **One freeze for both:** the CPU and CUDA images have the same `pip freeze` (138 packages, sha256 `f7cf75ff8450…`). The CPU image ships the CUDA torch build (`2.10.0+cu128`) and the `nvidia-*-cu12` wheels.
- **The freeze against `docker/ray/uv.lock` on main:** 135 of 138 packages match at the lock's version, with no version differences. Three are outside the lock, installed by pip after `uv sync`:
  - `uv` 0.12.24, unpinned in `install_python.sh`;
  - `prettytable` 3.18.0 and `wcwidth` 0.9.2, from the OSS-compliance step (inferred).

  Attempt 1 asserted strict equality and failed on these three. The entrypoint and `sagemaker_serve.py` are byte-identical to main's.
- **`import cv2` fails in both images**: `ImportError: libxcb.so.1`. A vendored `opencv-python-headless==4.14.0.94` (the same version, 169 MB installed) on PYTHONPATH shadows the image's `cv2`, and it imports and works (`cv2.resize`).
- **Site-packages:** there is no `sitecustomize` or `usercustomize`. Site-packages is writable (root) and holds two `.pth` files (`_cuda_bindings_redirector.pth`, `distutils-precedence.pth`).
- **CUDA image metadata:** `NVIDIA_REQUIRE_CUDA` is `cuda>=12.9` plus `brand=…,driver>=N,driver<N+1` alternatives for drivers 535, 550, 560, 565 and 570. `CUDA_VERSION` is 12.9.1.

**What it changes:**
- **The bump script records the image's measured freeze per digest.** That's the constraints file, not the repo's `uv.lock`: `uv` is unpinned, and the three extras would otherwise be unconstrained. One file serves both Ray digests today.
- **Section 3.8's OpenCV case is answered:** vendor `opencv-python-headless` and leave `opencv-python` alone. No image build is needed for it.
- **Section 3.7's OR reading is confirmed** on the real variable. The 550 clause is what lets the image run on gpu-3-1.

## (B) Vendored deps on an isolated Ray CPU IC: passed (with one expectation corrected)
- **Vendoring:** the GLiNER2 hero, with no `code/requirements.txt`. `gliner2[local]==2.1.0` was resolved on this host against A's freeze with `uv pip compile --python-platform x86_64-manylinux_2_34 -c freeze --generate-hashes`.
  - **Packages:** 4 were vendored (`accelerate`, `gliner2`, `peft`, `psutil`) and 59 came from the image. All were wheels, with nothing built from source.
  - **The `deps` tree:** 475 files and a 1.41 MB Gzip tarball.
- **Isolation and env:** the Models and the endpoint config both had `EnableNetworkIsolation`, and each Model had 20 env entries. Both IC startup timeouts were 600 s, and every create ran as the draft operator.
- **v1, the `deps` tree as a Gzip `S3Object` AMDS channel plus `PYTHONPATH`:**
  - The IC was InService in **225.6 s** (M0 (a) 199 s, M0 (d) 214 s), and the first 200 came 0.9 s later. Its entities were the same as M0 (a)'s.
  - `gliner2`, `peft` and `accelerate` imported from `/opt/ml/additional-model-data-sources/deps`.
  - The logs show no pip and no index.
- **v2, a wheelhouse `S3Prefix` channel plus a generated `--no-index --find-links … --only-binary=:all: --require-hashes` `code/requirements.txt`:**
  - The IC was InService in **215.0 s**, on an instance where v1 had already pulled the image. Its entities were the same.
  - The DLC's own pip installed 4 local wheels ("Processing /opt/ml/additional-model-data-sources/deps/…"). Everything else was "Requirement already satisfied", with no index access.
- **Unproven pieces of section 4.2, now proven:**
  - Gzip on an AMDS channel works.
  - Exec bits survive SageMaker's untar: `0755`, and a shell probe ran.
  - `PYTHONPATH` from the Model's `Environment` reaches the Serve replicas. The replica's `sys.path` is `/app`, `/usr/local/bin`, Ray's `thirdparty_files` and `_private/workers`, `/opt/ml/model`, `/opt/ml/model/code`, the deps channel, the stdlib, then site-packages.
  - A `.pth` in the tree is **not** processed, as predicted.
  - Ray's `thirdparty_files` comes first, so the vendored `psutil` was shadowed by Ray's own copy (the same version).
- **Network inside the container:** DNS fails, there's no route out (`1.1.1.1:443` is unreachable) and IMDS is unreachable. **But the container-credentials endpoint (`169.254.170.2`) answers 200, and boto3 finds credentials ("container-role").** C saw the same in an own image: temporary `ASIA…` keys, with no RoleArn in the response. The row's expectation "no credentials" is false for IC endpoints. Only "no egress" holds.
- **The mismatched-isolation create:** a non-isolated Model (made by the admin; the operator's guard refuses it) as an IC on the isolated endpoint. `CreateInferenceComponent` refused it synchronously in 1.1 s with `ValidationException: Model and endpoint config have different network isolation configurations…`.
- **Writable model dir:** `/opt/ml/model` is writable for a root container on an IC. Section 3.3 says read-only. In C it was read-only for uid 1000.
- **Teardown:** each IC delete took 155–175 s.

**What it changes:**
- **Default to the vendored tree (v1).** It runs no pip at wake and serves under isolation. The offline wheelhouse (v2) works too, so question 3's fallback is real, but it isn't needed for this hero. `network = "isolated"` as the default for every deployment (product decision, "after spike B passes") is now unblocked.
- **The vendor step should drop `bin/`.** `uv pip install --target` writes console scripts whose shebang is this host's interpreter path. Otherwise rewrite them.
- **Section 4.2 step 4 must say Ray's `thirdparty_files` precedes the deps channel.** In the pinned CPU image it holds only `psutil` 7.2.2 and `colorama` 0.4.6. Plan can skip vendoring them.
- **Correct the section 3.6, 4.1 and 5 claims.** Under isolation an IC container still holds the execution role's credentials, but has no network to use them. The response body is the only way out. This leaves residual 4 as stated (egress is what isolation removes) and reinforces "never bake secrets in". It doesn't support any "no credentials" wording.
- **The classifier gets a synchronous mismatch error.** The receipt or plan should make the Model and the endpoint config agree, which render does already.

## (C) An own image end to end with the scoped grant: passed
- **Image and repos:** a 118 MB `python:3.13-slim` image (44 MB compressed) with a stdlib server. It was pushed to a new private, tag-immutable, AES256 `gpubox/test-byoc-<run>` and to `gpubox-test-foreign-<run>`, which is outside `gpubox/*`.
- **Plan by tag, as the operator:**
  - `DescribeImages` gave the digest, equal to the pushed one.
  - `BatchGetImage` read the manifest.
  - **`GetDownloadUrlForLayer` serves the config blob**, verified by its sha256.
  - The contract checks warned on the `USER 1000` + `EXPOSE 7860` variant (`root`, `port_8080`) and passed the root one.
  - A one-entry manifest list (`docker manifest create/push`) resolved to its amd64 child, the root digest.
- **SageMaker takes an index digest.** A Model on the manifest-list digest created, and its IC served in 51.5 s.
- **Weights as the primary `S3Prefix` `ModelDataSource` (no `[code].dir`):** the server listed all 8 staged files under `/opt/ml/model`, readable by both root and uid 1000.
- **`DataCacheConfig {EnableCaching: true}` is accepted** on such a Model. It reads back on `DescribeInferenceComponent`, and the IC was InService in 61.9 s.
- **IC image readback isn't available.** `DescribeInferenceComponent` has no `Specification.Container` for a Model-based IC, so there's no `DeployedImage`. `DescribeModel` `PrimaryContainer.Image` returns the digest URI as given.
- **The non-root variant serves.** SageMaker ran it as uid 1000 with `serve` as argv, and `EXPOSE 7860` didn't matter because it listens on 8080.
- **The foreign repo is denied twice and fails fast:**
  - plan's `DescribeImages` gave `AccessDeniedException … no identity-based policy allows the ecr:DescribeImages action`;
  - `CreateModel` refused it **synchronously in 0.6 s** with `ValidationException: Role …/gpubox-ds-spike-runtime cannot pull <image>. Ensure that the role exists and the image was granted pull permission.`
  - No IC ever reached `Creating`, so 0 s billed.
- **Payloads:** bodies of 6,291,456 B, 6,291,457 B and 20,000,000 B all returned 200, with the full size received by the container. The API reference still says 6,291,456 maximum, and botocore doesn't enforce it client-side.
- **Cleanup:** the reaper (now ECR-aware) deleted both repos with the run.

**What it changes:**
- **Section 3.4 is settled.** The config read works under `ReadOwnImages`, and an index digest is accepted. Pinning the amd64 child stays the safer rule, because it's what the receipt can name.
- **Receipts record `DescribeModel` `PrimaryContainer.Image`.** There's no IC readback.
- **The design is confirmed for own images with weights:** primary `S3Prefix` at `/opt/ml/model` plus `DataCacheConfig` (critic finding 4).
- **The classifier maps a pull denial at `CreateModel` (`ValidationException`, "cannot pull") to "image not pullable by gpubox-runtime".** It doesn't bill.
- **Treat 6 MiB as a documented, not enforced, limit.** Warn above it and don't refuse. The real ceiling is above 20 MB and wasn't measured.
- **Non-root images work.** The `root` and `port_8080` checks stay warnings, and the docs' "three-line fix" only needs "listen on 8080 and accept `serve`".

## (D) The 0.7 IAM guards, simulated and real ($0): passed
- **`RequireNetworkIsolation` (Deny, `BoolIfExists: {sagemaker:NetworkIsolation: "false"}`):**
  - Simulator: `CreateModel` and `CreateEndpointConfig` are `explicitDeny` for false and for omitted, and `allowed` for true.
  - Real calls as the operator: false and omitted were `AccessDeniedException … with an explicit deny`, and true created both. So AWS does put the key in both requests.
- **`AllowedInstanceTypes` (Deny `ForAnyValue:StringNotEquals` plus a `Null` deny):**
  - c6i and g6 are allowed.
  - p4d.24xlarge, a mixed c6i + p4d config and an omitted type are denied, both simulated and real. A real two-variant config is refused by IAM before validation.
- **`ReadOwnImages` (operator):** the four reads are allowed on `gpubox/*` and implicitly denied on:
  - a repo outside `gpubox/*`;
  - another prefix;
  - `gpubox/*` in another region;
  - **AWS's DLC account 763104351884**.

  Real calls agree: inside `gpubox/*` the answer is `RepositoryNotFoundException`, which means IAM allowed it, and outside it, and on 763104351884, it's `AccessDeniedException`. The operator has no ECR push, delete, repo-policy or create.
- **`PullOwnImages` (runtime):** pulls are allowed on `gpubox/*` and on the DLC accounts, and denied elsewhere. The runtime role has no describe and no writes.

**What it changes:**
- **The guards can ship as designed.**
- **Question 12 (other AWS DLCs through `image`, unsupported) needs one more grant.** Plan can't pin a tag or read the config of a DLC outside the lock, because the 0.7 operator has no reads on 763104351884 or 683313688378. Choose one:
  - add `ecr:DescribeImages`, `BatchGetImage` and `GetDownloadUrlForLayer` on those two accounts' repos to `ReadOwnImages`;
  - require a digest and skip the config checks with a warning (section 3.6, residual 3).

  `PullDlcImages` already lets SageMaker pull them.

## Section 10 questions these settle
- **Q2 (local vendoring), done:** the resolve and vendor took under a second on this host with warm uv and pip caches (compile 0.1 s, tree 0.1 s, wheelhouse 0.3 s), wheels only, with no billed job.
- **Q3 (offline pip fallback):** proven (v2), but not needed for the hero.
- **Q4 (own images in M1b after isolation):** the 0.7 grants work end to end, and a wrong repo fails at `CreateModel` with no billing.
- **Q7 (isolated by default):** B passed, so the "for all after the spike" half of the decision can land. The docs must say "no egress", not "no credentials".
- **Q11:** done, for about $0.11.
- **Q12:** needs operator ECR reads on the DLC accounts, or digest-only (D).
- **Also settled from section 3.3 and the critic's list:**
  - an index digest is accepted;
  - `GetDownloadUrlForLayer` serves config blobs;
  - there's no IC `DeployedImage` readback;
  - an isolation mismatch is a synchronous `ValidationException`;
  - more than 16 env entries are accepted on an IC's Model;
  - `DataCacheConfig` is allowed without AMDS;
  - `cv2` is broken in the Ray DLCs, and the headless wheel fixes it.

**Not measured:** section 12.3's question of whether the two startup timeouts run back to back. Every IC here started well inside 600 s.

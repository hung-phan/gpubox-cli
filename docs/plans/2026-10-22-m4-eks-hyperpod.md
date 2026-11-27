# M4: the EKS target (a KubeRay RayService) and the HyperPod layer, Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

The 2026-10-22 revision applies the human's no-ingress decision (product-decisions, "Privacy on EKS is 'no ingress'") and the plan review of the same day.

**Goal:** `gpubox deploy --on eks` puts the same generic Ray app gpubox ships to SageMaker into a KubeRay RayService in the user's own namespace. Nothing has ingress, so the deployment is private. It gets ClusterIP Services only. The person reaches it with `kubectl port-forward` on 127.0.0.1 and their own kube credentials. A consent gate guards the deploy, and gpubox verifies the teardown. A small read-only HyperPod layer then lets the same target run on SageMaker HyperPod clusters that use EKS.

**Architecture:**
- A new target package, `src/gpubox/targets/eks/`, has the shape of `targets/sagemaker/` but is much smaller:
  - a kubectl runner that always names the context and the namespace (`kube`)
  - a pure renderer and linter (`render`)
  - read-only plan checks (`preflight`)
  - the deploy flow (`apply`), `status`, `teardown` and a loopback port-forward (`portforward`)
- Nothing gpubox-owned runs in the pods. The app's code rides one ConfigMap. An init container on the pinned image downloads a model's files with huggingface_hub's own `hf download`.
- Every request is data, as on SageMaker: `{kind, name, action, api, request}`, where `request` is the exact Kubernetes manifest. The plan hash covers:
  - the manifests
  - the live RayService's identity (`uid`, `generation`, its `gpubox/spec-sha256` annotation)
  - the context, the cluster (entry name, server, CA hash) and the namespace
- Apply walks the requests in order under the person's own context. `down` builds its own list from the ledger.
- The core needs few changes. `plan.TARGET_FIELDS`, `consent.TARGET_FIELDS`, the ledger's EKS header fields, the card's EKS "where" line and `events.FLOWS["eks-deploy"]` already exist. M4a fills in the target, adds the cluster's server and CA fields, and adjusts the flow.

**Tech Stack:**
- Python 3.10+.
- The user's own `kubectl`: no Kubernetes Python client (spec 3).
- KubeRay 1.6+ (the test cluster runs 1.7.0).
- Ray Serve 2.59 in AWS's Ray Serve DLC, pinned by digest in `engines.lock.json`.
- huggingface_hub's `hf` CLI in that image (the pod-side fetch).
- httpx (invoke).
- k3d and Helm for the local tier.

**Spec:**
- `docs/product-decisions.md`:
  - "Privacy on EKS is 'no ingress' (human, 2026-10-22)": no RBAC, no gate key, no Ray auth. Other pods in the cluster can call the model and the Ray head (accepted)
  - "HyperPod on EKS (human, 2026-10-22)" and "The real HyperPod test (human, 2026-10-22)"
  - v1 scope, "No model-specific code in the product", P6 salvage
- `docs/research/2026-10-22-hyperpod-eks.md`: section 3 option 1 and section 4 (the HyperPod layer and its tests).
- `docs/specs/2026-10-11-gpubox-design.md`. The parts the no-ingress decision supersedes are the Serve gate, the namespaced Roles, Ray token auth and section 9.4's identities and RBAC checks. Task 8 rewrites them.
  - section 4: EKS lifecycle, code and weights, EKS idle, teardown
  - section 5: EKS images
  - section 7: private only, EKS scope
  - section 8: errors
  - section 9.2 and 9.4: the k3d and EKS tests
  - section 12: the M4 row
  - section 13: overrides and open questions
- `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md` (part 2) S7: the EKS field detail. Its verb lists go with the RBAC.
- `docs/specs/2026-10-11-gpubox-interfaces.md`:
  - section 1: `--context`, `-n`
  - section 4: phases and classes
  - 5.2 to 5.7: files, ledger, names, labels
  - 5.9: EKS deadlines
- `docs/working-rules.md` (the EKS test cluster rules) and `docs/verification.md` (tiers, `.env`, protected namespaces and k3d clusters).

---

## Slices

| Slice | Ends in | Tasks | Detail here |
|---|---|---|---|
| **M4a: core deploy, invoke, status, down** | A CPU Ray app deployed, invoked and torn down for real on local k3d (real KubeRay) and on the shared EKS test cluster in `gpubox-test`. A test-only ServiceAccount confines the run to that namespace, and the "nothing has ingress" checks pass. | 8 | full |
| **M4b: lifecycle, operations, GPU and S3 mode** | stop/start, idle (scale to zero), code-only and resource redeploys, logs, the UI's port-forward proxy, `doctor`, S3 mode with EKS Pod Identity, the GPU path (Ray CUDA, and the LLM path on Ray Serve LLM), and one real GPU run on the test cluster | 11 | task titles and key requirements |
| **M4c: the HyperPod layer** | HyperPod clusters found by read-only calls, GPU groups sized with the instance catalog, node-health affinity, Kueue labels, the card's money lines, the linter and Never list, `doctor`. Unit tests cover all of it on API-shaped data. The milestone also requires a real run on a per-session, fully private HyperPod EKS test cluster at its end (human, 2026-10-22: "i want you to test in real eks hyperpod cluster later"). | 7 | task titles and key requirements |

M4b is the largest slice. Its planner may split it in two (operations on CPU, then GPU and S3 mode).

---

## Rulings

Each ruling is either the spec's (or the human's) answer, or a smaller completion of it. Numbers stay stable across revisions. Removed rulings say so. The main session records them in `docs/product-decisions.md` (worker's rulings, the human may reverse them).

1. **EKS identity for pods, first slice.**
   - Ruling: M4a ships ConfigMap mode only, and pods get no AWS identity at all. The app's code rides the `gpubox-<id>-code` ConfigMap (1 MiB cap). An init container downloads an ungated model's files from the Hub inside the pod, at the commit sha (ruling 15). Gated and private repos stop in plan.
   - M4b adds S3 mode with an **EKS Pod Identity association** for a ServiceAccount gpubox creates, `gpubox-<id>` (ruling 22). The association uses a role that trusts `pods.eks.amazonaws.com`, with S3 GetObject on `bundles/*` and `weights/*` only. gpubox prints the role and the association, and an admin applies them (IAM, not RBAC). M4b doesn't use IRSA.
   - Why: ConfigMap mode is the only mode the shared EKS test account allows today (design 13, option 3). It needs no admin IAM work, and it keeps the Hugging Face token off the pods. Pod Identity needs no OIDC provider and runs on Auto Mode and on HyperPod. Both list the `eks-pod-identity-agent` add-on (research 4.2).
   - Cost if wrong: every new worker pod downloads the weights from the Hub (slow, needs pod egress). Clusters without egress can't use M4a until M4b.

2. **Images for the CPU and CUDA templates.**
   - Ruling: the EKS target runs the same AWS Ray Serve DLC digests the SageMaker target already pins (`engines.lock.json` `sagemaker.ray-cpu` and `ray-cuda`, Ray 2.59.0). It pulls them in the cluster's region (`images.in_region`).
   - This supersedes the design's "multi-arch digest that ships without torch or transformers" sentence (section 5).
   - Why: gpubox builds and tests the generic app, the contract runtime (`app/gpubox_serve/`) and the vendored dependencies against exactly this image and its freeze. `engines/freeze/ray-cpu.txt` holds torch 2.10.0, transformers 5.19.0, huggingface_hub 1.33.0, boto3 1.43.108, smart_open 8.0.2 and starlette 1.7.0. The image lives in ECR, which private VPCs reach through endpoints. The human's HyperPod test frame requires that.
   - No model-specific code: the family picks the image, as on SageMaker.
   - Cost if wrong: amd64 only, so CPU templates can't use Graviton nodes (head and workers get `kubernetes.io/arch: amd64`). Each new node also pulls a large image. Whether the image has `wget` is unknown (ruling 5).

3. **The LLM path on KubeRay (M4b).**
   - Ruling: LLM tasks on EKS run Ray Serve LLM's `ray.serve.llm:build_openai_app` on AWS's Ray LLM DLC, with vLLM inside. That image is `ray:serve-llm-cuda`, digest-pinned through `scripts/bump_engines.py`.
     - gpubox's vLLM `[engine_args]` allowlist maps to `LLMConfig.engine_kwargs` (the same lower-case names).
     - The served model name is the deployment ID.
     - The image gets its own vendored vLLM capability file, as `engines/vllm-cpu.json` is for its image.
   - Rejected:
     - The Ray CUDA image with vLLM pip-installed through runtime_env: several GB at every start, and no vendoring in ConfigMap mode. ai-on-eks warns against it.
     - AWS's SageMaker vLLM image as a plain Deployment: not a RayService, so no Ray autoscaler and no shared lifecycle.
   - Why: it is the design's EKS LLM image (section 5 table, section 13 override). It is the only Ray LLM image AWS ships for EKS ("GPU on EC2 and EKS", AWS DLC page read 2026-10-22). It is pullable from ECR, and it is generic (LLMConfig names no model). ml-review agrees that vLLM is the general-purpose default engine (wiki: ml-training/inference-optimization §8).
   - Cost if wrong: that page lists vLLM 0.26.0, against SageMaker's 0.31.1. The capability file will refuse some newer architectures at plan on EKS. That refusal is honest, and better than a failed start. The fallback is `rayproject/ray-llm` pinned by digest, from Docker Hub, which a private cluster can't reach without a mirror.

4. **GPU sizing on EKS nodes (M4b), and plain-EKS node types.**
   - Ruling: each GPU worker pod requests whole GPUs (`nvidia.com/gpu: N`), and tensor parallel stays inside one pod, never across pods.
   - Hardware facts come from the instance catalog:
     - An EC2 type the user's `[eks] node_selector` names (`node.kubernetes.io/instance-type: g5.xlarge`) maps to its `ml.` row (`ml.g5.xlarge`). The row gives GPU count, memory and compute capability only, never price.
     - `eks.amazonaws.com/instance-gpu-name` or `karpenter.k8s.aws/instance-gpu-name` maps to the smallest catalog GPU of that name.
     - A HyperPod group's `ml.*` type is a catalog row as it is (M4c).
   - gpubox never picks an EC2 type for plain EKS: Karpenter does.
   - With unknown hardware:
     - A Ray app plans, with a `gpu-fit-unchecked` warning.
     - gpubox refuses a vLLM plan (`gpu-unknown`), because its `max_model_len` and KV-cache budget need the GPU memory. ml-review rates an unaccounted KV budget a HIGH-severity risk (wiki: ml-libraries/vllm §"Critical Parameters").
   - Pod CPU and memory requests come from the row, with headroom: kuberay#3079 shows Auto Mode rejecting requests close to the node's size.
   - Plain-EKS `price_per_hour` stays "unknown" (design 4).
   - Why: gpubox doesn't read nodes, and the catalog already holds every type's hardware. The wiki names tensor parallel across pods on plain EKS networking as an anti-pattern (ml-training/inference-optimization §7.3: "TP within a node, replica across nodes").
   - Cost if wrong: an unpinned GPU pool may land a smaller GPU than the user meant. gpubox then refuses vLLM at plan (safe), and a Ray app may fail its load, which it reports as `model-load`.

5. **Probes without `wget`.**
   - Ruling: gpubox renders the worker container's readiness probe itself, in the form of KubeRay's own `BasePythonHealthCommand` (`python -c "import urllib.request ..."`). It checks `http://localhost:52365/api/healthz` and `http://localhost:8000/-/healthz`. KubeRay's other probes stay as they are. Task 1 checks whether the installed operator (1.7.0) still renders `wget` exec probes for the head or for worker liveness on Ray 2.59. If it does, gpubox renders those too, in the same form.
   - Why:
     - KubeRay injects a `bash -c "wget ..."` readiness probe on RayService workers whatever the Ray version (`kuberay/ray-operator/controllers/ray/common/pod.go:830-847`).
     - An earlier study found that AWS's serve-ml image lacks `wget` (`docs/specs/2026-10-10-build-vs-reuse.md:36`).
     - KubeRay keeps a probe the user set (`pod.go:803, 822`).
   - Cost if wrong: if KubeRay changes its probe semantics, gpubox's probe drifts from theirs. Task 1 and the k3d tier catch it.

6. **EKS flow events.**
   - Ruling: EKS flows start with `plan` and `consent`, like every other target. The CLI emits one `plan` event for every command (`cli.py:1159`), so `preflight`, `render` and `diff` are steps inside it, not events.
   - `events.FLOWS["eks-deploy"]` becomes `plan, consent, bundle, apply-check, apply, operator-reconcile, pods-scheduled, image-pull, serve-deploy, smoke, ready`. M4b inserts `stage-weights` after `consent` in S3 mode. The interfaces doc's two EKS rows change to match.
   - Why: one rule for every target. Nothing emits those three phases today.
   - Cost if wrong: none found. No reader watches for them.

7. **Contexts** (simplified 2026-10-22).
   - Ruling: an EKS deployment has one context and one namespace: `gpubox.toml`'s `[eks]`.
     - `init --on eks` and `deploy <model-id> --on eks` take `--context` and `-n`, and write them into `[eks]`. `deploy` takes them only when it inits a new app (review I10).
     - Every other command refuses a `--context` or `-n` that differs from `[eks]` (`context-differs`: "edit [eks] in gpubox.toml").
     - `status`, `invoke` and `down` use the context the ledger header recorded.
   - The per-group contexts of the design's sketch are gone (no RBAC).
   - Why: the approving process re-renders with no flags (`targets.rerender`), so a context taken from a flag would always read as `plan-changed`. A second context only made sense with the dropped Roles.
   - Cost if wrong: a person who keeps two contexts on one cluster must pick one in `gpubox.toml`.

8. **Cluster identity** (strengthened 2026-10-22, review I6).
   - Ruling: gpubox pins three things from one `kubectl config view --minify --raw --context=<ctx> -o json` read. It keeps them in memory only. gpubox drops the user and credential parts of that output unread.
     - `cluster_arn`: the kubeconfig cluster entry's name. It is the EKS ARN for contexts made by `aws eks update-kubeconfig`, and `k3d-gpubox-test` on the local tier.
     - `cluster_server`: the server URL.
     - `cluster_ca_sha256`: the sha256 of `certificate-authority-data`.
   - All three are hashed target fields. The card's where-line shows `cluster_server`. gpubox checks all three before every write and at the start of every wait (`kube.pin`).
   - The region comes from an ARN-shaped name. Any other name uses the lock's region.
   - Why: with the person's own, often admin, credentials, this pin is the only wrong-cluster guard. A regenerated kubeconfig that keeps the entry's name but points elsewhere fails it.
   - Cost if wrong: a cluster whose CA rotates looks like another cluster: plan again.

9. **Removed (2026-10-22, no-ingress decision): the gate key.** There is no Serve gate, no gate Secret, no local gate-key file and no `key rotate`. Task 4 deletes the `key rotate` stub and its flow.

10. **The smoke** (rewritten 2026-10-22).
    - Ruling: the smoke uses the API to prove that the plan's deploy is what serves. Then it makes one real call:
      - The RayService's `gpubox/spec-sha256` annotation equals the plan's, and `status.observedGeneration == metadata.generation`.
      - The code ConfigMap's `gpubox/bundle` annotation equals the plan's bundle sha256.
      - Every running pod labelled `gpubox/deployment=<id>` carries the pod-template annotation `gpubox/bundle` with that same sha256.
      - Then the plan's smoke request, through a port-forward on 127.0.0.1, answers 2xx. gpubox retries it on a loading answer, on the SageMaker schedule.
    - Why: the human asked for "some other simple way" once the gate went. The API holds the proof, and the app's own answer shows it serves.
    - Cost if wrong: in M4a every pod comes from the first deploy, so a stale pod can't serve. M4b's code-only redeploy, where pods stay and only the replicas restart, needs a replica-side check (M4b Task 3).

11. **No scale to zero in M4a.**
    - Ruling: one CPU worker runs until `gpubox down`. The plan warns `eks-always-on` and the card says it. `stop`, `start`, `idle` and `logs` on an EKS deployment refuse `preflight`/`not-implemented`, naming M4b.
    - Why: it is the smallest real slice. Idle needs the in-tree autoscaler, which makes KubeRay create a ServiceAccount, Role and RoleBinding for the head (`kuberay/ray-operator/controllers/ray/common/rbac.go:13-80`). That is M4b's own proof.
    - Cost if wrong: an M4a deployment bills its worker, and the node under it, around the clock until `down`. The card states this.

12. **Redeploy in M4a.**
    - Ruling: a deploy whose plan has nothing to change is a no-op that ends `ready` after its smoke. "Nothing to change" means:
      - the live RayService's `gpubox/spec-sha256` equals the render's
      - the code ConfigMap exists, with the same `gpubox/bundle` annotation (review M11)
    - gpubox refuses a changed deploy over a live RayService with `eks-redeploy` ("`gpubox down -d <id>`, then deploy"). M4b updates in place.
    - The plan hashes the live RayService's `uid`, `generation` and annotation, never its `resourceVersion` (review I3).
    - Why:
      - KubeRay's status and finalizer writes bump `resourceVersion` without a spec change. Hashing it would make every approval `plan-changed`.
      - A code-only change and a cluster change (KubeRay's NewCluster, which needs twice the resources, D-kuberay section 2) each need their own proof.
    - Cost if wrong: one extra down and deploy per edit during M4a.

13. **Foreign objects.**
    - Ruling: `apply-check` refuses (`foreign-object`) any object it is about to apply that already exists in the namespace. It allows such an object only when the ledger recorded it `created` by this deployment with the same UID. Without that check, server-side apply would take over another owner's fields silently.
    - There is one exception: an object the ledger shows as `intent` whose `gpubox/deployment` label names this deployment. That is a killed apply's object. gpubox adopts it and records it `created` with `adopted: true` (interfaces 5.6).
    - Why: design 7, "gpubox can only delete or change what it created".
    - Cost if wrong: none expected.

14. **ConfigMap mode carries `app/` only** (fixed 2026-10-22, review C1).
    - Ruling: ConfigMap mode refuses an app whose requirements need vendoring (`configmap-no-deps`). That means `prepare(ctx).deps` is not None: `vendor.vendor` found requirement lines the image doesn't already have. The fix text: "ConfigMap mode ships app/ only; the image already has torch, transformers and huggingface_hub; S3 mode (M4b) ships vendored deps". The comment-only `requirements.txt` that `gpubox init` writes passes. M4b ships vendored deps as a `py_modules` zip from S3.
    - Why: vendored wheels don't fit in 1 MiB. runtime_env `pip` would install from PyPI at every start, which the vendoring rule exists to stop (product-decisions, "Vendor Ray dependencies in v1").
    - Cost if wrong: apps that need extra packages wait for M4b.

15. **The weights fetch is an init container, and it runs huggingface_hub's own CLI** (simplified 2026-10-22, review M17).
    - Ruling: in ConfigMap mode, the worker pod gets an init container `gpubox-weights` on the same pinned image. It runs `hf download --revision <sha> --local-dir /gpubox/weights -- <repo> <files...>` (the options before `--`, as built) with:
      - the plan's exact file list (`target.staged_files`)
      - `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `HF_HUB_DISABLE_UPDATE_CHECK=1`, `HF_HOME=/gpubox/weights/.cache/hf-home` and `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` (as built: xet kept, its cache inside the weights emptyDir)
      - no token anywhere in the pod
      - small explicit requests
    - If Task 1 finds no `hf` on PATH, the command is `python -m huggingface_hub.cli.hf download ...`, the same CLI by module.
    - Over 1,000 files, or 64 KiB of arguments, the plan refuses (`configmap-too-many-files`, "S3 mode (M4b) stages any size").
    - The head fetches nothing: it hosts no replica.
    - Why: no gpubox file runs in the pod (no fetch script, no runtime ConfigMap), and the app's runtime copy needs no change. A failed fetch fails the pod visibly, as `weights-fetch-failed` with its message, instead of a replica restart loop.
    - Cost if wrong: each new worker pod downloads again. The design already accepts re-pulls on EKS wakes (section 13).

16. **Head and worker sizes, and the CPU fit.**
    - Ruling: the CPU worker requests 2 CPU and 8 GiB, with its memory limit equal to the request. The head requests 1 CPU and 4 GiB and starts with `num-cpus: "0"` and `num-gpus: "0"`, so replicas never land on it.
    - The plan's CPU fit is the existing `allowlist.CPU_AUTO_BYTES` rule (8 GiB x `CPU_USABLE`). So a model plans on EKS CPU exactly when it would auto-pick CPU on SageMaker.
    - Why: one sizing rule across targets.
    - Cost if wrong: an OOMKilled head or worker. Task 1 measures both and changes the constants before Task 3 if needed.

17. **The local k3d cluster** (guard text exact, 2026-10-22, review I14).
    - Ruling: the harness makes k3d cluster `gpubox-test` at the start of each test session and deletes it at the end. The cluster:
      - has its API on `127.0.0.1` only, no load balancer, and traefik and servicelb turned off
      - runs the k3s image at the test cluster's Kubernetes minor (1.36)
      - runs KubeRay 1.7.0 with `RayServiceIncrementalUpgrade` on (the test cluster's settings, working-rules), from the public Helm chart
      - pulls the pinned DLC images by digest from ECR, through a k3s `registries.yaml` holding one read-only ECR token. That is the same `ecr:GetAuthorizationToken` call T1 makes (`tests/engines_local.py:103-136`).
    - The guard:
      - Every k3d call first refuses any cluster named in `GPUBOX_TEST_PROTECTED_K3D`, and any cluster other than `gpubox-test`.
      - On that per-session cluster, which gpubox owns, the harness may install KubeRay into its own namespace (`kuberay-system`). It may also scale that operator for Task 7's finalizer test, and restores it in a `finally`.
      - Every other harness kubectl call on k3d, and every harness call on the shared EKS cluster, stays inside `gpubox-test` (ruling 23).
      - KubeRay is already installed on the shared EKS cluster, and nothing touches it.
    - Why: digests stay exact (a `k3d image import` of a docker-saved image may not keep the registry digest), and nothing listens beyond loopback.
    - Cost if wrong: each k3d session pulls several GB again (minutes). Task 1 measures this, and may switch to a cluster kept between sessions, the way `aws_stack` keeps the stack.

18. **New test tiers** (2026-10-22, reviews I11-I13).
    - Ruling: two new tiers:
      - `tests/integration/k3d/`: marker `k3d`, run by `make test-k3d`, $0 apart from the read-only ECR token. It runs serially, because there is one namespace.
      - `tests/integration/eks/`: marker `eks`, gated on `GPUBOX_TEST_EKS=1`, run by `make test-eks`. It uses the shared test cluster, one session at a time behind `.integration/locks/eks.lock`.
    - Both tiers' modules carry `pytestmark = pytest.mark.network`, as the containers tier's do. The autouse `offline_tier` guard then keeps their AWS files and switches. The switches are `GPUBOX_TEST_EKS` and `GPUBOX_TEST_K3D_KUBERAY`.
    - `make coverage-offline` runs k3d. At the end of the branch, the run order is `make coverage-offline`, `make test-eks`, `make t2-related BASE=<base>` (coverage appended), then `make coverage-finish`. `coverage-finish` combines the k3d and EKS data and skips a data file that isn't there. Never `make coverage`, which is the whole T2 suite.
    - Each task's gate is `make lint` and `make test`, plus the k3d tests it names.
    - Why: it follows the containers tier's pattern, and working-rules' "real-AWS end-to-end runs at the end, not per change".
    - Cost if wrong: small.

19. **HyperPod (M4c).**
    - Ruling: option 1, as the research and product-decisions rule.
    - The HyperPod layer turns on only when a read-only AWS call finds a HyperPod cluster whose `Orchestrator.Eks.ClusterArn` is the context's EKS ARN. Denied reads, or no AWS credentials, give a warning that names the three read actions it needed. The deploy then plans as plain EKS.
    - gpubox makes no HyperPod writes in plan, apply or teardown, and never wraps or imports the `hyp` CLI (research 2.5).
    - The same AWS read path also brings EKS DescribeCluster's Auto Mode node pools, for the design's amd64-head warning, which M4a skips.
    - Why: research section 3. Option 1 keeps "nothing has ingress" and "deletes only what it created".
    - Cost if wrong: a HyperPod user without the read rights gets plain-EKS behaviour (no health affinity, no group sizing) plus a warning.

20. **The real HyperPod test frame (M4c, required).**
    - Ruling, as the human answered on 2026-10-22: "Same per-session cluster, but fully private: no NAT and no public EKS endpoint (VPC endpoints, image mirrors, SSM access; more setup, no Hugging Face downloads in the cluster)".
    - The test driver creates the frame per session in the SageMaker test account (us-east-1), and deletes it afterwards. The frame has:
      - private subnets only: no internet gateway, no NAT and no public IP anywhere
      - VPC endpoints for everything the nodes and HyperPod need
      - images only from ECR
      - weights only from gpubox's S3 cache, so the rung runs S3 mode (M4b)
      - the EKS API endpoint private only, reached from the devbox through an SSM port-forward from a small SSM-managed instance in the VPC.
    - The bootstrap order of that SSM path is unverified (research 4.4, option 4b), so it is the rung's first spike.
    - The CPU rung runs first, on `ml.m5.xlarge` (review I17). The GPU rung (1 x ml.g5.xlarge) runs only at the end of the milestone.
    - Why: it is the human's binding answer.
    - Cost if wrong: more setup than research option 2a. The costs are in M4c Task 7.

21. **Privacy is "no ingress"** (new, 2026-10-22, the human's answer).
    - Ruling: gpubox renders only a ConfigMap and a RayService, and KubeRay creates ClusterIP Services for them. The linter is the privacy guarantee:
      - It allows only those two kinds.
      - It refuses every field that makes KubeRay create something exposed. Those fields are a `serveService` or a `headGroupSpec.serviceType` other than ClusterIP, `headGroupSpec.headService`, `enableIngress`, and any `upgradeStrategy` other than exactly `{type: NewCluster}`. The last one covers `clusterUpgradeOptions.gatewayClassName` and `gatewayRef`, which make KubeRay create a Gateway and an HTTPRoute (review I16).
      - It refuses host-level pod settings.
    - A person reaches the app only by `kubectl port-forward --address 127.0.0.1` of the Serve port, with their own kube credentials.
    - There is no RBAC from gpubox, no gate, and no Ray token auth.
    - Known and accepted (product-decisions): other pods in the same cluster can call the model and the Ray head's ports, including the dashboard and job submission. The docs and the skill say so.
    - Why: it is the human's answer, "When you create anything without ingess, it means it is private".
    - Cost if wrong: in-cluster callers, which the human accepted. M4b's S3 mode makes this sharper (M4b open item).

22. **No ServiceAccount in M4a** (new, 2026-10-22, review C2).
    - Ruling: the pod templates name no `serviceAccountName`, so the pods run as the namespace's `default` ServiceAccount, with `automountServiceAccountToken: false`. The linter refuses any `serviceAccountName`. In M4b's S3 mode, gpubox creates its own namespaced ServiceAccount `gpubox-<id>` for the Pod Identity association. That is one more kind, and `down` deletes it.
    - Why: nothing else creates `gpubox-ray` now that the printed bootstrap is gone. A missing ServiceAccount stops every pod create at admission.
    - Cost if wrong: none for M4a.

23. **Confinement of the EKS test tier** (new, 2026-10-22, the coordinator's ruling).
    - Ruling: the EKS tier runs gpubox under one ServiceAccount `gpubox-test-runner`. It has one Role and one RoleBinding, inside `gpubox-test` only. The harness creates them right after the namespace and deletes them with it. gpubox's kubeconfig comes from a one-hour TokenRequest token. So even a gpubox bug can't reach another namespace, and gpubox's children need no AWS credentials.
    - The harness's own admin calls do only three things. It creates and deletes `gpubox-test`. It creates those objects inside it, plus the private-only ResourceQuota and the test NetworkPolicy. It also reads.
    - This is test-harness safety (working-rules), not product RBAC. The product prints no Roles.
    - Why: working-rules' "never touch any existing namespace", enforced by the API server rather than only by gpubox's own `-n`.
    - Cost if wrong: a gpubox call outside the namespace fails Forbidden in tests. That is the point of the confinement.

24. **The card's code and weights for an EKS plan** (new, 2026-10-22, review I4).
    - Ruling: the EKS plan adds two view-only records that apply and down skip by their `api: "none"`:
      - `{"kind": "bundle", "action": "none", "api": "none", "request": {"Sha256", "Files", "FileSha256"}}`
      - with a model, `{"kind": "weights", "action": "none", "api": "none", "request": {"Files", "Sizes"}}`
    - The card's existing code and weights sections, and P6's code diff against the deployed bundle, read these records.
    - Why: these are the records the card already reads (`plan.py:274-296, 495-527`). Teaching the card to read ConfigMaps would be the larger change.
    - Cost if wrong: two extra records in the hashed set.

25. **Ledger generations and identity for EKS** (new, 2026-10-22, review I8).
    - Ruling:
      - EKS writes its own ledger header (`deployment`, `target: eks`, `context`, `cluster_arn`, `cluster_server`, `cluster_ca_sha256`, `namespace`, `plan_hash`, `command`) or a `plan` record.
      - A deploy over a finished generation rotates it, reusing `sagemaker.apply.finished` and `rotate`.
      - Plan refuses `identity-mismatch` while live ledger resources sit under another context, cluster or namespace ("`gpubox down -d <id>` first").
      - A resumed apply skips the `intent` for an object the ledger already shows `created` with the live UID. It then applies that object and re-reads the UID (review I9).
    - Why: without these, a deploy after a namespace edit would leave the old namespace's objects outside `down`'s reach, and a resume would hit `LedgerError`.
    - Cost if wrong: none expected. This is Bedrock's pattern (`targets/bedrock/target.py`).

---

## Facts this plan relies on (read 2026-10-22)

- **KubeRay** (`oss-study/kuberay`). The clone is master at `a439529`. The plan review re-checked these facts at tag `v1.7.1` (`git show v1.7.1:<path>`). Cite and re-read them at that tag.
  - Command: KubeRay replaces the Ray container's command with `/bin/bash -c -- "ulimit -n ...; ray start ..."`, unless the container's command already says `ray start` (`ray-operator/controllers/ray/common/pod.go:915-940`, `utils/util.go:1008-1016`). So the image needs `bash` and `ray` on PATH, not its own entrypoint.
  - Probes: from Ray 2.53, head and liveness probes are HTTP GETs on the dashboard agent's `/api/healthz` (port 52365). RayService workers still get an exec readiness probe with `wget`, which adds `8000/-/healthz` (`pod.go:751-850`, `utils/constant.go:338-343`). KubeRay keeps a probe the user set (`pod.go:803, 822`).
  - RayService spec: `upgradeStrategy.type` (`NewCluster`, `NewClusterWithIncrementalUpgrade`, `None`) and `clusterUpgradeOptions` (`gatewayClassName`, `gatewayRef`), `suspend`, `serveService`, `excludeHeadPodFromServeSvc`. The unhealthy-threshold fields are deprecated (`apis/ray/v1/rayservice_types.go:22-172`). With the incremental strategy, KubeRay creates a Gateway and an HTTPRoute (`rayservice_controller.go:966, 1200`).
  - Status: conditions `Ready`, `UpgradeInProgress`, `RollbackInProgress`, `Suspending` and `Suspended`. `Ready` means "serve endpoints > 0". KubeRay writes status through the status subresource, which bumps `resourceVersion` but not `generation` (`rayservice_types.go:183-280`, D-kuberay section 1).
  - Serve Service: KubeRay creates `<name>-serve-svc` and labels the serving pods only in a reconcile after the cluster is ready (`rayservice_controller.go:282-300, 571-577`). The name caps the RayService at 53 characters (`constant.go:391-392`).
  - Labels: pods carry the pod template's labels and annotations, plus `ray.io/cluster`, `ray.io/node-type` and `ray.io/originated-from-cr-name` (`utils/constant.go:11-24`).
  - Autoscaler RBAC: the in-tree autoscaler creates a ServiceAccount, Role and RoleBinding for the head (`common/rbac.go:13-80`).
- **SkyPilot** (`oss-study/skypilot`):
  - Port-forward is `kubectl --pod-running-timeout <s> -n <ns> --context <ctx> port-forward <target> :<remote>`. The local port comes from the `Forwarding from 127.0.0.1:<port>` line (`sky/utils/command_runner.py:1648-1670`, `sky/server/server.py:3679-3698`).
  - SkyPilot classifies FailedScheduling messages as `Insufficient cpu|memory|<gpu key>` or as node-affinity mismatches (`sky/provision/kubernetes/instance.py:815-900`).
  - A FailedScheduling under Karpenter is not grounds to extend or cut a deadline (`instance.py:50-60`).
  - A pod held by Kueue's scheduling gate is a quota wait, not a provisioning delay (`instance.py:62-66`).
- **ai-on-eks** (`blueprints/inference/vllm-rayserve-gpu/ray-service-vllm.yaml`): the head runs with `num-cpus: "0"` on x86 CPU nodes. GPU workers tolerate `nvidia.com/gpu`. Containers have `preStop: ray stop` and a `/tmp/ray` emptyDir. `VLLM_PORT` moves off 8000. gpubox takes the layout and skips their HF-token Secret, their public custom image and the deprecated threshold fields.
- **HyperPod CLI** (`oss-study/sagemaker-hyperpod-cli`, v3.12.0):
  - Required node affinity is `sagemaker.amazonaws.com/node-health-status In [Schedulable]`. Preferred is `sagemaker.amazonaws.com/deep-health-check-status In [Passed]` with weight 100 (`src/sagemaker/hyperpod/cli/constants/command_constants.py:19-23`).
  - Kueue labels are `kueue.x-k8s.io/queue-name` and `kueue.x-k8s.io/priority-class`. Team namespaces are `hyperpod-ns-*`, and LocalQueues have the name `<namespace>-localqueue` (`command_constants.py:29-30, 42-43`).
- **AWS Ray LLM DLC** (aws.github.io/deep-learning-containers/ray-llm, read 2026-10-22): tag `serve-llm-cuda`. Ray 2.58.0, vLLM 0.26.0, CUDA 13.0.2, Python 3.13. "GPU on EC2 and EKS", not SageMaker. You declare `containerPort: 8000` yourself. `rayproject/ray-llm` has 2.60.0 tags for amd64 and arm64 (Docker Hub, 2026-10-21).
- **The research's study notes** on KubeRay's EC2 runtime (sections 1-5 and 12):
  - Map phases from the conditions plus the app and deployment statuses, and always compare `observedGeneration`.
  - A `serveConfigV2` edit applies in place. A cluster-spec edit builds a second cluster.
  - Scale to zero is Serve's delay, then the autoscaler's 60 s, then Karpenter's `consolidateAfter`. Set `initial_replicas: 1`.
  - KubeRay surfaces no image-pull or scheduling failures, so read the pods' `containerStatuses` and their Events.

---

## Global Constraints

Every task's requirements include these. The values come from the spec or the human's words.

- **Privacy is "no ingress"** (the human, 2026-10-22: "When you create anything without ingess, it means it is private"):
  - gpubox renders only ClusterIP Services, never LoadBalancer, NodePort, Ingress, Gateway or HTTPRoute. It renders none of "the RayService fields that make KubeRay create them" (design 7). That includes any `upgradeStrategy` other than exactly `{type: NewCluster}`.
  - The linter also rejects the host-level pod settings of part 2 S7: hostNetwork, hostPID, hostPort, privileged, hostPath, externalIPs and loadBalancerSourceRanges.
  - M4c adds `RayDashboardConnection`, `HyperpodRayEndpointAccessStrategy` and the Ray Endpoint Operator's objects (research section 3).
  - Other pods in the cluster can call the model and the Ray head. This is accepted, and the docs state it.
- **Scope on the cluster** (design 7, EKS scope): "Every kubectl call names `--context` and `-n`. gpubox writes only namespaced objects it named. Cluster-scoped pieces are printed for an admin and never applied." gpubox writes no RBAC object of any kind.
- **Port-forward** (design 7): "gpubox and `gpubox ui` forward only the Serve port, never 8265 or 10001", bound to 127.0.0.1 (`kubectl port-forward --address 127.0.0.1`), with the person's own kube credentials. No test or spike binds `0.0.0.0` (working-rules).
- **Secrets** (design 7): "Pods never get the HF token." No token goes in a container's environment, the manifests, logs or events.
- **Plan** (design 4 and 13): "EKS plan: read-only". `diff --server-side` and the delete `can-i` run after consent.
- **Names and labels:**
  - Interfaces 5.7, minus the dropped gate Secret and runtime ConfigMap: the RayService is `gpubox-<id>` and the code ConfigMap is `gpubox-<id>-code`.
  - Labels are "`app.kubernetes.io/managed-by: gpubox`, `gpubox/app` and `gpubox/deployment`", with `gpubox/app` as `ids.slugify(cfg.app)` (label values are at most 63 characters, review M3).
  - Annotations: `gpubox/spec-sha256` (RayService) and `gpubox/bundle` (the code ConfigMap and the pod templates).
  - No ServiceAccount in M4a (ruling 22).
- **Deadlines** (interfaces 5.9):
  - operator reconcile: 60 s
  - `pods-scheduled`: 15 min
  - `image-pull` to `ready`: 30 min
  - object deletes in `down`: 10 min, then report the finalizer
  - the smoke: retried on the SageMaker schedule (5, 10 and 20 s, then every 30 s, up to 30 min)
- **ConfigMap mode** (design 4): "capped at 1 MiB (a larger bundle stops in plan)". Ungated weights only: gated repos stop in plan.
- **RayService render** (design 4, minus Ray auth):
  - "the `NewCluster` upgrade strategy, a pinned `rayVersion`" (`2.59.0`, the image's own, and KubeRay picks HTTP probes from it at 2.53 and later)
  - "the head on CPU (`num-gpus: "0"`, no GPU tolerations) with the workers' image digest and architecture"
  - "the user's nodeSelector and tolerations on the GPU worker group only"
  - No `authOptions`.
- **Consent** (P6 salvage):
  - A gated command never prompts. It files a pending plan and exits `needs-approval`, and approval is `gpubox approve` in the person's own terminal or `gpubox ui`.
  - No flag, env var or config key skips it.
  - Library tests approve through the `approve_plan` fixture only.
- **No model-specific code** (product-decisions, 2026-10-13): nothing under `src/gpubox/` or `skills/` names or branches on a model or a model library, and `tests/unit/test_no_model_specific_code.py` stays green. Test fixtures may use real models.
- **Real tests only** (working-rules):
  - No `unittest.mock`, moto, Stubber, or faked Hub or Kubernetes responses. Pure functions get unit tests over API-shaped data.
  - The local k3d cluster runs the real KubeRay operator.
  - Tests use the real EKS test cluster only in a new `gpubox-test` namespace. The harness creates, labels, deletes and verifies that namespace after each run, and confines gpubox to it (ruling 23). Never another namespace, including those in `GPUBOX_AWS_EKS_PROTECTED_NAMESPACES`.
  - Never a k3d cluster named in `GPUBOX_TEST_PROTECTED_K3D`.
- **Nothing public** (working-rules): no public IPs, internet-facing load balancers, public tunnels or open ingress. Reach test resources only through `kubectl port-forward` or private endpoints.
- **No account info in git** (working-rules):
  - Account IDs, ARNs, profiles, and cluster, context and namespace values come from the git-ignored `.env`, through python-dotenv.
  - Docs and evidence use placeholders (`<eks-test-account>`, `<EKS test context>`).
  - `tests/unit/test_no_account_info.py` stays green.
- **Coverage:** every file, the total line coverage and the total function coverage stay at 95% or more (`tests/covgate.py`, run by `make coverage-finish`). New files ship at 95%+.
- **Smallest change:** the smallest complete change, reusing the helpers each task names. Docs and skill text change in the same task as the code they describe.
- **House rules for running things:**
  - Filter test output with `rg`, `grep` or `tail`. Never read it whole.
  - Run probes under `ulimit -v`.
  - Never `pkill -f` or `pgrep -f`.
  - Agent scratch goes only under `<worktree>/.scratch/<name>/`, deleted when done.
- **Commits:** `make lint` and `make test` pass at each task's end. Only the main session commits. Implementers and reviewers never create commits, branches or repos.

## Review Focus

These are the five inputs or conditions the spec implies that no happy-path test meets, most likely first. Each has a test in the task that owns it.

1. **The context points at another cluster between plan and approval.** For example, the kubeconfig was regenerated, a context name was reused, or a server changed under the same entry name.
   - Expected: the approval's apply stops `consent`/`identity-mismatch` before the re-render and before any write, and nothing is created. `_approved` pins first (review I5).
   - Pinned by `test_apply_refuses_a_context_moved_to_another_cluster` (Task 5, k3d) and `test_pin_compares_name_server_and_ca` (Task 2, local).
2. **A gpubox-named object already exists that this deployment didn't create**, such as another person's ConfigMap `gpubox-<id>-code`, or a reused namespace.
   - Expected: `apply-check` stops `foreign-object`, names it, and leaves the object byte for byte as it was.
   - Pinned by `test_apply_check_refuses_a_foreign_object_and_leaves_it` (Task 5, k3d).
3. **The pods can't fetch the weights**: no egress, the Hub is down, or the repo turned gated after the plan.
   - Expected: the deploy fails within minutes with `ship`/`weights-fetch-failed`, not after the 30-minute deadline. The failure carries the init container's message (from `state` or `lastState`, review I15). It says what still runs and names `gpubox down`.
   - Pinned by `test_weights_fetch_failure_fails_fast` (Task 5, k3d, under a deny-egress NetworkPolicy the harness applies).
4. **A deploy killed after the RayService was created** (SIGKILL, a closed terminal).
   - Expected: a resumed deploy adopts what the killed one made, without a ledger error. `down` deletes everything the ledger's `intent` lines name, even with no `created` line. It waits until the pods are gone, and the sweep finds nothing labelled.
   - Pinned by `test_a_resumed_deploy_adopts_what_a_killed_one_made` (Task 5, k3d) and `test_down_after_a_killed_deploy_leaves_nothing` (Task 7, k3d).
5. **A rendered field makes KubeRay create something exposed.** That is a LoadBalancer or NodePort serve or head Service, an Ingress, or a Gateway and HTTPRoute through `upgradeStrategy.clusterUpgradeOptions` (review I16).
   - Expected: the linter refuses the plan, and after a real deploy the namespace holds only ClusterIP Services and no Ingress, Gateway or HTTPRoute.
   - Pinned by `test_the_linter_refuses_every_field_that_exposes` (Task 3, unit) and `test_only_clusterip_services_exist_after_deploy` (Task 5, k3d, and Task 8, EKS).

---

## File Structure (M4a)

```
src/gpubox/targets/eks/__init__.py          # empty
src/gpubox/targets/eks/kube.py              # the kubectl runner: --context= and --namespace= on every call, errors, the pin
src/gpubox/targets/eks/render.py            # pure: names, labels, the code ConfigMap, the RayService, serveConfigV2, lint
src/gpubox/targets/eks/preflight.py         # read-only plan checks, and their pure interpreters
src/gpubox/targets/eks/target.py            # EksTarget: plan, apply, status, teardown, config_for
src/gpubox/targets/eks/apply.py             # the deploy flow, its waits and the smoke
src/gpubox/targets/eks/portforward.py       # kubectl port-forward on 127.0.0.1, Serve port only
src/gpubox/targets/eks/status.py            # gpubox status for EKS
src/gpubox/targets/eks/teardown.py          # down: plan from the ledger, delete, verify, sweep, receipt
src/gpubox/invoke/eks.py                    # gpubox invoke for EKS: pin, port-forward, one call
src/gpubox/targets/__init__.py              # (modified) BUILTIN gains eks
src/gpubox/targets/sagemaker/phases.py      # (modified) CLASS_OF gains the EKS phases
src/gpubox/plan.py, src/gpubox/consent.py   # (modified) TARGET_FIELDS gain cluster_server, cluster_ca_sha256; the card's
                                            #   where-line shows the server
src/gpubox/events.py                        # (modified) FLOWS["eks-deploy"]; DETAIL_SCHEMAS for the EKS phases; the plan
                                            #   doc schema's new fields; key-rotate's flow and terminal phase deleted
src/gpubox/cli.py                           # (modified) --context/-n rules (ruling 7); `key rotate` deleted; invoke,
                                            #   status, logs and _done branches for eks
src/gpubox/ui/proxy.py, src/gpubox/ui/server.py   # (modified) an EKS deployment answers target-unavailable (M4b)
tests/kube_harness.py                       # the k3d and EKS harness: guards, namespaces, k3d, KubeRay, confinement
tests/integration/k3d/{__init__,conftest}.py, test_spike_m4.py, test_k3d_*.py
tests/integration/eks/{__init__,conftest}.py, test_eks_e2e.py
tests/unit/test_eks_*.py, tests/unit/test_kube_harness.py
tests/integration/local/test_cli_eks.py, test_eks_kubeconfig.py, test_eks_smoke.py
docs/spikes/m4/k3d.json, docs/spikes/m4/k3d-results.md
skills/gpubox-deploy/references/eks.md      # a short plain procedure for --on eks
```

---

## M4a tasks

### Task 1: The k3d tier, the harness guards, and the pre-M4 k3d spike

The design asks for a k3d check before any M4 code (section 4: "Before M4, a k3d check confirms the mounts, PYTHONPATH ... and the ConfigMap redeploy on the pinned images, and that those images include boto3 and `smart_open[s3]`"). This task builds the harness every later real test uses. It then answers, with hand-written manifests, the facts that rulings 2, 5, 15, 16 and 17 depend on. Tasks 3 to 5 start only after its results are committed. If a result contradicts a ruling, the main session amends the ruling first.

**Files:**
- Create: `tests/kube_harness.py`, `tests/integration/k3d/__init__.py`, `tests/integration/k3d/conftest.py`, `tests/integration/k3d/test_spike_m4.py`, `tests/unit/test_kube_harness.py`, `docs/spikes/m4/k3d.json`, `docs/spikes/m4/k3d-results.md`
- Modify:
  - `tests/conftest.py`: `TIERS` gains `k3d` and `eks`.
  - `pyproject.toml`: markers `k3d` and `eks`.
  - `Makefile`: `test-k3d` and `test-eks`. `coverage-offline` adds k3d. `coverage-finish` combines `COV_K3D` and `COV_EKS` and skips a missing data file.
  - `docs/verification.md`: a "k3d tier" section.

**Interfaces:**
- Consumes: `tests/engines_local.py` `_read_only(region)` and its identity pin (the read-only ECR token). It also consumes `tests/testenv.py` (the `.env` reads, and the protected-names tuple reader at `testenv.py:57`).
- Produces (used by every later real test):
  - `kube_harness.NAMESPACE = "gpubox-test"`, `K3D_CLUSTER = "gpubox-test"`, `OPERATOR_NAMESPACE_K3D = "kuberay-system"`, `OWNER_LABEL = "gpubox.test/owner"`, `RUN_LABEL = "gpubox.test/run"`, `K3S_IMAGE` (pinned by this task), `KUBERAY_VERSION` (`"1.7.0"`, or `GPUBOX_TEST_K3D_KUBERAY` when it is set)
  - `@dataclass(frozen=True) class Cluster: kubeconfig: Path; admin_context: str; cluster_name: str; protected: tuple[str, ...]; owned: bool` (`owned` is True only for the per-session k3d cluster)
  - `class Refused(RuntimeError)`
  - `refuse_protected_k3d(name: str, protected: tuple[str, ...]) -> None`
  - `refuse_namespace(ns: str, cluster: Cluster, *, operator: bool = False) -> None`: `kuberay-system` passes only with `operator=True` on an `owned` cluster
  - `owned(ns_doc: dict, run_id: str) -> str`: `"ours"`, `"leftover"` or `"foreign"`
  - `kubectl(cluster: Cluster, *args: str, namespace: str, input: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess[bytes]`: always `--kubeconfig`, `--context=` and `--namespace=`, after `refuse_namespace`
  - `create_namespace(cluster: Cluster, run_id: str) -> str` (returns its UID) and `delete_namespace(cluster: Cluster, uid: str, run_id: str, deadline_s: int = 600) -> None`
  - `k3d_up(work: Path) -> Cluster`, `k3d_down() -> None`, `install_kuberay(cluster: Cluster, version: str) -> None`
  - k3d fixtures: session-scoped `k3d_cluster` (a `Cluster`), and function-scoped `k3d_ns`, which creates and deletes `gpubox-test` and yields `(cluster, run_id)`

- [ ] **Step 1: Write the failing unit tests for the guards** (`tests/unit/test_kube_harness.py`):

```python
import pytest
from tests import kube_harness as kh

def test_a_protected_or_other_k3d_cluster_is_refused_by_name():
    with pytest.raises(kh.Refused, match="not-ours"):
        kh.refuse_protected_k3d("not-ours", ("not-ours", "other"))
    with pytest.raises(kh.Refused):
        kh.refuse_protected_k3d("some-cluster", ())
    kh.refuse_protected_k3d("gpubox-test", ("not-ours",))  # ours passes

def cluster(tmp_path, owned):
    return kh.Cluster(kubeconfig=tmp_path / "k", admin_context="admin", cluster_name="c",
                      protected=("team-a",), owned=owned)

def test_only_gpubox_test_is_ever_a_test_namespace(tmp_path):
    for owned_ in (True, False):
        c = cluster(tmp_path, owned_)
        for ns in ("default", "kube-system", "team-a", "gpubox-test-2", ""):
            with pytest.raises(kh.Refused):
                kh.refuse_namespace(ns, c)
        kh.refuse_namespace("gpubox-test", c)

def test_the_operator_namespace_only_on_our_own_k3d_cluster(tmp_path):
    kh.refuse_namespace("kuberay-system", cluster(tmp_path, True), operator=True)
    with pytest.raises(kh.Refused):  # the shared EKS cluster's operator is never touched
        kh.refuse_namespace("kuberay-system", cluster(tmp_path, False), operator=True)
    with pytest.raises(kh.Refused):
        kh.refuse_namespace("kuberay-system", cluster(tmp_path, True))

@pytest.mark.parametrize(("labels", "verdict"), [
    ({"gpubox.test/owner": "harness", "gpubox.test/run": "r1"}, "ours"),
    ({"gpubox.test/owner": "harness", "gpubox.test/run": "r0"}, "leftover"),
    ({}, "foreign"),
    ({"gpubox.test/owner": "someone", "gpubox.test/run": "r1"}, "foreign"),
])
def test_namespace_ownership_reads_both_labels(labels, verdict):
    assert kh.owned({"metadata": {"labels": labels}}, "r1") == verdict
```

- [ ] **Step 2: Run them to see them fail.** `uv run --group dev pytest tests/unit/test_kube_harness.py -q 2>&1 | tail -5`. Expected: ImportError (there is no `tests/kube_harness.py` yet).

- [ ] **Step 3: Write the harness.** The guards are the code under test in Step 1. The rest:
  - **`create_namespace`:**
    - It runs `kubectl create namespace gpubox-test` (create, never apply).
    - On AlreadyExists it reads the namespace:
      - `"foreign"` raises `Refused`, naming it for the human, and touches nothing.
      - `"leftover"` raises `Refused`, telling the human to run `python -m tests.kube_harness --reap-leftover <run>`. That command deletes the namespace only when both labels match, then verifies it is gone.
    - Then it labels the namespace `OWNER_LABEL=harness` and `RUN_LABEL=<run>`, and returns `.metadata.uid`.
  - **`delete_namespace`:**
    - It reads the namespace, and requires `owned(...) == "ours"` and the same UID.
    - It deletes with a UID precondition: `kubectl delete --raw /api/v1/namespaces/gpubox-test -f <file>`, where the file is a DeleteOptions body with `preconditions.uid` (review M9).
    - Then it polls until NotFound for `deadline_s`. On time-out it raises, naming `.spec.finalizers` and `.status.conditions`.
    - If the spike finds that `--raw -f` takes no body, it keeps a read-check-delete instead, with the comment `# shortcut: the UID is checked just before the delete; a narrow race inside one run's lock`.
  - **`k3d_up`:**
    - `refuse_protected_k3d(K3D_CLUSTER, protected)`.
    - Pick a free loopback port: bind `127.0.0.1:0`, read the port, close.
    - Write `registries.yaml` (0600) into `work`, which is pytest's session tmp dir and never the repo or `.integration/`, with the read-only ECR token for the DLC registry. k3d copies the token into the node container, where it stays until `k3d_down` (review M14).
    - Run: `k3d cluster create gpubox-test --image <K3S_IMAGE> --api-port 127.0.0.1:<port> --no-lb --wait --k3s-arg --disable=traefik@server:0 --k3s-arg --disable=servicelb@server:0 --registry-config <work>/registries.yaml --kubeconfig-update-default=false --kubeconfig-switch-context=false`.
    - Then `k3d kubeconfig get gpubox-test` into `<work>/kubeconfig` (0600).
    - Check that `docker port k3d-gpubox-test-server-0` lists only `127.0.0.1` bindings. If it lists more, delete the cluster and fail.
    - The token never goes in argv, in logs or in the repo.
  - **`install_kuberay`:** `refuse_namespace("kuberay-system", cluster, operator=True)`, then `helm install kuberay-operator kuberay-operator --repo https://ray-project.github.io/kuberay-helm/ --version <v> --namespace kuberay-system --create-namespace --kubeconfig <file> --kube-context k3d-gpubox-test --wait`, with the chart's feature-gate values for `RayServiceIncrementalUpgrade=true`. The spike records the exact `--set` keys the 1.7.0 chart takes.
  - **`k3d_down`:** `refuse_protected_k3d` again, then `k3d cluster delete gpubox-test` only.
  - **The k3d `conftest.py`:**
    - It skips, with the reason, when `k3d`, `kubectl`, `helm` or `docker` is missing, or when the read-only profile isn't set.
    - The session fixture `k3d_cluster` runs `k3d_up` and `install_kuberay` once, and `k3d_down` at the end, also on failure.
    - The function fixture `k3d_ns` wraps `create_namespace` and `delete_namespace`, and fails the test if the namespace is still there after teardown.
    - Every module in the tier sets `pytestmark = pytest.mark.network` (ruling 18), so `offline_tier` leaves its AWS files and switches alone.

- [ ] **Step 4: Run the unit tests.** Expected: PASS.

- [ ] **Step 5: Register the tiers.**
  - `tests/conftest.py`: `TIERS = {"container": ..., "k3d": TESTS / "integration" / "k3d", "eks": TESTS / "integration" / "eks"}`.
  - `pyproject.toml` markers:
    - `"k3d: under tests/integration/k3d: the local k3d cluster gpubox-test with the real KubeRay operator, $0 apart from one read-only ECR token (set from the path)"`
    - `"eks: under tests/integration/eks: the shared EKS test cluster, confined to gpubox-test (GPUBOX_TEST_EKS=1)"`
  - `Makefile`:

```make
K3D := uv run --group dev --group spike pytest -n 0 -m k3d tests/integration/k3d
EKS := GPUBOX_TEST_EKS=1 uv run --group dev --group spike pytest -n 0 -m eks tests/integration/eks
COV_K3D := build/k3d.coverage
COV_EKS := build/eks.coverage
test-k3d:
	COVERAGE_FILE=$(COV_K3D) $(K3D) $(COV) --cov-report=term-missing
test-eks:
	COVERAGE_FILE=$(COV_EKS) $(EKS) $(COV) --cov-report=term-missing
```
  - `coverage-offline` also runs `COVERAGE_FILE=$(COV_K3D) $(K3D) $(COV) --cov-report=`.
  - `coverage-finish` combines `$(wildcard $(COV_AWS) $(COV_K3D) $(COV_EKS))` with the rest, so a branch end that ran no T2, or no EKS run, still combines.
  - `make test` runs neither new tier.

- [ ] **Step 6: Write and run the spike.**
  - Location: `tests/integration/k3d/test_spike_m4.py` (review I11), which skips unless `GPUBOX_SPIKE=1` and uses `k3d_cluster` and `k3d_ns`.
  - Manifests, hand-written as Python dicts:
    - a code ConfigMap holding a two-file echo app (`config.yaml`, `deployment.py`), mounted with `items` at `/gpubox/app`
    - a RayService on the pinned `ray-cpu` digest: head `num-cpus: "0"`, one CPU worker, `upgradeStrategy: {type: NewCluster}`, `rayVersion: "2.59.0"`, no `serviceAccountName`, `automountServiceAccountToken: false`, `PYTHONPATH=/gpubox/app`, and a pod-template annotation `gpubox/bundle`
  - Each question is a test function that writes its answer into `docs/spikes/m4/k3d.json`:
    - **S1:** KubeRay's generated `bash -c "... ray start ..."` runs on the DLC (the pods go Ready). `which wget bash python ray hf` inside the image (one `kubectl exec` as admin, spike only). Whether the DLC runs as root.
    - **S2:** the pull by digest through `registries.yaml`: seconds to pull, and the image size. The k3s image is pinned (`K3S_IMAGE`).
    - **S3:** the app imports from the code ConfigMap through PYTHONPATH, with no `working_dir`. An `items` path in a subfolder (`gpubox_serve/x.py`) mounts where expected. `mode: 0755` on one item lands as executable.
    - **S4:** which probes the installed 1.7.0 operator rendered on the head and the worker (`kubectl get pod -o json`). A user readiness probe in the python form (ruling 5) replaces KubeRay's and still passes. Whether `allowPrivilegeEscalation: false` and `capabilities: {drop: [ALL]}` keep Ray working.
    - **S5:** an init container on the same image runs `hf download` (or `python -m huggingface_hub.cli.hf download`). It downloads two small files of a fixture model at a pinned sha into an emptyDir, with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and no token. The main container sees the files. A made-up file name fails the init container, with the error as its last log line. A later status read shows the message in `state.terminated` or `lastState.terminated`.
    - **S6:** head and worker memory, idle and after one call with the echo app. Read it from `kubectl top` if metrics-server exists. If not, read the container's cgroup `memory.current` through `kubectl exec` (spike only). Also measure the seconds from apply to `Ready`, and the seconds for a ConfigMap update to reach the mounted files (for M4b). Also record whether the object store used `/tmp` instead (the Ray log line), for review M12.
    - **S7:** `kubectl port-forward --address 127.0.0.1 svc/<name>-serve-svc :8000` prints `Forwarding from 127.0.0.1:<port> -> 8000`, and `ss -ltn` shows the listener on 127.0.0.1 only. How many seconds after `Ready` the forward first works.
    - **S8:** the namespace holds only ClusterIP Services after the deploy (`kubectl get svc -o json`).
    - **S9:** the UID-precondition namespace delete of Step 3 works (`--raw -f` with a DeleteOptions body).
  - Run: `GPUBOX_SPIKE=1 make test-k3d 2>&1 | tail -15`.

- [ ] **Step 7: Record the results.** In `docs/spikes/m4/k3d-results.md`, one line per question with the measured value, then either "rulings confirmed" or the amendment the main session makes (by ruling number). The JSON holds no account ID and no token (the guard test checks).

- [ ] **Step 8: Docs.** A new "k3d tier" section in `docs/verification.md`. It covers what it runs and the tools it needs. It covers the guards: protected clusters, one namespace, and the operator namespace only on our own cluster. It also covers the per-session cluster and its ECR token, `make test-k3d`, and that nothing listens beyond 127.0.0.1.

- [ ] **Step 9: Gate.** `make lint` and `make test 2>&1 | tail -20` pass. The main session commits (`test(m4): the k3d tier, its guards and the pre-M4 spike`).

**Acceptance:**
- The guard tests pass.
- The spike answers S1-S9 in `docs/spikes/m4/k3d.json`.
- The k3d cluster is gone after the session (`k3d cluster list` shows no `gpubox-test`), and no protected cluster was touched.

---

### Task 2: The kubectl runner and the cluster pin

**Files:**
- Create: `src/gpubox/targets/eks/__init__.py`, `src/gpubox/targets/eks/kube.py`
- Modify: `src/gpubox/plan.py` and `src/gpubox/consent.py`: `TARGET_FIELDS` gain `cluster_server` and `cluster_ca_sha256`, and the card's where-line shows `cluster_server` beside the cluster (`plan.py:758-761`). Also `src/gpubox/events.py`: `PLAN_DOC_SCHEMA` gains both fields.
- Test: `tests/unit/test_eks_kube.py`, `tests/integration/local/test_eks_kubeconfig.py`, `tests/integration/k3d/test_k3d_kube.py`

**Interfaces:**
- Consumes: `GpuboxError` (`errors.py`), `targets.sagemaker.aws.scrub` (strips ARNs and account IDs out of causes), `escape.cut`.
- Produces:
  - `KUBECTL = "kubectl"`. `ARN_RE` matches `arn:aws[a-z-]*:eks:<region>:<12 digits>:cluster/<name>`.
  - `@dataclass(frozen=True) class Kube: context: str; namespace: str`, with these methods:
    - `argv(self, *args: str) -> list[str]` returns `["kubectl", f"--context={ctx}", f"--namespace={ns}", *args]`. The `=` forms mean no value is ever read as a flag (review M13).
    - `run(self, *args: str, input: bytes | None = None, timeout: float = 60) -> bytes` returns stdout, and raises `classify(...)` on a non-zero exit.
    - `get(self, kind: str, name: str) -> dict | None` returns None on NotFound.
    - `items(self, kind: str, selector: str) -> list[dict]`.
    - `apply(self, manifests: list[dict], *, dry_run: bool = False) -> None` runs `apply --server-side --field-manager=gpubox -f -`, with stdin `{"apiVersion": "v1", "kind": "List", "items": manifests}` (review M1) and never `--force-conflicts`.
    - `diff(self, manifests: list[dict]) -> bool` runs `diff --server-side --field-manager=gpubox -f -` (the same List): exit 0 is False, exit 1 is True, any other exit raises.
    - `delete(self, kind: str, name: str) -> bool` runs `delete --ignore-not-found --wait=false`, and returns False when the object was already gone.
    - `can_i(self, verb: str, resource: str) -> bool`.
    - `explains(self, field: str) -> bool` runs `explain --api-version=ray.io/v1 <field>` and checks for exit 0.
    - `events(self, kind: str, name: str) -> list[dict]` reads Events by `involvedObject`, newest first.
  - `cluster_of(context: str) -> dict` returns `{"cluster_arn", "cluster_server", "cluster_ca_sha256"}` from `kubectl config view --minify --raw --context=<ctx> -o json`. It keeps only the `clusters[0]` fields, and drops the `users` part unread.
  - `pin(context: str, want: dict) -> None` raises `preflight`/`identity-mismatch` when any of the three differs.
  - `region_of(cluster_arn: str) -> str | None`.
  - `classify(stderr: str, *, what: str, kube: Kube) -> GpuboxError` (pure).

- [ ] **Step 1: Write the failing unit tests** (`tests/unit/test_eks_kube.py`):

```python
import pytest
from gpubox.targets.eks import kube

ZEROS = "0" * 12  # a placeholder account in API-shaped text, never a real one

def test_every_call_names_the_context_and_the_namespace_as_one_token_each():
    k = kube.Kube("ctx", "ns")
    assert k.argv("get", "rayservice", "gpubox-a-1") == [
        "kubectl", "--context=ctx", "--namespace=ns", "get", "rayservice", "gpubox-a-1"]

@pytest.mark.parametrize(("ctx", "ns"), [("", "ns"), ("ctx", ""), ("a b", "ns"), ("ctx", "Bad_NS")])
def test_a_runner_without_both_is_refused(ctx, ns):
    with pytest.raises(ValueError):
        kube.Kube(ctx, ns)

@pytest.mark.parametrize(("stderr", "code"), [
    ('Error from server (Forbidden): rayservices.ray.io "x" is forbidden: User '
     f'"arn:aws:sts::{ZEROS}:assumed-role/admin/me" cannot get resource "rayservices"', "forbidden"),
    ("Unable to connect to the server: dial tcp 10.0.0.1:443: i/o timeout", "cluster-unreachable"),
    ('error: context "nope" does not exist', "context-missing"),
    ("getting credentials: exec: executable aws failed with exit code 255", "kube-credentials"),
    ("something else", "kubectl-failed"),
])
def test_kubectl_failures_have_one_code_each_and_no_arn(stderr, code):
    e = kube.classify(stderr, what="get the RayService", kube=kube.Kube("ctx", "ns"))
    assert (e.cls, e.code) == ("preflight", code)
    assert "arn:aws" not in e.cause and ZEROS not in e.cause

def test_the_region_comes_from_an_eks_arn_only():
    assert kube.region_of(f"arn:aws:eks:us-west-2:{ZEROS}:cluster/c") == "us-west-2"
    assert kube.region_of("k3d-gpubox-test") is None
```

- [ ] **Step 2: Run them, expecting ImportError.**

- [ ] **Step 3: Write `kube.py`.**
  - `Kube.__post_init__` refuses a context or namespace that is empty or doesn't match `config.CONTEXT_RE` and `config.NAMESPACE_RE` (`ValueError`).
  - `run` uses `subprocess.run(argv, input=..., capture_output=True, timeout=..., check=False)`.
    - FileNotFoundError becomes `preflight`/`kubectl-missing` ("install kubectl and put it on PATH").
    - A time-out becomes `preflight`/`cluster-unreachable`.
  - Manifests go on stdin as JSON (`json.dumps` of the List), so no value ever reaches argv.
  - `classify` keeps at most 300 characters of stderr, scrubbed. Each code's fix names what the person's own access lacks, never a gpubox command:
    - `forbidden`: "your kube identity on <ctx> can't <verb> <resource> in <ns>; ask your cluster admin for that right in <ns>". The verb and resource are parsed from the message.
    - `cluster-unreachable`: "check the context: kubectl --context <ctx> get rayservices -n <ns>".
    - `context-missing`: "add the context to your kubeconfig (for EKS: aws eks update-kubeconfig --name <cluster> --alias <ctx>)".
    - `kube-credentials`: "refresh the credentials your kubeconfig's exec plugin uses (for EKS, the AWS profile behind aws eks get-token)".
    - `kubectl-failed`: "rerun; if it repeats, this is a gpubox bug: report it with this cause".
  - `pin` compares `cluster_of(context)` with `want` field by field, and raises `GpuboxError("preflight", "identity-mismatch", f"context {ctx} now points at {what changed}, not at the plan's cluster", "plan again from the context that holds this deployment")`. The cause names which of name, server or CA changed, and never prints the CA.

- [ ] **Step 4: Run the unit tests.** Expected: PASS.

- [ ] **Step 5: Local tests with the real kubectl and no cluster** (`tests/integration/local/test_eks_kubeconfig.py`). Write a kubeconfig in `tmp_path` with two contexts on two cluster entries. Name one like an EKS ARN with a twelve-zero placeholder account, and name the other `k3d-x`. Each entry gets its own server and a CA blob. Set `KUBECONFIG` for the call, then check:
  - `cluster_of` for each context.
  - `test_pin_compares_name_server_and_ca`: `pin` passes unchanged, and refuses after each of these edits: the entry renamed, the server changed under the same name, and the CA changed.
  - `context-missing` for an unknown context.
  - `kubectl-missing` with a `PATH` that has no kubectl.
  The test skips, with the reason, when kubectl isn't installed.

- [ ] **Step 6: The card.** `TARGET_FIELDS` (plan and consent) gain the two fields, so they are hashed and carried into pending records. The card's EKS where-line becomes `context <ctx>, cluster <name> at <server>, namespace <ns>`. A unit test renders an EKS plan doc's card and finds the server in it. A SageMaker plan's hash doesn't change: the fields are absent there, and `HASHED` skips absent keys.

- [ ] **Step 7: k3d tests** (`tests/integration/k3d/test_k3d_kube.py`, `k3d_ns`):
  - `get` of a missing RayService is None.
  - `apply(dry_run=True)` of a tiny labelled ConfigMap passes the API and creates nothing.
  - `apply` followed by `items("configmap", "gpubox/deployment=t")` finds it.
  - `diff` is False right after the apply, and True after a value change.
  - `delete` returns True, then False.
  - `can_i("get", "rayservices.ray.io")` is True as admin.
  - `cluster_of` on the k3d kubeconfig gives `k3d-gpubox-test`, its loopback server and a CA hash.

- [ ] **Step 8: Gate and commit** (main session): `feat(eks): the kubectl runner and the cluster pin (name, server, CA)`.

**Acceptance:**
- No code path builds a kubectl argv without `--context=` and `--namespace=`. A unit test greps `kube.py` for `"kubectl"` used outside `Kube.argv` and `cluster_of`.
- Errors carry one code each, with no ARN and no gpubox command in their fix.

---

### Task 3: The renderer and the linter

**Files:**
- Create: `src/gpubox/targets/eks/render.py`
- Test: `tests/unit/test_eks_render.py`, `tests/integration/k3d/test_k3d_render.py`

**Interfaces:**
- Consumes:
  - `config.AppConfig` and `EksConfig`
  - `ship.bundle.Bundle` (`data`, `sha256`, `files`, `file_sha256`)
  - `targets.sagemaker.images.engine("ray-cpu")` and `images.in_region`
  - `targets.sagemaker.target.entrypoint_for(cfg, root)` (used only when the bundle has no `config.yaml`)
  - `allowlist.CPU_AUTO_BYTES` and `CPU_USABLE`
  - `targets.sagemaker.render` `SECRET_ENV` and `SECRET_VALUE` (the secret-looking env lint)
  - `ids.slugify`, `plan.content_hash`
- Produces:
  - Names: `rayservice_name(dep) -> f"gpubox-{dep}"`, `code_name(dep) -> f"gpubox-{dep}-code"`, `serve_service(dep) -> f"gpubox-{dep}-serve-svc"`
  - `labels_of(cfg) -> dict[str, str]`, with `gpubox/app` set to `ids.slugify(cfg.app)` cut to 63 characters
  - Constants:
    - `RAY_VERSION`: the `ray-cpu` lock entry's `version`, 2.59.0
    - `SERVE_PORT = 8000`
    - `HEAD_CPU = "1"`, `HEAD_MEMORY = "4Gi"`, `WORKER_CPU = "2"`, `WORKER_MEMORY_GIB = 8` (Task 1's measurement may change them)
    - `APP_MOUNT = "/gpubox/app"`, `WEIGHTS_MOUNT = "/gpubox/weights"`
    - `CONFIGMAP_MAX = 1_000_000`
    - `FETCH_MAX_FILES = 1000`, `FETCH_MAX_ARGV = 64 * 1024`
    - `KINDS = ("ConfigMap", "RayService")`, in apply order
    - `FETCH_COMMAND`, set from Task 1's S1: `["hf", "download"]`, or `["python", "-m", "huggingface_hub.cli.hf", "download"]`
  - `applications(bundle: Bundle, cfg) -> list[dict]`: the Serve applications from the bundle's own `config.yaml` (review I1)
  - `code_configmap(cfg, bundle: Bundle) -> dict`: raises `preflight`/`bundle-too-large`
  - `serve_config(apps: list[dict], env: dict[str, str]) -> str`: YAML
  - `rayservice(cfg, *, image: str, bundle_sha: str, serve_config: str, fetch: dict | None) -> dict`
  - `manifests(cfg, *, image, bundle, env, fetch) -> list[dict]`, in `KINDS` order
  - `app_names(manifests) -> list[str]`: the Serve application names, which Task 5's `serve_state` requires (review I2)
  - `lint(manifests: list[dict], dep: str, namespace: str) -> None`: raises `preflight`/`lint` naming the first problem

**What the manifests hold** (design 4, part 2 S7, rulings 5, 15, 16, 21, 22):
- **The code ConfigMap `gpubox-<id>-code`:**
  - Each regular file of the bundle's tar.gz (read in memory with `tarfile`) goes under key `f-<sha256(path)[:16]>`: in `data` when it is UTF-8, and in `binaryData` (base64) otherwise.
  - The volume's `items` map each key to its path, with `mode: 0755` only where the tar marks the file executable (review M16).
  - Annotation `gpubox/bundle: <bundle sha256>`.
  - Over `CONFIGMAP_MAX` serialized bytes it raises `bundle-too-large`: "ConfigMap mode holds at most 1 MiB of app/; S3 mode (M4b) holds more".
- **`serveConfigV2`:**
  - `applications(bundle, cfg)` reads `config.yaml` from the bundle with `yaml.safe_load`. Each application keeps its `name`, `import_path`, `route_prefix` and `runtime_env.env_vars`. Any other runtime_env key (`working_dir`, `pip`, `py_modules` and the rest) is refused, `lint`.
  - With no `config.yaml`, there is one application `app` from `entrypoint_for`.
  - A `gpubox.toml` below v 3 is refused on EKS (`eks-needs-v3`: "run gpubox init --upgrade").
  - Every application's `runtime_env.env_vars` gains `GPUBOX_DEPLOYMENT` and `GPUBOX_CPUS: "2"`. With a model it also gains `GPUBOX_WEIGHTS`, `GPUBOX_MODEL_ID`, `GPUBOX_REVISION` and `HF_HUB_OFFLINE: "1"`.
- **The RayService:**
  - `metadata`: the name `gpubox-<id>`, the plan's namespace, `labels_of(cfg)`, and the annotation `gpubox/spec-sha256`, which is `content_hash` of the rendered `spec`.
  - `spec.upgradeStrategy: {type: NewCluster}` exactly, and `spec.serveConfigV2`.
  - `spec.rayClusterConfig`: `rayVersion: RAY_VERSION`. It holds no `authOptions`, no `enableInTreeAutoscaling` (ruling 11), no `headServiceAnnotations` and no ingress option.
  - `headGroupSpec.rayStartParams: {"num-cpus": "0", "num-gpus": "0"}`.
  - `workerGroupSpecs: [{groupName: "cpu", replicas: 1, minReplicas: 1, maxReplicas: 1, rayStartParams: {}}]`.
- **Each pod template:**
  - `labels_of(cfg)` and the annotation `gpubox/bundle: <sha256>`.
  - No `serviceAccountName`, and `automountServiceAccountToken: false` (ruling 22).
  - `nodeSelector: {"kubernetes.io/arch": "amd64"}` (ruling 2).
  - One container, `ray-head` or `ray-worker`, on the pinned image:
    - no container ports (as built): KubeRay's defaults give `<name>-serve-svc` port 8000
    - `resources`: requests, and a memory limit equal to the request
    - `securityContext: {allowPrivilegeEscalation: false}`, plus `capabilities: {drop: [ALL]}` if Task 1's S4 kept Ray working with it
    - `lifecycle.preStop: ray stop`
    - env `PYTHONPATH=/gpubox/app`
    - volume mounts: the code ConfigMap at `APP_MOUNT` with `items`, a `/tmp/ray` emptyDir, and on the worker an emptyDir at `WEIGHTS_MOUNT`
  - No token and no HF variable.
- **The worker's readiness probe (ruling 5):** `exec: [python, -c, <urllib check of http://localhost:52365/api/healthz and http://localhost:8000/-/healthz>]`, with period 5 s and failure threshold 1. These are KubeRay's own values for RayService workers (`utils/constant.go:300-320`).
- **With a model (ConfigMap mode, ruling 15):** the worker's init container `gpubox-weights`:
  - on the same image, with `command: FETCH_COMMAND + ["--revision", sha, "--local-dir", WEIGHTS_MOUNT, "--", repo, *files]` (as built: the options before `--`)
  - env `FETCH_ENV`: `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, `HF_HUB_DISABLE_UPDATE_CHECK=1`, `HF_HOME=/gpubox/weights/.cache/hf-home` and `HF_XET_CHUNK_CACHE_SIZE_BYTES=0` (xet kept, its cache inside the weights emptyDir)
  - `resources: {requests: {cpu: "250m", memory: "512Mi"}, limits: {memory: "1Gi"}}` (review M7)
  - `terminationMessagePolicy: FallbackToLogsOnError`
  - the weights mount only
  - Over `FETCH_MAX_FILES` names or `FETCH_MAX_ARGV` bytes, it raises `configmap-too-many-files`.

**The linter refuses** (`preflight`/`lint`, naming the object and the field, ruling 21):
- a kind outside `KINDS`: `Service`, `Ingress`, `Gateway`, `HTTPRoute`, `Secret`, any RBAC kind, `RayDashboardConnection`, `HyperpodRayEndpointAccessStrategy` and anything else
- a name not starting with `gpubox-<id>`, a namespace other than the plan's, or a missing gpubox label
- in the RayService:
  - an `upgradeStrategy` other than exactly `{"type": "NewCluster"}`
  - `spec.serveService` with a type other than ClusterIP
  - `headGroupSpec.serviceType` other than ClusterIP
  - `headGroupSpec.headService`
  - `enableIngress` anywhere
  - `headServiceAnnotations`
  - a `rayVersion` other than the lock's
- in every pod template (containers and init containers):
  - `hostNetwork`, `hostPID`, `hostIPC`, a `hostPort`
  - `privileged`, `allowPrivilegeEscalation: true`, `capabilities.add`
  - a `hostPath` volume
  - any `serviceAccountName`, or `automountServiceAccountToken` not false
  - an image that isn't one of the lock's digests in some region
  - a `secretKeyRef`, or a secret-looking env name or value (`SECRET_ENV`, `SECRET_VALUE`, the `HF_TOKEN` family)
- in `serveConfigV2`: the same secret-looking names among each application's `runtime_env.env_vars` (they become replica env stored in the CR, review M15), and any runtime_env key but `env_vars`
- anywhere: `externalIPs`, `loadBalancerSourceRanges`, `type: LoadBalancer` or `type: NodePort`

- [ ] **Step 1: Write the failing unit tests** (`tests/unit/test_eks_render.py`). Build `cfg` with `AppConfig(..., target="eks", eks=EksConfig("ctx", "team-a"), v=3)`, and a `Bundle` from `ship.bundle.build` of a tmp `app/` written by `templates.render.render_app` (real files, including the skeleton's `config.yaml`). Representative tests:

```python
def test_the_rayservice_is_pinned_cpu_only_and_names_no_service_account(rendered):
    rs = rendered[-1]
    spec = rs["spec"]["rayClusterConfig"]
    assert rs["spec"]["upgradeStrategy"] == {"type": "NewCluster"}
    assert "authOptions" not in spec and spec["rayVersion"] == render.RAY_VERSION
    assert spec["headGroupSpec"]["rayStartParams"] == {"num-cpus": "0", "num-gpus": "0"}
    for t in (spec["headGroupSpec"]["template"], spec["workerGroupSpecs"][0]["template"]):
        assert "serviceAccountName" not in t["spec"] and t["spec"]["automountServiceAccountToken"] is False
        assert t["metadata"]["annotations"]["gpubox/bundle"] == bundle.sha256
    assert rs["metadata"]["annotations"]["gpubox/spec-sha256"] == content_hash(rs["spec"])
    render.lint(rendered, "app-a1b2c3", "team-a")  # passes

def test_serve_config_comes_from_the_apps_own_config_yaml(rendered):
    apps = yaml.safe_load(rendered[-1]["spec"]["serveConfigV2"])["applications"]
    assert [(a["name"], a["import_path"]) for a in apps] == [("app", "deployment:app")]
    assert render.app_names(rendered) == ["app"]

UPGRADE = ["spec", "upgradeStrategy"]

@pytest.mark.parametrize("breaker", [
    lambda m: m.append({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "gpubox-app-a1b2c3-x"}}),
    lambda m: m.append({"apiVersion": "sagemaker.amazonaws.com/v1", "kind": "HyperpodRayEndpointAccessStrategy",
                        "metadata": {"name": "gpubox-app-a1b2c3-y"}}),
    lambda m: m[-1]["spec"].update(serveService={"spec": {"type": "LoadBalancer"}}),
    lambda m: m[-1]["spec"].update(upgradeStrategy={"type": "NewClusterWithIncrementalUpgrade",
                                                    "clusterUpgradeOptions": {"gatewayClassName": "istio"}}),
    lambda m: m[-1]["spec"]["upgradeStrategy"].update(clusterUpgradeOptions={"gatewayRef": {"name": "g"}}),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"].update(headService={"spec": {"type": "NodePort"}}),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"].update(enableIngress=True),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"].update(hostNetwork=True),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"].update(serviceAccountName="x"),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["volumes"].append(
        {"name": "h", "hostPath": {"path": "/"}}),
    lambda m: m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0][
        "env"].append({"name": "HF_TOKEN", "value": "hf_x"}),
    lambda m: m[0]["metadata"].update(namespace="other"),
])
def test_the_linter_refuses_every_field_that_exposes(rendered, breaker):
    breaker(rendered)
    with pytest.raises(GpuboxError) as e:
        render.lint(rendered, "app-a1b2c3", "team-a")
    assert (e.value.cls, e.value.code) == ("preflight", "lint")
```
  Further tests:
  - The code ConfigMap's `items` paths round-trip every bundle file's bytes: decode `data` or `binaryData` and compare with the tar.
  - An executable file gets `mode: 0755`, and no other file gets a mode.
  - A bundle over the cap raises `bundle-too-large`.
  - A `config.yaml` whose application uses `working_dir` is refused.
  - A serveConfigV2 env name `HF_TOKEN` is refused.
  - `WORKER_MEMORY_GIB * 2**30 * allowlist.CPU_USABLE == allowlist.CPU_AUTO_BYTES`: one rule (ruling 16).
  - With a model, the init container's argv lists the plan's files after the repo, and its env holds no token.
  - 1,001 files raise `configmap-too-many-files`.
  - The RayService name is at most 53 characters for the longest deployment ID (31).
  - `gpubox/app` is a valid label value for a 96-character app name that starts with `_`.

- [ ] **Step 2: Run them, expecting ImportError.** **Step 3: Write `render.py`.** **Step 4: Run them. PASS.**

- [ ] **Step 5: A k3d dry run** (`test_k3d_render.py`, `k3d_ns`): the rendered manifests for a blank echo app and for a model app pass `kubectl apply --server-side --dry-run=server`. The real CRD therefore validates every field. They create nothing: `items` by label is empty afterwards.

- [ ] **Step 6: Gate and commit** (main session): `feat(eks): render the RayService and the code ConfigMap, and lint them`.

**Acceptance:**
- Every refusal the Global Constraints list has a parametrized case.
- The real CRD accepts the render.

---

### Task 4: The EKS plan

**Files:**
- Create: `src/gpubox/targets/eks/preflight.py`, `src/gpubox/targets/eks/target.py`
- Modify:
  - `src/gpubox/targets/__init__.py`: `BUILTIN["eks"] = ("gpubox.targets.eks.target", "EksTarget")`. `MILESTONE["eks"] = "M4"` stays, for the text about what isn't built.
  - `src/gpubox/cli.py`:
    - The `--context`/`-n` rules (ruling 7): `deploy` accepts them only when it inits a new app (review I10). Other commands refuse a value that differs from `[eks]`.
    - Delete `key rotate`: `key_app` and its `add_typer` (`cli.py:91, 95`), `MUTATING`'s and the milestone map's `key rotate` (`cli.py:108, 110`), and the stub at `cli.py:2861-2865`.
  - `src/gpubox/events.py`:
    - ruling 6's flow.
    - delete `FLOWS["key-rotate"]` and its `TERMINAL_PHASE` entry (`events.py:130, 141`).
    - add `DETAIL_SCHEMAS` for the EKS phases.
  - `tests/unit/test_consent_records.py:355`: drop the `key rotate` case.
  - `docs/specs/2026-10-11-gpubox-interfaces.md`:
    - section 1's `key rotate` row and line 152's mention go.
    - section 4's EKS flow rows.
    - the new error codes.
    - 5.6's EKS resource kinds and header fields.
- Test: `tests/unit/test_eks_preflight.py`, `tests/integration/local/test_cli_eks.py` (new), `tests/integration/k3d/test_k3d_plan.py`

**Interfaces:**
- Consumes:
  - `targets.sagemaker.target.prepare(ctx)` and `Prepared`: the selection, smoke, contract, bundle, staged files and `deps`, with no AWS call
  - `targets.sagemaker.apply.finished`
  - `render.*`, `kube.Kube`, `kube.cluster_of`, `kube.pin`, `kube.region_of`
  - `images.engine`, `images.in_region`, `images.lock`
  - `targets.base.TargetPlan`, `ledger.Ledger`
- Produces:
  - `preflight.read(kube: Kube) -> list[dict]`. It returns warnings and raises on refusals. It checks:
    - the context is reachable.
    - the CRD resolves (`explains("rayservices.spec.upgradeStrategy.type")`, else `kuberay-missing`, whose fix is the KubeRay Helm install line).
    - the person's own rights: `can_i` for get, create, patch and delete on `rayservices.ray.io` and `configmaps`, `create` on `pods/portforward`, and `get` on `pods` and `events`. A missing right is `access-missing`: "your kube identity on <ctx> lacks <verb> on <resource> in <ns>; ask your cluster admin for it".
    - the namespace's ResourceQuotas.
  - pure helpers:
    - `preflight.private_quota(quotas: list[dict]) -> bool`
    - `preflight.refusals(cfg: AppConfig, p: Prepared, gated: bool) -> None`
    - `preflight.ledger_identity(st: LedgerState, fields: dict) -> None` (ruling 25)
  - `target.requests_for(manifests: list[dict], live: dict | None, code: dict | None) -> list[dict]`. `live` is the live RayService as `get` returns it, or None. `code` is the live code ConfigMap, or None.
    - One record per manifest: `{"kind": "configmap"|"rayservice", "name", "action", "api": "kubectl:apply", "request": manifest}`. The RayService's record carries `"live": {"uid", "generation", "spec_sha256"}`, or None (ruling 12).
    - Actions: `create` for every record when there's no live RayService. `none` for every record when the annotations match and the code ConfigMap exists (ruling 12, review M11). In any other case the plan raises `eks-redeploy`.
    - Plus ruling 24's view-only `bundle` and `weights` records.
  - `target.plan_deploy(ctx: PlanContext) -> TargetPlan` with:
    - `target_fields={"context", "cluster_arn", "cluster_server", "cluster_ca_sha256", "namespace", "ship_mode": "configmap"}`
    - `instance_type=None`, `price_per_hour="unknown"`, `idle_tail="unknown"`
    - `smoke=p.smoke`, `contract=p.contract.to_dict()`
    - `warnings`: always `eks-always-on` and `eks-in-cluster-callers` ("other pods in this cluster can call this model and the Ray head"). It adds `no-private-quota` or `quota-unreadable`, as read
  - `class EksTarget`, with `name = "eks"`, `plan` (deploy and down, and any other command raises `not-implemented`, naming M4b) and `config_for`.
  - `target.config_for(command, dep) -> AppConfig`:
    - `deploy` reads `gpubox.toml`.
    - `down` and `invoke` build the config of what is deployed. They read the ledger header (context, cluster fields, namespace) and `state.last_plan` (model, revision, task, contract, smoke). They do this as SageMaker's `deployed_config` does, and without a region.

**The plan's refusals** (`preflight.refusals` and `plan_deploy`, each with its fix):

| Condition | Code | Fix |
|---|---|---|
| the selected engine isn't `ray` | `engine-not-on-eks` | "vLLM and TEI tasks land on EKS in M4b; set `engine = "ray"` where the task allows it, or deploy to SageMaker" |
| the accelerator is GPU (this also covers a model too large for the CPU worker: `detect.rules.accelerator` picks CPU only within `allowlist.CPU_AUTO_BYTES`, ruling 16) | `gpu-on-eks` | "this model needs a GPU worker (it doesn't fit the 8 GiB CPU worker); GPU workers land on EKS in M4b" |
| `image` is set | `image-not-on-eks` | "own images on EKS land later; remove `image`" |
| `[eks] ship = "s3"` | `s3-mode-not-built` | "S3 mode lands in M4b; remove `ship` (ConfigMap mode is the default)" |
| `prepare(ctx).deps` is not None (ruling 14, review C1) | `configmap-no-deps` | "ConfigMap mode ships app/ only; the image already has torch, transformers and huggingface_hub; S3 mode (M4b) ships vendored deps" |
| a gated or private repo | `gated-on-eks` | "pods never get your token, and ConfigMap mode downloads in the pod; S3 mode (M4b) stages from your machine" |
| `gpubox.toml` below v 3 | `eks-needs-v3` | "run gpubox init --upgrade" |
| the cluster's region (from its ARN) isn't one the engines lock serves | `region-unsupported` (the existing code) | the existing fix text |
| live ledger resources sit under another context, cluster or namespace (ruling 25) | `identity-mismatch` | "`gpubox down -d <id>` first; it still has objects in <ns> on <cluster>" |
| `--context` or `-n` differs from `[eks]` (ruling 7, review M10) | `context-differs` | "edit [eks] in gpubox.toml" |

The `no-private-quota` warning prints, inline, the YAML an admin can add: a ResourceQuota with `services.loadbalancers: "0"` and `services.nodeports: "0"` (product-decisions line 35's EKS guard). It names no gpubox command.

- [ ] **Step 1: Write the failing unit tests:**
  - `refusals`, on a `Prepared` built from fixture rows, as the SageMaker tests do. Include `test_inits_own_requirements_file_passes`: the comment-only `requirements.txt` `gpubox init` writes gives `deps` None, so no `configmap-no-deps`.
  - `private_quota`: a quota with both limits at "0" passes. One at "1", or no quota, fails.
  - `ledger_identity`: same fields pass. Another namespace with live resources refuses. A finished generation passes.
  - `requests_for`:
    - no live RayService gives `create`.
    - the same `gpubox/spec-sha256` and bundle annotations with the code ConfigMap present give `none`.
    - a missing code ConfigMap gives `eks-redeploy`.
    - another annotation gives `eks-redeploy`.
    - a status-only change (a new `resourceVersion`, the same `generation`) leaves the hash unchanged.
    - the view-only records are present.

- [ ] **Step 2: Run them, expecting failures.**

- [ ] **Step 3: Write `preflight.py` and the plan half of `target.py`.** `plan_deploy` runs, in order:
  1. Refuse a differing `ctx.context` or `ctx.namespace`.
  2. `Kube(cfg.eks.context, cfg.eks.namespace)`.
  3. `fields = kube.cluster_of(context)`.
  4. `ledger_identity`.
  5. `prepare(ctx)`, then `refusals`, then `preflight.read`.
  6. Render, with the image `images.in_region(images.engine("ray-cpu"), kube.region_of(arn) or images.lock()["region"])`.
  7. `render.lint`.
  8. `get` the live RayService and the code ConfigMap.
  9. `requests_for`.

- [ ] **Step 4: Run them. PASS.**

- [ ] **Step 5: CLI.**
  - In `deploy`, when it inits (a model ID or `--model`/`--image`, and no `gpubox.toml` yet), `--context` and `-n` pass to `_init`. Otherwise the gated path refuses them unless they equal `[eks]`.
  - `_no_profile` keeps refusing `--profile`.
  - Local tests (`test_cli_eks.py`):
    - `gpubox deploy <model> --on eks --context c -n ns` passes the flag check. It fails later at context-missing, with a temp kubeconfig.
    - `gpubox deploy --context other` on an existing EKS app exits `preflight`/`context-differs`.
    - `gpubox plan` of an EKS app whose context isn't in `KUBECONFIG` exits `preflight`/`context-missing`.
    - `gpubox stop|start|idle|logs` on an EKS deployment exit `preflight`/`not-implemented`, naming M4b.
    - `gpubox key rotate` is gone (usage error).

- [ ] **Step 6: Events and the interfaces doc.**
  - `FLOWS["eks-deploy"]` as ruling 6. The `eks-code-redeploy` row keeps its place for M4b, with `plan, consent` at its head too.
  - `DETAIL_SCHEMAS` gains the EKS phases with `PHASE_DETAIL` (they report `seconds`, `files`, `bytes`, `attempt`, `http_status` and `reused`).
  - The interfaces doc gets:
    - section 4's two EKS rows.
    - the class table (`apply` and `operator-reconcile` in `preflight`).
    - 5.6's EKS resource kinds (`configmap` and `rayservice`, each `created` with its `uid`) and header fields (ruling 25).
    - 5.7's names without the gate Secret and the runtime ConfigMap.
    - the new codes: `kubectl-missing`, `context-missing`, `context-differs`, `cluster-unreachable`, `kube-credentials`, `kubectl-failed`, `forbidden`, `access-missing`, `kuberay-missing`, `engine-not-on-eks`, `gpu-on-eks`, `image-not-on-eks`, `s3-mode-not-built`, `configmap-no-deps`, `configmap-too-many-files`, `gated-on-eks`, `eks-needs-v3` and `eks-redeploy`, plus those Tasks 5-7 add.

- [ ] **Step 7: k3d plan tests** (`test_k3d_plan.py`, `k3d_ns`):
  - `gpubox plan` of a blank echo app succeeds.
  - Every object in `gpubox-test` keeps its `resourceVersion`, and nothing new exists after the plan: the plan only reads.
  - Two plans in a row have the same hash.
  - The plan lists `create` for the code ConfigMap and the RayService, plus the view-only `bundle` record.
  - Without a private-only quota the plan warns `no-private-quota`, quoting the YAML. With one (the harness applies it), it doesn't.
  - A plan whose context points at the k3d cluster under another kubeconfig cluster name stops `identity-mismatch` at the ledger check, when a ledger exists.

- [ ] **Step 8: Gate and commit** (main session): `feat(eks): plan a RayService deploy, read-only`.

**Acceptance:**
- `gpubox plan` makes only reads. The k3d test checks `resourceVersion`s.
- Every refusal above has a unit test.
- `deploy <model> --on eks --context c -n ns` works as design 2 advertises.

---

### Task 5: The approved apply: the deploy flow, port-forward and the smoke

**Files:**
- Create: `src/gpubox/targets/eks/apply.py`, `src/gpubox/targets/eks/portforward.py`
- Modify:
  - `src/gpubox/targets/eks/target.py`: `EksTarget.apply` and `_approved`.
  - `src/gpubox/targets/sagemaker/phases.py`: `CLASS_OF` maps `apply-check`, `apply` and `operator-reconcile` to `preflight`, `pods-scheduled` to `capacity`, `image-pull` to `container`, and `serve-deploy` to `health`.
  - `src/gpubox/cli.py`: `_done` gains the EKS deploy line: "`<id>` serves in `<namespace>` on `<context>` (one CPU worker, always on until gpubox down; other pods in the cluster can call it). Try: gpubox invoke -d `<id>` --data '<json>'; gpubox down removes it."
  - `state.py` itself doesn't change: apply calls `state.update_deployment(dep, context=..., cluster_arn=..., namespace=..., state=...)`.
- Test: `tests/unit/test_eks_apply.py`, `tests/integration/local/test_eks_smoke.py`, `tests/integration/k3d/test_k3d_deploy.py`

**Interfaces:**
- Consumes:
  - `consent.Approval`, `targets.rerender`, `plan.plan_hash`
  - `ledger.Ledger` (`header`, `plan`, `intent`, `created` with `uid`)
  - `targets.sagemaker.apply.finished` and `rotate`
  - `targets.sagemaker.phases.Phases`
  - `state.update_deployment`, `state.atomic_write_json`, `state.plan_path`
  - `invoke.sagemaker.classify` (the loading and load-failed bodies)
  - `kube.*`, `render.*`
- Produces:
  - `portforward.forward(kube: Kube, service: str, *, port: int = 8000, timeout_s: float = 30) -> ContextManager[int]` (yields the local port), and `portforward.parse_port(line: str) -> int | None`
  - `apply.record(ledger: Ledger, plan: dict) -> None` (ruling 25)
  - `apply.deploy(plan: dict, emit, *, kube: Kube) -> dict`, whose result is `{"command": "deploy", "deployment", "target": "eks", "namespace", "context"}`
  - pure interpreters:
    - `apply.scheduled(pods: list[dict], want: int) -> bool`
    - `apply.unschedulable(events: list[dict]) -> GpuboxError` (the hint)
    - `apply.pod_failure(pods: list[dict]) -> GpuboxError | None`
    - `apply.serve_state(rs: dict, names: list[str]) -> str`: `deploying` or `running`, or raises `serve-deploy-failed`
    - `apply.ready(rs: dict) -> bool`
    - `apply.foreign(manifests: list[dict], live: dict[str, dict | None], st: LedgerState, dep: str) -> str | None`
    - `apply.proven(rs: dict, code: dict, pods: list[dict], plan: dict) -> str | None`: why not, or None
  - `apply.smoke(kube: Kube, plan: dict, *, deadline_s: float = 1800) -> dict`, returning `{"http_status", "attempt", "seconds"}`

**The flow.** Each step is a phase (`Phases(emit).run(...)`):
1. **consent** (`EksTarget._approved`, where any refusal is a `consent` failure). The approval must name this plan, and `plan_hash(plan)` must match. Then, in this order (review I5):
   - `kube.pin(plan["context"], plan cluster fields)`, which raises `identity-mismatch`.
   - `targets.rerender` must give the same hash (`plan-changed` otherwise).
   Then `apply.record(...)` (the header or a `plan` record, and a finished generation rotates first), `plan.json`, and the index fields.
2. **bundle**: the code ConfigMap from the approving process's own render matches the plan's request. It does, because the hash matched. Detail: `files`, `bytes`.
3. **apply-check:**
   - `get` each object, and `foreign(...)` refuses per ruling 13, adopting a killed apply's labelled `intent`.
   - The live RayService's `uid`, `generation` and annotation must equal the plan's `live` (`plan-changed` otherwise).
   - `kube.diff(manifests)` must succeed. A server refusal (admission, PSA or a quota) is `preflight`/`dry-run-refused`, with the server's cause.
   - `can_i("delete", "rayservices.ray.io")` must be true (`access-missing`: "gpubox down will need it").
   - An unchanged plan, where every action is `none`, skips to the proof and the smoke (ruling 12).
4. **apply:** for each manifest in `KINDS` order:
   - a ledger `intent`, skipped for an object the ledger already shows `created` with the live UID (ruling 25, review I9).
   - `kube.apply([m])`.
   - `get` the object.
   - a ledger `created` with its `uid`.
   Never `--force-conflicts`.
5. **operator-reconcile:** poll the RayService every 2 s until `status.observedGeneration == metadata.generation`, for at most 60 s. Otherwise `preflight`/`no-operator`: "no KubeRay operator reconciles this namespace; ask your cluster admin to install KubeRay 1.6 or later (helm install kuberay-operator ...)".
6. **pods-scheduled:** poll the pods labelled `gpubox/deployment=<id>` until the head and the worker exist and each has `PodScheduled=True`, for at most 15 min. At the deadline:
   - `unschedulable(...)` reads the pods' FailedScheduling events, newest first, and the RayCluster's own events. A `FailedCreate` there means the pod was never created, for example by a namespace quota (review M7). It returns `capacity`/`unschedulable` with a hint:
     - "Insufficient cpu|memory": the size.
     - "didn't match Pod's node affinity/selector": the amd64 selector ("the cluster needs an amd64 CPU node pool").
     - "untolerated taint": taints.
   - It never ends early on FailedScheduling. Karpenter may still be launching (SkyPilot's lesson).
7. **image-pull:** wait until every container runs. `pod_failure` reads `state` and `lastState` of `containerStatuses` and `initContainerStatuses` (review I15), and raises at once on:
   - `InvalidImageName`.
   - `ErrImagePull` or `ImagePullBackOff` seen for 5 min (`container`/`image-pull`).
   - a crash loop (`container`/`crash-loop`, with the last terminated reason and exit code).
   - the init container `gpubox-weights` terminated non-zero (`ship`/`weights-fetch-failed`, with its message scrubbed and cut to 300).
8. **serve-deploy:** `serve_state` on the RayService checks each of `render.app_names(...)`'s applications, pending or active (review I2). It ends when all are `RUNNING`. `DEPLOY_FAILED` or `UNHEALTHY` raises `health`/`serve-deploy-failed`, with Serve's message scrubbed and cut. Then it waits for `ready(rs)` (`Ready=True` with `observedGeneration` matching), because KubeRay creates the serve Service only once the cluster is ready (review I7). The 30-minute deadline runs from the start of `image-pull`.
9. **smoke** (ruling 10):
   - `proven(rs, code, pods, plan)` must be None (`preflight`/`not-the-plan`, naming what differs).
   - Then `portforward.forward(kube, render.serve_service(dep))`, and a POST of the plan's smoke body, with its content type and with the route from its `custom_attributes` as the URL path.
   - Loading answers (`classify`) and refused connections are retried on the SageMaker schedule, for up to 30 min. A refused connection reopens the forward.
   - It must end 2xx. Otherwise it fails `invoke` with the classified code.
10. **ready:** the index state becomes `serving`.

Any failure after the RayService exists says in its cause what still runs ("the RayService's head and worker pods still run, and their nodes bill"). It also names `gpubox down -d <id>`.

**`portforward.forward`:**
- It runs `kube.argv("port-forward", "--address", "127.0.0.1", "--pod-running-timeout", "30s", f"svc/{service}", f":{port}")` with `subprocess.Popen`.
- It reads stdout lines until `parse_port` finds `Forwarding from 127.0.0.1:<port> -> <port>` (SkyPilot's pattern). After that, a daemon thread drains stdout, so "Handling connection" lines never fill the pipe (review M6).
- It raises `preflight`/`port-forward-failed`, with kubectl's stderr, when kubectl exits first or after `timeout_s`.
- It yields the port, then terminates and waits for the process on exit.
- It refuses any `port` but 8000 (`ValueError`).

- [ ] **Step 1: Write the failing unit tests** (`tests/unit/test_eks_apply.py`), over API-shaped dicts. Shape the pods, events and RayService statuses as the Kubernetes and KubeRay APIs return them, with the fields the D-kuberay notes list.

```python
def test_a_failed_weights_fetch_fails_at_once_from_last_state():
    pods = [pod("worker", init={"name": "gpubox-weights",
            "state": {"waiting": {"reason": "CrashLoopBackOff"}},
            "lastState": {"terminated": {"exitCode": 1, "message": "huggingface_hub.errors.EntryNotFoundError: 404"}}})]
    e = apply.pod_failure(pods)
    assert (e.cls, e.code) == ("ship", "weights-fetch-failed") and "404" in e.cause

def test_unschedulable_names_the_arch_selector():
    events = [ev("FailedScheduling", "0/3 nodes are available: 3 node(s) didn't match Pod's node affinity/selector")]
    e = apply.unschedulable(events)
    assert (e.cls, e.code) == ("capacity", "unschedulable") and "amd64" in e.fix

def test_a_gpubox_named_object_not_in_the_ledger_is_foreign():
    live = {"gpubox-a-code": {"metadata": {"uid": "u-1", "labels": {}}}}
    assert apply.foreign([cm("gpubox-a-code")], live, LedgerState(), "a") == "gpubox-a-code"

def test_every_named_application_must_run():
    rs = {"status": {"pendingServiceStatus": {"applicationStatuses": {
        "app": {"status": "RUNNING"}, "second": {"status": "DEPLOY_FAILED", "message": "ImportError: x"}}}}}
    with pytest.raises(GpuboxError) as e:
        apply.serve_state(rs, ["app", "second"])
    assert e.value.code == "serve-deploy-failed" and "ImportError" in e.value.cause

def test_a_pod_from_another_bundle_is_not_the_plan():
    assert "bundle" in apply.proven(rs_ok(), code_ok(), [pod("w", annotations={"gpubox/bundle": "other"})], PLAN)
```
  Further tests:
  - `parse_port` on kubectl's lines: IPv4 only, and an `[::1]` line is ignored.
  - `scheduled` and `ready`.
  - `record`: a header with the EKS fields. A `plan` record over a live generation. Rotation over a finished one.
  - A resumed `intent`/`created` sequence raises no `LedgerError`.

- [ ] **Step 2: Run them, expecting failures.** **Step 3: Write `portforward.py`, `apply.py`, `EksTarget.apply` and `_approved`.** **Step 4: Run them. PASS.**

- [ ] **Step 5: Local smoke tests** (`tests/integration/local/test_eks_smoke.py`). The smoke's HTTP half (`apply.post_smoke(port, plan)`, factored out of `smoke`) runs against a real uvicorn server on `127.0.0.1`, port 0, with a tiny Starlette app:
  - it passes on a 2xx.
  - an app that answers 503 `{"error":"loading"}` twice and then 200 passes with `attempt: 3`.
  - a 500 `load-failed` body raises `model-load`/`load-failed` without retrying.
  - a refused connection (the server stopped and started again) is retried.

- [ ] **Step 6: k3d deploy tests** (`test_k3d_deploy.py`, `k3d_ns`, the `approve_plan` fixture). The fixture app is made by `gpubox init --blank --on eks --context <k3d admin context> -n gpubox-test`, with `tests.helpers.write_function` writing `load` (returns None) and `predict` (returns `{"echo": call.doc}`) into `app/deployment.py`.
  - `test_a_blank_app_deploys_and_serves`: plan, approve, then `target.apply` as gpubox does. Check that:
    - the events are `FLOWS["eks-deploy"][1:]` in order, from consent onwards.
    - the ledger header holds the context, the three cluster fields and the namespace.
    - the code ConfigMap and the RayService carry the gpubox labels and annotations.
    - the result's smoke detail shows 2xx.
  - Review Focus 5, `test_only_clusterip_services_exist_after_deploy`: every Service in `gpubox-test` is `ClusterIP`. No Ingress exists, and no Gateway or HTTPRoute if the API serves those kinds. gpubox created no RBAC object (`kubectl get roles,rolebindings,serviceaccounts` holds only what the namespace started with).
  - `test_a_model_app_fetches_its_weights_in_the_pod`: the same, with a small ungated fixture model (`dslim/distilbert-NER` from `tests/fixtures/models.json`). `load` builds a transformers pipeline from `weights` and `predict` runs it. This is test code, not product code. The smoke passes, and the files the init container fetched are the plan's list.
  - Review Focus 1, `test_apply_refuses_a_context_moved_to_another_cluster`: plan, then rewrite the test kubeconfig so the context sits on a cluster entry named otherwise (the same server), then apply. Expect `consent`/`identity-mismatch`, with nothing labelled existing.
  - Review Focus 2, `test_apply_check_refuses_a_foreign_object_and_leaves_it`: as admin, create ConfigMap `gpubox-<id>-code` with other data, then deploy. `apply-check` fails `foreign-object`, naming it, and its data and `resourceVersion` are unchanged.
  - Review Focus 3, `test_weights_fetch_failure_fails_fast`: the harness applies a deny-all-egress NetworkPolicy in `gpubox-test` (k3s enforces NetworkPolicy), then deploys the model app. Expect `ship`/`weights-fetch-failed` within 5 min of the start of `image-pull`.
  - Review Focus 4, `test_a_resumed_deploy_adopts_what_a_killed_one_made`: run the approved apply in a child process (the pattern of `tests/integration/local/apply_child.py`). SIGKILL it once the RayService's `created` is in the ledger. Then deploy again. It completes with no `LedgerError` and no second object.
  - `test_an_unchanged_deploy_is_a_no_op_and_a_changed_one_is_refused`: deploy again with nothing changed. It ends `ready`, with no `apply` writes (`generation`s unchanged). Then edit `predict` and plan: `eks-redeploy`.

  Each test ends with `down` (Task 7) or, until Task 7 lands, the harness's namespace delete. The namespace must be gone afterwards.

- [ ] **Step 7: Gate and commit** (main session): `feat(eks): the approved deploy and its smoke through a loopback port-forward`.

**Acceptance:**
- A real deploy on k3d serves through 127.0.0.1 only, and the namespace holds only ClusterIP Services.
- Every Review Focus test this task owns passes.

---

### Task 6: Status and invoke

**Files:**
- Create: `src/gpubox/targets/eks/status.py`, `src/gpubox/invoke/eks.py`
- Modify:
  - `src/gpubox/targets/eks/target.py`: `EksTarget.status`.
  - `src/gpubox/cli.py`:
    - `invoke` gets an EKS branch **before** the `account` check at `cli.py:1691` (review M18: the Bedrock branch sits after it).
    - `status_lines` gets a workers line.
    - `logs`: `_no_bedrock_logs` becomes `_no_container_logs`, which also covers EKS, naming M4b.
  - `src/gpubox/ui/proxy.py`: `_deployed` of an EKS deployment raises `target-unavailable` ("gpubox invoke calls EKS deployments; gpubox ui's port-forward proxy lands in M4b").
  - `src/gpubox/ui/server.py`: the logs route refuses EKS the same way.
- Test: `tests/unit/test_eks_status.py`, `tests/integration/local/test_cli_eks.py` (more cases), `tests/integration/k3d/test_k3d_invoke.py`

**Interfaces:**
- Consumes: `kube.Kube`, `kube.pin`, `portforward.forward`, `invoke.sagemaker.Reply`, `invoke.sagemaker.classify`, `invoke.MAX_BODY`, `serve_runtime.routes.route_of`, and the `consent.ApplyLock` probe (busy state).
- Produces:
  - `status.state_of(rs: dict | None, pods: list[dict], names: list[str], *, busy: str | None) -> str` (pure). The state is:
    - `deploying` or `updating` while an apply holds the lock.
    - `not-deployed` with no RayService.
    - `failed` on `DEPLOY_FAILED` or `UNHEALTHY`, or on a pod failure.
    - `creating` until `Ready`.
    - `serving` after that.
  - `status.status(dep: str) -> dict` reads under the ledger's context, pinned, and returns `{"v": 1, "deployment", "target": "eks", "state", "context", "namespace", "workers": {"ready", "desired"}, "fix"?}`.
  - `invoke.eks.invoke_deployment(dep: str, body: bytes, *, route: str, content_type: str, accept: str | None) -> Reply`.

`invoke_deployment` takes the ledger header's context and namespace, runs `kube.pin` and `portforward.forward`, and makes one `httpx.post(f"http://127.0.0.1:{port}{route}", content=body, headers={...})` with a 70 s read timeout. Non-2xx bodies go through `classify(status, "ModelError", text)`, as SageMaker's do. A 2xx is a `Reply`. The route comes from `--route`, or from `[invoke] custom_attributes` (`route_of`), as the URL path. There is no key and no extra header.

- [ ] **Step 1: Write the failing unit tests** for `state_of` (each state, from API-shaped RayService and pod dicts) and for the CLI's EKS status line (`workers 1 of 1 ready in <namespace>`).
- [ ] **Step 2: Run them, expecting failures.** **Step 3: Write `status.py`, `invoke/eks.py`, and the CLI and UI branches.** **Step 4: Run them. PASS.**
- [ ] **Step 5: Local tests:**
  - `gpubox invoke` of an EKS deployment the index marks `deleted` exits `preflight`/`not-deployed`, with no kubectl call.
  - `/r/<id>/predict` in `gpubox ui` (the existing local UI client) answers 503 `target-unavailable`.
  - `gpubox logs -d <eks id>` exits `not-implemented`, naming M4b.
- [ ] **Step 6: k3d tests** (`test_k3d_invoke.py`). After a deploy:
  - `gpubox status` says `serving` and shows the workers line.
  - `gpubox invoke --data '{"x": 1}'` prints `{"echo": {"x": 1}}`.
  - `--route /nope` gets the runtime's 404, listing the routes.
  - a body over `MAX_BODY` is refused before any port-forward starts.
  - after each call, `ss -ltn` shows no loopback listener left by gpubox.
- [ ] **Step 7: Gate and commit** (main session): `feat(eks): status and gpubox invoke through a loopback port-forward`.

**Acceptance:** nothing invoke opens outlives the call, and it binds 127.0.0.1 only.

---

### Task 7: Down

**Files:**
- Create: `src/gpubox/targets/eks/teardown.py`
- Modify:
  - `src/gpubox/targets/eks/target.py`: `plan_down` and `EksTarget.teardown`.
  - `src/gpubox/cli.py`: `_done` gains the EKS down line.
  - `docs/specs/2026-10-11-gpubox-interfaces.md`: the EKS receipt, and the codes `finalizer-stuck` and `already-down`.
- Test: `tests/unit/test_eks_teardown.py`, `tests/integration/local/test_cli_eks.py` (`down --plan` with no kubectl), `tests/integration/k3d/test_k3d_down.py`

**Interfaces:**
- Consumes:
  - `ledger.Ledger.replay` (`resources` by `(kind, name)`)
  - the rule of `targets.sagemaker.names_lint`: each request names this deployment's own objects
  - `state.receipt_path`, `state.atomic_write_json`, `state.update_deployment`
  - `kube.*`, `EksTarget._approved`
- Produces:
  - `teardown.down_requests(st: LedgerState, dep: str) -> list[dict]` (pure). It makes a `delete` for each resource the ledger shows as `intent` or `created` and not `deleted`: the RayService first, then the code ConfigMap. Every name must be exactly the kind's own: `gpubox-<dep>` for the RayService and `gpubox-<dep>-code` for the ConfigMap. A name that is only a prefix is refused `preflight`/`lint` (ruled in Task 7's review, as built). A planted ledger therefore can't name another object, a longer-named one of another deployment included.
  - `target.plan_down(ctx) -> TargetPlan`, from the ledger alone. There is no kubectl call, so `down --plan` works offline.
  - `teardown.down(plan: dict, emit, *, kube: Kube, deadline_s: float = 600) -> dict` returns `{"command": "down", "deployment", "target": "eks", "receipt": {...}}`, where the receipt is `{"v": 1, "deleted": [...], "leftovers": [...], "usd": "unknown", "window": {"from", "to"}}`.

**The flow** (the `down` phases):
- **down-stop-billing:**
  - Delete the RayService, then wait until `get` says NotFound and no pod carries `gpubox/deployment=<id>`, for at most `deadline_s`.
  - A RayService still there at the deadline is `teardown`/`finalizer-stuck`. The error names its finalizers: "the KubeRay operator removes it; ask your cluster admin to check the operator; gpubox never removes finalizers". The deployment becomes `down-incomplete`.
- **down-delete:** delete the code ConfigMap and verify it NotFound. Each ledger `deleted` is written only after the NotFound, under a pinned context.
- **down-sweep:** `items` of rayservices, rayclusters (`ray.io/originated-from-cr-name=gpubox-<id>`) and configmaps by `gpubox/deployment=<id>`. Anything left is a leftover, reported by kind and name, and never deleted: it isn't the ledger's.
- **receipt:**
  - gpubox writes the receipt to `state.receipt_path(dep)` (review M5). It holds `usd: "unknown"`, because plain-EKS nodes are the cluster's. It also holds the window from the header's time to now, the deleted list and the leftovers.
  - The phase's event detail carries only `deleted`, `leftovers` and `billable`, never `usd`, because `PHASE_DETAIL` types `usd` as a number (review M4).
  - The index state becomes `deleted`, or `down-incomplete` while a RayService or a pod is left. In that case `down` exits `teardown`. With only non-billable leftovers it exits 0 (design 4).
  - A second `down` on a finished generation says `already-down`.

- [ ] **Step 1: Write the failing unit tests:**
  - `down_requests` from a ledger with every object `created`.
  - from a ledger with only `intent` lines (a killed deploy: the RayService is still in the list).
  - from a planted ledger naming `gpubox-other-...` (refused, `lint`).
  - the receipt document's shape, and the event detail without `usd`.
- [ ] **Step 2: Run them, expecting failures.** **Step 3: Write `teardown.py` and the target's down half.** **Step 4: Run them. PASS.**
- [ ] **Step 5: Local test:** `gpubox down --plan -d <id>`, with a `PATH` that holds no kubectl, prints the plan from the ledger.
- [ ] **Step 6: k3d tests** (`test_k3d_down.py`):
  - `test_down_leaves_nothing`: deploy, then down. No labelled object, pod or RayCluster is left. `receipt.json` exists. The index says `deleted`. The ledger generation is finished. A second `down` says `already-down`.
  - Review Focus 4, `test_down_after_a_killed_deploy_leaves_nothing`: SIGKILL the apply child once the RayService's `intent` is in the ledger, then `down`. Everything goes.
  - `test_down_after_a_configmap_was_deleted_by_hand`: as admin, delete the code ConfigMap, then down. It passes, and the receipt lists the RayService as deleted.
  - `test_a_stuck_finalizer_is_reported_not_waited_forever`: as admin on our own k3d cluster (ruling 17's one exception), scale the KubeRay operator Deployment in `kuberay-system` to 0, then run `down` with `deadline_s=60`. Expect `finalizer-stuck` naming `ray.io/rayservice-finalizer`. A `finally` scales the operator back to 1 and runs `down` again, which finishes, so the namespace delete never waits on the finalizer (review I14).
- [ ] **Step 7: Gate and commit** (main session): `feat(eks): down, verified, from the ledger`.

**Acceptance:** after every k3d test, the namespace holds no gpubox object, and the harness's namespace delete finds nothing to wait for.

---

### Task 8: The run on the shared EKS test cluster, the KubeRay 1.6 run, docs and the skill

**Files:**
- Create: `tests/integration/eks/__init__.py`, `tests/integration/eks/conftest.py`, `tests/integration/eks/test_eks_e2e.py`, `skills/gpubox-deploy/references/eks.md`
- Modify:
  - `tests/kube_harness.py`: `confined_kubeconfig`.
  - `docs/verification.md`: the EKS part, covering the namespace lifecycle of design 9.4 as built, the confinement (ruling 23), the NetworkPolicy, and what each check proves.
  - `docs/specs/2026-10-11-gpubox-design.md`:
    - section 3: `gpubox_runtime`'s "and the EKS Serve gate" goes.
    - section 4: the Serve gate bullet, the runtime ConfigMap and `authOptions` go. The flow follows ruling 6. The smoke follows ruling 10.
    - section 5: the EKS image sentence, per ruling 2.
    - section 7: "no ingress = private" and the accepted in-cluster reachability replace the EKS identity sketch, the Serve gate key and Ray token auth.
    - section 9.4: the confinement and the no-ingress checks replace the identities and RBAC checks.
    - section 12: the M4 row's exit, below.
    - section 13: the overrides.
  - `docs/specs/2026-10-11-gpubox-interfaces.md`: anything Tasks 4-7 left, and 5.4's `gate-key` file goes.
  - `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md`: S7's RBAC verbs, access entries and NetworkPolicy lines go, with a pointer to the decision.
  - `skills/gpubox-deploy/SKILL.md`: one line pointing to `references/eks.md`. The file stays under 12 KiB.
- Test: `tests/integration/eks/test_eks_e2e.py`

**Interfaces:**
- Consumes:
  - `kube_harness`: the namespace lifecycle and the guards.
  - From `.env`: `GPUBOX_AWS_EKS_CONTEXT`, `GPUBOX_AWS_EKS_ACCOUNT`, `GPUBOX_AWS_EKS_CLUSTER`, `GPUBOX_AWS_EKS_NAMESPACE`, `GPUBOX_AWS_EKS_PROTECTED_NAMESPACES`, and `GPUBOX_AWS_EKS_PROFILE` (the profile the admin context's `aws eks get-token` uses).
  - The CLI end-to-end pattern of `tests/integration/aws/test_t2_e2e_cli.py`: `gpubox approve` on a pty.
- Produces: `kube_harness.confined_kubeconfig(cluster: Cluster, work: Path) -> Path`. It writes a 0600 kubeconfig with one context, `gpubox-test`. The context sits on the admin's cluster entry under its own name and server and CA, so the pin matches. It carries a one-hour TokenRequest token for `gpubox-test-runner` and the namespace `gpubox-test`.

**The EKS `conftest.py`** (every module sets `pytestmark = pytest.mark.network`):
- It skips unless `GPUBOX_TEST_EKS=1` and the `.env` values are set.
- The harness's own kubectl calls get `AWS_PROFILE=<GPUBOX_AWS_EKS_PROFILE>` and the test AWS files, so the admin context's exec plugin works. Before any other call, it checks that the kubeconfig's exec block for that context names no `default` profile (working-rules: never switch the default profile).
- It pins the admin context: `kube.cluster_of(GPUBOX_AWS_EKS_CONTEXT)["cluster_arn"]` must equal the ARN built from `GPUBOX_AWS_EKS_ACCOUNT`, `us-east-1` and `GPUBOX_AWS_EKS_CLUSTER`. It also runs `kubectl auth whoami` and records the identity in the run's evidence, redacted.
- It holds `.integration/locks/eks.lock` exclusive for the session.
- It creates `gpubox-test` with `kube_harness.create_namespace`, and deletes it on every exit path with `delete_namespace` (UID and labels checked). A test fails if the namespace survives.
- As admin, inside `gpubox-test` only (ruling 23), it creates:
  - the ServiceAccount `gpubox-test-runner`.
  - a Role `gpubox-test-runner` (narrowed in Task 8's fix round 1 from `apiGroups: ["", "ray.io"]`, `resources: ["*"]`, `verbs: ["*"]`, so it can't delete the private-only quota or the NetworkPolicy). It allows write (get, list, watch, create, patch, delete) on `configmaps` and `ray.io` `rayservices`. It allows get, list, watch, create and delete on `pods` (the egress probe). It allows get and create on `pods/portforward` (a websocket upgrade is a GET). It allows reads only on `pods/log`, `services`, `serviceaccounts`, `events`, `resourcequotas` and `ray.io` `rayclusters`. It holds `kube_harness.RUNNER_RULES`. The harness also creates its RoleBinding.
  - the private-only ResourceQuota (`services.loadbalancers: "0"`, `services.nodeports: "0"`, `requests.nvidia.com/gpu: "0"`: working-rules' GPU cap).
  - a NetworkPolicy that admits ingress to the namespace's pods only from `gpubox-test` and from the KubeRay operator's namespace. That namespace is found by a read: the namespace of the Deployment labelled `app.kubernetes.io/name=kuberay-operator`.

  The NetworkPolicy is test-harness safety on the shared cluster. Whether the cluster enforces it is not checked (design 13's open question).
- gpubox's children run with `KUBECONFIG=confined_kubeconfig(...)`, and with no AWS variables or files (`AWS_CONFIG_FILE=/dev/null`, `AWS_SHARED_CREDENTIALS_FILE=/dev/null`, no `AWS_PROFILE`). The token needs none.
- Before the tests, a confinement self-check: as `gpubox-test-runner`, `kubectl get rayservices -n default` is Forbidden. That is a read, never a write outside `gpubox-test`.

**`test_eks_e2e.py`** (one test function per check, sharing one deployment through a module fixture, CPU only):
1. `gpubox init --blank --dir <tmp> --on eks --context gpubox-test -n gpubox-test`, then the echo `load` and `predict`.
2. `gpubox plan` succeeds, and changes no object in `gpubox-test`.
3. `gpubox deploy` exits 3 (`needs-approval`). `gpubox approve` on a pty applies it. `gpubox events --follow` ends at `ready`.
4. `gpubox status` is `serving`, and `gpubox invoke --data ...` returns the echo.
5. No ingress (Review Focus 5): every Service in `gpubox-test` is ClusterIP. No Ingress exists, and no Gateway or HTTPRoute if the API serves those kinds. gpubox created no RBAC object. During `gpubox invoke`, `ss -ltn` on the devbox shows its forward on 127.0.0.1 only.
6. The model app deploys and serves on EKS too, but only if a probe Job can reach `huggingface.co`. The Job runs on the same pinned image in `gpubox-test`, tries once, carries the run label, and the harness deletes it after. Otherwise the test records "no pod egress" and skips with that reason.
7. `gpubox down` (pty approval): the receipt lists every object deleted, and no labelled object or pod is left. Then the harness deletes the namespace and verifies it gone.

- [ ] **Step 1: Write `confined_kubeconfig`, the conftest and the e2e test.**
- [ ] **Step 2: The KubeRay 1.6 run** (design 9.2: "plus one run on 1.6.x"). Run `GPUBOX_TEST_K3D_KUBERAY=1.6.<latest patch> make test-k3d 2>&1 | tail -20` once, and record the result in `docs/spikes/m4/k3d-results.md`.
- [ ] **Step 3: Run the slice's real suite at the end of the branch** (ruling 18, review I13):
  1. `make coverage-offline 2>&1 | tail -20` (unit, local, hub, containers and k3d).
  2. `make test-eks 2>&1 | tail -20`.
  3. `make t2-related BASE=<M4a base> 2>&1 | tail -20`, which appends to the aws data and runs only the T2s this branch can affect.
  4. `make coverage-finish 2>&1 | tail -30`, the gate: every file at 95% or more.

  After the EKS run, as admin and read-only: `kubectl --context <EKS test context> get namespace gpubox-test` is NotFound, and no object labelled `gpubox.test/run=<run>` exists in any namespace the admin can list. These are reads, never a write outside `gpubox-test`.
- [ ] **Step 4: The skill reference** `skills/gpubox-deploy/references/eks.md`, a short plain procedure (product-decisions, plain procedural skills):
  - when to pick `--on eks`: the user already runs EKS with KubeRay.
  - what the person's own kube access must allow in the namespace: RayServices, ConfigMaps, pods and their port-forward, and events.
  - the steps: `init --on eks --context <ctx> -n <ns>`, plan, deploy (needs approval), `gpubox invoke`, `gpubox status`, `gpubox down`.
  - privacy: nothing has ingress, so only a port-forward from your machine reaches it. Other pods in the same cluster can call the model and the Ray head.
  - what M4a doesn't do yet (M4b): GPU, LLM engines, scale to zero, logs, stop and start.
  - Never: port-forward 8265 or 10001, or apply a LoadBalancer, Ingress, NodePort or Gateway.

  SKILL.md gets one line in its routing list.
- [ ] **Step 5: Docs**, as listed under Files. Design 12's M4 exit criterion becomes: "M4a: a real end-to-end run in ConfigMap mode in the `gpubox-test` namespace on the shared EKS test cluster, confined to it (ruling 23), with only ClusterIP Services and no ingress, then deleted and verified; the same on local k3d with the real KubeRay operator, plus one run on KubeRay 1.6. S3 mode, GPU and the lifecycle are M4b's exit." The main session updates `docs/progress.md` and records the rulings in `docs/product-decisions.md`.
- [ ] **Step 6: Gate and commit** (main session): `test(eks): the M4a end-to-end run on the shared test cluster; docs and the skill's EKS reference`.

**Acceptance (M4a's exit, as rewritten in design 12):** the k3d and EKS runs above pass. Nothing is left on either cluster, and the coverage gate passes. S3 mode's real run counts as blocked, not failed (design 13), until M4b and the human's answer on fixtures.

---

## M4b tasks (lifecycle, operations, GPU and S3 mode)

The M4b planner details each task in this plan's form. Key requirements:

0. **Carried from M4a's review:** `gpubox status` on an EKS deployment writes no index state. SageMaker's status writes the live state it read into the index (`state.update_deployment`), and EKS's reads the RayService and writes nothing. Build it with idle, when the state can change between deploys.

1. **stop and start through `spec.suspend`.**
   - `stop` patches `spec.suspend: true` and waits for the `Suspended` condition (2 min).
   - With no condition (KubeRay before 1.7.0), it stops and offers a consented delete of the RayService that keeps the manifest in the ledger. A CRD with no `suspend` field makes the delete the stop plan.
   - `start` unsuspends or re-applies, waits for `ready`, smokes, and restores idle.
   - Both plan from the ledger, and go through consent and `apply-check` (design 4, EKS idle).
2. **Idle (scale to zero).**
   - Settings: `enableInTreeAutoscaling: true`. The worker group at `replicas: 0` and `minReplicas: 0`. Serve with `min_replicas: 0`, `initial_replicas: 1` and an explicit `downscale_to_zero_delay_s`. `idle off` sets `min_replicas: 1`.
   - The plan's idle tail is Serve's delay, plus the autoscaler's `idleTimeoutSeconds` (60 s), plus the NodePool's `consolidateAfter` ("unknown" when gpubox can't read it).
   - KubeRay then creates the head's own ServiceAccount, Role and RoleBinding, which `down`'s sweep expects and doesn't touch: they are owned by the RayCluster.
   - Never `NewClusterWithIncrementalUpgrade` (ray#62682, and ruling 21 refuses it anyway).
   - Measure scale to zero and the wake on the test cluster.
3. **Redeploys.**
   - Code-only: update the code ConfigMap in place, then patch a `GPUBOX_BUNDLE` env in `serveConfigV2` so Serve restarts the replicas. The contract runtime answers 503 loading while its mounted bundle stamp differs from `GPUBOX_BUNDLE`. This is the replica-side half of ruling 10, and it raises the `RUNTIME_VERSION` migration question for SageMaker apps again. Settle that first.
   - Image or resource change: KubeRay's NewCluster, with:
     - the card showing the second cluster's resources and the outage risk.
     - the namespace quota checked.
     - `capacity` when the upgrade doesn't finish.
     - a consented delete-and-recreate offer.
   - The `eks-code-redeploy` flow.
4. **Logs.** `gpubox logs` on EKS reads the head and worker pods' container logs with the person's own credentials. A k3d check decides the env that brings Serve replica output to the container's stderr. Also the UI's logs view.
5. **The UI's port-forward supervisor.** `gpubox ui`'s page invoke and `/r/` reach EKS deployments through a supervised forward of 8000 only, on 127.0.0.1. gpubox re-resolves the forward when its pod goes away or the cluster's pin changes. It adds no key: there is none (ruling 9).
6. **`bootstrap print --eks` for S3 mode only** (IAM, not RBAC): the Pod Identity role (S3 GetObject on `bundles/*` and `weights/*`) and the `aws eks create-pod-identity-association` line for the `gpubox-<id>` ServiceAccount (ruling 22). It prints no namespaced Roles, access entries or NetworkPolicy.
7. **`doctor` for EKS:** it checks that kubectl is present. It checks that the context is reachable and pinned. It checks the KubeRay CRD, with the Helm install line when it is missing, and the Kubernetes version's support window. It checks the person's own access (ruling 7's `can_i` list). It checks the private-only quota, with the YAML.
8. **S3 mode with EKS Pod Identity.**
   - It is the default when the `gpubox` stack exists in the cluster's own account and region (design 4).
   - gpubox creates the namespaced ServiceAccount `gpubox-<id>` (a new `KINDS` entry that `down` deletes). The Pod Identity association is the admin's (task 6).
   - The bundle goes as a zip `working_dir` with a root manifest, and vendored deps as a `py_modules` zip, both content-addressed under `bundles/`.
   - Weights are copied from `weights/<org>--<name>/<sha>/` by the init container's S3 branch (boto3 in the image), manifest first. Gated repos are staged from the person's machine (M2b's path).
   - The `stage-weights` phase.
   - Its real run stays blocked on the shared test cluster (design 13's fixtures question), and gets its first real run on M4c's frame.
   - **Open item for the human, before M4b starts:** with no Ray auth, any pod in the cluster can submit a Ray job to the head. Once the worker pods hold S3 read on `bundles/*` and `weights/*`, such a job can read every staged blob, gated repos staged from the person's machine included.
9. **GPU workers (Ray CUDA):**
   - the `ray-cuda` digest (ruling 2).
   - a GPU worker group with `nvidia.com/gpu: N`, and the user's `node_selector` and `tolerations` on that group only.
   - the head on CPU, with no GPU toleration.
   - sizing per ruling 4: the catalog row from an instance-type or GPU-name selector.
   - the plan names its node-pool assumption, and the docs state the CUDA 12.9 image's driver needs (the nodes' driver is the cluster's).
10. **The LLM path (ruling 3):**
    - `build_openai_app` on the pinned Ray LLM DLC.
    - an `LLMConfig` from the vLLM selection: the served name, `engine_kwargs` from `[engine_args]`, and `max_model_len` and `gpu_memory_utilization` from the existing sizer with the planned GPU's memory (refused `gpu-unknown` without it).
    - `deployment_config.autoscaling_config` with `target_ongoing_requests` set explicitly. Ray Serve LLM's default is 1e9 (`docs/research/2026-10-12-performance-and-scaling.md:162`).
    - the OpenAI contract, and an env-only smoke that checks the served model name.
    - the image's vendored capability file, from `scripts/probe_engines.py`.
    - `VLLM_PORT` moved off 8000.
11. **M4b's real runs:**
    - k3d for every CPU path: stop/start, idle, both redeploys, logs and the UI proxy.
    - the shared EKS test cluster for idle (with scale to zero and the wake measured) and for the lifecycle.
    - one GPU run on `gpu-mixed-node-pool` (spot, taint `gpu-mixed-workload`, at most 1 GPU under the namespace quota, per working-rules), for Ray CUDA and for one small LLM.
    Each is torn down and verified.

### What a real user's EKS cluster looks like (study, 2026-10-22)

A read-only study of a real team's EKS Auto Mode clusters (the human's own infrastructure, with nothing identifying copied) sets these M4b requirements:
- **KubeRay is already installed cluster-wide** (Helm chart 1.7.0, default values, watching every namespace). gpubox never installs an operator or CRDs on a cluster that has them, and doesn't rely on non-default feature gates (`upgradeStrategy: {type: NewCluster}` stays).
- **Workload nodes come from Karpenter NodePools.** There are CPU and GPU pools, on-demand and spot ("mixed") pools. Every GPU pool taints `nvidia.com/gpu:NoSchedule`, and spot pools add their own taint (e.g. `gpu-mixed-workload`). A pod picks a pool with tolerations plus `nodeSelector: karpenter.sh/nodepool=<pool>`. So M4b's GPU workers always tolerate `nvidia.com/gpu` (Exists, NoSchedule), which puts them on on-demand GPU nodes. Spot is opt-in.
- **Pools allow amd64 and arm64**, GPU pools included: the `kubernetes.io/arch: amd64` selector stays on every gpubox pod while the images are amd64-only.
- **Consolidation is aggressive** (WhenEmptyOrUnderutilized after 5 minutes): every gpubox pod carries `karpenter.sh/do-not-disrupt: "true"` (added in M4a Task 5).
- **PriorityClasses are the cluster's own** (there: three non-preempting classes for infra, services and workflows). gpubox creates none and sets none by default.
- **gpubox.toml gains three optional raw passthroughs in M4b's `[eks]` table** (no "pool" abstraction): `priority_class_name` (plan checks it exists), `node_selector` (a map) and `tolerations` (a list). gpubox merges them onto its defaults, and the linter allows them only in those fields.
- **No ResourceQuota, LimitRange, PSA or NetworkPolicy** on such clusters: nothing caps gpubox, so plan's card states the GPUs it asks for.
- **People reach in-cluster apps by `kubectl port-forward`** to ClusterIP Services, as gpubox does. The cluster also runs the AWS Load Balancer Controller and Auto Mode load balancing. Any LoadBalancer Service or Ingress would therefore become a real AWS load balancer. The no-ingress linter is load-bearing there.

## M4c tasks (the HyperPod layer)

Research section 3 option 1 and section 4 are the requirements, and product-decisions' "HyperPod on EKS" rules option 1. Every task but the last costs $0 and is unit-tested on API-shaped data (shapes from the SageMaker API reference: `DescribeCluster`, `ListClusters`, `ListClusterNodes`). Before writing Task 7's frame code, shallow-clone and read InstantStart's staging and teardown (`github.com/haozhx23/HyperPod-InstantStart`, research section 3's last line), but never run it.

1. **The read-only lookup.**
   - It runs with AWS credentials: the user's source profile, read-only calls. The operator role isn't needed.
   - From the context's EKS ARN: `sagemaker:ListClusters`, then `DescribeCluster` until `Orchestrator.Eks.ClusterArn` matches. Then `ListClusterNodes` for per-group counts and health. Then EKS `DescribeCluster` for Auto Mode's `computeConfig.nodePools` (the design's amd64-head warning, ruling 19).
   - AccessDenied, no credentials or no match give a warning, which names `sagemaker:ListClusters`, `sagemaker:DescribeCluster` and `sagemaker:ListClusterNodes`, and the deploy plans as plain EKS.
   - The plan records the HyperPod cluster ARN (hashed) beside the EKS cluster fields. The ledger pins both, checked before each write.
2. **Group sizing with the instance catalog.**
   - Candidate groups are those whose `ml.*` type is a hosting-catalog row with a GPU. Each is checked with `allowlist.fit`, using the row's per-node GPU count (and the vLLM sizer for LLMs).
   - Candidates are ranked by the new `Cluster:` rate, then by schedulable nodes (static groups) or by Karpenter's ability to scale the group (`AutoScaling` on).
   - Types outside the hosting catalog (for example `ml.t3.*`) are head candidates only: CPU, amd64.
   - When no group fits, the plan is refused, naming the groups and why.
   - The GPU worker group gets `node.kubernetes.io/instance-type: <type>`, and the group's taints as tolerations (`InstanceGroups[].KubernetesConfig.CurrentTaints`). The head lands on a CPU group whose taints it tolerates. If there is none, the plan says the cluster needs one.
3. **Node health and Kueue.**
   - Every pod template gets the required node affinity `sagemaker.amazonaws.com/node-health-status In [Schedulable]`, and the preferred `sagemaker.amazonaws.com/deep-health-check-status In [Passed]` with weight 100.
   - gpubox finds the LocalQueue `<namespace>-localqueue` by a plain read of `localqueues.kueue.x-k8s.io` with the person's own credentials. In a namespace with one, the RayService gets `kueue.x-k8s.io/queue-name`, and the priority class when the user names one.
   - Pods held by Kueue's scheduling gate are a quota wait. A workload not admitted by `pods-scheduled`'s deadline is `capacity`/`not-admitted`.
   - Whether Kueue admits the RayCluster when only the RayService carries the labels is open (research 6, item 2). The first real run answers it.
4. **The card's money lines and prices.**
   - `scripts/sagemaker_rates.py` reads the `<REGION>-Cluster:ml.<type>` usage type into the catalog's rates.
   - Static groups: "uses N GPUs of group X, billed by the cluster whether this runs or not". Karpenter: "may add up to N x ml.X at $Y/h". Under task governance, `stop` gives the team's quota back, and idle frees GPUs but not quota (research section 3).
   - On static groups, the receipt shows GPU-hours and `usd` "unknown".
5. **The linter, the Never list, status and doctor.**
   - The linter's kind allowlist already refuses `RayDashboardConnection` and `HyperpodRayEndpointAccessStrategy`. Add their names to the skill's Never list, with the Ray Endpoint Operator and `AmazonSagemakerHyperpodInferencePolicy` (too broad for an agent, research 2.5).
   - `status` adds the group and its node health.
   - `doctor` adds the cluster found, and KubeRay present, with the install line from AWS's page when it is missing. It also adds the Kubernetes version and its support cost, and the autoscaling mode. That is the checklist product-decisions line 416 names.
6. **The reaper and the teardown checklist for the frame.**
   - The reaper (`tests/reaper/reap.py`, standalone) learns the frame's types, in research 4.6's order adapted to the private frame:
     1. gpubox's own `down` for each test app, then the namespace.
     2. `DeleteCluster`, polled until not found, and `ListClusterNodes` until empty.
     3. the EKS add-ons and the Pod Identity associations.
     4. the EKS cluster.
     5. the SSM instance.
     6. the VPC endpoints.
     7. network interfaces left `available`.
     8. the frame stack (VPC, subnets, security groups, roles).
     9. the HyperPod log group.
     10. the lifecycle-script prefix.
     11. the per-session ECR repositories.
   - `--verify` fails on any of them. Every check is a read-only Describe, as the reaper does today.
7. **The real HyperPod rung.** It is required (human, 2026-10-22: "i want you to test in real eks hyperpod cluster later"). It runs at the end of the milestone, after M4a and M4b pass, and only in the SageMaker test account. Per the human's answer (ruling 20):
   - **The frame, per session, us-east-1, fully private:**
     - One VPC with two private subnets in two AZs (EKS needs two) and no public subnet. There is no internet gateway, no NAT gateway, no Elastic IP, and no public IP anywhere (`MapPublicIpOnLaunch` false). No subnet carries the `kubernetes.io/role/elb` tag.
     - A free S3 gateway endpoint, whose policy allows the gpubox bucket, the lifecycle-script prefix and ECR's layer bucket for the region.
     - Interface endpoints, in one subnet each: `ecr.api`, `ecr.dkr`, `sts`, `ec2`, `eks`, `eks-auth` (Pod Identity), `sagemaker.api`, `logs`, `ssm`, `ssmmessages` and `ec2messages`. The first spike adds any other endpoint that a node or the HyperPod agents turn out to need. A node that never goes InService names it in its logs.
     - EKS 1.35, auth mode `API`, with the endpoint private only (`endpointPublicAccess: false`), and the add-ons `vpc-cni`, `kube-proxy`, `coredns` and `eks-pod-identity-agent`.
     - Everything tagged `gpubox:app=test-<run>`, built by a small CloudFormation frame of our own, never AWS's quick-setup stack (research 4.2).
   - **Images only from ECR:** the pinned DLC digests come from AWS's DLC registry through the ECR endpoints. The devbox copies the KubeRay operator image and the HyperPod Helm chart's images (Neuron, EFA and MPI off) by digest. They go into per-session private ECR repositories in the test account. The devbox tags them, and deletes them at teardown. The chart's and the operator's values point at them. The cluster never pulls from Docker Hub, quay.io or nvcr.io.
   - **Weights only from gpubox's S3 cache:** the rung runs S3 mode (M4b Task 9), with a Pod Identity association for `gpubox-<id>` in the test namespace. It also runs the no-weights echo app in ConfigMap mode. The cluster never reaches Hugging Face.
     - The S3-mode CPU model vendors one dep, so its head runs as `gpubox-<id>` (M4b ruling 36).
     - **The head-ServiceAccount check** (M4b ruling 36), inside that head pod's autoscaler container, which holds both tokens and the CA:
       - The same SelfSubjectAccessReview for `patch pods` goes out with each token, through Python's `urllib`, and only the results are printed.
       - Positive control: the autoscaler's token gets `allowed: true`.
       - Negative: the Pod Identity token (audience `pods.eks.amazonaws.com`) gets HTTP 401.
       - Neither token leaves the pod. M4b Task 9 proved the mechanism on k3d. This run confirms EKS's API audiences.
   - **Reaching the private EKS API:**
     - A small SSM-managed instance in a private subnet, with no public IP and only `AmazonSSMManagedInstanceCore`.
     - The devbox runs `aws ssm start-session --document-name AWS-StartPortForwardingSessionToRemoteHost` to the EKS private endpoint's host on 443, bound to 127.0.0.1.
     - The test kubeconfig points at `https://127.0.0.1:<port>`, with `tls-server-name` set to the endpoint's host. The pin's server field (ruling 8) is then the loopback URL, so the rung records it per session.
     - **The rung's first spike** (research 4.4 and option 4b: unverified) is the bootstrap order. That order is: VPC and endpoints, then the instance registered with SSM, then the forward, then the EKS access entry, Helm, KubeRay and `CreateCluster`. The spike records each step's time in `docs/spikes/hp/`.
   - **The CPU rung (L2):**
     - HyperPod `Continuous` mode, with one group `cpu` of 1 x `ml.m5.xlarge` (4 vCPU, 16 GiB). It holds the head (1 CPU, 4 GiB) and the worker (2 CPU, 8 GiB), plus the system and HyperPod pods (review I17). Root disk and pods per node (one network interface) are checked in the spike against the 8.9 GB image (research 6, item 7).
     - A no-op lifecycle script in the gpubox bucket's own prefix. The node role reads only that prefix.
     - The plan finds the HyperPod cluster. The echo app and one S3-mode CPU model deploy, are invoked through the SSM-forwarded API and a port-forward, and go down. The frame is torn down and verified (Task 6's list).
     - The "nothing public" checks of research 4.6 run in every session. There is no subnet with the ELB tag. There is no load balancer in the VPC. There is no network interface with a public IP (there is no NAT, so there are none at all). No internet gateway is attached.
   - **The GPU rung (L3), only at the end:** a second group `gpu` with 1 x `ml.g5.xlarge`. The account's quota is 1, and it counts toward the shared account's GPU cap of 2-4 instances. It runs a Ray CUDA or small LLM RayService with the health affinity, and is torn down and verified.
   - **Cost lines (us-east-1):**
     - EKS: $0.10/h.
     - 11 interface endpoints x 1 AZ x about $0.01/h: about $0.11/h (about $0.22/h if they span both AZs), plus $0.01/GB processed.
     - The SSM instance: about $0.005/h. ECR storage: pennies.
     - So the frame costs about $0.22/h with no nodes.
     - `ml.m5.xlarge`: $0.23/h at the hosting rate in the catalog (`instances.json`, as of 2026-10-22). The `Cluster:` rate is read by Task 4's reader before the run.
     - A CPU session (about 2 h of frame and 1 h of `ml.m5.xlarge`) is about $0.44 + $0.23, about $0.67 in all.
     - A GPU session adds about 1 h of `ml.g5.xlarge` at $1.408/h: about $2.08 in all, plus a few cents of endpoint data for the image pulls.
     - The endpoint rate is AWS's published PrivateLink rate. The session's own Pricing API read replaces it in the evidence.
   - **Quotas:** re-check before each session, because the account is shared. Check the VPC, interface endpoint and EKS cluster counts. Read on 2026-10-22 (research 4.3): `ml.m5.xlarge` for cluster usage (`L-E9225B85`) 20, `ml.g5.xlarge` (`L-4645950E`) 1, and the total across HyperPod clusters (`L-3308CCC7`) 30.

---

## Docs each slice updates

- **M4a:**
  - `docs/verification.md`: the k3d tier and the EKS part.
  - The interfaces doc: flows, codes, the receipt, the cluster fields. `key rotate` and the `gate-key` file go.
  - The design spec: sections 3, 4, 5, 7, 9.4, 12 and 13, per Task 8.
  - Part 2 S7: its RBAC lines go.
  - `skills/gpubox-deploy/references/eks.md`.
  - The main session: `docs/progress.md`, and `docs/product-decisions.md` (rulings 1-8 and 10-25, and ruling 9 is removed).
- **M4b:** the same docs, for lifecycle, idle, S3 mode, GPU and LLM. Also `docs/spikes/m4/` for the idle and wake measurements.
- **M4c:** `docs/research/2026-10-22-hyperpod-eks.md` (section 6's answered items), `docs/spikes/hp/`, the reaper section of `docs/verification.md`, and `docs/product-decisions.md` (rulings 19-20 as built).

## Execution

Recommended: subagent-driven, with one fresh implementer and one fresh reviewer per task, then a whole-branch review before the merge.
- The tasks hand each other exact interfaces: the runner, the renderer, and the ledger kinds and fields.
- Task 1's spike can change constants the later tasks use.
- A shipped mistake here is a privacy one: an exposed Service, or a write outside the namespace. A per-task reviewer is best placed to catch it.

Real-cluster runs follow "E2E at the end": k3d at each task where named, and EKS once, at the end of the slice.

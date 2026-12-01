# M4c: the HyperPod layer on EKS, Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

Written 2026-10-25 on branch `m4c-hyperpod`, from main `719b0e4` (M4a and M4b merged). It details the M4c slice of `docs/plans/2026-10-22-m4-eks-hyperpod.md`. That slice is "M4c tasks (the HyperPod layer)", items 1 to 7, and rulings 19 to 21. That plan's rulings 1 to 25, its Global Constraints and its Review Focus still hold. M4b's rulings 26 to 39 also hold (`docs/plans/2026-10-23-m4b-eks.md`). This plan adds rulings 40 to 48. It also says where it changes the M4 outline.

**Goal:** a SageMaker HyperPod cluster orchestrates the EKS cluster of the context. On such a context, `gpubox plan`/`deploy --on eks` finds that HyperPod cluster by read-only calls. It puts the worker on the cheapest instance group that fits, sized with the instance catalog. It puts the head on a CPU group. It keeps every pod on healthy nodes. It says when the namespace is under Kueue, which gpubox doesn't submit through in this build. It says on the card what the GPUs really cost. `status` and `doctor` show the cluster, the group and its node health. Everything else is M4a and M4b unchanged: one RayService, no ingress, a port-forward on 127.0.0.1, consent, verified teardown. A per-session, fully private HyperPod EKS frame in the SageMaker test account proves the layer for real.

**Architecture (what changes, smallest first):**
- One new pure-plus-reads module, `src/gpubox/targets/eks/hyperpod.py`: the lookup (`ListClusters`, `DescribeCluster`, `ListClusterNodes`, and EKS `DescribeCluster` for Auto Mode), the group pick, the money lines and the pin. Every decision is a pure function over the API's own response dicts. Unit tests cover them on recorded API-shaped data.
- The pick feeds the existing code paths. It narrows `[eks] node_selector` to the group's `node.kubernetes.io/instance-type`. The merged `gpu_worker` and `llm_render` then size the worker exactly as they do on plain EKS. gpubox never adds a group's own taints for the person. They must already be in `[eks] tolerations` (ruling 42). Only the head's selector and the health affinity are new render inputs (`render.Placement`). gpubox renders no Kueue label (ruling 43).
- The plan gains one hashed target field, `hyperpod_arn`. The ledger header carries it. Idle and start plans carry it from the header. `hyperpod.pin` checks it again before deploy, start and idle apply.
- The real rung is a test harness. It has a CloudFormation frame of our own (`tests/integration/hyperpod/frame.yaml`) and a driver (`tests/hyperpod_frame.py`). The driver reaches the private EKS API through an SSM port-forward. It mirrors images into per-session ECR. It installs the HyperPod chart and KubeRay. It creates the HyperPod cluster with boto3. The reaper learns the HyperPod cluster and the frame stack.

**Tech stack:** as M4b (Python 3.10+, the user's own `kubectl`, KubeRay 1.6+ (1.7.0 tested), k3d, Helm, httpx, boto3 for reads), and for the real rung only: the AWS CLI's `ssm start-session` with the Session Manager plugin, `helm`, and `docker` (image mirroring), all on the devbox.

**Spec:**
- `docs/plans/2026-10-22-m4-eks-hyperpod.md`: rulings 1-25 (19, 20 and 21 are this slice's), Global Constraints, Review Focus, "M4c tasks".
- `docs/plans/2026-10-23-m4b-eks.md`: rulings 26-39 (34: GPU sizing, 36: S3 mode and the head's ServiceAccount, 37: no NetworkPolicy).
- `docs/research/2026-10-22-hyperpod-eks.md`: section 3 option 1, section 4 (4.2 frame, 4.3 quotas, 4.4 times, 4.5 ladder, 4.6 teardown, 4.7 local), section 6 (open items 2-10).
- `docs/product-decisions.md`: "HyperPod on EKS (human, 2026-10-22)", including "Where (human, 2026-10-25): M4c's HyperPod runs go to the SageMaker test account" and "The real HyperPod test (human, 2026-10-22)", "Privacy on EKS is no ingress", "EKS: no NetworkPolicy", "No model-specific code".
- `docs/specs/2026-10-11-gpubox-design.md`: section 4 (EKS plan, "M4c reads DescribeCluster's node pools for the amd64-head warning", line 131), section 7 (private only, EKS scope), section 8 (errors, line 361's M4c warnings), section 12 (the M4 row), section 13.
- `docs/specs/2026-10-11-gpubox-interfaces.md`: section 4 (phases and classes), 5.6 (the ledger header, line 337), 5.9 (EKS deadlines).
- `docs/working-rules.md` (nothing public, no account info in git, the test account, tear down and verify) and `docs/verification.md` (tiers, `.env`, the reaper, locks).

---

## The outline, as changed by this plan

Each change is small and says why. The rest of the outline stands as written.

| Outline item | Change | Why |
|---|---|---|
| 1: "no match gives a warning" | No HyperPod match plans as plain EKS **without** a warning. Denied reads and missing credentials still warn, naming the three actions. | Every plain-EKS plan would carry a warning that says nothing is wrong. |
| 2: "the head lands on a CPU group whose taints it tolerates" | The head lands on an **untainted** amd64 CPU group. gpubox selects that group by its instance type, and the head still tolerates nothing. gpubox refuses a cluster whose CPU groups are all tainted with `hyperpod-no-head-group`. | `render._gpu_problem` (render.py:709-728) pins "only the worker tolerates a taint". So a tampered plan can't put the head on a GPU node through a toleration. Custom taints on CPU groups are rare, and the refusal names the fix. |
| 2: "candidate groups are those whose type is a hosting-catalog row with a GPU" | CPU rows are also worker candidates, for a worker that needs no GPU. gpubox checks their size against the worker's 2 CPU and 8 GiB. | Run 1's CPU rung needs a CPU worker group. A HyperPod cluster with CPU groups only must still place a CPU app. |
| 2: "the group's taints as tolerations" | gpubox adds only `nvidia.com/gpu` (on a GPU worker, as on plain EKS). Every other taint of a group must already be in `[eks] tolerations`. gpubox skips a group with a taint that is not there, and the refusal names the taint and the fix. | An admin's custom taint (`team=a:NoSchedule`) exists to keep other teams off that group. To tolerate it silently spends another team's GPUs (review I5, controller ruling). |
| 3: Kueue labels, the priority class, `not-admitted` | M4c leaves these out. gpubox renders no Kueue label and has no `not-admitted` path. The plan warns `kueue-not-used` and adds the `hyperpod-quota` money line when the namespace has a LocalQueue, or when the cluster serves Kueue. There is no `[eks] workload_priority_class` key. | Kueue v0.17+ manages a RayService as a top-level job. Autoscaling works only for elastic RayServices (v0.19, a feature gate the admin sets). Elastic mode does not support NewCluster upgrades (Facts KQ1-KQ3). gpubox pins the autoscaler and NewCluster, so Kueue would never admit a labelled RayService as built (review C1, controller ruling, option (b)). |
| 5: doctor's "install line from AWS's page" | doctor keeps gpubox's pinned line (`preflight.KUBERAY_INSTALL`, KubeRay 1.7.0 in `kuberay-system`), and its fix also cites AWS's page. | AWS's page installs the latest chart, unpinned, into the current namespace (read 2026-10-25, Facts H8). gpubox is tested on 1.7.0. HyperPod runs upstream KubeRay unchanged. |
| 6: the reaper's 11 steps | They become three reaper kinds in this order. First the HyperPod cluster. Then the frame stack: its delete takes the EKS cluster, its add-ons, access entries, the SSM instance, the endpoints, the VPC, its security group and roles. A pre-step before that delete removes the cluster's Pod Identity associations and the VPC's `available` network interfaces. Then the existing kinds: the HyperPod log group, the per-session ECR repositories, the `spike/<run>/` prefix with the lifecycle script, the tagged IAM roles. | CloudFormation already deletes the frame in dependency order. The reaper needs one new kind, one pre-step and per-kind deadlines, not eleven new kinds. `--verify` still fails on any of them (ruling 47). |
| 7: frame shape | The driver makes the calls for the add-ons, the HyperPod chart, KubeRay and `CreateCluster` after the stack. The lifecycle script lives in the frame stack's own bucket `sagemaker-gpubox-test-hp-<run>`. HyperPod takes a `SourceS3Uri` only under `s3://sagemaker-*` (run 1 try 2). CPU and GPU rungs share one frame and one cluster (human, 2026-10-26). The driver adds the GPU group to the live cluster after the CPU rung. | EKS add-ons like `coredns` don't go ACTIVE without nodes, which can stall a stack. `spike/` already has the reaper's prefix kind and the 2-day expiry backstop. The GPU group comes only after the CPU rung passed on that cluster. |
| 3: "Whether Kueue admits the RayCluster ... the first real run answers it" | M4c does not test this. gpubox renders no labels, and the frame has no task governance. | It follows from the row above. To submit through Kueue is a future option (below). |

**A future option, not in M4c (controller ruling on review C1):** submit through Kueue. gpubox would render the queue label and a WorkloadPriorityClass key with Kueue's elastic annotation `kueue.x-k8s.io/elastic-job: "true"`. It would refuse or warn when the cluster's Kueue can't admit an autoscaled RayService (older than v0.19, or without `ElasticJobsViaWorkloadSlices`). A cluster change would then need something other than NewCluster under elastic mode. This option needs its own $0 k3d spike with the Kueue version HyperPod task governance ships. A real run with task governance comes after that spike.

---


## Human answers (2026-10-25, binding; they override any text below that disagrees)

- **Q1, task governance in the frame:** "Yes, install task governance in the frame." Task 7's frame installs HyperPod task governance (AWS's EKS add-on, with a compute allocation for `gpubox-test`), about $0.05 a session. gpubox still renders no Kueue label (ruling 43, option (b)). The run records what the admin's Kueue does with an unlabelled gpubox RayService (admitted, ignored, or held). It checks that the plan warns `kueue-not-used` with the `hyperpod-quota` line. It writes the answer to research section 6 item 2 into `docs/spikes/hp/`. If Kueue holds an unlabelled RayService, the run stops. The main session then takes it to the human before any change to ruling 43.
- **Q1's namespace (human, 2026-10-25: "i think it is ok to just use gpubox-test namespace for test. in production, we will ask and record the namespace to deploy"):** the real run deploys only in `gpubox-test`, also in the frame. Task governance stays installed. The plan there must therefore warn `kueue-not-used` with the `hyperpod-quota` line (Kueue served, no queue). The run records what Kueue does with the unlabelled RayService. The team namespace that task governance makes (`hyperpod-ns-<team>`) gets no deploy. The "queue found" case stays unit-tested. This supersedes any line below that expects no `kueue-not-used` warning in the frame. In production the agent asks the person which namespace to deploy to and records it (`gpubox init --on eks -n <namespace>` writes `[eks] namespace`). The skill says so.
- **Q2, a Karpenter group:** "Yes, test a Karpenter group in a later session." A third session, after runs 1 and 2, adds an autoscaled (Karpenter) instance group. It checks the Karpenter card line and the pick on a cluster at 0 nodes. Its cost isn't approved yet. The main session asks for it, with its cap, before that session.
- **Q3, the run costs:** "Approve both runs at those caps." Run 1 (CPU) has a cap of $3.20 a try, at most 3 tries. Run 2 (GPU) has a cap of $5.69, one try. Both caps include the reaper's teardown time. A run projected above its cap stops and comes back to the human.
- **Q4, no NAT:** "Yes, stop and ask me; never add NAT." If the private frame needs a path no VPC endpoint or ECR mirror gives, the run stops. It deletes the frame and verifies the deletion. The main session then takes it to the human. No NAT gateway, internet gateway or public IP, ever.

- **One cluster per test run (human, 2026-10-26: "when we test eks, we should have only 1 cluster for the entire test run. also we should deploy it in private vpc, no public subnets"):** the driver creates the frame once per test run, with group `cpu` only. The frame is already private: no public subnet, IGW, NAT or public IP. `make test-hyperpod` runs the CPU rung on it. `make test-hyperpod-gpu` runs the CPU rung first. `Frame.add_gpu()` then adds group `gpu` (1 x `ml.g5.xlarge`) to the same cluster with `UpdateCluster`, and the GPU rung runs. Teardown deletes the one cluster. This supersedes any line below that says run 2 builds a fresh frame.

## Rulings (40-48)

Numbers continue M4b's. Each is a main-session ruling the human may reverse. The main session records them in `docs/product-decisions.md` under "HyperPod on EKS".

40. **The lookup** (outline 1, ruling 19).
    - It runs only for a context whose cluster entry name is an EKS ARN (`kube.region_of` is not None). A k3d or other context makes no AWS call.
    - It uses the person's own session, read-only, in the ARN's region (`sm_aws.source_session(ctx.profile or ctx.user.aws.profile, region)`, as `target.ship_reads` does). It calls `sagemaker:ListClusters` for every page. It then calls `DescribeCluster` on each summary until `Orchestrator.Eks.ClusterArn` equals the context's ARN. It then calls `ListClusterNodes` for every page of that cluster. No match: EKS `DescribeCluster` for `computeConfig`, for the Auto Mode note (Facts H6).
    - Every client of the lookup uses `sm_aws.QUICK_READ` (short timeouts, one retry, as `doctor.eks_support` does). The clients of `health` and `doctor` do the same (Task 5). A machine that can't reach the SageMaker API then doesn't stall every plain-EKS plan, approval re-render, `status` or `doctor` for minutes. Only `pin` uses `CONFIG` and fails closed, because it sits before a write (review I6).
    - Any failure of the SageMaker reads gives the warning `hyperpod-unread`. Those failures are no credentials, AccessDenied, throttling, no network, or a credential process that can't start. A credential process that can't start raises an `OSError` from botocore, which `sm_aws.unstartable_process` classifies as the other read paths do. The warning names `sagemaker:ListClusters`, `sagemaker:DescribeCluster` and `sagemaker:ListClusterNodes` and the cause. The plan goes on as plain EKS. The EKS read is optional. If it fails, there is no note.
    - A match whose `ClusterStatus` is not `InService`, `Updating` or `SystemUpdating` is refused `hyperpod-not-in-service` ("retry once it is InService").
    - `DescribeCluster` runs on every HyperPod cluster in the account and region until one matches, other people's included. That is read-only, so it is allowed. gpubox keeps, prints and records nothing from a cluster that doesn't match (review M18).
    - Cost if wrong: a HyperPod user without the read rights gets plain-EKS behaviour plus the warning (ruling 19's own cost).

41. **The pin** (outline 1).
    - `hyperpod_arn` joins `plan.TARGET_FIELDS` (hashed), `consent.TARGET_FIELDS`, the plan doc schema (events.py:415) and the EKS ledger header. It is absent on plain EKS, so every existing plan hashes as before: `plan_hash` hashes only the keys present (plan.py:146-147). In the ledger header it is an extra field, and `HEADER_TARGET_FIELDS["eks"]` stays the five required ones.
    - `preflight.ledger_identity` refuses `identity-mismatch` when both the header and the plan have a `hyperpod_arn` and they differ. That check goes before the function's early return when the five fields match (preflight.py:209). Otherwise it would never run (review M8). One `hyperpod_arn` that appears or goes is allowed, because the EKS pin already proves it is the same cluster.
    - Idle and start plans build their target fields with `target.mode_fields(h, last)` (target.py:280-285, used at 684 and 798), which copies only the five header fields. It also copies `h["hyperpod_arn"]` when the header has one, so those plans hash it and the pin sees it (review I3).
    - `hyperpod.pin(plan)` runs `DescribeCluster` on the plan's ARN and refuses `identity-mismatch` when it is gone, orchestrates another EKS cluster, or is not live. It runs in `EksTarget.apply` (target.py:901-913) for `deploy`, `start` and `idle` only, right after `_approved` returns and before the command's first write. It does **not** run in `_approved`, which also serves `stop` and `down` (target.py:909, 917, review I2). A deploy also runs it in `apply.apply_objects` before each further write (apply.py:573). `lifecycle.idle` applies with `kube.apply` directly (lifecycle.py:38), so the call in `EksTarget.apply` covers its one write.
    - `down`, `stop`, `status`, `invoke` and `logs` don't run it. Deleting what gpubox created on the pinned EKS cluster is safe whatever HyperPod did. `down` must also work after someone deletes a HyperPod cluster. Task 6's order deletes HyperPod after `gpubox down`, but a user may not.

42. **Group sizing** (outline 2, rulings 4 and 34).
    - A group's types are its `InstanceType`. For a flexible group they are `InstanceRequirements.CurrentInstanceTypes` (Facts H2). Candidates are instance types, because pods select `node.kubernetes.io/instance-type`, which HyperPod sets to the `ml.` name (Facts H4). Groups that share a type form one pool, and their running nodes count together. The count is per group and type, from `ListClusterNodes`' own `InstanceType`, so a flexible group's g5 nodes never count toward its g6 pool (review M10).
    - **Taints (stricter default, controller ruling on review I5):** gpubox tolerates only `nvidia.com/gpu`, on a GPU worker, as it does on plain EKS (`render.GPU_TOLERATION`). A pool whose groups carry any other `KubernetesConfig.CurrentTaints` entry is a candidate only when `[eks] tolerations` already tolerates every one of them. Kubernetes' own rule applies: same key, effect empty or equal, `Exists` or an equal value. Otherwise the pick skips the pool with the reason "tainted <key>=<value>:<effect>: add it to [eks] tolerations if your team may use this group". The pick adds nothing to `[eks] tolerations`.
    - Worker candidates are hosting-catalog rows (`allowlist.load()`), amd64. They are GPU rows when the worker needs a GPU and CPU rows otherwise. The worker needs a GPU when the selection's accelerator is GPU, `gpus` is set, the engine is vLLM, or `[eks] node_selector`'s own instance type names a GPU row. `gpu_worker` itself reads it that way (review M9).
    - Each must be usable: autoscaling is on (`AutoScaling.Mode == "Enable"`, `AutoScalerType == "Karpenter"`, `Status == "InService"`), or at least one of its nodes is `Running` in `ListClusterNodes`.
    - Each must fit. GPU: the same `target.gpu_worker` (Ray) or `target.llm_render` (vLLM sizer) that plain EKS runs, on that type. Its first refusal's cause is the reason. CPU: the row's vCPUs and memory at `allowlist.CPU_USABLE` hold the worker's `render.WORKER_CPU` and `WORKER_MEMORY_GIB` (2 CPU, 8 GiB), as the head check below does. `gpu_worker` makes no size check on a CPU row. So the pick refuses `ml.c5.xlarge` and `ml.c6i.xlarge` (4 vCPU, 8 GiB, so 6 GiB usable) with "too small for the worker" (review I4).
    - The pick ranks them by the HyperPod rate (`allowlist.cluster_rate`, Task 4, unknown last), then by running nodes, most first. The best wins. Running counts are live, so an approval's re-render can pick another type and refuse `plan-changed`. That fails closed, and Review Focus names it.
    - `[eks] node_selector`'s own `node.kubernetes.io/instance-type`, when set, narrows the candidates to that type (with or without `ml.`). If no group has it, gpubox refuses the plan `hyperpod-no-group`.
    - No candidate: refused `hyperpod-no-group`, naming each type and why the pick skipped it.
    - Head candidates are amd64 CPU types with no taint. Their hardware must hold the head's 1.5 CPU and 4.5 GiB at `allowlist.CPU_USABLE`. That hardware is the hosting row, else the training row (`ml.t3.*` is a training row only). They must also be usable as above. The pick ranks them by the HyperPod rate. None: refused `hyperpod-no-head-group` ("the cluster needs an untainted amd64 CPU group, ml.t3.large or larger, for the Ray head").
    - `hardware.row_for` accepts an instance-type label already prefixed `ml.` (today it searches for `ml.ml.g5.xlarge`, hardware.py:24-25).
    - Cost if wrong: two groups of one type that an admin meant for different teams look like one pool. A custom taint still keeps gpubox off a group unless the person tolerates it.

43. **Health affinity, and Kueue only as a warning** (outline 3, controller ruling on review C1, option (b)).
    - On HyperPod both pod templates get `render.HEALTH_AFFINITY`: required `sagemaker.amazonaws.com/node-health-status In [Schedulable]`, preferred `sagemaker.amazonaws.com/deep-health-check-status In [Passed]` at weight 100 (Facts H4, H9). The linter allows `spec.affinity` only absent or exactly that.
    - gpubox renders no Kueue label, adds no config key for Kueue, and has no `not-admitted` path.
    - On HyperPod, plan makes one namespaced read with the person's credentials: `kube.get("localqueues.kueue.x-k8s.io", "<namespace>-localqueue")`, which uses the served preferred version (review M12).
      - "doesn't have a resource type" (the cause of the `kubectl-failed` error): the cluster doesn't serve Kueue, so no warning.
      - Found: the warning `kueue-not-used` ("this namespace has Kueue's LocalQueue <q>; gpubox doesn't submit through Kueue in this build, so the RayService runs outside your team's queue and quota accounting; if your admin's Kueue manages workloads without a queue name, it may hold the pods: the deploy then fails unschedulable"), plus Task 4's `hyperpod-quota` money line.
      - NotFound while the CRD is served (the cluster runs Kueue, this namespace has no queue): the same warning without the queue's name.
      - Forbidden: the warning `queue-unread`, with the same words.
    - Why not labels: Facts KQ1-KQ3. Kueue v0.17+ suspends the RayService itself. Autoscaled RayServices need Kueue v0.19's elastic mode behind an admin feature gate. Elastic mode doesn't support NewCluster. gpubox pins `enableInTreeAutoscaling: true` (render.py:825) and `NewCluster` (render.py:822), so a labelled gpubox RayService would wait unadmitted. KubeRay's label copy (Facts K6) is true, but current Kueue doesn't read it.
    - Cost if wrong: a team whose quota matters must ask its admin. The RayService still runs and bills, and the card says so.

44. **Money lines, rates and the receipt** (outline 4).
    - `scripts/sagemaker_rates.py` reads the `<REGION>-Cluster:ml.<type>` usage type (Facts H7) into `rates[<region>]["cluster"]`. It does this for every type botocore's `ClusterInstanceType` enum lists. `allowlist.cluster_rate(type, region)` returns `{"usd", "source", "as_of"}` or None.
    - Card lines (warnings, in this order):
      - Static (no Karpenter): `hyperpod-static`: "uses <N> GPUs (or: CPU) of the cluster's <type> nodes (<running> running), billed by the HyperPod cluster whether this runs or not; the head runs on its <head type> nodes".
      - Karpenter: `hyperpod-karpenter`: "may add up to 1 x <type> at $<usd>/h (HyperPod's <region> rate, <as_of>) while the worker runs; idle scales the worker to zero and Karpenter removes the worker's node". When the head pool has no running node, the line adds ", and 1 x <head type> for the head at $<usd>/h (HyperPod's <region> rate, <as_of>), billed until gpubox stop or down" after "while the worker runs" (controller ruling, Task 4 review I1: the head's node is the one Karpenter cost that bills until stop or down, so the card prices it). Rates show as money, with at least two decimals ($1.00/h, $1.408/h). On the card `hyperpod-quota` follows the `kueue-not-used` (or `queue-unread`) warning it explains.
      - When ruling 43's read finds a LocalQueue or a served Kueue: `hyperpod-quota`: "under task governance, a RayCluster your admin's Kueue admits holds your team's quota for its declared size while it exists, idle or not: gpubox stop gives it back, idle doesn't; gpubox doesn't submit through the queue in this build" (research section 3).
    - `price_per_hour` stays "unknown", as on plain EKS: the cost is on the card line.
    - The receipt (`teardown.receipt`) adds `gpu_hours` on a HyperPod deployment whose worker asked GPUs. The value is the window's hours x its GPUs, rounded to 0.01. The receipt describes it as an upper bound, because workers scale to zero. `usd` stays "unknown".

45. **doctor's KubeRay fix keeps gpubox's pinned line** (outline 5, table above).

46. **The frame** (outline 7, ruling 20).
    - **Names (review M4):** the stack, the EKS cluster and the HyperPod cluster are all `gpubox-test-hp-<run>`, so the HyperPod log group is `/aws/sagemaker/Clusters/gpubox-test-hp-<run>/<id>`. The roles are `gpubox-test-hp-<run>-node`, `gpubox-test-hp-<run>-eks` and `gpubox-test-hp-<run>-ssm`.
    - One CloudFormation stack per session, tagged `gpubox:app=test-<run>` (stack tags propagate to the resources), with:
      - one VPC (DNS support and hostnames on), two private subnets in two AZs, `MapPublicIpOnLaunch: false`, and no internet gateway, NAT, Elastic IP or ELB-tagged subnet.
      - one security group `FrameSg` whose only ingress is from itself. The EKS cluster, the HyperPod nodes, the SSM instance and every interface endpoint use it (review M5).
      - the S3 gateway endpoint, whose policy allows the gpubox bucket's `bundles/eks/*` objects and `ListBucket` on that prefix, the lifecycle bucket `sagemaker-gpubox-test-hp-<run>` (`GetObject`, `ListBucket`), and `arn:aws:s3:::prod-us-east-1-starport-layer-bucket/*` (ECR's layer bucket).
      - 11 interface endpoints in subnet A only, private DNS on: `ecr.api`, `ecr.dkr`, `sts`, `ec2`, `eks`, `eks-auth`, `sagemaker.api`, `logs`, `ssm`, `ssmmessages`, `ec2messages`.
      - the SSM instance: `t3.nano`, AL2023 by its SSM parameter, no public IP, `MetadataOptions.HttpTokens: required`, in subnet A, with the role `gpubox-test-hp-<run>-ssm` and its instance profile holding only `AmazonSSMManagedInstanceCore`.
      - the EKS cluster: 1.35, auth mode `API`, `BootstrapClusterCreatorAdminPermissions: true`, `EndpointPublicAccess: false`, `EndpointPrivateAccess: true`, both subnets, `FrameSg`, control-plane logging off, with the cluster role `gpubox-test-hp-<run>-eks` (trusted by `eks.amazonaws.com`, `AmazonEKSClusterPolicy`).
      - the HyperPod node role `gpubox-test-hp-<run>-node` (review I1), trusted by `sagemaker.amazonaws.com`, holding:
        - AWS's managed `AmazonSageMakerClusterInstanceRolePolicy`.
        - AWS's inline policy for HyperPod on EKS, verbatim from "IAM role for SageMaker HyperPod > Using Amazon EKS" ([sagemaker-hyperpod-prerequisites-iam](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites-iam.html), read 2026-10-25), shown below. Its `eks-auth:AssumeRoleForPodIdentity` is "required if you plan to use EKS Pod identity", which S3 mode does.
        - `s3:GetObject` and `s3:ListBucket` on the lifecycle bucket `sagemaker-gpubox-test-hp-<run>` only.

        ```json
        {
          "Version":"2012-10-17",
          "Statement": [
            {
              "Effect": "Allow",
              "Action": [
                "ec2:AssignPrivateIpAddresses",
                "ec2:AttachNetworkInterface",
                "ec2:CreateNetworkInterface",
                "ec2:CreateNetworkInterfacePermission",
                "ec2:DeleteNetworkInterface",
                "ec2:DeleteNetworkInterfacePermission",
                "ec2:DescribeInstances",
                "ec2:DescribeInstanceTypes",
                "ec2:DescribeNetworkInterfaces",
                "ec2:DescribeTags",
                "ec2:DescribeVpcs",
                "ec2:DescribeDhcpOptions",
                "ec2:DescribeSubnets",
                "ec2:DescribeSecurityGroups",
                "ec2:DetachNetworkInterface",
                "ec2:ModifyNetworkInterfaceAttribute",
                "ec2:UnassignPrivateIpAddresses",
                "ecr:BatchCheckLayerAvailability",
                "ecr:BatchGetImage",
                "ecr:GetAuthorizationToken",
                "ecr:GetDownloadUrlForLayer",
                "eks-auth:AssumeRoleForPodIdentity"
              ],
              "Resource": "*"
            },
            {
              "Effect": "Allow",
              "Action": [
                "ec2:CreateTags"
              ],
              "Resource": [
                "arn:aws:ec2:*:*:network-interface/*"
              ]
            }
          ]
        }
        ```
    - After the stack the driver makes the calls the stack can't wait on. They are the EKS add-ons (`vpc-cni`, `kube-proxy`, `coredns`, `eks-pod-identity-agent`, created but not waited on), the image mirror, the HyperPod Helm chart (Neuron, EFA and MPI off, images from ECR), KubeRay 1.7.0 (image from ECR), and `CreateCluster` (`Continuous`, `NodeRecovery: Automatic`, no deep health checks, `VpcConfig` subnet A and `FrameSg`, tags).
    - Images: the pinned DLC digests come from AWS's DLC registry through `ecr.dkr` and the S3 gateway. The driver copies by digest, from the devbox, every other image that the KubeRay chart and the HyperPod chart render outside an `*.dkr.ecr.*.amazonaws.com` registry. The copies go into `gpubox-test-<run>-<name>` repositories in the test account, tagged `gpubox:app=test-<run>`. The cluster never pulls from Docker Hub, quay.io or nvcr.io.
    - The lifecycle script is a no-op `on_create.sh` at `s3://sagemaker-gpubox-test-hp-<run>/hp/`. The frame stack makes that bucket (block public access on, SSE-S3, `DenyInsecureTransport`, no versioning, tagged `gpubox:app=test-<run>`). **The prefix rule (run 1 try 2, 2026-10-26):** `CreateCluster` refused the gpubox harness bucket with a ValidationException ("is not owned by your account. Cross-account S3 buckets are not allowed for lifecycle scripts"). `HeadBucket` with `ExpectedBucketOwner` showed that the bucket is ours. The API reference for `ClusterLifeCycleConfig.SourceS3Uri` says the path must start with `s3://sagemaker-`. So the name, not the owner, was the cause. `Frame.down` empties the bucket by its exact name before the stack's delete. The reaper's `frame-bucket` kind takes `sagemaker-gpubox-test-hp-<run>` only when its name and tag agree. It finds it by exact name with `--run`, and every `sagemaker-gpubox-test-hp-*` for the sweep. It empties and deletes it before the stack. The S3-mode bundles stay in the harness bucket.
    - The driver makes the Pod Identity role for the S3-mode app. It runs `gpubox bootstrap print --eks --json`'s three commands as printed, which proves the print. It then runs `aws iam tag-role` with `gpubox:app=test-<run>`. The role's name is the product's (`render.eks_role`), `gpubox-eks-hp-<run>-s3`. The S3-mode app's deployment ID is `hp-<run>-s3`, tagged `gpubox:app=test-<run>` like every test app. The ID doesn't start `test-`, because the role name that it would make shares its first characters with a `.env` value. `tests/unit/test_no_account_info.py` refuses that value in tracked files. If the session dies between `create-role` and `tag-role`, the role is untagged and the reaper can't see it. So `Frame.down` always deletes that exact name (its inline policy first) whatever its tags. verification.md says so (review M6).
    - Everything reaches AWS only through the endpoints. The devbox reaches the EKS API only through `aws ssm start-session --document-name AWS-StartPortForwardingSessionToRemoteHost` on 127.0.0.1.
    - **Policies left as AWS's examples have them (Task 7 security review, M2 and M3):** the 11 interface endpoints keep their default (full-access) endpoint policy. The three trust policies (node, EKS, SSM roles) carry no `aws:SourceAccount` condition. Only `FrameSg` reaches the endpoints and there is no route out, so scoping them would be defense in depth only. The S3 gateway's `ListBucket` is limited to `bundles/eks/*` and `spike/<run>/hp/*` (M1).

47. **The reaper** (outline 6).
    - New kind `hyperpod-cluster`: a `arn:aws:sagemaker:...:cluster/<id>` tagged `gpubox:app=test-*`, found by the tagging API. Its delete call is `DeleteCluster`. It is gone when `DescribeCluster` says `ResourceNotFound`. It runs first.
    - The existing `stack` kind, for a stack named `gpubox-test-hp-*`, runs a pre-step before each `DeleteStack`: delete the Pod Identity associations of the stack's EKS cluster, then the network interfaces in the stack's VPC whose status is `available`. The reaper deletes a `DELETE_FAILED` stack again on the next poll.
    - Per-kind deadlines: `hyperpod-cluster` 30 min, a `gpubox-test-hp-*` stack 45 min, everything else `DEADLINE_S` (15 min).
    - The name sweep adds the HyperPod log groups `/aws/sagemaker/Clusters/gpubox-test-hp-<run>/<id>`, matched by the cluster name segment (ruling 46's name). It also adds IAM roles that start `gpubox-eks-hp-`. They still need a test tag, as `gpubox-test-` roles do.
    - `--verify` fails on any of them, as on every kind today (reap.py:880-904).

48. **One cluster per session, caps and locks** (ruling 20, research 4.5, human, 2026-10-26).
    - Run 1 (`make test-hyperpod`): the bootstrap spike and the CPU rung L2 on 1 x `ml.m5.xlarge`. The driver creates the cluster with group `cpu` only. Run 2 (`make test-hyperpod-gpu`) comes only after run 1 passed and the human approved its cost. One session runs both modules on one cluster, the CPU rung first. `Frame.add_gpu()` then adds group `gpu` (1 x `ml.g5.xlarge`), and the GPU rung L3 runs.
    - Each session holds `.integration/locks/hyperpod.lock` exclusive and `stack-users.lock` shared (S3 mode uses the kept `gpubox` stack and bucket, so no sweep may run under it). The GPU rung's `gpu_frame` fixture takes `gpu.lock` exclusive before `add_gpu()`. It holds the lock until the cluster is gone, because the `ml.g5.xlarge` counts toward the shared account's 2-4 GPU instance cap.
    - Each session's driver has a wall-clock limit (`HP_SESSION_S`, 4 h). At the limit, or on any failure, it goes directly to teardown. The driver deletes the GPU group with `UpdateCluster`'s `InstanceGroupsToDelete`, at most `HP_GPU_S` (2 h) after `add_gpu()`'s `UpdateCluster` returns.
    - **The caps include teardown (review M1).** After the limit, the frame bills through the reaper's deadlines. That is up to 30 min for the HyperPod cluster (its nodes bill until it is gone) plus 45 min for the stack, 1.25 h of frame in all. Both limits live in the driver process. A detached watchdog in its own session reaps the run 30 min past the 4 h limit if the driver is gone (`tests/hyperpod_frame.py` `WATCHDOG_S`, its PID and start time in the session directory's `watchdog.json`). The reaper `down()` starts runs in its own session, so a Ctrl-C can't kill it mid-delete (Task 7 security review I3). A lost devbox still ends both, so the rule below stands. `HP_GPU_S` starts when `add_gpu()`'s `UpdateCluster` returns, so the g5's launch counts (review I2). **On any abnormal exit** (the driver killed, the terminal closed, a pytest crash, a lost devbox session), the main session's first action, before anything else, is `python -m tests.reaper.reap --run <run> --apply`, then `--verify`.
    - **Room on run 1's one node (review I7).** The head (1.5 CPU, 4.5 GiB) and the worker (2 CPU, 8 GiB) ask 3.5 CPU and 12.5 GiB. An `ml.m5.xlarge` has about 3.92 CPU allocatable before the system and HyperPod pods. So right after the node is Ready, the driver makes a $0 check. It reads the node's allocatable CPU, memory and pods, minus every request already on it (`kubectl get node` and `kubectl get pods --all-namespaces --field-selector spec.nodeName=<node>`). It compares that with the head plus the worker. If they don't fit, the fallback, decided now, is `UpdateCluster` raising group `cpu` to 2 x `ml.m5.xlarge`, which the HyperPod quota (20) allows. Ruling 42's pick then sees two Running nodes of one type, and the scheduler spreads the head and the worker. A larger type would mean recreating the group. The fallback's node-hours are in run 1's cap. Nothing deploys before the check passes.
    - The main session retries a failed session at most twice more (three frames). It then takes the failure to the human.

---

## Facts this plan relies on (read 2026-10-25)

- **SageMaker HyperPod API reference** (read through the AWS documentation tool, 2026-10-25):
  - H1. `ListClusters` returns `ClusterSummaries[]` of `ClusterArn`, `ClusterName`, `ClusterStatus`, `CreationTime`, `ImageVersionStatus`, `TrainingPlanArns`, and `NextToken`. `MaxResults` is 1-100. It has no orchestrator field, so the match needs `DescribeCluster` ([API_ListClusters](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ListClusters.html)).
  - H2. `DescribeCluster` returns `ClusterArn`, `ClusterName`, `ClusterStatus` (`Creating | Deleting | Failed | InService | RollingBack | SystemUpdating | Updating`), `Orchestrator.Eks.ClusterArn`, `NodeProvisioningMode` (`Continuous`), `NodeRecovery`, `AutoScaling {Mode: Enable|Disable, Status: InService|Failed|Creating|Deleting, AutoScalerType: Karpenter, FailureMessage}`, `VpcConfig`. It also returns `InstanceGroups[]` with `InstanceGroupName`, `InstanceType`, `CurrentCount`, `TargetCount`, `MinCount`, `Status` (`InService | Creating | Updating | Failed | Degraded | SystemUpdating | Deleting`), `InstanceRequirements {CurrentInstanceTypes, DesiredInstanceTypes}` (flexible groups), `InstanceTypeDetails[] {CurrentCount, InstanceType, ThreadsPerCore}`, `KubernetesConfig {CurrentLabels, CurrentTaints[] {Effect: NoSchedule|PreferNoSchedule|NoExecute, Key, Value?}, DesiredLabels, DesiredTaints}`, `LifeCycleConfig`, `OnStartDeepHealthChecks`. Error `ResourceNotFound` (HTTP 400) ([API_DescribeCluster](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeCluster.html), [API_ClusterInstanceGroupDetails](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ClusterInstanceGroupDetails.html), [API_ClusterAutoScalingConfigOutput](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ClusterAutoScalingConfigOutput.html), [API_ClusterKubernetesTaint](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ClusterKubernetesTaint.html)).
  - H3. `ListClusterNodes` takes `ClusterName` (name or ARN), `InstanceGroupNameContains`, `IncludeNodeLogicalIds` and `NextToken`. It returns `ClusterNodeSummaries[]` of `InstanceGroupName`, `InstanceId`, `InstanceStatus {Status: Running | Failure | Pending | ShuttingDown | SystemUpdating | DeepHealthCheckInProgress | NotFound, Message}`, `InstanceType`, `LaunchTime`, `PrivateDnsHostname`, and more ([API_ListClusterNodes](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ListClusterNodes.html), [API_ClusterInstanceStatusDetails](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ClusterInstanceStatusDetails.html)). Every instance-type enum includes `ml.m5.xlarge`, `ml.g5.xlarge` and `ml.t3.*`.
  - H4. Node labels: `sagemaker.amazonaws.com/node-health-status` is `Schedulable`, `Unschedulable`, `UnschedulablePendingReplacement` or `UnschedulablePendingReboot`. `sagemaker.amazonaws.com/deep-health-check-status` is `InProgress`, `Passed` or `Failed`. Under a deep health check HyperPod taints the node and removes the taint when it passes ([node labels](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-resiliency-node-labels.html)). HyperPod nodes carry `node.kubernetes.io/instance-type` with the `ml.` name (`values: ["ml.g6.xlarge"]` in AWS's HyperPod NodePool sample, [autoscaling blog](https://aws.amazon.com/blogs/machine-learning/introducing-auto-scaling-on-amazon-sagemaker-hyperpod/)).
  - H5. A group can have 0 machines. With continuous provisioning and managed Karpenter, groups grow from 0 when pods wait (research 2.1).
  - H6. EKS `DescribeCluster` returns `cluster.computeConfig {enabled, nodePools[], nodeRoleArn}` for Auto Mode. `nodePools` holds the built-in pools in use (`general-purpose`, `system`) ([API_DescribeCluster](https://docs.aws.amazon.com/eks/latest/APIReference/API_DescribeCluster.html), [API_ComputeConfigResponse](https://docs.aws.amazon.com/eks/latest/APIReference/API_ComputeConfigResponse.html)).
  - H7. The HyperPod price list usage type is `<REGION>-Cluster:ml.<type>`. There is no separate HyperPod fee. Idle nodes bill. A group at 0 costs nothing (research 2.7). us-east-1, 2026-10-22: `ml.g5.xlarge` $1.408/h. `ml.m5.xlarge` hosting is $0.23/h (`instances.json`), and Task 4 reads its `Cluster:` rate.
  - H8. AWS's KubeRay page: `helm repo add kuberay https://ray-project.github.io/kuberay-helm/`, `helm install kuberay-operator kuberay/kuberay-operator` (no version, no namespace). "HyperPod uses the open source operator without any changes" ([install KubeRay](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-install-kuberay.html)).
  - H9. The HyperPod CLI's own affinity: required `node-health-status In [Schedulable]`, preferred `deep-health-check-status In [Passed]` weight 100. The same constants give the Kueue labels `kueue.x-k8s.io/queue-name` and `kueue.x-k8s.io/priority-class`, and LocalQueues named `<namespace>-localqueue` (`oss-study/sagemaker-hyperpod-cli/src/sagemaker/hyperpod/cli/constants/command_constants.py:19-23, 29-30, 42-43`, v3.12.0).
- **KubeRay** (a read-only clone, tag `v1.7.1`, `git show v1.7.1:<path>`):
  - K6. `constructRayClusterForRayService` copies the RayService's labels onto the RayCluster and adds `ray.io/originated-from-cr-name` and `-crd` (`ray-operator/controllers/ray/rayservice_controller.go:1506-1509`). After creation, the RayCluster's `spec.suspend` "is delegated to Kueue" and `rayClusterSpecForHashing` drops `Suspend` (`rayservice_controller.go:1456-1464, 1494-1500`). This is true, but current Kueue doesn't act through it (KQ1).
- **Kueue** (kueue.sigs.k8s.io, read by the plan review on 2026-10-25, the reason for ruling 43):
  - KQ1. From Kueue v0.17 a RayService is a top-level job: "Kueue controls the spec.rayClusterConfig.suspend field of the RayService" ([run RayServices](https://kueue.sigs.k8s.io/docs/tasks/run/rayservices/)).
  - KQ2. "Autoscaling is only supported for elastic RayService objects" (from v0.19.0). That needs the `ElasticJobsViaWorkloadSlices` feature gate, which the cluster admin sets, and the annotation `kueue.x-k8s.io/elastic-job: "true"`. The RayCluster integration says the same.
  - KQ3. "Upgrade strategies that provision a secondary surge cluster (`spec.upgradeStrategy.type: NewCluster` ...) are not currently supported when workload slicing is enabled because pending cluster pods will remain gated."
  - KQ4. HyperPod task governance admits Ray workloads with Kueue's `waitForPodsReady` gang scheduling, and only in namespaces with a compute allocation ("Setting up task governance for Ray", AWS). Kueue's current API is `kueue.x-k8s.io/v1beta2`. Kueue deprecated v1beta1.
- **AWS IAM for HyperPod on EKS** (I1 in ruling 46): `AmazonSageMakerClusterInstanceRolePolicy` plus AWS's inline policy (the vpc-cni network-interface actions, `ec2:CreateTags` on network interfaces, the ECR pull actions, `eks-auth:AssumeRoleForPodIdentity`) ([sagemaker-hyperpod-prerequisites-iam](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites-iam.html), "IAM role for SageMaker HyperPod > Using Amazon EKS", read 2026-10-25).
- **The merged code** (main `719b0e4`), every name this plan touches:
  - `targets/eks/target.py`: `ship_reads` (184-242: the person's session, lazy botocore import, the read pattern to copy), `mode_fields` (280-285, used by `idle_plan` at 684 and `plan_start` at 798), `gpu_worker` (409-462), `llm_render` (483-516), `plan_deploy` (519-591, the LLM image at 554, `foreign_edit` at 576, the lint call at 575), `linted` (707), `EksTarget._approved` (879-899: it runs for deploy, idle, stop, start and down), `apply` (901-913), `teardown` (915-918).
  - `targets/eks/lifecycle.py`: `idle` applies with `kube.apply` directly (38), not through `apply.apply_objects`.
  - `targets/eks/render.py`: `_LABELS` (130), `_META` (137), `_POD` (155-160), `SHAPES` (170-178), `WORKER_CPU, WORKER_MEMORY_GIB = "2", 8` (60), `worker_resources` (467-477), `_template` (480-532), `rayservice` (567-602), `manifests` (605-620), `llm_manifests` (623-632), `lint` (668-706), `_gpu_problem` (709-728), `_pinned_values` (745-776), `_lint_rayservice` (815-, `upgradeStrategy` pinned to NewCluster at 822, `enableInTreeAutoscaling` at 825).
  - `targets/eks/apply.py`: `HINTS` (84-121), `record` (133-146), `unschedulable` (220-259), `apply_objects` (561-587), `come_up` (634-672), `deploy` (784-).
  - `targets/eks/preflight.py`: `RIGHTS` (32-41), `read` (136-149), `priority_class` (152-168), `ledger_identity` (205-214, its early return when the five fields match is at 209).
  - `targets/eks/kube.py`: `Kube.get` (142-144: `--ignore-not-found`, so NotFound is None), `cluster_of` (191-231), `pin` (243-256), `region_of` (259-260).
  - `targets/eks/hardware.py`: `row_for` (18-29). `targets/eks/status.py`: `status` (69-99). `targets/eks/teardown.py`: `receipt` (118-123), `delete` (175-193), `down` (210-).
  - `targets/sagemaker/allowlist.py`: `load` (57-66), `training` (107-110), `rates` (128-130), `price` (133-142), `fit` (200-), `CPU_USABLE` (21). `targets/sagemaker/aws.py`: `CONFIG` (77), `QUICK_READ` (79), `reads` (238-245), `source_session` (283-302), `unstartable_process` (302-310), `caller`'s `OSError` branch (313-319, the pattern to copy).
  - `plan.py`: `TARGET_FIELDS` (34-43), `plan_hash` (146-147), the card's where-line (797-800). `consent.py`: `TARGET_FIELDS` (58). `ledger.py`: `HEADER_TARGET_FIELDS` (29-34). `events.py`: `PLAN_DOC_SCHEMA` (401-), the status schema's EKS fields (645-647). `config.py`: `EKS_KEYS` (104), `EksConfig` (122-128), the `priority_class_name` parse (355-368). `doctor.py`: `version_check` (218-228), `eks_support` (231-244), `eks_checks` (262-285). `tests/unit/test_doctor.py`'s `ALLOWED_IMPORTS` (389-).
  - `scripts/sagemaker_rates.py`: `USAGE` (34), `ENUMS` (35), `rate_of` (97-112), `rates_in` (115-120), `build` (169-206), `read` (215-238), `enums` (241-245).
  - `tests/reaper/reap.py`: `ORDER` (72-91), `ROLE_PREFIX` (97), `DEADLINE_S` (102), `_classify` (266-283), `find` (498-585), `_delete` (608-), `_gone` (710-), `reap` (826-852), `verdict` (880-).
  - `tests/kube_harness.py`: `Cluster` (121-133), `install_kuberay` (483-492), `eks_cluster` (505-533), `confined_kubeconfig` (545-557), `confine` (571-). `tests/integration/eks/conftest.py`: `eks_cluster`, `record` (102-). `tests/integration/k3d/test_k3d_s3.py:124` (a plan dict built by hand for `apply.deploy`). `tests/spike/conftest.py:198` (`aws_stack`). `tests/integration/aws/t2.py`: `locks_for` (232), `hold` (245).

---

## Global Constraints

M4a's Global Constraints and M4b's all hold. Restated where M4c touches them, with exact values:
- **Nothing public anywhere** (working-rules, 2026-10-10): no public IPs, internet-facing load balancers, public tunnels or open ingress. The frame has no internet gateway, NAT gateway or Elastic IP, and no subnet tagged `kubernetes.io/role/elb`. It sets `MapPublicIpOnLaunch: false` and `EndpointPublicAccess: false`. It has no security-group ingress from any CIDR, only from `FrameSg` itself. Every listener a test or spike starts binds `127.0.0.1`: the SSM forward, every `kubectl port-forward --address 127.0.0.1` of port 8000 only (never 8265 or 10001). No test binds `0.0.0.0`.
- **gpubox renders only** a ServiceAccount (S3 mode), a ConfigMap (not for an LLM) and a RayService. It never renders a `RayDashboardConnection`, a `HyperpodRayEndpointAccessStrategy`, an `InferenceEndpointConfig`, or anything of the Ray Endpoint Operator (research 2.2, 2.5). gpubox makes no HyperPod write in plan, apply or teardown. It never wraps or imports the `hyp` CLI (ruling 19).
- **The cluster is the user's:** never write `~/.kube/config`. Tests build their own kubeconfig file, 0600, in the session's temp directory. Every `helm` and `kubectl` call of the harness names `--kubeconfig <session file>` and `--kube-context`/`--context <ctx>`, so nothing uses `KUBECONFIG` or `~/.kube/config` as a fallback (review M3). Every gpubox kubectl call names `--context` and `-n`. On any cluster the tests didn't create, they use only the `gpubox-test` namespace. On the per-session frame cluster, which the harness owns, the harness may install the HyperPod chart into `kube-system` and KubeRay into `kuberay-system`. It installs nothing else outside `gpubox-test`. gpubox itself still runs confined to `gpubox-test` (ruling 23).
- **The SageMaker test account only, us-east-1 only** (human, 2026-10-25): every AWS call of the real rung pins `GPUBOX_AWS_ACCOUNT` from `.env` with STS before any other call. The real rung never modifies or deletes others' resources: any HyperPod cluster, EKS cluster, VPC or stack not named and tagged as this run's.
- **No account info in git** (working-rules): no account IDs, ARNs, profile, cluster or context names in tracked files. Recorded API shapes use `123456789012` (tests/data/allowed_account_ids.txt:15) and made-up IDs. The harness scrubs the real rung's re-recorded shapes before it writes them (`sed -E 's/[0-9]{12}/123456789012/g'` plus IDs replaced). Evidence goes through `tests/integration/eks/conftest.record`'s refusal (no account, ARN, profile, cluster or context). `tests/unit/test_no_account_info.py` stays green.
- **Real tests only** (working-rules): no `unittest.mock`, moto, Stubber or faked AWS or Kubernetes responses. Pure functions take recorded API-shaped dicts. Real read-only calls run where the tier allows (the T2 read test, the frame). The no-credentials path is the real botocore path under the unit tier's offline guard.
- **Tear down and verify after every run:** `gpubox down` for each app, the namespace, then `python -m tests.reaper.reap --run <run> --apply`, then `--verify`, whatever the outcome.
- **Consent** (P6): the CLI files every deploy and down in the real rung. The approval happens on a pty with `gpubox approve`. Library tests use the `approve_plan` fixture only.
- **No model-specific code:** nothing under `src/gpubox/` or `skills/` names a model or a HyperPod group name. `tests/unit/test_no_model_specific_code.py` stays green. Fixtures may name models and groups.
- **Coverage:** every file, the total line coverage and the total function coverage at 95% or more (`make coverage-finish`). New files ship at 95%+. The T2 read test and the real rung cover `hyperpod.py`'s read functions. Unit tests cover everything else.
- **Smallest change:** the smallest complete change, which reuses the helpers each task names. Docs and skill text change in the task that changes what they describe. The skill documents every user-facing option (what it does, what it bills, an example).
- **House rules:** Filter output with `rg`, `grep` or `tail`. Run probes under `ulimit -v`. Never `pkill -f` or `pgrep -f` (the driver kills only the PIDs it started). Keep scratch only under `<worktree>/.scratch/<name>/`, and delete it when done. Only the main session commits. Never print, cat or grep `.env`.

## Review Focus (M4c)

The five inputs or conditions most likely to bite a person that no happy-path test meets, most likely first. Each has its test in the owning task.

1. **The HyperPod reads fail** (no AWS credentials on the machine, AccessDenied, a session in another account).
   - Expected: the plan goes on as plain EKS with one `hyperpod-unread` warning naming the three actions, never a crash and never a guessed group.
   - Pinned by `test_no_credentials_plans_as_plain_eks_with_the_warning` (Task 1, unit: the offline guard strips every credential, so botocore's own resolution fails for real) and `test_reads_find_nothing_for_an_unknown_eks_arn` (Task 1, T2, read-only).
2. **Group shapes the happy path doesn't have:** two groups of one type, a flexible group, a group at 0 with no autoscaling, a group with a custom taint, a CPU type too small for the worker (`ml.c5.xlarge`), a type outside the catalog, only GPU groups (no head group).
   - Expected: pools by type. The pick skips a group at 0 unless Karpenter is on. A custom taint the person hasn't tolerated skips the group. The pick skips a too-small CPU type. The refusals name each type and why.
   - Pinned by `test_groups_of_one_type_are_one_pool`, `test_an_untolerated_taint_skips_the_group_and_names_it`, `test_a_static_group_with_no_running_node_is_skipped`, `test_a_cpu_type_too_small_for_the_worker_is_refused`, `test_only_gpu_groups_refuse_the_head` and `test_the_refusal_names_every_type_and_why` (Task 2, unit).
3. **The HyperPod cluster moves between plan and approval** (deleted, recreated, now orchestrating another EKS cluster, Deleting).
   - Expected: the approval's apply stops `consent`/`identity-mismatch` before any write.
   - Pinned by `test_moved_names_each_way_the_hyperpod_cluster_changed` (Task 1, unit) and the real rung's check 3 (Task 7: `hyperpod.pin` before the first write).
4. **The namespace is under Kueue**, which gpubox doesn't submit through (ruling 43).
   - Expected: plan warns `kueue-not-used` (or `queue-unread`) and shows the quota line. gpubox renders no Kueue label. A cluster without Kueue gets neither.
   - Pinned by `test_kueue_read_classifies_found_absent_and_unserved` (Task 3, unit, on kubectl's own outputs) and `test_no_kueue_label_is_ever_rendered` (Task 3, unit).
5. **The frame leaks** (a session killed mid-`CreateCluster`, a stack `DELETE_FAILED` on leftover network interfaces, a Pod Identity association left behind).
   - Expected: `reap --run <run> --apply` finishes it in order, and `--verify` exits 1 naming each leftover until it is gone.
   - Pinned by `test_frame_kinds_are_classified_and_ordered` and `test_role_and_log_group_sweeps_take_only_test_names` (Task 6, offline tooling tests). Task 7's teardown also pins it: that teardown is the reaper alone after `gpubox down` (no separate harness delete path besides the untagged-role case, ruling 46).

Also known, and failing closed (review M16): the pick reads live Running counts. An approval's re-render can therefore choose another type when a node came or went, and the approval refuses `plan-changed`. The fix is to plan again.

---

## File Structure (M4c)

```
src/gpubox/targets/eks/hyperpod.py      # (new) lookup, pin, group pick, money lines, node health: pure functions over the
                                         #   API's dicts plus three read functions
src/gpubox/targets/eks/target.py        # (mod) plan_deploy calls the lookup and the pick; mode_fields carries
                                         #   hyperpod_arn; EksTarget.apply pins it for deploy, start and idle
src/gpubox/targets/eks/render.py        # (mod) Placement, HEALTH_AFFINITY, head selector; lint
src/gpubox/targets/eks/hardware.py      # (mod) row_for takes an ml.-prefixed type
src/gpubox/targets/eks/preflight.py     # (mod) kueue_note; ledger_identity compares hyperpod_arn
src/gpubox/targets/eks/apply.py         # (mod) header's hyperpod_arn; pin before writes; the health hint
src/gpubox/targets/eks/status.py        # (mod) the hyperpod group and its node health
src/gpubox/targets/eks/teardown.py      # (mod) receipt gpu_hours
src/gpubox/targets/sagemaker/allowlist.py, instances.json   # (mod) cluster_rate; rates[<region>]["cluster"]
scripts/sagemaker_rates.py              # (mod) the Cluster: usage type
src/gpubox/plan.py, consent.py, events.py   # (mod) hyperpod_arn; schemas
src/gpubox/doctor.py                    # (mod) hyperpod and autoscaling checks; the version's support cost
skills/gpubox-deploy/SKILL.md, references/eks.md       # (mod) HyperPod section, the Kueue note, Never list
tests/fixtures/hyperpod/*.json          # (new) API-shaped responses (hand-written from the API reference; Task 7 adds
                                         #   scrubbed real ones)
tests/unit/test_eks_hyperpod.py         # (new) Tasks 1-4
tests/hyperpod_shapes.py                # (new) the recorded shapes' loader and constants, shared by the unit tests
tests/integration/aws/test_t2_hyperpod_reads.py      # (new) the lookup's real read-only calls, $0
tests/integration/k3d/test_k3d_hyperpod.py           # (new) the health affinity and the head selector on real KubeRay
tests/kube_harness.py                   # (mod) label_node (owned k3d only); frame_cluster
tests/reaper/reap.py                    # (mod) hyperpod-cluster, the frame stack's pre-step, deadlines, sweeps
tests/integration/aws/test_t2_harness.py   # (mod) the reaper's offline checks for the new kinds
tests/hyperpod_frame.py                 # (new) the frame driver: inventory, stack, SSM forward, kubeconfig, mirror,
                                         #   chart, KubeRay, CreateCluster, teardown order
tests/integration/hyperpod/{__init__,conftest}.py, frame.yaml, test_hp_cpu.py, test_hp_gpu.py   # (new)
tests/unit/test_hyperpod_frame.py       # (new) the template's privacy lint, the kubeconfig, the mirror list ($0)
tests/conftest.py, Makefile, .env.example   # (mod) the hyperpod tier
docs/spikes/hp/frame.json, docs/spikes/hp/results.md   # (new) the bootstrap spike's times and answers
```

---

## Tasks

| # | Task | Real tier | Cost | Depends on |
|---|---|---|---|---|
| 1 | The read-only lookup and the pin | unit; T2 reads | $0 | — |
| 2 | Group sizing with the instance catalog | unit | $0 | 1 |
| 3 | Node health, and the Kueue warning | unit; k3d | $0 (one read-only ECR token) | 2 |
| 4 | The card's money lines, the `Cluster:` rates, the receipt | unit; the rates script's read-only Pricing reads | $0 | 2 |
| 5 | The linter, the Never list, status and doctor | unit; local | $0 | 1, 3 |
| 6 | The reaper and the frame's teardown order | tooling (offline) | $0 | — |
| 7 | The real HyperPod rung | the frame | run 1 about $0.90, $1.25 with the second node (cap $3.20 a try). Run 2, both rungs on one cluster, about $2.85 (cap $6.72, was $5.69 for a separate frame) | 1-6 |

Tasks 4, 5 and 6 can run in any order once their dependencies merge. Task 7 runs last, at the end of the milestone.

---

### Task 1: The read-only lookup and the pin

**Files:**
- Create: `src/gpubox/targets/eks/hyperpod.py`, `tests/unit/test_eks_hyperpod.py` and `tests/integration/aws/test_t2_hyperpod_reads.py`. Also create these fixtures: `tests/fixtures/hyperpod/list_clusters.json`, `describe_cluster_static.json`, `describe_cluster_karpenter.json`, `describe_cluster_slurm.json`, `list_cluster_nodes.json`, `list_cluster_nodes_karpenter.json`, `eks_describe_cluster_auto.json`.
- Modify `src/gpubox/plan.py:34-43`: `TARGET_FIELDS` gains `"hyperpod_arn"`, and the card's where-line at 797-800 appends `, HyperPod cluster <id>` when present. Modify `src/gpubox/consent.py:58`, where `TARGET_FIELDS` gains it, and `src/gpubox/events.py`, where `PLAN_DOC_SCHEMA` gains `"hyperpod_arn": {"type": "string"}`. Modify `src/gpubox/targets/eks/apply.py:133-146`, where `record` writes the header's `hyperpod_arn` when the plan has one, and `:561-587`, where `apply_objects` calls `hyperpod.pin(plan)` next to `pin(...)` before a write. Modify `src/gpubox/targets/eks/preflight.py:205-214`: `ledger_identity`, the new check before the early return at 209. Modify `src/gpubox/targets/eks/target.py:280-285`, where `mode_fields` carries `hyperpod_arn`, and `:519-591` (`plan_deploy`) and `:901-913`, where `EksTarget.apply` pins deploy, start and idle.

**Interfaces:**
- Consumes: `kube.region_of(arn) -> str | None`, `sm_aws.source_session(profile, region) -> boto3.Session`, `sm_aws.reads(what)` (a botocore error becomes a `GpuboxError` with the AWS code), `sm_aws.QUICK_READ` (the lookup's clients), `sm_aws.CONFIG` (the pin's), `sm_aws.unstartable_process(e, what)` and `GpuboxError(cls, code, cause, fix)`.
- Produces (later tasks rely on these exact names):
  - `READS: tuple[str, str, str]`, `LIVE: frozenset[str]` (`InService`, `Updating`, `SystemUpdating`).
  - `@dataclass(frozen=True) class Group: name: str; types: tuple[str, ...]; running: dict[str, int]; taints: tuple[dict, ...]`. `running` holds this group's `Running` nodes by instance type, from `ListClusterNodes`' own `InstanceType`. The taints stay as the API gives them: `{"Key", "Value"?, "Effect"}`.
  - `@dataclass(frozen=True) class HyperPod: arn: str; name: str; status: str; karpenter: bool; groups: tuple[Group, ...]`.
  - These pure functions: `orchestrates(described: dict, eks_arn: str) -> bool`, `autoscaled(described: dict) -> bool`, `types_of(group: dict) -> tuple[str, ...]`, `hyperpod_of(described: dict, nodes: list[dict]) -> HyperPod`, `unread(cause: str) -> dict`, `auto_mode_note(compute: dict | None) -> dict | None` and `moved(described: dict | None, plan: dict) -> str | None`.
  - These two make the reads: `lookup(eks_arn: str, profile: str | None) -> tuple[HyperPod | None, list[dict]]` and `pin(plan: dict) -> None`.

- [x] **Step 1: Write the API-shaped fixtures.** By hand from the response syntax in Facts H1-H3 and H6, every field name exactly as the reference spells it, account `123456789012`, made-up 12-character cluster IDs. `describe_cluster_static.json`: EKS orchestrator `arn:aws:eks:us-east-1:123456789012:cluster/team-eks`, `ClusterStatus: InService`, no `AutoScaling`, groups `cpu` (`ml.m5.xlarge`, `CurrentCount` 1, no taints), `small` (`ml.c5.xlarge`, count 1, no taints: too small for the worker, review I4), `gpu-a` and `gpu-b` (both `ml.g5.xlarge`, count 1 each, `gpu-b` with `CurrentTaints: [{"Key": "team", "Value": "a", "Effect": "NoSchedule"}]`), `big` (`ml.p4d.24xlarge`, count 1, `CurrentTaints: [{"Key": "nvidia.com/gpu", "Effect": "NoSchedule"}]`), `t3` (`ml.t3.large`, count 1). `describe_cluster_karpenter.json`: `AutoScaling: {"Mode": "Enable", "Status": "InService", "AutoScalerType": "Karpenter"}`, a group `flex` with `InstanceRequirements.CurrentInstanceTypes: ["ml.g6.xlarge", "ml.g5.xlarge"]` and count 1, a group `cpu` (`ml.m5.xlarge`, count 0). `describe_cluster_slurm.json`: `Orchestrator: {"Slurm": {...}}`. `list_cluster_nodes.json`: one `Running` node in `cpu`, `small`, `gpu-a`, `gpu-b` and `big`, one `DeepHealthCheckInProgress` in `t3`, each with its `InstanceType`. `list_cluster_nodes_karpenter.json`: one `Running` `ml.g5.xlarge` node in `flex` (so `flex`'s g6 pool counts 0 running). `list_clusters.json`: three summaries (the Slurm one first). `eks_describe_cluster_auto.json`: `computeConfig: {"enabled": true, "nodePools": ["system"]}`.

- [x] **Step 2: Write the failing unit tests** (`tests/unit/test_eks_hyperpod.py`):

```python
"""HyperPod on EKS (M4c rulings 40-44) on API-shaped data from the SageMaker and EKS API references."""

import json
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.eks import hyperpod

DATA = Path(__file__).parents[1] / "fixtures" / "hyperpod"
EKS = "arn:aws:eks:us-east-1:123456789012:cluster/team-eks"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def test_orchestrates_matches_the_eks_arn_only():
    assert hyperpod.orchestrates(load("describe_cluster_static.json"), EKS)
    assert not hyperpod.orchestrates(load("describe_cluster_static.json"), EKS.replace("team-eks", "other"))
    assert not hyperpod.orchestrates(load("describe_cluster_slurm.json"), EKS)


def test_hyperpod_of_counts_running_nodes_per_group_and_keeps_taints():
    hp = hyperpod.hyperpod_of(load("describe_cluster_static.json"), load("list_cluster_nodes.json")["ClusterNodeSummaries"])
    by = {g.name: g for g in hp.groups}
    assert (by["cpu"].running, by["t3"].running) == ({"ml.m5.xlarge": 1}, {})  # DeepHealthCheckInProgress isn't Running
    assert by["gpu-b"].taints == ({"Key": "team", "Value": "a", "Effect": "NoSchedule"},)
    assert not hp.karpenter and hp.status == "InService"


def test_a_flexible_group_lists_its_current_types_and_karpenter_is_read():
    hp = hyperpod.hyperpod_of(load("describe_cluster_karpenter.json"), load("list_cluster_nodes_karpenter.json")["ClusterNodeSummaries"])
    flex = {g.name: g for g in hp.groups}["flex"]
    assert flex.types == ("ml.g6.xlarge", "ml.g5.xlarge")
    assert flex.running == {"ml.g5.xlarge": 1}  # counted by the node's own type: none toward the g6 pool (review M10)
    assert hp.karpenter


@pytest.mark.parametrize(("status", "mode", "want"), [("InService", "Enable", True), ("Creating", "Enable", False),
                                                       ("InService", "Disable", False)])
def test_autoscaled_needs_karpenter_enabled_and_in_service(status, mode, want):
    d = {"AutoScaling": {"Mode": mode, "Status": status, "AutoScalerType": "Karpenter"}}
    assert hyperpod.autoscaled(d) is want


def test_unread_names_the_three_reads():
    w = hyperpod.unread("AccessDeniedException")
    assert w["code"] == "hyperpod-unread"
    assert all(a in w["message"] for a in hyperpod.READS) and "plain EKS" in w["message"]


@pytest.mark.parametrize(("compute", "code"), [(None, None), ({"enabled": False}, None),
                                               ({"enabled": True, "nodePools": ["general-purpose", "system"]}, None),
                                               ({"enabled": True, "nodePools": ["system"]}, "amd64-pool-unseen")])
def test_auto_mode_note_only_without_the_general_purpose_pool(compute, code):
    note = hyperpod.auto_mode_note(compute)
    assert (note or {}).get("code") == code


def test_auto_mode_note_reads_the_recorded_eks_shape():
    assert hyperpod.auto_mode_note(load("eks_describe_cluster_auto.json")["cluster"]["computeConfig"])


def test_moved_names_each_way_the_hyperpod_cluster_changed():
    plan = {"cluster_arn": EKS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    d = load("describe_cluster_static.json")
    assert hyperpod.moved(d, plan) is None
    assert "gone" in hyperpod.moved(None, plan)
    assert "another EKS cluster" in hyperpod.moved({**d, "Orchestrator": {"Eks": {"ClusterArn": EKS + "x"}}}, plan)
    assert "Deleting" in hyperpod.moved({**d, "ClusterStatus": "Deleting"}, plan)


def test_lookup_skips_a_context_that_is_not_an_eks_arn():
    assert hyperpod.lookup("k3d-gpubox-test", None) == (None, [])  # no AWS call at all


def test_no_credentials_plans_as_plain_eks_with_the_warning():
    # the unit tier's offline guard strips every credential source, so botocore's own resolution fails for real
    hp, notes = hyperpod.lookup(EKS, None)
    assert hp is None and [n["code"] for n in notes] == ["hyperpod-unread"]


def test_pin_does_nothing_without_a_hyperpod_arn():
    hyperpod.pin({"cluster_arn": EKS})  # no read, no error


def test_lookup_uses_quick_reads():
    # review I6: a host that can't reach SageMaker mustn't stall every plain-EKS plan; the pin alone fails closed
    assert hyperpod.READ_CONFIG is sm_aws.QUICK_READ and hyperpod.PIN_CONFIG is sm_aws.CONFIG
```

  (`from gpubox.targets.sagemaker import aws as sm_aws` joins the imports.)

  And in `tests/unit/test_eks_idle.py` and `tests/unit/test_eks_lifecycle.py` (review I3):

```python
def test_idle_and_start_plans_carry_the_headers_hyperpod_arn():
    h = {**HEADER, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    assert target.mode_fields(h, {})["hyperpod_arn"] == h["hyperpod_arn"]
    assert "hyperpod_arn" not in target.mode_fields(HEADER, {})
```

  (`HEADER` is the EKS header those files already build. `idle_plan` and `plan_start` take their target fields from `mode_fields`, so the field reaches both plans and their hash.) And `test_only_deploy_start_and_idle_pin_hyperpod`: `target.PINNED == frozenset({"deploy", "start", "idle"})`, the set `EksTarget.apply` checks before it calls `hyperpod.pin` (review I2: `_approved` also serves stop and down, which must never pin).

  And in `tests/unit/test_eks_preflight.py`:

```python
def test_ledger_identity_refuses_a_changed_hyperpod_arn_only_when_both_have_one(live_ledger_state):
    h = {**FIELDS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/aaaaaaaaaaaa"}
    st = live_ledger_state(h)
    preflight.ledger_identity(st, FIELDS)  # appeared/gone: allowed
    with pytest.raises(GpuboxError, match="identity-mismatch"):
        preflight.ledger_identity(st, {**FIELDS, "hyperpod_arn": h["hyperpod_arn"].replace("a" * 12, "b" * 12)})
```

  (`FIELDS` and the live-state builder are the ones `test_eks_preflight.py` already uses for `ledger_identity`. Reuse them, and don't add a new fixture if one exists.) In `tests/unit/test_plan.py`: a plan without `hyperpod_arn` hashes exactly as before (compare with a recorded hash from an existing EKS test plan), and one with it hashes differently.

- [x] **Step 3: Run them to verify they fail.** `uv run --group dev pytest tests/unit/test_eks_hyperpod.py tests/unit/test_eks_preflight.py -k "hyperpod or identity" 2>&1 | tail -15`. Expected: `ModuleNotFoundError: gpubox.targets.eks.hyperpod`.

- [x] **Step 4: Write `hyperpod.py`'s Task 1 part.**

```python
"""SageMaker HyperPod clusters that orchestrate the context's EKS cluster (M4c, rulings 19 and 40-44): read-only
calls under the person's own AWS session, and pure functions over the API's own response dicts. gpubox makes no
HyperPod write, and never imports the `hyp` CLI."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from gpubox.errors import GpuboxError
from gpubox.targets.eks.kube import region_of
from gpubox.targets.sagemaker import aws as sm_aws

READS = ("sagemaker:ListClusters", "sagemaker:DescribeCluster", "sagemaker:ListClusterNodes")
LIVE = frozenset({"InService", "Updating", "SystemUpdating"})  # DescribeCluster's ClusterStatus that serves pods
READ_CONFIG = sm_aws.QUICK_READ  # plan, status, doctor: an unreachable API must not stall them (review I6)
PIN_CONFIG = sm_aws.CONFIG  # before a write: retry, then fail closed


@dataclass(frozen=True)
class Group:
    name: str
    types: tuple[str, ...]
    running: dict[str, int]  # its Running nodes by their own InstanceType (a flexible group mixes types)
    taints: tuple[dict, ...]  # KubernetesConfig.CurrentTaints, as the API gives them


@dataclass(frozen=True)
class HyperPod:
    arn: str
    name: str
    status: str
    karpenter: bool
    groups: tuple[Group, ...]


def orchestrates(described: dict, eks_arn: str) -> bool:
    return ((described.get("Orchestrator") or {}).get("Eks") or {}).get("ClusterArn") == eks_arn


def autoscaled(described: dict) -> bool:
    a = described.get("AutoScaling") or {}
    return (a.get("Mode"), a.get("AutoScalerType"), a.get("Status")) == ("Enable", "Karpenter", "InService")


def types_of(group: dict) -> tuple[str, ...]:
    """A group's instance types: a flexible group's CurrentInstanceTypes, else its InstanceType."""
    flexible = (group.get("InstanceRequirements") or {}).get("CurrentInstanceTypes")
    return tuple(flexible) if flexible else ((group["InstanceType"],) if group.get("InstanceType") else ())


def hyperpod_of(described: dict, nodes: list[dict]) -> HyperPod:
    running = Counter((n.get("InstanceGroupName"), n.get("InstanceType")) for n in nodes
                      if (n.get("InstanceStatus") or {}).get("Status") == "Running")  # fmt: skip
    groups = tuple(Group(name := g.get("InstanceGroupName", ""), types_of(g),
                         {t: k for (gn, t), k in running.items() if gn == name},
                         tuple((g.get("KubernetesConfig") or {}).get("CurrentTaints") or ()))
                   for g in described.get("InstanceGroups") or [])  # fmt: skip
    return HyperPod(described["ClusterArn"], described["ClusterName"], described["ClusterStatus"],
                    autoscaled(described), groups)  # fmt: skip


def unread(cause: str) -> dict:
    return {"code": "hyperpod-unread", "message": f"gpubox couldn't read whether a SageMaker HyperPod cluster runs "
            f"this EKS cluster ({cause}), so it plans as plain EKS: no node-health affinity and no instance-group "
            f"sizing; your AWS session needs {', '.join(READS)} (read-only)"}  # fmt: skip


def auto_mode_note(compute: dict | None) -> dict | None:
    """The design's amd64-head warning (section 4; ruling 19): Auto Mode without its general-purpose pool."""
    if not (compute or {}).get("enabled") or "general-purpose" in ((compute or {}).get("nodePools") or []):
        return None
    return {"code": "amd64-pool-unseen", "message": "EKS Auto Mode runs here without its general-purpose node pool, "
            "so the head and a CPU worker need an amd64 CPU node pool of your own, which gpubox can't see: without "
            "one the pods stay Pending"}  # fmt: skip


def moved(described: dict | None, plan: dict) -> str | None:
    if described is None:
        return "is gone"
    if not orchestrates(described, plan["cluster_arn"]):
        return "now orchestrates another EKS cluster"
    if described.get("ClusterStatus") not in LIVE:
        return f"is {described.get('ClusterStatus')}"
    return None


def _pages(call, key: str, **kwargs) -> list[dict]:
    out, token = [], None
    while True:
        page = call(**kwargs, **({"NextToken": token} if token else {}))
        out += page.get(key) or []
        if not (token := page.get("NextToken")):
            return out


def lookup(eks_arn: str, profile: str | None) -> tuple[HyperPod | None, list[dict]]:
    """Ruling 40: (the HyperPod cluster that orchestrates `eks_arn`, the notes); (None, []) for a context that isn't
    an EKS ARN, without any AWS call."""
    region = region_of(eks_arn)
    if region is None:
        return None, []
    try:
        s = sm_aws.source_session(profile, region)
        with sm_aws.reads("read the SageMaker HyperPod clusters"):
            sm = s.client("sagemaker", region_name=region, config=READ_CONFIG)
            found = next((d for c in _pages(sm.list_clusters, "ClusterSummaries")
                          if orchestrates(d := sm.describe_cluster(ClusterName=c["ClusterArn"]), eks_arn)), None)  # fmt: skip
            nodes = _pages(sm.list_cluster_nodes, "ClusterNodeSummaries", ClusterName=found["ClusterArn"]) if found else []
    except GpuboxError as e:
        return None, [unread(e.cause)]
    except OSError as e:  # botocore lets a credential_process that can't start through (aws.caller's rule)
        return None, [unread(sm_aws.unstartable_process(e, "read the SageMaker HyperPod clusters").cause)]
    if found is None:
        try:
            with sm_aws.reads("read the EKS cluster"):
                eks = s.client("eks", region_name=region, config=READ_CONFIG)
                compute = eks.describe_cluster(name=eks_arn.rsplit("/", 1)[-1])["cluster"].get("computeConfig")
        except (GpuboxError, OSError):
            compute = None  # optional: no note
        return None, [n for n in (auto_mode_note(compute),) if n]
    hp = hyperpod_of(found, nodes)
    if hp.status not in LIVE:
        raise GpuboxError("preflight", "hyperpod-not-in-service", f"HyperPod cluster {hp.name}, which runs this EKS "
                          f"cluster, is {hp.status}", "retry once it is InService")  # fmt: skip
    return hp, []


def pin(plan: dict) -> None:
    """Ruling 41: before a deploy write, the plan's HyperPod cluster still orchestrates its EKS cluster."""
    if not (arn := plan.get("hyperpod_arn")):
        return
    from botocore.exceptions import ClientError  # lazy, as target.ship_reads

    region = arn.split(":")[3]
    sm = sm_aws.source_session(None, region).client("sagemaker", region_name=region, config=PIN_CONFIG)
    try:
        with sm_aws.reads("read the plan's HyperPod cluster"):
            try:
                described = sm.describe_cluster(ClusterName=arn)
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") != "ResourceNotFound":
                    raise
                described = None
    except GpuboxError as e:
        e.cause = f"the plan's HyperPod cluster can't be read before the write: {e.cause}"
        raise
    if why := moved(described, plan):
        raise GpuboxError("preflight", "identity-mismatch", f"the plan's HyperPod cluster {arn.rsplit('/', 1)[-1]} "
                          f"{why}", "plan again from the context that holds this deployment")  # fmt: skip
```

  `pin`'s session is the user's config profile: `sm_aws.source_session(config.load_user().aws.profile, region)` (import `config` lazily), the same one the approving process's re-render uses. Use that in place of `None` above.

- [x] **Step 5: Wire it in.**
  - `plan.py:34-43`: append `"hyperpod_arn"` to `TARGET_FIELDS`. The card's where-line (797-800): `+ (f", HyperPod cluster {w['hyperpod_arn'].rsplit('/', 1)[-1]}" if w.get("hyperpod_arn") else "")`.
  - `consent.py:58` and `events.py`'s `PLAN_DOC_SCHEMA`: `hyperpod_arn`.
  - `target.plan_deploy`, after the region check and before `prepare`: `hp, hp_notes = hyperpod.lookup(fields["cluster_arn"], ctx.profile or ctx.user.aws.profile)`. Then `if hp: fields["hyperpod_arn"] = hp.arn`, before `preflight.ledger_identity(st, fields)`. `hp_notes` join `warnings` after `ship_note`. (Task 2 uses `hp`.)
  - `preflight.ledger_identity`: also refuse when `h.get("hyperpod_arn") and fields.get("hyperpod_arn") and h["hyperpod_arn"] != fields["hyperpod_arn"]`, checked **before** the early return at preflight.py:209, which fires when the five fields match (review M8). Keep the `h is None or not st.live()` part of that return ahead of it.
  - `target.mode_fields(h, last)` (280-285): `**({"hyperpod_arn": h["hyperpod_arn"]} if h.get("hyperpod_arn") else {})`, so idle and start plans carry and hash it (review I3).
  - `apply.record` header: `**({"hyperpod_arn": plan["hyperpod_arn"]} if plan.get("hyperpod_arn") else {})`.
  - `EksTarget.apply` (901-913): `PINNED = frozenset({"deploy", "start", "idle"})`. For a command in it, call `hyperpod.pin(plan)` right after `self._approved(...)` returns and before the command runs. A refusal goes out as a `consent` failure, like `_approved`'s own. `_approved` itself doesn't change: it also serves stop and down, which never pin (review I2). In `apply.apply_objects`, call `hyperpod.pin(plan)` right after its `pin(...)` (line 573), for a deploy's further writes. The call in `EksTarget.apply` covers `lifecycle.idle`'s one `kube.apply` (lifecycle.py:38).

- [x] **Step 6: The T2 read test** (`tests/integration/aws/test_t2_hyperpod_reads.py`, marked `aws`, read-only profile `GPUBOX_AWS_RO_PROFILE`, $0):

```python
"""The lookup's real read-only calls in the test account (ruling 40): every page of ListClusters and each
DescribeCluster, with no HyperPod cluster orchestrating a made-up EKS ARN; nothing is written."""

import pytest

from gpubox.targets.eks import hyperpod
from tests import testenv

pytestmark = pytest.mark.aws


def test_reads_find_nothing_for_an_unknown_eks_arn(ro_profile_env):
    account = testenv.get("GPUBOX_AWS_ACCOUNT")
    arn = f"arn:aws:eks:us-east-1:{account}:cluster/gpubox-no-such-cluster"
    hp, notes = hyperpod.lookup(arn, testenv.get("GPUBOX_AWS_RO_PROFILE"))
    assert hp is None and notes == []  # EKS DescribeCluster's ResourceNotFound is an optional read: no note
```

  This makes `DescribeCluster` calls on every HyperPod cluster in the account (other teams' too). That is read-only and allowed. The test asserts nothing about them, and prints and records nothing from them (review M18).
  - Coverage dependency: `lookup`'s found branch and `pin`'s describe paths have no real caller before Task 7's run 1, so `hyperpod.py` reaches 95% only once that run's coverage is in `coverage-finish` (subprocess coverage is on, `pyproject` `patch = ["subprocess"]`). That is the end-of-branch gate, as for every real tier.

  (`ro_profile_env` stands for however the T2 tier already points botocore at the test AWS files for a read-only call. Use the existing fixture of that tier, e.g. the one `test_t2_regions.py` uses for `sagemaker_rates.py check`.)

- [x] **Step 7: Run the tests to verify they pass.** `uv run --group dev pytest tests/unit/test_eks_hyperpod.py tests/unit/test_eks_preflight.py tests/unit/test_plan.py 2>&1 | tail -15` (PASS). The T2 waits for the end-of-branch run (Task 7 Step 9).

- [x] **Step 8: Gate and commit.** `make lint` and `make test 2>&1 | tail -20`. Commit (main session): `feat(eks): find the HyperPod cluster by read-only calls and pin it`.

**Acceptance:** a plain-EKS plan hashes as before. An ARN context with no credentials plans as plain EKS with one `hyperpod-unread` warning. A k3d context makes no AWS call. `hyperpod.py` is at 95%+ with the T2 run counted.

---

### Task 2: Group sizing with the instance catalog

**Files:**
- Modify `src/gpubox/targets/eks/hyperpod.py` (the pick) and `src/gpubox/targets/eks/hardware.py:18-29`, where `row_for` takes `ml.` and `cpu_amd64` arrives. Modify `src/gpubox/targets/eks/render.py` (`Placement`, the head's selector, `_gpu_problem`'s head rule) and `src/gpubox/targets/eks/target.py:519-591`, where `plan_deploy` places the worker and the head, and the LLM image moves above the pick.
- Test: `tests/unit/test_eks_hyperpod.py`, `tests/unit/test_eks_hardware.py`, `tests/unit/test_eks_render.py`.

**Interfaces:**
- Consumes: Task 1's `HyperPod` and `Group`, `allowlist.load() -> dict[str, Instance]`, `allowlist.training() -> dict[str, dict]`, `allowlist.CPU_USABLE`, `target.gpu_worker(cfg, p, image) -> (row, gpus, lines)`, `target.llm_render(ctx, p, *, image, fetch, s3) -> (manifests, lines)`, `render.HEAD_CPU`, `render.HEAD_MEMORY`, `render.AUTOSCALER`, `render.WORKER_CPU`, `render.WORKER_MEMORY_GIB` and `render.GPU_TOLERATION`.
- Produces:
  - `render.Placement`: `@dataclass(frozen=True) class Placement: head_type: str` (the head group's `ml.` type, on HyperPod only).
  - `render.manifests(..., hp: Placement | None = None)`, `render.llm_manifests(..., hp: Placement | None = None)`, `render.rayservice(..., hp: Placement | None = None)`, `render._template(..., hp: Placement | None = None)`.
  - `hardware.cpu_amd64(itype: str) -> tuple[int, int] | None` ((vCPUs, GiB) of an amd64 CPU type: the hosting row, else the training row).
  - `hyperpod.HEAD_NEEDS: tuple[float, float]` (1.5 CPU, 4.5 GiB) and `hyperpod.WORKER_NEEDS: tuple[float, float]` (2 CPU, 8 GiB). Also `tolerated(taint: dict, tolerations: list[dict]) -> bool`, `pools(hp: HyperPod) -> dict[str, list[Group]]`, `pick_worker(hp, *, gpu: bool, tolerations: list[dict], fits: Callable[[str], str | None], rate: Callable[[str], float | None], want: str | None = None) -> tuple[str, int]` (the type and its tolerated pool's running nodes), `pick_head(hp, *, rate: Callable[[str], float | None]) -> tuple[str, int]` and `placed(cfg: AppConfig, itype: str) -> AppConfig` (pure: `[eks] node_selector` gains the type, and the tolerations stay as they are).

- [x] **Step 1: Write the failing tests.**

```python
# tests/unit/test_eks_hyperpod.py (continued)
NODES = load("list_cluster_nodes.json")["ClusterNodeSummaries"]
STATIC = hyperpod.hyperpod_of(load("describe_cluster_static.json"), NODES)
KARPENTER = hyperpod.hyperpod_of(load("describe_cluster_karpenter.json"),
                                 load("list_cluster_nodes_karpenter.json")["ClusterNodeSummaries"])
FITS = lambda t: None  # noqa: E731  every type fits
RATE = {"ml.g5.xlarge": 1.408, "ml.p4d.24xlarge": 25.91, "ml.m5.xlarge": 0.23, "ml.c5.xlarge": 0.204,
        "ml.t3.large": 0.10}.get
TEAM_A = {"key": "team", "operator": "Equal", "value": "a", "effect": "NoSchedule"}
GPU_TOL = [render.GPU_TOLERATION]  # what a GPU worker tolerates by itself (ruling 42)


def test_groups_of_one_type_are_one_pool():
    assert {g.name for g in hyperpod.pools(STATIC)["ml.g5.xlarge"]} == {"gpu-a", "gpu-b"}


@pytest.mark.parametrize(("taint", "tols", "want"), [
    ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [TEAM_A], True),
    ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [{"key": "team", "operator": "Exists"}], True),
    ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [{**TEAM_A, "value": "b"}], False),
    ({"Key": "team", "Value": "a", "Effect": "NoExecute"}, [TEAM_A], False),
    ({"Key": "nvidia.com/gpu", "Effect": "NoSchedule"}, GPU_TOL, True),
])
def test_tolerated_follows_kubernetes_rules(taint, tols, want):
    assert hyperpod.tolerated(taint, tols) is want


def test_an_untolerated_taint_skips_that_group_and_counts_only_the_rest():
    t, running = hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert (t, running) == ("ml.g5.xlarge", 1)  # gpu-b (team=a) is skipped: only gpu-a's node counts
    _, running = hyperpod.pick_worker(STATIC, gpu=True, tolerations=[*GPU_TOL, TEAM_A], fits=FITS, rate=RATE)
    assert running == 2  # the person tolerates team=a: both groups count


def test_an_untolerated_taint_skips_the_group_and_names_it():
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceGroupName"] == "gpu-b"]
    with pytest.raises(GpuboxError, match="hyperpod-no-group") as e:
        hyperpod.pick_worker(hyperpod.hyperpod_of(d, NODES), gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert "tainted team=a:NoSchedule: add it to [eks] tolerations if your team may use this group" in e.value.cause


def test_the_nvidia_taint_is_tolerated_by_a_gpu_worker_alone():
    t, _ = hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL, fits=lambda t: None if "p4d" in t else "no",
                                rate=RATE)
    assert t == "ml.p4d.24xlarge"  # big carries nvidia.com/gpu:NoSchedule


def test_a_type_that_does_not_fit_falls_to_the_next():
    t, _ = hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL,
                                fits=lambda t: "too small" if t == "ml.g5.xlarge" else None, rate=RATE)
    assert t == "ml.p4d.24xlarge"


def test_a_static_group_with_no_running_node_is_skipped():
    hp = hyperpod.hyperpod_of(load("describe_cluster_static.json"), [])  # nothing Running
    with pytest.raises(GpuboxError, match="hyperpod-no-group") as e:
        hyperpod.pick_worker(hp, gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert "no running node" in e.value.cause


def test_karpenter_groups_at_zero_are_candidates_and_flexible_types_count_by_node_type():
    t, running = hyperpod.pick_worker(KARPENTER, gpu=True, tolerations=GPU_TOL, fits=FITS,
                                      rate={"ml.g6.xlarge": 1.127, "ml.g5.xlarge": 1.408}.get)
    assert (t, running) == ("ml.g6.xlarge", 0)  # cheaper, and Karpenter scales it; flex's g5 node isn't counted here


def test_the_users_instance_type_narrows_the_pick():
    t, _ = hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE, want="p4d.24xlarge")
    assert t == "ml.p4d.24xlarge"
    with pytest.raises(GpuboxError, match="hyperpod-no-group"):
        hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE, want="g6.xlarge")


def test_the_refusal_names_every_type_and_why():
    with pytest.raises(GpuboxError) as e:
        hyperpod.pick_worker(STATIC, gpu=True, tolerations=GPU_TOL, fits=lambda t: "needs 30 GB", rate=RATE)
    assert "ml.g5.xlarge: needs 30 GB" in e.value.cause and "ml.p4d.24xlarge: needs 30 GB" in e.value.cause


def test_a_cpu_type_too_small_for_the_worker_is_refused():
    # review I4: ml.c5.xlarge is cheaper than ml.m5.xlarge, but 8 GiB x CPU_USABLE (6 GiB) can't hold the worker's 8 GiB
    t, _ = hyperpod.pick_worker(STATIC, gpu=False, tolerations=[], fits=FITS, rate=RATE)
    assert t == "ml.m5.xlarge"
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceGroupName"] == "small"]
    with pytest.raises(GpuboxError) as e:
        hyperpod.pick_worker(hyperpod.hyperpod_of(d, NODES), gpu=False, tolerations=[], fits=FITS, rate=RATE)
    assert "ml.c5.xlarge: too small for the worker" in e.value.cause


def test_the_head_takes_the_cheapest_untainted_cpu_group_that_holds_it():
    t, _ = hyperpod.pick_head(STATIC, rate=RATE)
    assert t == "ml.c5.xlarge"  # holds the head's 1.5 CPU and 4.5 GiB; ml.t3.large's one node isn't Running


def test_only_gpu_groups_refuse_the_head():
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceType"].startswith(("ml.g5", "ml.p4d"))]
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group"):
        hyperpod.pick_head(hyperpod.hyperpod_of(d, NODES), rate=RATE)


def test_needs_match_the_render():
    assert hyperpod.HEAD_NEEDS == (float(render.HEAD_CPU) + 0.5, int(render.HEAD_MEMORY.removesuffix("Gi")) + 0.5)
    assert hyperpod.WORKER_NEEDS == (float(render.WORKER_CPU), float(render.WORKER_MEMORY_GIB))


def test_placed_narrows_the_selector_and_leaves_tolerations_alone(eks_app_config):
    cfg = hyperpod.placed(eks_app_config, "ml.g5.xlarge")
    assert cfg.eks.node_selector["node.kubernetes.io/instance-type"] == "ml.g5.xlarge"
    assert cfg.eks.tolerations == eks_app_config.eks.tolerations
```

  `test_eks_hardware.py`: add `({"node.kubernetes.io/instance-type": "ml.g5.xlarge"}, "ml.g5.xlarge")` to the parametrized table, and `cpu_amd64("ml.t3.large") == (2, 8)`, `cpu_amd64("ml.g5.xlarge") is None`, `cpu_amd64("ml.c7g.xlarge") is None` (arm64). `test_eks_render.py`:

```python
def test_a_placed_head_selects_its_cpu_type_and_still_tolerates_nothing(eks_cfg, bundle):
    m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None,
                         hp=render.Placement(head_type="ml.m5.xlarge"))
    head = m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    assert head["nodeSelector"] == {"kubernetes.io/arch": "amd64", "node.kubernetes.io/instance-type": "ml.m5.xlarge"}
    assert "tolerations" not in head
    render.lint(m, eks_cfg.deployment, eks_cfg.eks.namespace)  # passes


def test_the_linter_refuses_a_head_on_a_gpu_type(eks_cfg, bundle):
    m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None,
                         hp=render.Placement(head_type="ml.g5.xlarge"))
    with pytest.raises(GpuboxError, match="nodeSelector"):
        render.lint(m, eks_cfg.deployment, eks_cfg.eks.namespace)
```

  (Use the config, bundle and image fixtures `test_eks_render.py` already has under whatever names it gives them. `test_eks_hyperpod.py` imports `render`.)

- [x] **Step 2: Run them to verify they fail.** `uv run --group dev pytest tests/unit/test_eks_hyperpod.py tests/unit/test_eks_hardware.py tests/unit/test_eks_render.py 2>&1 | tail -15`. Expected: `AttributeError: module 'gpubox.targets.eks.hyperpod' has no attribute 'pools'`, `TypeError: manifests() got an unexpected keyword argument 'hp'`.

- [x] **Step 3: Write the pick** (in `hyperpod.py`, with `hardware.cpu_amd64` in hardware.py):

```python
# hardware.py
def cpu_amd64(itype: str) -> tuple[int, int] | None:
    """(vCPUs, GiB) of an amd64 CPU type: its hosting row, else its training row (ml.t3.* is one); None otherwise."""
    if (row := allowlist.load().get(itype)) is not None:
        return (row.vcpu, row.memory_gib) if row.gpu is None and row.arch == "amd64" else None
    t = allowlist.training().get(itype)
    return (t["vcpu"], t["memory_gib"]) if t and t["gpu"] is None and t["arch"] == "amd64" else None
```

```python
# hyperpod.py
HEAD_NEEDS = (float(render.HEAD_CPU) + 0.5, int(render.HEAD_MEMORY.removesuffix("Gi")) + 0.5)  # + the autoscaler
WORKER_NEEDS = (float(render.WORKER_CPU), float(render.WORKER_MEMORY_GIB))


def tolerated(taint: dict, tolerations: list[dict]) -> bool:
    """Kubernetes' rule (pure): a toleration with the taint's key (or none, with Exists), an empty or equal effect,
    and Exists or an equal value."""
    for t in tolerations:
        if t.get("key") not in (None, taint["Key"]) or t.get("effect") not in (None, "", taint["Effect"]):
            continue
        if t.get("operator") == "Exists" or t.get("value") == taint.get("Value"):
            return True
    return False


def _shown(taint: dict) -> str:
    return f"{taint['Key']}{'=' + taint['Value'] if taint.get('Value') else ''}:{taint['Effect']}"


def pools(hp: HyperPod) -> dict[str, list[Group]]:
    out: dict[str, list[Group]] = {}
    for g in hp.groups:
        for t in g.types:
            out.setdefault(t, []).append(g)
    return out


def _pool(hp, t, groups, tolerations) -> tuple[int, str | None]:
    """(running nodes of the groups whose every taint is tolerated, why none is usable)."""
    ok = [g for g in groups if all(tolerated(x, tolerations) for x in g.taints)]
    if not ok:
        first = next(x for g in groups for x in g.taints if not tolerated(x, tolerations))
        return 0, f"tainted {_shown(first)}: add it to [eks] tolerations if your team may use this group"
    running = sum(g.running.get(t, 0) for g in ok)
    return running, None if hp.karpenter or running else "no running node and no autoscaling"


def _fits_shape(shape, needs) -> bool:
    return shape[0] * allowlist.CPU_USABLE >= needs[0] and shape[1] * allowlist.CPU_USABLE >= needs[1]


def _no(code: str, hp: HyperPod, what: str, reasons: list[str], fix: str) -> GpuboxError:
    return GpuboxError("preflight", code, f"no instance group of HyperPod cluster {hp.name} fits {what}: "
                       f"{'; '.join(reasons) or 'it has none'}", fix)  # fmt: skip


def _best(ok):
    _, _, t, running = min(ok)
    return t, running


def pick_worker(hp, *, gpu, tolerations, fits, rate, want=None) -> tuple[str, int]:
    """Ruling 42's worker pick (pure): the cheapest usable, fitting, tolerated hosting-catalog type of the right kind,
    then the one with the most running nodes; `want` ([eks] node_selector's type, with or without ml.) narrows it.
    `tolerations`: what the worker will carry ([eks] tolerations, and GPU_TOLERATION first on a GPU worker)."""
    want = want if want is None or want.startswith("ml.") else f"ml.{want}"
    ok, reasons, rows = [], [], allowlist.load()
    for t, groups in sorted(pools(hp).items()):
        if want and t != want:
            continue
        row = rows.get(t)
        running, unusable = _pool(hp, t, groups, tolerations)
        why = ("not in gpubox's hosting catalog" if row is None
               else "not amd64" if row.arch != "amd64"
               else ("a CPU type" if gpu else "a GPU type") if bool(row.gpu) != gpu
               else "too small for the worker" if not gpu and not _fits_shape((row.vcpu, row.memory_gib), WORKER_NEEDS)
               else unusable or fits(t))  # fmt: skip
        if why:
            reasons.append(f"{t}: {why}")
            continue
        ok.append((rate(t) if rate(t) is not None else float("inf"), -running, t, running))
    if not ok:
        raise _no("hyperpod-no-group", hp, "the worker", reasons or [f"{want}: no group"],
                  "add an instance group that fits, tolerate its taints in [eks] tolerations, or name one of the "
                  "cluster's types in [eks] node_selector (node.kubernetes.io/instance-type)")  # fmt: skip
    return _best(ok)


def pick_head(hp, *, rate) -> tuple[str, int]:
    ok, reasons = [], []
    for t, groups in sorted(pools(hp).items()):
        shape = hardware.cpu_amd64(t)
        running, unusable = _pool(hp, t, groups, [])  # the head tolerates nothing
        why = ("not an amd64 CPU type gpubox knows" if shape is None
               else "too small for the head" if not _fits_shape(shape, HEAD_NEEDS) else unusable)  # fmt: skip
        if why:
            reasons.append(f"{t}: {why}")
            continue
        ok.append((rate(t) if rate(t) is not None else float("inf"), -running, t, running))
    if not ok:
        raise _no("hyperpod-no-head-group", hp, "the Ray head", reasons, "the cluster needs an untainted amd64 CPU "
                  "instance group (ml.t3.large or larger) for the Ray head; ask your cluster admin")  # fmt: skip
    return _best(ok)


def placed(cfg, itype):
    eks = cfg.eks
    return dataclasses.replace(cfg, eks=dataclasses.replace(
        eks, node_selector={**eks.node_selector, hardware.INSTANCE_LABEL: itype}))
```

  (`hyperpod.py` imports `render`, `hardware` and `allowlist`. render imports neither hyperpod nor target, so there is no cycle.)

- [x] **Step 4: `row_for` and render.**
  - `hardware.row_for`: `return rows.get(ec2 if ec2.startswith("ml.") else f"ml.{ec2}")`.
  - `render.Placement` (above, beside `AMD64`). `_template(..., hp=None)`: for `role == "head"` with `hp`, `spec["nodeSelector"] = {**AMD64, hardware.INSTANCE_LABEL: hp.head_type}` (render imports `INSTANCE_LABEL` and `cpu_amd64` from `hardware`, which imports only allowlist). `rayservice`, `manifests` and `llm_manifests` pass `hp` through.
  - `_gpu_problem` (709-728): the head's selector is `AMD64`, or `AMD64` plus `INSTANCE_LABEL` naming a type `hardware.cpu_amd64` accepts.
- [x] **Step 5: `plan_deploy` places them.** Move the LLM image above the pick (the code computes it inside the vLLM branch today, target.py:554, review M7): `llm_image = images.in_region(images.engine(render.LLM_KEY), region).uri if p.sel.engine == "vllm" else None`, and the vLLM branch uses it. Then, after `preflight.refusals(...)` and before the render branch:

```python
placement = None
if hp is not None:
    own = hardware.row_for(eks.node_selector)  # the person's own type, as gpu_worker reads it (review M9)
    gpu = (p.sel.accelerator == "gpu" or cfg.gpus is not None or p.sel.engine == "vllm"
           or bool(own is not None and own.gpu))  # fmt: skip
    rate = lambda t: (r := allowlist.cluster_rate(t, region)) and r["usd"]  # noqa: E731  Task 4's; None until then

    def fits(t: str) -> str | None:
        probe = hyperpod.placed(cfg, t)
        try:
            if p.sel.engine == "vllm":
                llm_render(dataclasses.replace(ctx, app=probe), p, image=llm_image, fetch=fetch, s3=s3)
            else:
                gpu_worker(probe, p)
        except GpuboxError as e:
            return e.cause
        return None

    tols = [*([render.GPU_TOLERATION] if gpu else []), *eks.tolerations]
    worker, w_running = hyperpod.pick_worker(hp, gpu=gpu, tolerations=tols, fits=fits, rate=rate,
                                             want=eks.node_selector.get(hardware.INSTANCE_LABEL))  # fmt: skip
    head, h_running = hyperpod.pick_head(hp, rate=rate)  # both counts feed Task 4's money lines
    cfg = hyperpod.placed(cfg, worker)
    ctx = dataclasses.replace(ctx, app=cfg)
    placement = render.Placement(head_type=head)
```

  Then pass `hp=placement` to `render.manifests` and `llm_render` (which passes it to `render.llm_manifests`). On HyperPod, drop `gpu_worker`'s `eks-gpu` line (it says "Karpenter picks the node, not gpubox; price unknown", wrong here). Task 4 adds the money line. Until Task 4 merges, `rate` is a local that returns None, so the pick ranks by running nodes. Task 4 swaps in `allowlist.cluster_rate`.
- [x] **Step 6: Run the tests to verify they pass.** `uv run --group dev pytest tests/unit/test_eks_hyperpod.py tests/unit/test_eks_hardware.py tests/unit/test_eks_render.py tests/unit/test_eks_llm.py 2>&1 | tail -15`.
- [x] **Step 7: Gate and commit.** `make lint`, `make test 2>&1 | tail -20`. Commit: `feat(eks): size HyperPod instance groups with the instance catalog`.

**Acceptance:** on the recorded shapes, the worker lands on the cheapest usable, fitting and tolerated type. Ray and vLLM go through the same `gpu_worker`/`llm_render` plain EKS runs, and the pick checks each CPU type against the worker's size. The head lands on an untainted CPU type. No group taint is tolerated unless the person said so, or unless it is `nvidia.com/gpu` on a GPU worker. Every refusal names each type and why. Plain-EKS renders are byte-for-byte as before (the existing render tests stay green unchanged).

---

### Task 3: Node health, and the Kueue warning

Controller ruling on review C1, option (b): gpubox renders no Kueue label in M4c and has no `not-admitted` path (ruling 43, with the reason in Facts KQ1-KQ3). This task adds the health affinity and one warning.

**Files:**
- Modify `src/gpubox/targets/eks/render.py` (`HEALTH`, `DEEP_HEALTH`, `HEALTH_AFFINITY`, `_POD`'s `affinity`, `lint`), `src/gpubox/targets/eks/preflight.py` (`kueue_note`, `kueue_of`), `src/gpubox/targets/eks/apply.py:84-121, 220-259` (the health hint) and `src/gpubox/targets/eks/target.py`, where `plan_deploy` adds the note on HyperPod. Modify `skills/gpubox-deploy/references/eks.md` (the HyperPod paragraph, the Kueue note, the optional read right).
- Create: `tests/integration/k3d/test_k3d_hyperpod.py`.
- Modify: `tests/kube_harness.py`, which gains `label_node(cluster, node, labels) -> dict` and its restore. The call returns the old labels, and it is refused unless `cluster.owned`.
- Test: `tests/unit/test_eks_render.py`, `tests/unit/test_eks_preflight.py`, `tests/unit/test_eks_apply.py`.

**Interfaces:**
- Consumes: Task 2's `render.Placement` and `hp=` plumbing, `Kube.get` (`--ignore-not-found`: NotFound is None), `kube.classify`'s `kubectl-failed` and `forbidden` codes, and `apply.unschedulable(events, pods, *, schedule_s, rs)`.
- Produces:
  - `render.HEALTH = "sagemaker.amazonaws.com/node-health-status"`, `render.DEEP_HEALTH = "sagemaker.amazonaws.com/deep-health-check-status"`, `render.HEALTH_AFFINITY: dict`.
  - `preflight.kueue_of(found: dict | None, error: GpuboxError | None) -> str` (pure: `"queue"`, `"served"`, `"none"` or `"unread"`), `preflight.kueue_lines(state: str, namespace: str) -> list[dict]` (pure), and `preflight.kueue_note(kube: Kube) -> tuple[list[dict], str]` (one read: the lines and the state).

- [x] **Step 1: Write the failing unit tests.**

```python
# tests/unit/test_eks_render.py
def test_hyperpod_pods_get_the_health_affinity(eks_cfg, bundle):
    m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None,
                         hp=render.Placement(head_type="ml.m5.xlarge"))
    cluster = m[-1]["spec"]["rayClusterConfig"]
    for t in (cluster["headGroupSpec"]["template"], cluster["workerGroupSpecs"][0]["template"]):
        assert t["spec"]["affinity"] == render.HEALTH_AFFINITY
    render.lint(m, eks_cfg.deployment, eks_cfg.eks.namespace)


def test_no_kueue_label_is_ever_rendered(eks_cfg, bundle):
    for hp in (None, render.Placement(head_type="ml.m5.xlarge")):
        m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None, hp=hp)
        assert "kueue.x-k8s.io" not in json.dumps(m)


@pytest.mark.parametrize("breaker", [
    lambda rs: rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"].__setitem__("affinity", {"podAntiAffinity": {}}),
    lambda rs: rs["metadata"]["labels"].__setitem__("kueue.x-k8s.io/queue-name", "q"),  # off the shape: refused
])
def test_the_linter_pins_the_affinity_and_refuses_kueue_labels(eks_cfg, bundle, breaker):
    m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None,
                         hp=render.Placement(head_type="ml.m5.xlarge"))
    breaker(m[-1])
    with pytest.raises(GpuboxError, match="lint"):
        render.lint(m, eks_cfg.deployment, eks_cfg.eks.namespace)
```

```python
# tests/unit/test_eks_preflight.py
NO_TYPE = GpuboxError("preflight", "kubectl-failed", 'could not read: error: the server doesn\'t have a resource type '
                      '"localqueues"', "")  # kubectl's own words, as kube.classify wraps them


def test_kueue_read_classifies_found_absent_and_unserved():
    assert preflight.kueue_of({"metadata": {"name": "gpubox-test-localqueue"}}, None) == "queue"
    assert preflight.kueue_of(None, None) == "served"  # NotFound with the CRD served: Kueue runs, no queue here
    assert preflight.kueue_of(None, NO_TYPE) == "none"
    assert preflight.kueue_of(None, GpuboxError("preflight", "forbidden", "...", "")) == "unread"


@pytest.mark.parametrize(("state", "codes"), [("queue", ["kueue-not-used"]), ("served", ["kueue-not-used"]),
                                              ("unread", ["queue-unread"]), ("none", [])])
def test_the_kueue_note_says_gpubox_doesnt_submit_through_kueue(state, codes):
    notes = preflight.kueue_lines(state, "gpubox-test")
    assert [n["code"] for n in notes] == codes
    assert all("doesn't submit through Kueue" in n["message"] for n in notes)
```

  (`kueue_lines(state, namespace) -> list[dict]` is the pure half of `kueue_note`.)

```python
# tests/unit/test_eks_apply.py
def test_the_affinity_hint_names_the_node_health_label():
    ev = [{"reason": "FailedScheduling",
           "message": "0/3 nodes are available: 3 node(s) didn't match Pod's node affinity/selector."}]
    e = apply.unschedulable(ev, [], schedule_s=1, rs=HYPERPOD_RS)  # a request rendered with HEALTH_AFFINITY
    assert "node-health-status" in e.fix
    assert "node-health-status" not in apply.unschedulable(ev, [], schedule_s=1, rs=PLAIN_RS).fix
```

- [x] **Step 2: Run them to verify they fail.** `uv run --group dev pytest tests/unit/test_eks_render.py tests/unit/test_eks_preflight.py tests/unit/test_eks_apply.py -k "hyperpod or kueue or affinity" 2>&1 | tail -15`.

- [x] **Step 3: Implement.**
  - `render.py`:

```python
HEALTH, DEEP_HEALTH = "sagemaker.amazonaws.com/node-health-status", "sagemaker.amazonaws.com/deep-health-check-status"
HEALTH_AFFINITY = {"nodeAffinity": {  # the HyperPod CLI's own (command_constants.py:19-23)
    "requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [
        {"matchExpressions": [{"key": HEALTH, "operator": "In", "values": ["Schedulable"]}]}]},
    "preferredDuringSchedulingIgnoredDuringExecution": [
        {"weight": 100, "preference": {"matchExpressions": [{"key": DEEP_HEALTH, "operator": "In", "values": ["Passed"]}]}}]}}
```

    `_POD["spec"]["affinity"]` gets the shape of `HEALTH_AFFINITY` (its dicts and lists of `SCALAR`). `_template` sets `spec["affinity"] = copy.deepcopy(HEALTH_AFFINITY)` when `hp`. `_lint_rayservice`: each template's `affinity` is absent or `== HEALTH_AFFINITY`. The labels' shape stays `_LABELS`, so any Kueue label is refused as off the shape. The affinity sits inside `rayClusterConfig`, so `cluster_hash` already changes with it.
  - `preflight.kueue_note(kube)`: one `kube.get("localqueues.kueue.x-k8s.io", f"{kube.namespace}-localqueue")`, which takes the served preferred version (review M12, and Kueue serves `v1beta2` today). A `GpuboxError` goes to `kueue_of`. Code `forbidden` is `"unread"`. A `kubectl-failed` whose cause holds "doesn't have a resource type" is `"none"`. Anything else re-raises. `kueue_lines(state, ns)` gives ruling 43's words. There is no `kube.explains` change and no `RIGHTS` change: the read is optional, and Forbidden only warns.
  - `target.plan_deploy` on HyperPod: `k_lines, k_state = preflight.kueue_note(kube)` after `preflight.read`. The lines join `warnings`, and `k_state` reaches Task 4's money lines.
  - `HINTS`' affinity line: when the plan's RayService carries `HEALTH_AFFINITY`, its fix starts "no Schedulable node (sagemaker.amazonaws.com/node-health-status) matches: HyperPod may be checking or replacing the group's nodes; or ". `unschedulable` already gets `rs`, the request.
  - `eks.md`, a "HyperPod" paragraph: gpubox finds the HyperPod cluster itself (the three read actions). Pods go only to Schedulable nodes. A group's own taints must be in `[eks] tolerations` for gpubox to use it (ruling 42). Under Kueue, gpubox warns that it doesn't submit through the queue. The rights paragraph adds "on HyperPod, `get localqueues.kueue.x-k8s.io` (optional; without it the plan warns `queue-unread`)" (review M13).

- [x] **Step 4: The k3d test** (`tests/integration/k3d/test_k3d_hyperpod.py`, on the per-session k3d cluster with real KubeRay, `pytestmark = pytest.mark.network`). Module setup on the owned cluster only, restored in `finally`: `kh.label_node(cluster, <the k3d node>, {"sagemaker.amazonaws.com/node-health-status": "Schedulable", "node.kubernetes.io/instance-type": "ml.m5.xlarge"})`. Each test builds its plan by hand, as `test_k3d_s3.py:124` does, with `render.manifests(..., hp=render.Placement("ml.m5.xlarge"))`:
  1. `test_a_hyperpod_render_serves_on_the_healthy_node`: deploy reaches `ready` and the smoke passes. The head and the worker sit on the labelled node and carry `HEALTH_AFFINITY`. `down` leaves nothing.
  2. `test_no_schedulable_node_is_unschedulable_with_the_health_fix`: the test relabels the node `UnschedulablePendingReboot`. Deploy fails `capacity`/`unschedulable` with the health fix at `schedule_s=60`. Then `down`.
  3. `test_the_kueue_read_on_a_cluster_without_kueue`: `preflight.kueue_note` on k3d (no Kueue CRD) returns no lines, so the real kubectl wording "doesn't have a resource type" is pinned.
  - Run: `PYTEST_ADDOPTS="-k hyperpod" make test-k3d 2>&1 | tail -20`. $0 apart from the read-only ECR token.
- [x] **Step 5: Run the unit tests to verify they pass**, then the k3d module.
- [x] **Step 6: Gate and commit.** `make lint`, `make test 2>&1 | tail -20`, the k3d module above. Commit: `feat(eks): HyperPod node-health affinity; warn under Kueue`.

**Acceptance:** on k3d with real KubeRay, a HyperPod-shaped render serves on a Schedulable node and an unhealthy node gives the health fix. No manifest ever carries a Kueue label, and the linter refuses one. A namespace under Kueue gets `kueue-not-used`, and a cluster without Kueue gets nothing.

---

### Task 4: The card's money lines, the `Cluster:` rates and the receipt

**Files:**
- Modify `scripts/sagemaker_rates.py:34-35, 169-245` (the `Cluster` usage type, the `ClusterInstanceType` enum, `build`'s cluster rates) and `src/gpubox/targets/sagemaker/instances.json`, which `sagemaker_rates.py write` regenerates: rates only, every row unchanged. Modify `src/gpubox/targets/sagemaker/allowlist.py` (`cluster_rate`), `src/gpubox/targets/eks/hyperpod.py` (`money_lines`), `src/gpubox/targets/eks/target.py` (the pick's `rate`, the lines), `src/gpubox/targets/eks/teardown.py:118-123, 210-` (`receipt(..., gpus=0, hyperpod=False)`) and the interfaces doc's receipt fields.
- Test: `tests/unit/test_sagemaker_rates.py`, `tests/unit/test_catalog.py`, `tests/unit/test_eks_hyperpod.py`, `tests/unit/test_eks_teardown.py`.

**Interfaces:**
- Consumes: Task 2's `pick_worker`/`pick_head` results, and `allowlist._data()`.
- Produces: `allowlist.cluster_rate(itype: str, region: str) -> dict | None` (`{"usd": float, "source": "static <region> HyperPod rate", "as_of": str}`), `hyperpod.money_lines(hp: HyperPod, *, worker: str, worker_running: int, head: str, head_running: int, gpus: int, kueue: str, region: str) -> list[dict]` (`kueue` is Task 3's state, `"queue"`, `"served"`, `"none"` or `"unread"`), and `teardown.receipt(st, left, *, gpus: int = 0, hyperpod: bool = False) -> dict`.

- [x] **Step 1: Write the failing tests.**

```python
# tests/unit/test_sagemaker_rates.py
def product(usage: str, usd: str) -> dict:  # the GetProducts PriceList item shape the existing tests use
    return {"product": {"attributes": {"usagetype": f"USE1-{usage}"}},
            "terms": {"OnDemand": {"x": {"priceDimensions": {"y": {"unit": "Hrs", "pricePerUnit": {"USD": usd}}}}}}}


def test_cluster_rates_read_the_cluster_usage_type():
    got = sagemaker_rates.rates_in([product("Cluster:ml.g5.xlarge", "1.408"), product("Host:ml.g5.xlarge", "1.408")],
                                   "cluster")
    assert got == {"ml.g5.xlarge": 1.408}


def test_build_writes_cluster_rates_for_cluster_types_only(raw_reads):  # the existing build fixture, plus "cluster"
    table = sagemaker_rates.build(raw_reads, ENUMS, "2026-10-25", ACCOUNT_QUOTAS, cluster_types=["ml.g5.xlarge"])
    assert table["rates"]["us-east-1"]["cluster"] == {"ml.g5.xlarge": {"usd": 1.408, "as_of": "2026-10-25"}}
    assert "cluster" not in {k for k in table if k != "rates"}  # rates only: no row table
```

```python
# tests/unit/test_eks_hyperpod.py
def test_static_groups_say_billed_by_the_cluster():
    lines = hyperpod.money_lines(STATIC, worker="ml.g5.xlarge", worker_running=1, head="ml.m5.xlarge", head_running=1,
                                 gpus=1, kueue="none", region="us-east-1")
    (line,) = lines
    assert line["code"] == "hyperpod-static" and "billed by the HyperPod cluster whether this runs or not" in line["message"]


@pytest.mark.parametrize("kueue", ["queue", "served"])
def test_karpenter_says_may_add_at_the_rate_and_the_quota_line_follows_kueue(kueue):
    lines = hyperpod.money_lines(KARPENTER, worker="ml.g5.xlarge", worker_running=0, head="ml.m5.xlarge", head_running=0,
                                 gpus=1, kueue=kueue, region="us-east-1")
    assert [x["code"] for x in lines] == ["hyperpod-karpenter", "hyperpod-quota"]
    assert "may add up to 1 x ml.g5.xlarge at $" in lines[0]["message"] and "for the head" in lines[0]["message"]
    assert "stop gives it back, idle doesn't" in lines[1]["message"]
```

```python
# tests/unit/test_eks_teardown.py
def test_a_hyperpod_receipt_has_gpu_hours_and_no_usd(st_with_header_two_hours_ago):
    r = teardown.receipt(st_with_header_two_hours_ago, [], gpus=1, hyperpod=True)
    assert r["usd"] == "unknown" and 1.99 <= r["gpu_hours"] <= 2.01
    assert "gpu_hours" not in teardown.receipt(st_with_header_two_hours_ago, [])
```

  `test_catalog.py`: `allowlist.cluster_rate("ml.g5.xlarge", "us-east-1")["usd"] > 0` on the regenerated table, and `cluster_rate("ml.nope", "us-east-1") is None`.

- [x] **Step 2: Run them to verify they fail.** `uv run --group dev pytest tests/unit/test_sagemaker_rates.py tests/unit/test_catalog.py tests/unit/test_eks_hyperpod.py tests/unit/test_eks_teardown.py 2>&1 | tail -15`.

- [x] **Step 3: Implement.**
  - `sagemaker_rates.py` gains `USAGE = {"hosting": "Host", "training": "Train", "cluster": "Cluster"}` and `CLUSTER_ENUM = "ClusterInstanceType"`. `cluster_types()` reads that enum from botocore's SageMaker model as `enums()` does. `build(raw, enums, today, account_quotas, cluster_types=())` adds, per region, `rates[region]["cluster"] = {t: {"usd": r, "as_of": today} for t, r in sorted(raw["rates"][region]["cluster"].items()) if t in cluster_types}`. `enums()` stays hosting and training only, so the script builds no row table for `cluster`. `main`/`differences` pass `cluster_types()`. `read()` already loops `USAGE`, so it reads the cluster kind: one more GetProducts query per region.
  - Regenerate: `uv run --group dev --group spike python scripts/sagemaker_rates.py write 2>&1 | tail -3` ($0, read-only Pricing, EC2 and Service Quotas reads under `GPUBOX_AWS_RO_PROFILE`). Then `git diff --stat` shows only `instances.json`'s rates changing: new `cluster` tables, and hosting and training rates that move only by their dates. If anything else moved, stop and report it to the main session, because a catalog refresh is its own change.
  - `allowlist.cluster_rate(itype, region)`: `r = _data()["rates"].get(region, {}).get("cluster", {}).get(itype)`. Without it, `None`. With it, `{"usd": r["usd"], "source": f"static {region} HyperPod rate", "as_of": r["as_of"]}`.
  - `hyperpod.money_lines(...)` (ruling 44's three lines, with `hyperpod-quota` when `kueue` is `"queue"` or `"served"`). In `target.plan_deploy`, the pick's `rate` becomes `allowlist.cluster_rate`'s `usd`. It passes the running counts `pick_worker` and `pick_head` return, and Task 3's Kueue state. The lines go into `warnings` after the GPU lines.
  - `teardown.receipt(st, left, *, gpus=0, hyperpod=False)`: with `hyperpod and gpus`, `gpu_hours = round(hours(header ts, now) * gpus, 2)`. `down` passes `hyperpod=bool(plan.get("hyperpod_arn") or (st.header or {}).get("hyperpod_arn"))` and `gpus` from the last plan's RayService worker request (`state.last_plan(dep)`, its `requests.nvidia.com/gpu`, 0 when absent). The interfaces doc's receipt gains `gpu_hours` ("an upper bound: the window's hours x the worker's GPUs; workers scale to zero").
- [x] **Step 4: Run the tests to verify they pass.**
- [x] **Step 5: Gate and commit.** `make lint`, `make test 2>&1 | tail -20`. Commit: `feat(eks): HyperPod's money lines, Cluster rates and the GPU-hours receipt`.

**Acceptance:** the card states the static or Karpenter cost and the quota line, priced from the table's `Cluster:` rate with its date. `price_per_hour` stays "unknown". The receipt's `gpu_hours` appears only on HyperPod.

---

### Task 5: The linter, the Never list, status and doctor

**Files:**
- Modify `src/gpubox/targets/eks/hyperpod.py` (`health_of`), `src/gpubox/targets/eks/status.py:69-99`, `src/gpubox/events.py` (the status schema's `hyperpod`), `src/gpubox/cli.py:2264-2266` (`status_lines`, for the group and its node health), `src/gpubox/doctor.py:218-285` and `tests/unit/test_doctor.py:389-`, where `ALLOWED_IMPORTS` gains `gpubox.targets.eks.hyperpod`. Modify `skills/gpubox-deploy/SKILL.md` (Never list) and `skills/gpubox-deploy/references/eks.md`.
- Test: `tests/unit/test_eks_render.py`, `tests/unit/test_eks_status.py`, `tests/unit/test_doctor.py`, `tests/unit/test_skill.py`, `tests/integration/local/test_cli_eks.py`.

**Interfaces:**
- Consumes: Task 1's `lookup`, `hyperpod_of` and `Group`, and `doctor.check`, `doctor.skip` and `doctor.guarded`.
- Produces: `hyperpod.health_of(hp: HyperPod, itype: str | None, nodes: list[dict]) -> dict` (the one signature, review M14), which is pure and gives `{"cluster", "group", "type", "nodes": {status: count}}`. Also `hyperpod.health(hyperpod_arn: str, itype: str | None) -> dict`, which reads `DescribeCluster` and `ListClusterNodes`, and gives `{"unread": cause}` for a failed read. Also the pure `doctor.hyperpod_check(hp: HyperPod | None, notes: list[dict]) -> dict` and `doctor.autoscaling_check(hp: HyperPod | None) -> dict`. `version_check`'s warning names the support cost.

- [x] **Step 1: Write the failing tests.**

```python
# tests/unit/test_eks_render.py
@pytest.mark.parametrize("kind", ["RayDashboardConnection", "HyperpodRayEndpointAccessStrategy", "InferenceEndpointConfig",
                                  "Ingress", "Service"])
def test_the_linter_refuses_hyperpods_exposing_kinds(eks_cfg, bundle, kind):
    m = render.manifests(eks_cfg, image=CPU_IMAGE, bundle=bundle, env={}, fetch=None)
    extra = {"apiVersion": "v1", "kind": kind, "metadata": {"name": f"gpubox-{eks_cfg.deployment}",
                                                            "namespace": eks_cfg.eks.namespace}}
    with pytest.raises(GpuboxError, match="lint"):
        render.lint([*m, extra], eks_cfg.deployment, eks_cfg.eks.namespace)
```

```python
# tests/unit/test_eks_hyperpod.py
def test_health_of_counts_the_workers_type_nodes_by_status():
    hp = hyperpod.hyperpod_of(load("describe_cluster_static.json"), NODES)
    h = hyperpod.health_of(hp, "ml.g5.xlarge", NODES)
    assert h == {"cluster": hp.name, "group": "gpu-a, gpu-b", "type": "ml.g5.xlarge", "nodes": {"Running": 2}}
```

  (`health_of` counts the node summaries of that type's groups by `InstanceStatus.Status`. `health(arn, itype)` makes the two reads with `hyperpod.READ_CONFIG` (`QUICK_READ`, review I6) and catches `OSError` as `lookup` does.)

  The recorded shapes move into one small helper, `tests/hyperpod_shapes.py` (`load`, `NODES`, `STATIC`, `KARPENTER`, `EKS`), which `test_eks_hyperpod.py` and `test_doctor.py` import. Neither test module imports the other (review M14).

```python
# tests/unit/test_doctor.py
from tests.hyperpod_shapes import KARPENTER, STATIC

def test_hyperpod_check_names_the_cluster_or_the_missing_reads():
    assert doctor.hyperpod_check(STATIC, [])["status"] == "ok"
    assert doctor.hyperpod_check(None, [])["status"] == "ok"  # "not a HyperPod cluster": plain EKS
    unread = doctor.hyperpod_check(None, [hyperpod.unread("AccessDeniedException")])
    assert unread["status"] == "warn" and "sagemaker:ListClusterNodes" in unread["detail"]


def test_autoscaling_check_says_static_or_karpenter():
    assert "Karpenter" in doctor.autoscaling_check(KARPENTER)["detail"]
    assert "static" in doctor.autoscaling_check(STATIC)["detail"]
    assert doctor.autoscaling_check(None)["status"] == "skip"


def test_extended_support_names_its_cost():
    w = doctor.version_check("1.31", {"versionStatus": "EXTENDED_SUPPORT", "endOfStandardSupportDate": None})
    assert w["status"] == "warn" and "$0.60/h" in w["detail"] and "$0.10/h" in w["detail"]
```

  `test_skill.py`: the Never list names `RayDashboardConnection`, `HyperpodRayEndpointAccessStrategy`, "Ray Endpoint Operator" and `AmazonSagemakerHyperpodInferencePolicy`. `test_eks_status.py`: the status document with a `hyperpod` entry validates against the status schema, and `status_lines` prints `hyperpod <cluster>: group gpu-a, gpu-b (ml.g5.xlarge), nodes Running 1`.

- [x] **Step 2: Run them to verify they fail.**

- [x] **Step 3: Implement.**
  - The linter needs no code change: `lint`'s kind check (render.py:676-680) already refuses any kind outside `KINDS`. The test pins it.
  - `SKILL.md` Never list, one line: "Never create a RayDashboardConnection or a HyperpodRayEndpointAccessStrategy, never install the HyperPod Ray Endpoint Operator, and never ask for or use the AmazonSagemakerHyperpodInferencePolicy access policy: each makes the Ray dashboard or jobs reachable, or grants far more than gpubox needs." `eks.md`'s **Never** line gets the same names. Check the SKILL.md size cap `test_skill.py` enforces.
  - `status.status`: when `header.get("hyperpod_arn")`, `doc["hyperpod"] = hyperpod.health(header["hyperpod_arn"], <the live RayService's worker nodeSelector instance type>)`. The status schema: `"hyperpod": {"type": "object"}`. `status_lines`: one line after the workers.
  - `doctor.eks_checks`: after `kubernetes-version`, `hp, notes = hyperpod.lookup(arn, profile)` (a `GpuboxError` such as `hyperpod-not-in-service` becomes `failed("hyperpod", e)`), then `hyperpod_check(hp, notes)` and `autoscaling_check(hp)`. Add both names to `later` for the skip paths. `kuberay_check`'s fix also cites AWS's page (ruling 45). `version_check`'s warning detail: "extended support bills the control plane $0.60/h instead of $0.10/h" (research 2.1).
  - `eks.md`: doctor's two new checks in its doctor paragraph, and one line on `amd64-pool-unseen`: on Auto Mode without the built-in general-purpose pool the plan warns that it can't see an amd64 CPU pool. A NodePool of your own that allows amd64 makes the warning harmless (review M15). The shared EKS test cluster runs its own NodePools, so its plans will carry this note. Task 7 Step 9 checks that `test_eks_e2e.py` and `test_eks_m4b.py` assert warnings by code, not as a whole list, and fixes any that compare the whole list.
- [x] **Step 4: Local CLI test** (`tests/integration/local/test_cli_eks.py`): `gpubox doctor --context <k3d-style context> -n gpubox-test --json` lists `hyperpod` and `autoscaling` as `skip`/`ok` for a non-ARN context, and makes no AWS call (the offline guard would fail it).
- [x] **Step 5: Run the tests to verify they pass.**
- [x] **Step 6: Gate and commit.** `make lint`, `make test 2>&1 | tail -20`. Commit: `feat(eks): HyperPod in status and doctor; the exposing kinds on the Never list`.

**Acceptance:** the linter test pins the three HyperPod kinds. `status` shows the group's node health. `doctor` shows the cluster, its autoscaling mode, KubeRay and the version's support cost.

---

### Task 6: The reaper and the frame's teardown order

**Files:**
- Modify `tests/reaper/reap.py` (`ORDER`, `_classify`, `find`'s sweeps, `_delete`'s two kinds, `_gone`, `reap`'s deadline, the module docstring), `tests/integration/aws/test_t2_harness.py` (its offline checks) and `docs/verification.md` ("Reaper": the frame's kinds and order).

**Interfaces:**
- Consumes: the reaper's `ORDER`, `_classify(arn) -> (kind, name)`, `_wanted(app, run_id, include_fixtures)`, `matches_run(name, run_id)`, `find`, `_delete`, `_gone`, `reap`, `verdict`.
- Produces: kind `"hyperpod-cluster"`, `FRAME_PREFIX = "gpubox-test-hp-"`, `ROLE_PREFIXES = ("gpubox-test-", "gpubox-eks-hp-")` and `DEADLINES = {"hyperpod-cluster": 1800, "frame-stack": 2700}`, which the pure `deadline_of(item) -> int` reads. Also the pure `hyperpod_log_groups(names: list[str], run_id: str | None) -> list[str]` and `frame_vpc_enis(enis: list[dict]) -> list[str]` (the `available` ones).

- [x] **Step 1: Write the failing offline checks** (in `test_t2_harness.py`, run by `make test-tooling`):

```python
def test_frame_kinds_are_classified_and_ordered():
    hp = "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"
    assert reap._classify(hp) == ("hyperpod-cluster", hp)
    stack = "arn:aws:cloudformation:us-east-1:123456789012:stack/gpubox-test-hp-r1/0000"
    assert reap._classify(stack) == ("stack", "gpubox-test-hp-r1")
    order = [reap.ORDER.index(k) for k in ("hyperpod-cluster", "stack", "log-group", "ecr-repository", "iam-role")]
    assert order[0] < order[1]  # HyperPod's DeleteCluster before the frame (AWS: HyperPod first, then EKS)
    assert order[-1] == max(order)  # roles last, as today


def test_the_frame_stack_and_the_hyperpod_cluster_get_long_deadlines():
    assert reap.deadline_of({"kind": "hyperpod-cluster", "name": "x"}) == 1800
    assert reap.deadline_of({"kind": "stack", "name": "gpubox-test-hp-r1"}) == 2700
    assert reap.deadline_of({"kind": "stack", "name": "gpubox-test-bench-r1"}) == reap.DEADLINE_S


def test_role_and_log_group_sweeps_take_only_test_names():
    assert reap.hyperpod_log_groups(["/aws/sagemaker/Clusters/gpubox-test-hp-r1/abcdefghijkl",
                                     "/aws/sagemaker/Clusters/team-prod/abcdefghijkl",
                                     "/aws/sagemaker/Clusters/gpubox-test-hp-r2/zzzzzzzzzzzz"], "r1") == [
        "/aws/sagemaker/Clusters/gpubox-test-hp-r1/abcdefghijkl"]
    assert len(reap.hyperpod_log_groups(["/aws/sagemaker/Clusters/gpubox-test-hp-r1/a",
                                         "/aws/sagemaker/Clusters/gpubox-test-hp-r2/b"], None)) == 2  # --all-test
    assert all(p.startswith("gpubox-") for p in reap.ROLE_PREFIXES) and "gpubox-eks-hp-" in reap.ROLE_PREFIXES


def test_only_available_enis_go():
    enis = [{"NetworkInterfaceId": "eni-1", "Status": "available"}, {"NetworkInterfaceId": "eni-2", "Status": "in-use"}]
    assert reap.frame_vpc_enis(enis) == ["eni-1"]
```

  The role sweep's existing test for `gpubox-test-` roles gains more roles. It takes a `gpubox-eks-hp-<run>-s3` role with a `test-<run>` tag. It keeps one without a tag. It never matches an untagged `gpubox-eks-<prod-id>`.

- [x] **Step 2: Run them to verify they fail.** `make test-tooling 2>&1 | tail -15`.

- [x] **Step 3: Implement.**
  - `ORDER`: `"hyperpod-cluster"` first. `"stack"` moves to just after it (before `log-group`, `ecr-repository`, `s3-prefix`), so the frame goes before its leftovers' sweeps. Check that no existing stack kind (the benchmark spike's `gpubox-test-*` roles stack, the `gpubox-ft-spike` fixture) depends on going after them, and keep `iam-role` last.
  - `_classify`: `":sagemaker:"` with resource type `cluster` is `("hyperpod-cluster", arn)`.
  - `_delete` for `hyperpod-cluster`: `smc.delete_cluster(ClusterName=item["arn"])`. The loop retries a `ConflictException` while the cluster is Deleting. `_delete` for a `stack` named `FRAME_PREFIX*` starts from `describe_stack_resources`. It takes the `AWS::EKS::Cluster` physical name, lists the associations and calls `delete_pod_identity_association` for each. A `ResourceNotFoundException` once EKS is gone is fine. It takes the `AWS::EC2::VPC` physical ID, calls `describe_network_interfaces` with filter `vpc-id`, then `delete_network_interface` for `frame_vpc_enis`. Then `delete_stack` as today, which also re-issues a `DELETE_FAILED` stack.
  - `_gone`: `hyperpod-cluster` is gone when `describe_cluster` raises `ResourceNotFound`. For `stack`, as today.
  - `reap`: `while time.time() - t0 < deadline_of(item) and ...`.
  - `find`: the log-group loop adds prefix `/aws/sagemaker/Clusters/gpubox-test-hp-` through `hyperpod_log_groups` (the cluster name segment is `gpubox-test-hp-<run>`, ruling 46). `_role_sweep` uses `ROLE_PREFIXES` (the stack-parameters hold applies to both).
  - Module docstring: the frame's paragraph (what each kind is, its order, AWS's "delete HyperPod first, then EKS", and that the stack takes the EKS cluster, its add-ons and access entries, the SSM instance, the endpoints, the VPC, the security group and the frame's roles).
  - `docs/verification.md` "Reaper": the frame's order as built, that `--verify` fails on each, and the one thing it can't see. A Pod Identity role `gpubox-eks-hp-<run>-s3` whose session died between `create-role` and `tag-role` is untagged, so `Frame.down` deletes it by its exact name (review M6).
- [x] **Step 4: Run them to verify they pass.** `make test-tooling 2>&1 | tail -15`.
- [x] **Step 5: Gate and commit.** `make lint`, `make test 2>&1 | tail -20`. Commit: `test(reaper): the HyperPod cluster and the private frame, in teardown order`.

**Acceptance:** the reaper finds a `test-*` HyperPod cluster and a frame stack by tag. It deletes them first and in that order, with their pre-step. It waits for each within its deadline. `--verify` fails and names either one while it exists. The reaper never matches anything outside `gpubox-test-*` names and `test-*` tags.

---

### Task 7: The real HyperPod rung

Required (human, 2026-10-22: "i want you to test in real eks hyperpod cluster later"), at the end of the milestone, only in the SageMaker test account (human, 2026-10-25), us-east-1 only, fully private (ruling 20). Steps 1-4 cost $0. Steps 5-8 run inside the two billed sessions.

**Files:**
- Create: `tests/hyperpod_frame.py`, `tests/integration/hyperpod/{__init__,conftest}.py`, `frame.yaml`, `test_hp_cpu.py`, `test_hp_gpu.py`, `tests/unit/test_hyperpod_frame.py`, `tests/fixtures/hyperpod/real-*.json` (scrubbed), `docs/spikes/hp/frame.json` and `docs/spikes/hp/results.md`.
- Modify `tests/conftest.py:28-29` for `TIERS["hyperpod"]`. The switches `GPUBOX_TEST_HYPERPOD` and `GPUBOX_TEST_HYPERPOD_GPU` already pass the offline guard by their `GPUBOX_TEST_` prefix (conftest.py:32), so they need no code. Modify `Makefile` (`test-hyperpod`, `test-hyperpod-gpu`, `COV_HP`, and `coverage-finish`'s `$(wildcard ...)` lists gain `$(COV_HP)`), `.env.example` (the two switches, no values that identify anything) and `tests/kube_harness.py` (`frame_cluster(work, kubeconfig, context) -> Cluster` with `owned=True`). Modify `docs/verification.md` (a "HyperPod tier" section), `docs/research/2026-10-22-hyperpod-eks.md` (section 6's answered items), the design spec (sections 12 and 13) and `skills/gpubox-deploy/references/eks.md` (HyperPod as tested).

**Interfaces:**
- Consumes: Tasks 1-6, `kube_harness.confine`, `confined_kubeconfig`, `create_namespace`, `delete_namespace` and `install_kuberay`, the reaper's CLI, `gpubox bootstrap print --eks --json` (M4b), `tests/spike/conftest.py:198`'s `aws_stack` (the kept `gpubox` stack, `stack-users.lock` shared), `t2.locks_for`/`t2.hold` for `gpu.lock`, and `tests/integration/eks/conftest.record`.
- Produces (`tests/hyperpod_frame.py`):
  - `ENDPOINTS: tuple[str, ...]` (the 11 interface endpoints of ruling 46), `HP_SESSION_S = 4 * 3600` and `HP_GPU_S = 2 * 3600`.
  - `private_problems(template: dict) -> list[str]` (pure: each way the template could make something public or reachable).
  - `kubeconfig(*, arn: str, host: str, port: int, ca: str, profile: str, region: str) -> dict` (pure: the 0600 file's document, with entry name = the EKS ARN, `server: https://127.0.0.1:<port>`, `tls-server-name: <host>` and exec `aws eks get-token`).
  - `mirror_list(rendered: str) -> list[str]` (pure: every `image:` in `helm template` output not on an `*.dkr.ecr.*.amazonaws.com` registry).
  - `inventory(session) -> dict` (reads only: counts, never names or IDs of others' resources).
  - `class Frame` with `up() -> None` (each step timed into `self.times`) and `down() -> None` (the harness part of teardown, then the reaper).

- [x] **Step 1: Study InstantStart, never run it.** `git clone --depth 1 https://github.com/haozhx23/HyperPod-InstantStart <start-up>/oss-study/HyperPod-InstantStart` (read-only clone, the "study OSS first" rule). Then read its staging and teardown code: the order it creates EKS, add-ons, the chart and HyperPod in, what it deletes and in what order, what it waits on, and which images or endpoints it needs. Never execute any of it, and copy nothing that makes anything public (its management container's security group "allows public access", research 2.9). Write five or fewer lines of what changed this plan's order or lists into `docs/spikes/hp/results.md` ("InstantStart study").
  - **The SSM forward's bind, before the first run (review M2):** read the Session Manager plugin's port-forwarding source (`aws/session-manager-plugin`, open source, read-only clone, never built from there) or its documentation for the address its local listener binds, and record the answer with its file and line in `results.md`. If it binds anything but loopback, stop: the main session takes it to the human (Q4's rule). Step 5.5's `ss -ltnp` check stays either way.

- [x] **Step 2: The read-only inventory** (`python -m tests.hyperpod_frame --inventory`, admin profile pinned to `GPUBOX_AWS_ACCOUNT` by STS before any call, us-east-1, $0). It prints counts only, and the evidence goes through the same scrub (`sed -E 's/[0-9]{12}/<acct>/g; s/arn:aws[^ ]*/<arn>/g'`):
  - HyperPod clusters (`sagemaker list-clusters`): the count, and whether any is named `gpubox-test-hp-*` (a leftover: run the reaper for its run first). The inventory counts others' clusters. It never describes them further and never touches them.
  - EKS clusters (`eks list-clusters`), VPCs (`ec2 describe-vpcs`), interface endpoints and network interfaces (counts), CloudFormation stacks named `gpubox-test-hp-*`.
  - Quotas by name through Service Quotas (`get_service_quota` on codes found by `list_service_quotas` names, never hard-coded): "VPCs per Region", "Interface VPC endpoints per VPC", "Clusters" (EKS), "ml.m5.xlarge for cluster usage" (`L-E9225B85` on 2026-10-22: 20), "ml.g5.xlarge for cluster usage" (`L-4645950E`: 1), "Total number of instances allowed across SageMaker HyperPod clusters" (`L-3308CCC7`: 30).
  - The tools: `session-manager-plugin --version`, `helm version`, `docker version`, `aws --version`.
  - It stops (exit 1, naming the item) when the VPC count is at its quota, a needed HyperPod quota is below 1 (2 for the GPU run's two groups' total), a `gpubox-test-hp-*` stack or cluster exists, or a tool is missing. The main session then asks the human. It deletes nothing to make room.

- [x] **Step 3: Write the frame and its $0 tests** (`frame.yaml`, `tests/hyperpod_frame.py`, `tests/unit/test_hyperpod_frame.py`):

```python
# tests/unit/test_hyperpod_frame.py
"""The private frame's template and the driver's pure parts (M4c Task 7, ruling 46): $0, no AWS call."""

import yaml

from tests import hyperpod_frame as hf

TEMPLATE = yaml.safe_load((hf.FRAME_YAML).read_text())  # the CloudFormation template (tags !Ref etc. via a loader)


def test_frame_template_is_private():
    assert hf.private_problems(TEMPLATE) == []


def test_private_problems_finds_every_way_to_go_public():
    bad = yaml.safe_load(hf.FRAME_YAML.read_text())
    res = bad["Resources"]
    res["Igw"] = {"Type": "AWS::EC2::InternetGateway"}
    res["Nat"] = {"Type": "AWS::EC2::NatGateway"}
    res["SubnetA"]["Properties"]["MapPublicIpOnLaunch"] = True
    res["Eks"]["Properties"]["ResourcesVpcConfig"]["EndpointPublicAccess"] = True
    res["FrameSg"]["Properties"]["SecurityGroupIngress"] = [{"IpProtocol": "-1", "CidrIp": "0.0.0.0/0"}]
    res["SubnetA"]["Properties"].setdefault("Tags", []).append({"Key": "kubernetes.io/role/elb", "Value": "1"})
    assert len(hf.private_problems(bad)) == 6


def test_the_endpoints_are_the_rulings_eleven_in_one_subnet():
    eps = [r for r in TEMPLATE["Resources"].values() if r["Type"] == "AWS::EC2::VPCEndpoint"
           and r["Properties"].get("VpcEndpointType") == "Interface"]
    assert len(eps) == len(hf.ENDPOINTS) == 11
    assert all(len(e["Properties"]["SubnetIds"]) == 1 and e["Properties"]["PrivateDnsEnabled"] for e in eps)


def test_kubeconfig_points_at_loopback_with_the_endpoints_name():
    doc = hf.kubeconfig(arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-test-hp-r1",
                        host="ABCD.gr7.us-east-1.eks.amazonaws.com", port=40443, ca="Q0E=", profile="p", region="us-east-1")
    (c,) = doc["clusters"]
    assert c["cluster"]["server"] == "https://127.0.0.1:40443"
    assert c["cluster"]["tls-server-name"] == "ABCD.gr7.us-east-1.eks.amazonaws.com"
    assert c["name"].startswith("arn:aws:eks:")  # so gpubox's pin and S3 mode read the account and region


def test_mirror_list_keeps_only_images_off_ecr():
    rendered = "image: 123456789012.dkr.ecr.us-east-1.amazonaws.com/x:1\nimage: quay.io/kuberay/operator:v1.7.0\n" \
               "  image: \"docker.io/kubeflow/training-operator@sha256:" + "0" * 64 + "\"\n"
    assert hf.mirror_list(rendered) == ["quay.io/kuberay/operator:v1.7.0", "docker.io/kubeflow/training-operator@sha256:" + "0" * 64]
```

  - `frame.yaml` holds exactly ruling 46's stack (parameters `Run` and `Bucket`, with no account ID in the file), with the node role's inline policy copied verbatim from ruling 46 and a comment naming its source page. Its outputs: `EksName`, `EksEndpointHost`, `SubnetA`, `FrameSg`, `NodeRoleArn`, `SsmInstanceId`, `VpcId`.
  - `private_problems` checks these things. The template has no `AWS::EC2::InternetGateway`, `NatGateway`, `EIP` or `VPCGatewayAttachment` with an internet gateway. Every subnet has `MapPublicIpOnLaunch` false and no `kubernetes.io/role/elb` tag. EKS has `EndpointPublicAccess` false. Every security group ingress is only `SourceSecurityGroupId: !Ref FrameSg`, with no `CidrIp`/`CidrIpv6`. No instance and no launch template has `AssociatePublicIpAddress` (review M5). There is no `AWS::ElasticLoadBalancingV2::*`.
  - More $0 tests on the template. The SSM instance and every interface endpoint use `FrameSg`, and the instance has `MetadataOptions.HttpTokens: required` (review M5). The node role holds `AmazonSageMakerClusterInstanceRolePolicy` and an inline statement with exactly the actions of AWS's policy (ruling 46's list, `eks-auth:AssumeRoleForPodIdentity` included) plus `ec2:CreateTags` on `arn:aws:ec2:*:*:network-interface/*` (review I1). The EKS cluster role holds `AmazonEKSClusterPolicy`. Every name is `gpubox-test-hp-<run>` or starts with it (review M4).
  - Run: `uv run --group dev pytest tests/unit/test_hyperpod_frame.py 2>&1 | tail -10` (fail, then implement, then pass).

- [x] **Step 4: The tier's plumbing** ($0). `tests/integration/hyperpod/conftest.py` skips the tier before any call unless `GPUBOX_TEST_HYPERPOD=1` and every tool and `.env` value is there, and it names what is missing. It takes `hyperpod.lock` exclusive and the `aws_stack` session fixture (`stack-users.lock` shared). For the GPU module it also takes `gpu.lock` exclusive. Its session fixture `frame` runs `Frame.up()` in a `try` and `Frame.down()` in `finally`. It then always runs `python -m tests.reaper.reap --run <run> --apply` and `--verify`. Makefile:

```make
COV_HP := build/hyperpod.coverage
HP := GPUBOX_TEST_HYPERPOD=1 uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod
test-hyperpod:
	COVERAGE_FILE=$(COV_HP) $(HP)/test_hp_cpu.py $(COV) --cov-report=term-missing
test-hyperpod-gpu:
	COVERAGE_FILE=$(COV_HP) GPUBOX_TEST_HYPERPOD_GPU=1 $(HP)/test_hp_gpu.py $(COV) --cov-append --cov-report=term-missing
```

- [x] **Step 5: `Frame.up()` in the bootstrap order** (the rung's first spike, research 4.4 and option 4b). Each step's seconds go into `docs/spikes/hp/frame.json`, keyed by step, with no identifiers:
  1. STS pin, then the run ID (`kube_harness.new_run`).
  2. Two things in parallel. First, `create_stack` (`frame.yaml`, stack name `gpubox-test-hp-<run>`, tags `gpubox:app=test-<run>`, wait `CREATE_COMPLETE`, at most 40 min). Second, on the devbox, `helm template` (offline: no cluster) of the KubeRay 1.7.0 chart and of the HyperPod chart at the pinned commit (Neuron, EFA and MPI off), then `mirror_list`, then for each image: `aws ecr create-repository --repository-name gpubox-test-<run>-<name> --tags Key=gpubox:app,Value=test-<run>`, `docker pull --platform linux/amd64 <src>`, `docker tag`, `docker push`, recording the source and pushed digests. The driver reads the chart's image keys that need overriding from its `values.yaml` and records them in `frame.json`.
  3. The lifecycle script: `on_create.sh` (`#!/bin/bash\nexit 0`) to `s3://sagemaker-gpubox-test-hp-<run>/hp/` (the frame stack's own bucket, under the `sagemaker-` prefix rule). `add_gpu`'s group uses the same URI.
  4. SSM: wait until `describe-instance-information` shows the instance `Online` (at most 10 min).
  5. The forward: `aws ssm start-session --target <instance> --document-name AWS-StartPortForwardingSessionToRemoteHost --parameters host=<EksEndpointHost>,portNumber=443,localPortNumber=<free port>` as a child whose PID the driver keeps (stdin closed, output to a session log file). `ss -ltnp` must show the port on `127.0.0.1` only, else the driver kills that PID and the run fails ("the SSM forward bound beyond loopback"). Then `kubeconfig(...)` to `<session tmp>/kubeconfig` (0600), never `~/.kube/config`, and `kubectl version` through it.
  6. Add-ons: `create_addon` for `vpc-cni`, `kube-proxy`, `coredns`, `eks-pod-identity-agent` (not waited on).
  7. `helm install --kubeconfig <session kubeconfig> --kube-context <the frame's context>` of the HyperPod chart into `kube-system` with the ECR image values, then `kube_harness.install_kuberay` with `image.repository`/`image.tag` pointing at the mirror, its Helm call naming the same two flags (review M3).
  8. `create_cluster`, named `gpubox-test-hp-<run>`, with ruling 46's request and group `cpu`, 1 x `ml.m5.xlarge`, in every session. The GPU rung adds `gpu`, 1 x `ml.g5.xlarge`, to this cluster later (Step 8). Then poll `DescribeCluster` until `InService` and the nodes are `Ready` in Kubernetes (at most 45 min). Record the node's root disk size and allocatable pods (research 6 item 7), its taints (item 3), and whether HyperPod made EKS access entries (`list-access-entries`, item 9).
  9. **The room check, $0, before any deploy (ruling 48, review I7):** check each node gpubox will use. That is the `cpu` node for the CPU rung, and after `add_gpu()` the `cpu` node for the head and the `gpu` node for the worker. Take its `status.allocatable` cpu, memory and pods, less the requests of every pod already on it (`kubectl get pods --all-namespaces --field-selector spec.nodeName=<node> -o json`, summed with `preflight.parse_quantity`). Compare that with what gpubox will put there: in run 1 the head plus the worker (3.5 CPU, 12.5 GiB, 2 pods), in run 2 the head on `cpu` and the worker on `gpu`. Record every number in `frame.json`. If run 1's node can't hold both, apply the fallback decided in ruling 48: `UpdateCluster` raising group `cpu` to 2 x `ml.m5.xlarge`, wait for the second node Ready, and check again (each node must hold one of the two). If even that fails, stop and tear down, and the main session takes the numbers to the human.
  10. **The picked node's room, after each plan (Task 2 review):** for every plan of Steps 6 and 8, check the node of each type the plan picked, the worker's and the head's. Its `status.allocatable` cpu, memory and `nvidia.com/gpu`, less what its other pods request as in 9, is at least what the plan's rendered RayService requests on it. That request is the worker's Ray container, and the head's Ray container plus the autoscaler sidecar. Record both sides in `frame.json`. A shortfall fails the test: ruling 42's `CPU_USABLE` headroom or `HEAD_NEEDS`/`WORKER_NEEDS` is wrong for HyperPod nodes, and the main session takes the numbers to the human.
  - If a node never goes `InService`, the driver reads its lifecycle and HyperPod logs (`/aws/sagemaker/Clusters/...`) for the endpoint or bucket it couldn't reach, records it, and fails. The fix (an endpoint in `ENDPOINTS`, a bucket in the gateway policy) is a code change and a new session, counted against ruling 48's three tries.

- [x] **Step 6: Run 1, the CPU rung L2** (`test_hp_cpu.py`, `make test-hyperpod 2>&1 | tail -30`). After `Frame.up()`, the harness creates and confines `gpubox-test` (`kube_harness.create_namespace`, `confine`). gpubox runs with the confined kubeconfig and the test AWS files (`.integration/aws-config`). The tests run in order, each through the real CLI, with every gated command filed and approved on a pty:
  1. `gpubox doctor --context gpubox-test -n gpubox-test --json`: `hyperpod` ok (the frame's cluster), `autoscaling` static, `kuberay` ok, `kubernetes-version` 1.35 standard support.
  2. The echo app, ConfigMap mode, no weights (`gpubox init --blank --on eks --context gpubox-test -n gpubox-test`): `gpubox plan --json` shows `hyperpod_arn` (equal to the frame's), the worker's and the head's `node.kubernetes.io/instance-type: ml.m5.xlarge`, `HEALTH_AFFINITY` on both templates, the `hyperpod-static` line (`hyperpod-karpenter` in the Karpenter session, with the worker's and head's rates), no Kueue label anywhere, and `kueue-not-used` with `hyperpod-quota` right after it (task governance serves Kueue in the frame and `gpubox-test` has no LocalQueue: Q1's namespace answer). Every object in the namespace also keeps its `resourceVersion`, because plan only reads.
  3. `gpubox deploy --json` exits 3, `gpubox approve` (pty) applies it (`EksTarget.apply` ran `hyperpod.pin` before the first write: the events show `apply` after `consent`, and a pin failure would be `consent`/`identity-mismatch`). The events end `ready`. Then `gpubox idle off` and `idle on` (pty): their plans carry `hyperpod_arn` (ruling 41, review I3) and each apply passes the pin.
  4. `gpubox status --json` shows `hyperpod.group` `cpu` and `nodes.Running` 1. `gpubox invoke` returns the echo while `ss -ltnp` shows kubectl's forward on `127.0.0.1` only.
  5. `gpubox down` (pty): the receipt lists the RayService and the code ConfigMap. Nothing labelled is left, and the receipt has no `gpu_hours` (CPU).
  6. S3 mode (ruling 46): the harness runs `gpubox bootstrap print --eks --json`'s three commands as printed, then `aws iam tag-role`. `gpubox init dslim/distilbert-NER --on eks --context gpubox-test -n gpubox-test` with deployment ID `hp-<run>-s3` (ruling 46), `[eks] ship = "s3"` and an app `requirements.txt` naming `humanize` (absent from `engines/freeze/ray-cpu.txt`, so it is vendored and the head runs as `gpubox-<id>`, M4b ruling 36). The plan shows `ship_mode: s3`. The deploy stages weights from the person's machine into the gpubox bucket, and the pods copy them from S3 through the gateway endpoint. The cluster never reaches Hugging Face, because no route exists. `invoke` returns entities.
  7. The head-ServiceAccount check (M4b ruling 36), inside the head pod's autoscaler container, which holds both tokens and the CA: the same SelfSubjectAccessReview for `patch pods` goes out with each token through Python's `urllib`, and the test prints only the results. The autoscaler's token gets `allowed: true`. The Pod Identity token (audience `pods.eks.amazonaws.com`) gets HTTP 401. Neither token leaves the pod.
  8. `gpubox down` (pty) for the S3 app: nothing left. The harness deletes the Pod Identity association. It deletes the namespace and verifies it is gone.
  9. "Nothing public" (research 4.6), read-only, every session. No subnet in the VPC carries the `kubernetes.io/role/elb` tag. There is no load balancer (`elbv2 describe-load-balancers`, filtered to the VPC) and no target group. No network interface has a public IP (`Association.PublicIp`). No internet gateway is attached to the VPC.
  10. Re-record the API shapes: `DescribeCluster`, `ListClusters` (filtered to this run's summary), `ListClusterNodes` and EKS `DescribeCluster`, scrubbed (account to `123456789012`, ARN IDs, instance IDs, hostnames and subnet/SG IDs replaced by fixed fakes) into `tests/fixtures/hyperpod/real-*.json`. `tests/unit/test_eks_hyperpod.py` gains a parametrized run of Tasks 1-2's pure tests on them, and must pass.
  11. The reaper's three unknowns (Task 6 review), recorded in `docs/spikes/hp/results.md`. First, whether the tagging API (`get_resources` with `gpubox:app`) lists the HyperPod cluster as an `arn:aws:sagemaker:...:cluster/<id>` ARN. If it does not, the reaper never finds it and the stack DELETE_FAILs on HyperPod's ENIs. Second, HyperPod's real log-group path (the reaper expects `/aws/sagemaker/Clusters/<cluster name>/<id>`). Third, that the frame driver tags `gpubox-eks-hp-<run>-s3` with `gpubox:app=test-<run>` after bootstrap's `create-role` (which adds no tags), checked with `iam list-role-tags`.
  - Then `Frame.down()`. `gpubox down` already ran. The harness deletes `gpubox-test` (if still there), deletes the role `gpubox-eks-hp-<run>-s3` by its exact name whatever its tags (review M6), kills the forward's PID, and runs `reap --run <run> --apply`. That reap deletes the HyperPod cluster, then the frame stack with its pre-step, then the log group, the ECR repositories, `spike/<run>/` and the tagged roles. Then `reap --verify`. Record each delete's seconds (research 6 item 5).
  - **Cost lines (us-east-1):** EKS control plane $0.10/h. 11 interface endpoints x 1 AZ x $0.01/h = $0.11/h, plus $0.01/GB processed (the image layers go through the free S3 gateway, so pennies). The SSM `t3.nano` $0.0052/h. ECR storage pennies. So the frame is about $0.215/h with no node. `ml.m5.xlarge` goes at its HyperPod (`Cluster:`) rate from Task 4's table (its hosting rate is $0.23/h, and record the rate read).
    - Typical: about 2.5 h of frame ($0.54) and 1.5 h of one `ml.m5.xlarge` (about $0.35): **about $0.90**. With the room check's fallback (a second `ml.m5.xlarge` for about 1.5 h, +$0.35): **about $1.25**.
    - **Cap per try: $3.20** (review M1, teardown included): the frame for the 4 h limit plus the reaper's 1.25 h, 5.25 h x $0.215 = $1.13. And up to two `ml.m5.xlarge` for 4 h plus the HyperPod delete's 0.5 h, 2 x 4.5 h x $0.23 = $2.07.
    - At most three tries before the human is asked: **$9.60** worst case for run 1.
- [x] **Step 7: Record the spike's answers.** `docs/spikes/hp/results.md` records these. The bootstrap order as it worked, and each step's time. Every endpoint and bucket the nodes turned out to need. The images mirrored. Whether the SSM forward bound loopback only. Research 6 items 3 (GPU taint: run 2), 5 (delete times), 6 (CreateCluster with Neuron, EFA and MPI off), 7 (root disk, pods per node), 9 (access entries) and 10 (whether the cluster admin's port-forward needed anything extra, and gpubox's own RIGHTS held). The research doc's section 6 marks them answered.
- [x] **Step 8: Run 2, the GPU rung L3** (`test_hp_gpu.py` after `test_hp_cpu.py` in one session, `make test-hyperpod-gpu 2>&1 | tail -30`), only after run 1 passed and the main session has the human's approval of its cost (open question Q3). One cluster (human, 2026-10-26): the CPU rung of Step 6 runs first. Then `gpu_frame` adds group `gpu` (1 x `ml.g5.xlarge`) to the same cluster (`UpdateCluster`, its node Ready in at most 45 min, the `gpubox-test` team's compute allocation gains the g5, the GPU node's room checked). In order:
  1. The driver probe: a run-labelled pod on the `ray-cuda` digest asking one GPU, with `HEALTH_AFFINITY` and `node.kubernetes.io/instance-type: ml.g5.xlarge`, runs `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`. Record the name and the driver, then delete the pod. Record the GPU node's taints next to `DescribeCluster`'s `CurrentTaints` (research 6 item 3).
  2. Ray CUDA: `init --blank --on eks` with `gpus = 1` and no `node_selector`. The plan itself picks group `gpu` (`ml.g5.xlarge`) for the worker and `cpu` for the head (ruling 42 for real), with the `hyperpod-static` line naming 1 GPU. Deploy reaches `ready`. `invoke` gives `cuda` true and a device name holding `A10G`. Then `down`. The receipt has `gpu_hours` and `usd` "unknown".
  3. The LLM, only when the probe's driver is 580 or later (CUDA 13.0's floor, M4b risk 1): `gpubox init Qwen/Qwen3-0.6B --on eks` (the `t2` fixture of `tests/fixtures/models.json`) with `[eks] ship = "s3"` (weights from the gpubox S3 cache only). The plan picks `ml.g5.xlarge` with the vLLM sizer's `max_model_len`. Deploy reaches `ready`. `GET /v1/models` through gpubox's loopback forward lists the deployment ID. One chat completion with `max_tokens` 16 answers. Then `down`. Below 580 the test fails with M4b's driver message, for the human.
  4. Steps 6.9 (nothing public) and the teardown as in run 1. The driver deletes the `gpu` group (`UpdateCluster` with `InstanceGroupsToDelete`) at `HP_GPU_S` if a step still runs.
  - **Cost lines (the combined session, CPU rung included):** frame about 3.5 h ($0.75), `ml.m5.xlarge` about 3 h ($0.69, and one more for about 1.5 h if the room fallback runs, +$0.35), `ml.g5.xlarge` about 1 h at $1.408/h ($1.41): **about $2.85, $3.20 with the fallback**.
    - **Cap: $6.72** (review M1, teardown included): frame 5.25 h x $0.215 = $1.13. Up to two `ml.m5.xlarge` for 4.5 h, 2 x 4.5 h x $0.23 = $2.07. `ml.g5.xlarge` for `HP_GPU_S` (2 h) plus the HyperPod delete's 0.5 h, 2.5 h x $1.408 = $3.52. That is run 1's cap plus the g5's $3.52, and less than the two separate caps ($3.20 + $5.69 = $8.89). But it is above the $5.69 the human approved for run 2, so the main session asks for it before the run.
    - One try, then the human. The `ml.g5.xlarge` uses the account's one HyperPod g5 quota and one of its shared GPU instance slots, under `gpu.lock`.
- [ ] **Step 9: The branch's real suite, in this order** (M4 ruling 18, working-rules' "E2E at the end"):
  1. `make coverage-offline 2>&1 | tail -20` (unit, local, hub, containers, k3d with `test_k3d_hyperpod.py`).
  2. `make test-eks 2>&1 | tail -20`: the shared EKS cluster is plain EKS, so its run proves the lookup's "no match" path and the unchanged plain-EKS render for real.
  3. The T2s this branch touches: `test_t2_hyperpod_reads.py` and `test_t2_regions.py` (the rates script's `check` with the new `cluster` tables), through `make t2-related BASE=main 2>&1 | tail -20` if its selector picks only those. If not, run those two by path. No SageMaker endpoint T2 is needed, because no SageMaker code path changed (a main-session ruling, as M4a's and M4b's).
  4. Runs 1 and 2 above (`test-hyperpod`, `test-hyperpod-gpu`).
  5. `make coverage-finish 2>&1 | tail -30`: every file at 95% or more, `hyperpod.py` included.
  - **On any abnormal exit of a real session** (the driver or pytest killed, the terminal closed, the devbox session lost), the main session's first action, before anything else, is `python -m tests.reaper.reap --run <run> --apply`. Then `--verify` (ruling 48, review M1). The driver's own limits die with its process.
  - Before step 2, check that `test_eks_e2e.py` and `test_eks_m4b.py` assert plan warnings by code rather than comparing the whole list, since the shared cluster's plans now carry `amd64-pool-unseen` (review M15). Fix any that compare the whole list.
  - After each real session (main session, read-only): `python -m tests.reaper.reap --verify` exits 0. `aws sagemaker list-clusters` and `aws eks list-clusters` show no `gpubox-test-hp-*`. There is no stack `gpubox-test-hp-*` other than `DELETE_COMPLETE`. No VPC, network interface or ECR repository carries the tag `gpubox:app=test-<run>` (the tagging API and a Describe of each).
- [x] **Step 10: Docs.** `docs/verification.md` (the HyperPod tier: switches, locks, order, costs, caps, the teardown, the evidence), the research doc's section 6, the design spec's section 12 M4c exit:

  > "the HyperPod layer (read-only lookup, group sizing from the catalog with the person's own tolerations, the health affinity, the Kueue warning, the money lines, status and doctor) is unit-tested on API-shaped data and on recorded real shapes, the affinity on k3d, and runs for real on a per-session, fully private HyperPod EKS frame in the SageMaker test account: the echo app and an S3-mode CPU model on ml.m5.xlarge, then Ray CUDA (and a small LLM when the driver allows) on one ml.g5.xlarge, each torn down and verified"

  and section 13 (what stays untested on real HyperPod: Karpenter mode and task governance. Submitting through Kueue is a future option). `eks.md`: HyperPod as tested. The main session updates `docs/progress.md` and records rulings 40-48 in `docs/product-decisions.md`.
- [ ] **Step 11: Gate and commit** (main session): `test(eks): the private HyperPod frame, the CPU and GPU rungs, and the reaper's frame order`.

**Acceptance (M4c's exit):**
- Runs 1 and 2 pass. The reaper alone took each frame down after `gpubox down`, and `--verify` exits 0.
- The "nothing public" checks pass in every session. The SSM forward and every port-forward bound `127.0.0.1` only.
- The recorded real shapes pass Tasks 1-2's tests.
- The coverage gate passes.
- `docs/spikes/hp/frame.json` holds the bootstrap order's times, the delete times and the answers of research 6 items 3, 5, 6, 7, 9 and 10. No account, ARN, profile, cluster or context name is in any tracked file.

---

## Results (2026-10-26) and follow-ups

- **Task 7 passed for real:** the combined session (one private cluster, the CPU rung, then the g5 added) passed 15 of 15
  in 78 min on try 3, and the cleanup check passed after every try. `docs/spikes/hp/results.md` holds the causes and
  fixes of the earlier tries, the measured times and research section 6's answers. The evidence is
  `docs/spikes/hp/frame.json` and `tests/fixtures/hyperpod/real-*.json`. Kueue (task governance installed) ignored the
  unlabelled RayServices, so ruling 43 stands. The tagging API lists the HyperPod cluster, and its log group is the
  path the reaper expects.
- **Product changes the real run made:** `NVIDIA_VISIBLE_DEVICES=void` goes on every container of a pod with no GPU
  (render `NO_GPU_ENV`, the autoscaler and init containers included), because HyperPod's CPU nodes run the NVIDIA
  runtime and the head runs the CUDA image. A crash loop's error quotes the runtime's message. doctor reads AWS with `[aws]
  profile` and reads the EKS version without `includeAll`. `gpubox status --profile` reaches the HyperPod read.
- **The NewCluster note:** `void` changes the rendered cluster, so every existing EKS deployment's next redeploy is a
  NewCluster (two RayClusters' nodes for a few minutes). The skill's EKS reference says so, and the release notes
  should too.
- **Left for the main session:** Step 9 (the branch's real suite, then `make coverage-finish`) and Step 11 (commit).
- **Follow-ups (not M4c):**
  - M4d: `gpubox hyperpod create/delete` from the private frame (decision 80ab4bb).
  - Detect the HyperPod Inference Add-on (research and ruling df5b2c9, with no deploy path yet).
  - A Karpenter (autoscaled) group session, human Q2: its cost goes to the human first.
  - Submitting through Kueue (the future option above), only with its own spike.

## Docs each task updates

| Task | Docs |
|---|---|
| 1 | interfaces (the header's `hyperpod_arn`, `hyperpod-unread`, `hyperpod-not-in-service`, `amd64-pool-unseen`), `eks.md` (gpubox finds HyperPod by read-only calls, the three actions) |
| 2 | interfaces (`hyperpod-no-group`, `hyperpod-no-head-group`), design 4 (the HyperPod placement, and only `nvidia.com/gpu` is tolerated for the person), `eks.md` |
| 3 | interfaces (`kueue-not-used`, `queue-unread`), `eks.md` (HyperPod: Schedulable nodes only, the person's own tolerations for a group's taints, the Kueue note, the optional `get localqueues` right), design 4 ("gpubox doesn't submit through Kueue in this build") |
| 4 | interfaces (the receipt's `gpu_hours`, the card's three lines), `eks.md` (what HyperPod costs) |
| 5 | SKILL.md (Never list), `eks.md` (status, doctor, Never), interfaces (doctor's checks, status's `hyperpod`) |
| 6 | `docs/verification.md` (Reaper) |
| 7 | `docs/verification.md` (HyperPod tier), research section 6, design 12 and 13, `eks.md`, `docs/spikes/hp/`. Main session: `progress.md`, `product-decisions.md` (rulings 40-48) |

## Execution

Recommended: subagent-driven, one fresh implementer and one fresh reviewer per task. Then a whole-branch review before the merge, and only then Task 7's real sessions. The main session runs them, and Steps 1-4 can be an implementer's.
- Tasks 1-3 hand each other exact names (`HyperPod`, `Group`, `pick_worker`, `render.Placement`, `HEALTH_AFFINITY`), and Task 2 changes the render every later task builds on.
- A shipped mistake here is a spend or a privacy one: a guessed GPU group that bills, a head on a GPU node, or a frame that leaks a public path or a billing resource. A per-task reviewer is best placed to catch it, and Task 7's frame code deserves its own review before the first `create_stack`.

## Self-review against the M4 outline

| Outline item | Where |
|---|---|
| Intro: every task but the last $0, unit-tested on DescribeCluster/ListClusters/ListClusterNodes shapes | Tasks 1-6 (fixtures: Task 1 Step 1. Real shapes re-recorded: Task 7 Step 6.10) |
| Intro: clone and read InstantStart before the frame code, never run it | Task 7 Step 1 |
| 1. The lookup with the user's source profile, read-only | Task 1 Steps 4-5, ruling 40 |
| 1. ListClusters then DescribeCluster until the ARN matches; ListClusterNodes; EKS computeConfig | Task 1 Step 4 (`lookup`, `auto_mode_note`) |
| 1. Denied, no credentials or no match: a warning naming the three actions, plain EKS | Task 1 (`unread`, `test_no_credentials_...`). "no match" changed to silent (table above) |
| 1. The plan records the HyperPod ARN, hashed. The ledger pins both, checked before each write | Task 1 Step 5, ruling 41: deploy, start and idle (idle and start plans carry it through `mode_fields`), not stop or down (`test_only_deploy_start_and_idle_pin_hyperpod`, `test_idle_and_start_plans_carry_the_headers_hyperpod_arn`) |
| 2. Candidates are hosting-catalog GPU rows, checked with `allowlist.fit` per node's GPUs and the vLLM sizer | Task 2 (`pick_worker` through `gpu_worker`/`llm_render`), ruling 42. CPU rows added for a CPU worker, size-checked (changed, table above, `test_a_cpu_type_too_small_for_the_worker_is_refused`) |
| 2. Ranked by the `Cluster:` rate, then schedulable nodes or Karpenter | Task 2 (ranking), Task 4 (the rate) |
| 2. Types outside the hosting catalog (ml.t3.*) are head candidates only | Task 2 (`hardware.cpu_amd64`, `pick_head`) |
| 2. No group fits: refused, naming the groups and why | Task 2 (`hyperpod-no-group`, `test_the_refusal_names_every_type_and_why`) |
| 2. Worker: instance-type selector and the group's taints as tolerations. Head on a CPU group | Task 2 (`placed`, `Placement.head_type`). Only `nvidia.com/gpu` is tolerated for the person, and other taints must be in `[eks] tolerations` (changed, table above, `test_an_untolerated_taint_skips_the_group_and_names_it`). Head on untainted groups (changed, table above) |
| 3. Required health affinity, preferred deep-health at weight 100, on every pod template | Task 3 (`HEALTH_AFFINITY`) |
| 3. LocalQueue read, queue-name label, priority class when named | The read stays (Task 3 `kueue_note`). The labels and the priority key are dropped, and the namespace gets `kueue-not-used` plus the quota line (changed, table above, Facts KQ1-KQ3, controller ruling on review C1) |
| 3. Kueue's gate is a quota wait. Not admitted by the deadline is `capacity`/`not-admitted` | Dropped with the labels: gpubox submits nothing through Kueue, so it has nothing to wait on (changed, table above) |
| 3. Whether Kueue admits the RayCluster from the RayService's labels: the first real run answers | Answered from Kueue's docs instead (Facts KQ1-KQ3: current Kueue reads the RayService, and an autoscaled NewCluster RayService needs elastic mode). Submitting through Kueue is a future option (table above) |
| 4. `sagemaker_rates.py` reads `Cluster:` | Task 4 Step 3 |
| 4. Static, Karpenter and task-governance card lines | Task 4 (`money_lines`) |
| 4. Static groups' receipt: GPU-hours, `usd` unknown | Task 4 (`receipt(..., gpus, hyperpod)`) |
| 5. Linter refuses RayDashboardConnection and HyperpodRayEndpointAccessStrategy. Never list with the Endpoint Operator and the inference policy | Task 5 Steps 1, 3 |
| 5. status adds the group and its node health | Task 5 (`health`, `health_of`) |
| 5. doctor: cluster found, KubeRay (install line), version and support cost, autoscaling mode | Task 5 (`hyperpod_check`, `autoscaling_check`, `version_check`). The install line stays gpubox's (ruling 45) |
| 6. The reaper's eleven types in order, `--verify` fails on any, read-only Describes | Task 6, ruling 47 (folded into three kinds plus a pre-step, table above) |
| 7. Required, at the end, only in the SageMaker test account | Task 7 intro, Steps 6 and 8, ruling 48 (the room check before any deploy, Step 5.9. The main session reaps first on any abnormal exit, Step 9) |
| 7. Frame: VPC, two private subnets, no IGW/NAT/EIP/public IP, no ELB tag | ruling 46, Task 7 Step 3 (`private_problems`) |
| 7. S3 gateway endpoint with the bucket, the lifecycle prefix and ECR's layer bucket | ruling 46 |
| 7. The eleven interface endpoints in one subnet each. The spike adds any missing | ruling 46, Task 7 Step 3 test, Step 5 last bullet |
| 7. EKS 1.35, auth `API`, private endpoint, the four add-ons | ruling 46, Task 7 Step 5.6 |
| 7. Everything tagged, our own CloudFormation frame, never AWS's quick setup | ruling 46, Task 7 Step 3 |
| 7. Images only from ECR. KubeRay and chart images copied by digest into per-session ECR, deleted at teardown | ruling 46, Task 7 Step 5.2, Task 6 (ECR via the existing kind) |
| 7. (implied) The nodes can join: the node role has what HyperPod on EKS needs | ruling 46: AWS's inline policy verbatim, with its source. Task 7 Step 3's template test |
| 7. Weights only from the S3 cache: S3 mode with Pod Identity, plus the ConfigMap echo app | Task 7 Step 6.2, 6.6 |
| 7. S3-mode CPU model vendors one dep, head runs as `gpubox-<id>`, and the head-ServiceAccount check | Task 7 Step 6.6-6.7 |
| 7. SSM-managed instance, port-forward on 127.0.0.1, kubeconfig on loopback with `tls-server-name` | ruling 46, Task 7 Step 3 (`kubeconfig`), Step 5.5 |
| 7. The first spike: the bootstrap order, timed in `docs/spikes/hp/` | Task 7 Step 5, Step 7 |
| 7. CPU rung on 1 x ml.m5.xlarge. No-op lifecycle script in the frame's own `sagemaker-` bucket. Plan finds the cluster. Echo and S3 CPU model deploy, invoke, down. Teardown verified | Task 7 Step 6 |
| 7. "Nothing public" checks every session | Task 7 Step 6.9 |
| 7. GPU rung: 1 x ml.g5.xlarge at the end. Ray CUDA or small LLM with the health affinity. Torn down and verified | Task 7 Step 8 |
| 7. Cost lines and the Pricing read | Task 7 Steps 6 and 8 (rates from Task 4's table, read the day of the run) |
| 7. Quotas re-checked before each session (VPC, endpoints, EKS) | Task 7 Step 2 |
| Docs: research 6, `docs/spikes/hp/`, verification.md's reaper, product-decisions | "Docs each task updates" |

Placeholder scan: no TBD or "implement later". The plan measures the one thing it can't name in advance, and gives the rule for using it: the HyperPod chart's image value keys (read from its `values.yaml` in Task 7 Step 5.2). These names are consistent across tasks: `hyperpod.lookup`, `pin`, `moved`, `tolerated`, `pools`, `pick_worker` and `pick_head` (each returning a type and its running count), `placed(cfg, itype)`, `money_lines(..., worker_running, head_running, kueue)`, `health`, `health_of(hp, itype, nodes)`, `READ_CONFIG` and `PIN_CONFIG`. Also `hardware.cpu_amd64`, `render.Placement(head_type)` and `HEALTH_AFFINITY`, `preflight.kueue_of`, `kueue_lines` and `kueue_note`, `target.PINNED`, `allowlist.cluster_rate`, `teardown.receipt(..., gpus, hyperpod)`, `reap.deadline_of`, `ROLE_PREFIXES` and `FRAME_PREFIX`, and `tests/hyperpod_shapes.py`.

Review fixes not applied as written, and why:
- M12 (use `kube.get` for the LocalQueue and drop the `explains` change): applied. The review's "it may fall away with C1" doesn't hold, because the Kueue warning still makes that one read.
- M13 (add the Kueue read rights to eks.md): applied for `get localqueues.kueue.x-k8s.io` only. The WorkloadPriorityClass read went with C1's key.
- The plan applies every other minor (M1-M11, M14-M18) as written.

---

## Open questions for the human

Only these need you. Everything else above is decided, with its reason.

- **Q2. Karpenter mode on the real frame.** The frame's groups are static. HyperPod's managed Karpenter (scale from 0, the `hyperpod-karpenter` line, cold-start time) would ship unit-tested only and be labelled untested on HyperPod. Should a later session add an autoscaled group? That needs a cluster role, a NodePool and a HyperpodNodeClass, plus about 30 more minutes of one node.
- **Q3. The runs' costs.** Run 1 (CPU) is about $0.90, or $1.25 if the room check needs a second `ml.m5.xlarge`. Its cap is $3.20 a try with teardown included, at most three tries ($9.60 worst case). Run 2 (GPU) is one `ml.g5.xlarge` session: about $2.41, capped at $5.69, one try, using the account's one HyperPod g5 quota and one shared GPU slot. Do you approve both, run 2 only after run 1 passes?
- **Q4. If fully private can't work.** The first spike may find that a HyperPod agent or a chart image needs a path that no VPC endpoint or ECR mirror gives. Your rule is no NAT and no public endpoint. If that happens, the run stops and I bring you what failed. Is that what you want, rather than a fallback?
- 2026-10-26 human: approved the combined session at $6.72 a try, up to 3 tries.

# SageMaker HyperPod on EKS as a gpubox target (2026-10-22)

The human asked (2026-10-22): "Can you research and do eks hyperpod".

Five research lenses fed this report: the platform, model serving, the open-source code, fit with gpubox, and real testing. This report merges what they found, settles where they disagree, and drops claims that had no evidence. No lens called AWS with credentials or touched a cluster. The only AWS reads were the main session's read-only Service Quotas and `ListClusters` calls (section 4.3). Public price lists, AWS docs and public repos supplied the rest.

Clones read, all shallow, in a read-only clone directory outside the repo:
- `aws/sagemaker-hyperpod-cli` at `c550d82` (v3.12.0, 2026-10-19)
- `aws/sagemaker-hyperpod-cluster-setup` at `a2d855b` (2026-10-21)
- `awslabs/ai-on-sagemaker-hyperpod` at `cb5620b` (2026-10-14)
- `aws-samples/awsome-distributed-training` at `302d025` (2026-10-21)
- `skypilot`, `dstack` and `kubetorch` (older clones)

The synthesis re-checked these facts itself, from public docs or the clones:
- An EKS-run cluster must give every instance group a lifecycle script (section 2.1). One lens said the script was optional. That was wrong, and it is fixed here.
- AWS's own words: Ray Serve on HyperPod "requires only the KubeRay operator", and HyperPod "uses the open source operator without any changes".
- AWS's blog links the InstantStart repo at `github.com/haozhx23/HyperPod-InstantStart` (blog published 2026-09-04).
- One AWS sample says the Inference Operator's ALB is internal by default. An AWS workshop says the Inference Gateway's load balancers are internal (section 2.3). The gateway is a separate part of the same add-on.
- Every gpubox repo `file:line` in this report.
- A later fact-check pass (2026-10-22) tried to refute 15 load-bearing claims against AWS docs, the public price list and the clones. It fixed the Helm, model-source, load-balancer, billing, quota-hold, option 2 prerequisite and option 2 role sentences.

Every other fact was checked by one lens against the source cited next to it. A fact marked **unverified** has no source yet.

## 1. What HyperPod on EKS is, and who has one

**What it is, in five sentences.**
1. SageMaker HyperPod is an AWS service that runs a long-lived cluster of GPU machines and repairs or replaces machines that break.
2. "With EKS" means the cluster's control plane is an Amazon EKS cluster you own (EKS is AWS's managed Kubernetes). HyperPod supplies the worker machines, in sets called "instance groups", and they join that EKS cluster.
3. You run work the normal Kubernetes way, by applying YAML objects to the cluster. HyperPod adds node health checks, auto-resume for training jobs, optional autoscaling (AWS-run Karpenter), and team quotas ("task governance", built on the open-source queue system Kueue).
4. You pay per machine-hour, from when a machine starts until it ends, whether or not any work runs on it. EKS adds $0.10 an hour per cluster.
5. One HyperPod cluster belongs to exactly one EKS cluster, in the same account and VPC (private network), on private subnets.

Sources: [HyperPod EKS overview](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks.html), [continuous provisioning](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-scaling-eks.html), [EKS extended support pricing](https://aws.amazon.com/blogs/containers/amazon-eks-extended-support-for-kubernetes-versions-pricing/).

**Who has one.**
- ML platform teams that already run many GPUs on Kubernetes, mostly for training.
- They want broken nodes replaced for them, GPUs shared fairly between teams (task governance), and reserved capacity ("training plans").
- They have a cluster admin who owns the VPC, EKS, add-ons and access.
- Their GPUs are often already paid for: static instance groups or training plans bill whether or not anything runs.

**What gpubox could give them.** A coding agent deploys a model or the user's own code into the team's namespace, on GPUs the team already pays for. Nobody writes Kubernetes YAML by hand, the deploy waits for consent, and nothing becomes public.

**Who it does not fit.** A solo developer with no cluster. A HyperPod setup costs at least about $0.15 an hour with nothing running (section 4.2). It also takes 20-35 minutes and admin work to create. That person is better served by gpubox's SageMaker target, which scales to zero.

## 2. The facts gpubox needs

### 2.1 Platform

| Fact | Source |
|---|---|
| The EKS cluster must run Kubernetes 1.30-1.35 and use auth mode `API` or `API_AND_CONFIG_MAP`. Its only CNI must be the AWS VPC CNI 1.18.3 or later. The CNI is the plugin that gives pods their network addresses. | [prerequisites](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-prerequisites.html) |
| Only 1.34 and 1.35 are both supported by HyperPod and in EKS standard support today. 1.31-1.33 bill $0.60/h. 1.31 is force-upgraded on 2026-11-26. 1.34 leaves standard support on 2026-12-02. | [EKS versions](https://docs.aws.amazon.com/eks/latest/userguide/kubernetes-versions.html) |
| The HyperPod CLI's cluster template still defaults to Kubernetes 1.31. | `oss-study/sagemaker-hyperpod-cli/hyperpod-cluster-stack-template/hyperpod_cluster_stack_template/creation_template.yaml:246-249` |
| You must install a Helm chart (a package of Kubernetes objects) into `kube-system` before `CreateCluster` when you build by API or CLI. The console and CloudFormation paths install it for you. With its defaults it adds 6 Kubeflow CRDs (custom object types) and more than 12 ClusterRoles. It also adds the namespaces `kubeflow`, `mpi-operator` and `aws-hyperpod`, and device-plugin DaemonSets (one pod on every node). | [Helm page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-install-packages-using-helm-chart.html), `sagemaker-hyperpod-cli/helm_chart/HyperPodHelmChart/values.yaml:114-312` |
| The chart grants HyperPod's service-linked role cluster-wide pod delete and eviction. | same chart, sub-charts `job-auto-restart` and `hyperpod-patching` |
| On EKS, every instance group needs `LifeCycleConfig` with `OnCreate` and an S3 path. The no-script option is Slurm-only. A no-op script works. | [Slurm CLI page, note](https://docs.aws.amazon.com/sagemaker/latest/dg/smcluster-getting-started-slurm-cli.html) (re-checked 2026-10-22), [continuous provisioning](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-scaling-eks.html) |
| The managed node policy reads S3 only from buckets named `sagemaker-*`. | [create cluster (CLI)](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-operate-cli-command-create-cluster.html) |
| An instance group can have 0 machines. With continuous provisioning (the default) and managed Karpenter, groups grow from 0 when pods wait and shrink back to 0 when idle. | [autoscaling](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-autoscaling.html) |
| Nodes carry `node.kubernetes.io/instance-type=ml.<type>` and `sagemaker.amazonaws.com/node-health-status` (`Schedulable`, `Unschedulable`, ...). The `ml.*` names match gpubox's catalog. | [node labels](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-resiliency-node-labels.html) |
| Each node has one network interface, which caps pods per node: 5 on `ml.t3.medium`, 11 on `ml.t3.large`, 14 on `ml.g5.xlarge`, 49 on `ml.p5.48xlarge`. | [prerequisites table](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-prerequisites.html) |
| `DescribeCluster` returns the EKS cluster ARN (`Orchestrator.Eks.ClusterArn`), the instance groups with types and counts, and whether Karpenter is on. | [DescribeCluster](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeCluster.html) |
| `DeleteCluster` removes only the HyperPod side. It does not drain pods. The EKS cluster, Helm release, add-ons, FSx, VPC and NAT stay, and several keep billing. | [delete cluster](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-operate-cli-command-delete-cluster.html) |

### 2.2 Serving

| Fact | Source |
|---|---|
| **Ray Serve path.** "Ray Serve on HyperPod requires only the KubeRay operator ... You do not install a separate inference operator." HyperPod runs open-source KubeRay unchanged. | [Ray Serve on HyperPod](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-accelerated-inference.html), [install KubeRay](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-install-kuberay.html) (both re-checked) |
| **Inference Operator path.** A closed-source AWS operator watches `InferenceEndpointConfig` objects (`inference.sagemaker.aws.amazon.com/v1`). It ships as the EKS add-on `amazon-sagemaker-hyperpod-inference`. The newest is v2.1.0-eksbuild.1, which is operator v3.7 (2026-09-21). | [release notes](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-inference-release-notes.html) |
| For each object it creates a Deployment, a Service, an ALB (an AWS Application Load Balancer) with TLS, and KEDA autoscaling. With `endpointName` set, it also creates a SageMaker endpoint that `InvokeEndpoint` reaches with IAM auth. | [Inference Gateway page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-inference-gateway.html), [deploy page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-deploy-ftm.html) |
| The object takes any image (vLLM, TGI, SGLang, AWS DLCs). Weights come from S3, FSx, Hugging Face (gated models through a token Secret, with internet egress) or a Kubernetes volume (`modelSourceType`: `s3`, `fsx`, `huggingface`, `kubernetesVolume`). Node NVMe is only a weights cache, not a source. Instance types must match `^ml\.`. | CRD `sagemaker-hyperpod-cli/helm_chart/HyperPodHelmChart/charts/inference-operator/config/crd/inference.sagemaker.aws.amazon.com_inferenceendpointconfigs.yaml` |
| The object's `loadBalancer` block has only `healthCheckPath`, `idleTimeoutSeconds` and `routingAlgorithm`. It has **no field for internal vs internet-facing**. | same CRD, lines 4539-4565 |
| Pods can scale to 0 (`autoScalingSpec.minReplicaCount` minimum 0). Money stops only when Karpenter also removes the node. A scale-up trigger must not be a metric the pods themselves produce. | CRD lines 228-233, [autoscaling policies](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-autoscaling.html) |
| Task governance counts quota for a whole RayCluster, so "a long-lived cluster holds its full declared capacity for as long as it runs". | [Ray on HyperPod FAQ](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-faq.html) |
| The HyperPod Ray Endpoint Operator "generates authenticated public endpoints for dashboard access and remote job submission". | [Ray capabilities blog](https://aws.amazon.com/blogs/machine-learning/introducing-new-ray-capabilities-on-sagemaker-hyperpod/) (re-checked) |

### 2.3 The load balancer question (settled as "not settled")

The lenses disagree on whether the Inference Operator's ALB is public by default:
- **Points to internal:**
  - The MIT-0 sample says "By default the ALB is internal (VPC-only), but it can be configured as internet-facing" (`awsome-distributed-training/examples/inference/vllm/cosmos-reason/hyperpod-eks/README.md:96-98`).
  - The workshop says the Inference Gateway's load balancers "are `internal` in scheme" (`ai-on-sagemaker-hyperpod/website/docs/00-eks-orchestration/inference/inference-gateway/05-cleanup-and-troubleshooting.md:114`). This is the gateway, not the per-model ALB.
  - The AWS Load Balancer Controller makes an Ingress's ALB `internal` unless the Ingress asks for `internet-facing` ([LBC annotations](https://github.com/kubernetes-sigs/aws-load-balancer-controller/blob/main/docs/guide/ingress/annotations.md), table row `alb.ingress.kubernetes.io/scheme`, default `internal`). Whether the operator asks is unknown.
- **Points to public:**
  - AWS's setup guide tags public subnets with `kubernetes.io/role/elb`. That is the tag the AWS Load Balancer Controller uses to place internet-facing ALBs ([setup](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html), [re:Post](https://repost.aws/knowledge-center/eks-alb-ingress-controller-setup)).
  - The doc examples call the ALB with plain curl and no auth ([launch blog](https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-hyperpod-launches-model-deployments-to-accelerate-the-generative-ai-model-development-lifecycle/)).
  - The controller allows `0.0.0.0/0` inbound by default ([LBC annotations](https://github.com/kubernetes-sigs/aws-load-balancer-controller/blob/main/docs/guide/ingress/annotations.md)). That opens an ALB to anyone who can route to it. It does not by itself make the ALB internet-facing.
- The operator is closed source, so nobody can read its Ingress settings. **Unverified.**

Either way, gpubox can't choose the scheme, because the object has no field for it. That is enough to keep this path out (section 3, option 2).

### 2.4 Training

| Fact | Source |
|---|---|
| HyperPod's own job type is `HyperPodPyTorchJob` (`sagemaker.amazonaws.com/v1`), run by the add-on `amazon-sagemaker-hyperpod-training-operator`. Its schema is in no public repo. | `sagemaker-hyperpod-cli/src/sagemaker/hyperpod/training/hyperpod_pytorch_job.py:46-51` |
| The image must contain `hyperpod-elastic-agent`, and the command must start through `hyperpodrun`. A plain `python train.py` is not the supported path. | [training operator install](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-eks-operator-install.html) |
| A plain Kubernetes Job also runs on HyperPod nodes. AWS's training access policy covers jobs and pods. | [cluster-access policies](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-studio-setup-eks.html) |

### 2.5 IAM and Kubernetes access

| Fact | Source |
|---|---|
| A person or agent needs an EKS access entry (the mapping from an IAM identity to Kubernetes groups) before it can call the cluster. Kubernetes RBAC (role-based access control) then decides what it may do. | [model deployment setup](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html) |
| AWS's access policy `AmazonSagemakerHyperpodInferencePolicy` gives full access to RayCluster, RayService, InferenceEndpointConfig and pods in a namespace, read-only on ConfigMaps, nothing on Secrets, and "Can create a `RayDashboardConnection`". The gpubox design assumed no EKS access policy covers `ray.io` (`docs/specs/2026-10-11-gpubox-design.md:296`). This one does, but it is too broad for the agent. | [cluster-access policies](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-studio-setup-eks.html) |
| Pods get no node credentials unless they use `hostNetwork`. S3 access from pods needs EKS Pod Identity or IRSA (IAM roles for service accounts). | [prerequisites](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-prerequisites.html) |
| The Inference Operator's role (`AmazonSageMakerHyperPodInferenceAccess`) may create and delete any SageMaker endpoint tagged `CreatedBy=HyperPodInference`, account-wide. | [policy](https://docs.aws.amazon.com/aws-managed-policy/latest/reference/AmazonSageMakerHyperPodInferenceAccess.html) |
| The `sagemaker-hyperpod` package (`hyp` CLI) rewrites `~/.kube/config`, pins `click==8.1.7` and even lists `pytest` as runtime dependencies, and sends telemetry with the account ID. We found no opt-out. gpubox should not wrap or import it. | `sagemaker-hyperpod-cli/setup.py:59-93`, `src/sagemaker/hyperpod/common/utils.py:195-271`, `common/telemetry/telemetry_logging.py:95-143` |

### 2.6 Networking

- Nodes sit in private subnets and must reach the EKS API and S3. Chart images come from Docker Hub and quay.io, so the VPC needs a NAT gateway (outbound-only internet access) or mirrored images ([custom VPC](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites.html), `sagemaker-hyperpod-cluster-setup` `vpc-template.yaml:345,361`).
- Hugging Face downloads need internet egress to `*.huggingface.co` and `*.hf.co` ([deploy page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-deploy-ftm.html)).
- AWS's own docs-site tutorials put an `internet-facing` ALB in front of Ray and of a model (`ai-on-sagemaker-hyperpod/website/docs/00-eks-orchestration/inference/ray-service/ray-service-readme.md:174-182`, `.../load-balancer-inference/inference-with-loadbalancer.md:221,292`). gpubox must never copy those patterns.
- AWS's quick-setup VPC template makes public subnets that hand out public IPs (`vpc-template.yaml:109`).

### 2.7 Cost (us-east-1, public price list published 2026-10-22)

- There is no separate HyperPod fee. The machine rate is the fee. Its price-list usage type is `<REGION>-Cluster:ml.<type>`. gpubox already reads the `Host:` and `Train:` types, so adding `Cluster:` is small.
- You pay from when the lifecycle script starts until the machine terminates. Idle nodes bill. A group at 0 costs nothing. A launch that fails (for example, no capacity) costs nothing. A lifecycle script that fails is billed for its runtime, then retried ([continuous provisioning](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-scaling-eks.html), "Usage metering"). These rules are written for continuous provisioning, the default.

| Type | HyperPod $/h | SageMaker hosting $/h |
|---|---|---|
| ml.t3.large | 0.10 | n/a |
| ml.t3.xlarge | 0.20 | n/a |
| ml.g4dn.xlarge | 0.7364 | 0.736 |
| ml.g6.xlarge | 1.127 | 1.1267 |
| ml.g5.xlarge | 1.408 | 1.408 |
| ml.g6e.xlarge | 2.61 | 2.6054 |
| ml.p4d.24xlarge | 25.91 | 25.251 (HyperPod +2.6%) |
| ml.p5.48xlarge | 66.048 | 63.296 (HyperPod +4.3%) |

Other costs: EKS $0.10/h (or $0.60/h in extended support), a NAT gateway $0.045/h plus $0.045/GB, its public IPv4 $0.005/h, HyperPod EBS $0.14/GB-month. AWS's default FSx for Lustre adds about $0.35/h. Sources: AmazonSageMaker, AmazonEKS and AmazonVPC price lists, and [VPC pricing](https://aws.amazon.com/vpc/pricing/). Its example is us-east-2, and us-east-1 is assumed the same, **unverified**.

### 2.8 Quotas and regions

- HyperPod has its own quota family: "ml.X for cluster usage". It also has "Maximum number instances allowed per SageMaker HyperPod cluster" and "Total number of instances allowed across SageMaker HyperPod clusters" (`L-3308CCC7`) ([prerequisites](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites.html)).
- For new accounts, every "cluster usage" quota and `L-3308CCC7` default to 0 ([SageMaker quotas](https://docs.aws.amazon.com/general/latest/gr/sagemaker.html)). gpubox's current endpoint and training quota checks don't cover this family.
- HyperPod is documented in 18 regions, including us-east-1 and us-west-2 ([HyperPod](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod.html)). Whether EKS orchestration covers every one of them is **unverified**.

### 2.9 Prior art

- **HyperPod InstantStart** is an open-source, agent-driven HyperPod control plane, linked from an AWS blog (2026-09-04). It has a Kiro CLI agent, 38 MCP tools, skills and a web UI. It creates EKS first and then HyperPod, in separate stages.
  - Repo: `github.com/haozhx23/HyperPod-InstantStart`, a personal account, linked from the blog.
  - Its management container's security group "allows public access ... for convenience". gpubox must not copy that.
  - [blog](https://aws.amazon.com/blogs/machine-learning/run-agent-driven-amazon-sagemaker-hyperpod-operations-with-instantstart/)
- **SkyPilot** runs on HyperPod as plain Kubernetes. It uses its own pods, Kueue queue labels and EFA detection, but neither HyperPod custom object (`skypilot/examples/hyperpod-eks/README.md`, `sky/skypilot_config.py:1281-1299`).
- **dstack** and **kubetorch** have no HyperPod code.

## 3. Options for a gpubox HyperPod target

What gpubox has today for EKS:
- The `[eks]` config table (context and namespace) is validated (`src/gpubox/config.py:313-319`).
- The target itself is not built: `targets.get("eks")` says it lands in M4 (`src/gpubox/targets/__init__.py:17`).
- M4 is designed (a KubeRay RayService in the user's namespace) but gated: "built after two design-partner asks" (`docs/specs/2026-10-11-gpubox-design.md:477`, `docs/product-decisions.md:94`).
- Standing rules that bound every option:
  - "gpubox never creates clusters" (`docs/product-decisions.md:10`).
  - HyperPod inference was cut from v1 (`docs/product-decisions.md:40`).
  - Nothing public (`docs/working-rules.md:22`).
  - Training is always network isolated, ruling R10 (`docs/product-decisions.md:311`).

### Option 1: HyperPod as a kind of EKS (the M4 RayService, plus a small HyperPod layer)

- **What the user must already have:**
  - a HyperPod EKS cluster with a GPU instance group
  - KubeRay installed (one `helm install` from AWS's page)
  - an EKS access entry for their identity
  - a namespace (their team's `hyperpod-ns-*` or one an admin makes)
  - gpubox's printed Roles, applied by an admin
- **Command mapping.** No new target name and no new config key. `--on eks` with the HyperPod cluster's kube context. Plan turns the HyperPod layer on when the context's EKS ARN belongs to a HyperPod cluster.

| Command | On HyperPod | New over plain M4 |
|---|---|---|
| `init` | as M4 | none |
| `plan` | M4 preflight, render, diff | Read `ListClusters`/`DescribeCluster` to find the HyperPod cluster, its groups and its Karpenter mode, and `ListClusterNodes` for healthy counts. Pick the GPU group by `ml.*` type, sized with the existing catalog. Add a node-health affinity. Add the two Kueue labels in a namespace that has a LocalQueue. If the reads are denied, warn and treat the cluster as plain EKS. |
| `deploy` | M4 phases | A Kueue workload that isn't admitted is reported as `capacity` |
| `status` | RayService and pod state | the instance group and its node health |
| `invoke`, `logs`, `key rotate` | as M4 (port-forward on 127.0.0.1 plus the gate key) | none |
| `stop` / `start` | `spec.suspend` | the card says `stop` also gives the team's quota back |
| `idle on/off` | Ray autoscaler plus Serve min replicas | the card says what idle really saves (see below) |
| `down` | delete the RayService, gate Secret, ConfigMaps and local key, then verify | none |
| `bootstrap print --eks` | M4's access entries and three namespaced Roles | plus the KubeRay install line and Kueue read verbs |
| `doctor` | M4 checks | cluster found, KubeRay present, autoscaling mode |

- **What idle really saves.** On static groups, scale to zero frees GPUs for other teams but saves no money. With Karpenter, freed nodes stop billing. Under task governance, AWS says an admitted RayCluster holds quota for its full declared size for its whole life. It holds that quota idle or not, until it is deleted ([Ray quota behavior](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-ray-task-governance-quota.html)). So a scaled-to-zero RayService still holds its team's quota. What "declared size" means for an autoscaling worker group (min or max replicas) is **unverified**.
- **What is reused:** all of M4 (config, ledger fields and event flows already in code, `ship/` bundles, the Serve gate, the consent card, `approve`/`ui`, the port-forward proxy). The instance catalog sizes HyperPod nodes for free.
- **Consent and permissions:**
  - Every deploy stays consent-gated (P6), as now.
  - The card's money line changes. On static groups: "uses N GPUs of group X, billed by the cluster whether this runs or not". With Karpenter: "may add up to N × ml.X at $Y/h".
  - IAM: read-only HyperPod calls (`DescribeCluster`, `ListClusters`, `ListClusterNodes`). gpubox makes no HyperPod writes in plan, apply or teardown.
  - Kubernetes: M4's three namespaced Roles, plus Kueue reads.
  - Don't give the agent `AmazonSagemakerHyperpodInferencePolicy` (too broad, section 2.5).
  - Pin the HyperPod cluster ARN beside the EKS ARN in the ledger and check both before each write.
- **How nothing becomes public:**
  - The same rules as M4: ClusterIP only. The linter refuses LoadBalancer, NodePort, Ingress, Gateway and HTTPRoute (`docs/specs/2026-10-11-gpubox-design.md:330`).
  - Port 8000 is forwarded only, and only with the gate key.
  - Add to the linter and the skill's Never list: `RayDashboardConnection`, `HyperpodRayEndpointAccessStrategy`, and the Ray Endpoint Operator.
  - None of this depends on the unknown ALB.
- **Work size:** M4 itself, about the size of M1a Part B (16 tasks). Add about 4-5 HyperPod tasks. They are the cluster lookup and group sizing, the health affinity and Kueue labels, and the card wording. The others are the linter and Never-list kinds, and a doctor check.
- **Risks:**
  - It is unverified whether Kueue admits the RayCluster when only the RayService carries the labels.
  - It is unverified whether HyperPod GPU nodes are tainted by default. That decides where the Ray head goes when a cluster has only GPU groups. Admins can set custom taints per group, and `DescribeCluster` returns them (`InstanceGroups[].KubernetesConfig.CurrentTaints`), so plan can read them ([DescribeCluster](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeCluster.html), [labels and taints](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-custom-labels-and-taints.html)). Nodes under deep health checks get a `NoSchedule` taint.
  - The receipt on static groups shows GPU-hours used and `usd` "unknown", as M4's EKS receipt does.
  - S3 code mode still waits on M4's open "EKS identity" question. ConfigMap mode does not.

### Option 2: the HyperPod Inference Operator (`InferenceEndpointConfig`)

- **What the user must already have:** the inference add-on and everything it needs. That is the AWS Load Balancer Controller, KEDA, cert-manager, the S3 and FSx CSI drivers, metrics-server, a TLS bucket and 3-4 IAM roles ([setup](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html)). That is much more than KubeRay to install by hand. But clusters made with the console's quick or custom setup get the add-on and its dependencies by default ([KV cache blog](https://aws.amazon.com/blogs/machine-learning/managed-tiered-kv-cache-and-intelligent-routing-for-amazon-sagemaker-hyperpod/), [setup blog](https://aws.amazon.com/blogs/architecture/unlock-efficient-model-deployment-simplified-inference-operator-setup-on-amazon-sagemaker-hyperpod/)). So many users will already have it.
- **Command mapping:**
  - `plan` renders one object, with `worker.image` set to gpubox's pinned vLLM or TEI DLC, weights from gpubox's S3 cache, `endpointName: gpubox-<id>` and the `gpubox:app` tag.
  - `deploy` applies it. Ready means `status.endpoints.sagemaker.state == CreationCompleted`. Failed means `DeploymentFailed` (`sagemaker-hyperpod-cli/test/integration_tests/inference/sdk/test_sdk_custom_s3_inference.py:103-130`).
  - `invoke` uses gpubox's SigV4 `InvokeEndpoint`, without an inference component.
  - `status` and `logs` read the object, the endpoint and the pods.
  - `stop`, `start` and `idle` patch the replicas.
  - `down` deletes the object, then checks that the ALB, the endpoint and the imported certificate are gone.
  - `train` has no mapping.
- **What is reused:** the SageMaker engine renders, staged weights, SigV4 invoke and the proxy. Little of M4.
- **Consent and permissions:** the operator's own role imports the certificate and creates the SageMaker endpoint, account-wide, under its `CreatedBy=HyperPodInference` tag. The ALB is made by a second role, the Load Balancer Controller's. Its standard policy is scoped only by the controller's own `elbv2.k8s.aws/cluster` tag (`aws-load-balancer-controller` v2.13.0 `docs/install/iam_policy.json`), not by anything gpubox or HyperPod sets. gpubox's rule "can only delete or change what it created" (`docs/specs/2026-10-11-gpubox-design.md:321`) no longer holds. The card would list resources gpubox doesn't make.
- **How nothing becomes public:** gpubox can't. The object has no scheme field, and the default is unsettled (section 2.3). Mitigations, all untested:
  - an admin-set IngressClassParams with `scheme: internal`
  - no subnet tagged `kubernetes.io/role/elb`
  - a check after every apply that deletes the object if its ALB is internet-facing

  A check after creation is already too late under the rule.
- **Work size:** medium to large, and mostly separate from M4.
- **Risks:** it reverses the v1 cut. Another risk is the public ALB question. It is unverified whether streaming, the 60 s invoke timeout and the zero-pods state behave through the registered endpoint. It is also unverified whether that endpoint costs extra.

### Option 3: HyperPod for training only, serving stays on SageMaker

- **What the user must already have:** a HyperPod cluster with a GPU group, a namespace and a printed Role. They also need an EKS Pod Identity association (admin-applied) for S3 access, and the gpubox stack in the same account and region.
- **Command mapping:**
  - `train plan` renders a plain `batch/v1` Job, with `activeDeadlineSeconds` set to the max runtime.
  - `train run` applies it, consent-gated.
  - `status` and `logs` read the Job and its pods.
  - `stop` suspends or deletes the Job. `down` deletes it and the staged objects.
  - `deploy --from-run` is unchanged.
  - A plain Job beats `HyperPodPyTorchJob`, which needs the elastic agent baked into the image (section 2.4).
- **What is reused:** most of M1c (staging, dataset leases, the eval gate, `--from-run`, the receipt).
- **Consent and permissions:** it needs an IAM role trusted by `pods.eks.amazonaws.com`. That is M4's open "EKS identity" decision.
- **How nothing becomes public:** there is no Service at all. But egress is open. R10 needs a NetworkPolicy, and gpubox applies none, so R10 needs an exception or an admin-applied policy that `doctor` checks.
- **Work size:** medium, 8-10 tasks, plus the identity decision. It needs no M4 work.
- **Risks:** the R10 conflict. Pod Identity is admin work. Single-node only.

### Recommendation: option 1

- It is the only option where gpubox itself keeps "nothing public" and "deletes only what it created".
- It needs nothing HyperPod-specific on the cluster beyond open-source KubeRay, which AWS documents as the Ray Serve path.
- It is mostly M4, so the same build also delivers plain EKS, which already has a real test cluster.
- The HyperPod layer is small (4-5 tasks) and makes no HyperPod writes.
- Option 2 waits until a user needs operator-only features (disaggregated prefill and decode, tiered KV cache, the gateway) and the ALB scheme is confirmed internal.
- Option 3 is a good later slice, once the EKS identity question is answered.
- Before finalizing the M4 plan, clone and read InstantStart's staging and teardown code (the "study OSS first" rule).

Build order:
1. The M4 RayService target. Test it on local k3d, then on the shared EKS test cluster in `gpubox-test`.
2. The HyperPod layer, unit-tested on API-shaped DescribeCluster data.
3. One real HyperPod run at the end, if the human approves a test cluster (decision 2).

## 4. How to test it for real

### 4.1 Why the shared EKS test cluster can't host HyperPod

- It runs Kubernetes 1.36 in Auto Mode (`docs/working-rules.md:38`). HyperPod supports only 1.30-1.35, and Auto Mode is not mentioned.
- Attaching installs cluster-wide charts and adds nodes. That breaks "test only in `gpubox-test`, never touch anything else" (`docs/working-rules.md:37`).
- So a real HyperPod test needs its own EKS cluster and VPC.
- Plain-EKS M4 tests still run on the shared cluster.

### 4.2 The smallest setup (SageMaker test account, us-east-1)

| Piece | Choice |
|---|---|
| VPC | One /16, two private subnets in two AZs (EKS needs two), one public subnet that holds only the NAT gateway (`MapPublicIpOnLaunch=false`), a free S3 gateway endpoint. No subnet tagged `kubernetes.io/role/elb`. |
| EKS | 1.35, auth mode `API`, add-ons `vpc-cni`, `kube-proxy`, `coredns`, `eks-pod-identity-agent`. No node group. Control-plane logs off. |
| Helm | `HyperPodHelmChart` at a pinned commit, with Neuron, EFA and MPI off. Whether `CreateCluster` checks for other sub-charts is **unverified**. Then KubeRay. |
| Lifecycle script | A no-op `on_create.sh` in S3. The node role gets read access to that one prefix of the gpubox bucket, because the managed policy reads only `sagemaker-*` buckets. |
| HyperPod | `Continuous` mode, one group `cpu` with 1 × `ml.t3.large` (11 pods, and `ml.t3.medium` fits only 5). A second group `gpu` with 1 × `ml.g5.xlarge`, only for GPU rungs. No deep health checks. Tag `gpubox:app=test-<run>`. |
| FSx, inference add-ons | none (option 1 needs neither) |

The smallest `CreateCluster` request (placeholders, with the shape from [CreateCluster](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateCluster.html)):

```json
{
  "ClusterName": "gpubox-test-<run>",
  "Orchestrator": {"Eks": {"ClusterArn": "<eks-cluster-arn>"}},
  "NodeProvisioningMode": "Continuous",
  "NodeRecovery": "Automatic",
  "VpcConfig": {"SecurityGroupIds": ["<sg>"], "Subnets": ["<private-subnet>"]},
  "InstanceGroups": [{
    "InstanceGroupName": "cpu", "InstanceType": "ml.t3.large", "InstanceCount": 1,
    "LifeCycleConfig": {"SourceS3Uri": "s3://<bucket>/<prefix>/", "OnCreate": "on_create.sh"},
    "ExecutionRole": "<node-role-arn>"}],
  "Tags": [{"Key": "gpubox:app", "Value": "test-<run>"}]
}
```

Build our own small CloudFormation frame (VPC, NAT, EKS, roles). Then the test driver runs `helm` and a boto3 `CreateCluster`. Don't reuse AWS's quick-setup stack: it defaults to FSx on, public subnets that hand out public IPs, all EKS logs and MLflow (`sagemaker-hyperpod-cluster-setup` `main-stack-eks-based-template.yaml:567-570,1188`, `vpc-template.yaml:109`).

**Cost.** EKS $0.10 + NAT $0.045 + its IP $0.005 = $0.15/h for the empty frame.

| Tier | What runs | $/hour |
|---|---|---|
| Frame | VPC, NAT, EKS, HyperPod with 0 nodes | 0.15 |
| CPU | frame + 1 × ml.t3.large | 0.25 |
| GPU | frame + 1 × ml.t3.large + 1 × ml.g5.xlarge | 1.66 |

- A session is about 2 hours of frame (create, tests, delete) and about 1 hour of nodes.
- A CPU session costs about $0.40. A GPU session costs about $1.80, plus a few cents of NAT data for images.
- Keeping the frame up between sessions costs about $110 a month.
- Option 2 would add the inference add-ons, a bigger CPU node (ml.t3.xlarge, +$0.10/h) and ALB checks.

### 4.3 Quotas

Measured by the main session on 2026-10-22, read-only, in the SageMaker test account, us-east-1:
- No HyperPod clusters exist (us-east-1 and us-west-2).
- 209 "cluster usage" quotas. Every AWS default is 0, and 37 have been raised.

| Type | Code | Applied | Enough? |
|---|---|---|---|
| ml.t3.large | L-7B131A59 | 20 | yes |
| ml.t3.medium | L-FD4AD312 | 50 | yes |
| ml.m5.xlarge | L-E9225B85 | 20 | yes |
| ml.g5.xlarge | L-4645950E | 1 | yes, one GPU node |
| ml.g6.xlarge | L-6F0EC0FD | 0 | no, so test on g5 instead |

- "Total number of instances allowed across HyperPod clusters" (`L-3308CCC7`, new-account default 0) reads 30 (applied), read-only, 2026-10-22. No quota request is needed (decision 5 is moot).
- The HyperPod GPU node counts toward the shared account's 2-4 GPU instance cap.
- The VPC, Elastic IP and NAT quotas are 5 each. On 2026-10-22 the account used 2 VPCs, 3 Elastic IPs and 3 live NAT gateways, and had no EKS cluster. One test frame fits. The account is shared, so re-check the counts before each session.

### 4.4 Create and delete times

| Step | Time | Source |
|---|---|---|
| EKS control plane | 8-12 min | [InstantStart blog](https://aws.amazon.com/blogs/machine-learning/run-agent-driven-amazon-sagemaker-hyperpod-operations-with-instantstart/) |
| Full console flow (VPC, EKS, operators, HyperPod) | about 20 min | [autoscaling blog](https://aws.amazon.com/blogs/machine-learning/introducing-auto-scaling-on-amazon-sagemaker-hyperpod/) |
| Our whole setup | about 25-35 min | lens estimate |
| Node join, scaling a group from 0 to 1 | **unverified** | measure in the first spike |
| Delete (HyperPod, EKS, VPC) | **unverified**, budget 15-25 min | measure in the first spike |

Write the measured times to `docs/spikes/hp/`.

### 4.5 Test ladder (each rung gates the next)

| Rung | Proves | Cost | Where |
|---|---|---|---|
| L0 | Render, linter, card wording, HyperPod layer logic on API-shaped DescribeCluster data. The RayService path on k3d with real KubeRay (HyperPod's KubeRay is upstream). A k3d node labelled like HyperPod tests gpubox's selectors only. | $0 | unit, integration/local |
| L1 | M4 end to end on plain EKS, in `gpubox-test`, on the shared test cluster | existing cluster | integration/aws |
| L2 | Our frame and IAM work. `CreateCluster` goes InService. The `ml.t3.large` joins. Plan finds the HyperPod cluster. A CPU RayService runs, and a port-forward invokes it. Then `down`, and teardown verified | about $0.40 | integration/aws, `aws_exclusive` |
| L3 | GPU group with 1 × `ml.g5.xlarge`, a GPU RayService, the health affinity, teardown verified | about $1.80 | `aws_gpu`, end of milestone only |
| optional | Karpenter scale from 0 (cold-start time), and a task-governance namespace (Kueue admission of a RayService) | similar to L3 | only if a decision needs it |

### 4.6 Teardown checklist (in this order)

AWS says to delete HyperPod first and EKS after. The reverse "may result in lingering resources" ([delete page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-operate-cli-command-delete-cluster.html)). Load balancers must go before EKS, or they block VPC deletion ([re:Post](https://repost.aws/knowledge-center/eks-delete-cluster-issues)).

1. `gpubox down` for each test app, then delete the `gpubox-test` namespace. Check that no ALB, target group or `k8s-*` security group exists in the VPC.
2. `DeleteCluster`. Poll `DescribeCluster` until it is not found, and `ListClusterNodes` until it is empty.
3. Delete the EKS add-ons we made and their Pod Identity associations.
4. Delete the EKS cluster and wait.
5. Delete network interfaces left `available` in the VPC.
6. Delete the frame stack (VPC, subnets, NAT, its Elastic IP, S3 endpoint, security group, roles) and wait for `DELETE_COMPLETE`.
7. Delete the log group `/aws/sagemaker/Clusters/<name>/<id>` (and `/aws/eks/<eks>/cluster` if logging was on).
8. Delete the lifecycle-script prefix in S3.
9. Delete leftover IAM roles and the OIDC provider (if IRSA was used). The service-linked role `AWSServiceRoleForSageMakerHyperPod` is an accepted leftover.
10. Verify read-only. No `gpubox-test-*` in `sagemaker list-clusters` or `eks list-clusters`. No NAT, Elastic IP, VPC, network interface or load balancer with our tag or in our VPC. The tag API lists nothing live. Re-check each item with Describe, as the reaper does.

- The reaper (`tests/reaper/reap.py`) needs these types, in this order, and `--verify` must fail on any of them.
- Whether `DeleteCluster` removes the EKS access entries it made is **unverified**. They go with the EKS cluster anyway.

"Nothing public" checks in every HyperPod test:
- No subnet carries `kubernetes.io/role/elb`.
- Every load balancer in the VPC is `internal` (there should be none).
- No network interface has a public IP except the NAT gateway's.

### 4.7 What can be tested locally first ($0)

- **Runs for real on k3d:** the RayService path with real KubeRay, M4's namespaced Roles under real RBAC, and the linter.
- **Plain logic tests:** the HyperPod layer's logic on DescribeCluster shapes taken from the API reference. This is pure logic, which the rules allow (`docs/working-rules.md:19`).
- **Possible:** upstream Kueue on k3d to check the queue labels. Whether it matches HyperPod's task-governance setup is **unverified**.
- **Can't run off AWS:** `CreateCluster`, node join, the health agent, Karpenter, and the closed operators.

## 5. Decisions only the human can make

1. **Lift the M4 gate and build option 1?**
   - (a) Yes: build M4 now, with the HyperPod layer. **Recommended.** "Do eks hyperpod" reads as lifting your own gate, so this records it in `docs/product-decisions.md`.
   - (b) Research only for now.
   - (c) Build option 2 or option 3 instead.
2. **A real HyperPod test cluster?**
   - (a) The test driver creates and deletes a small frame each session in the SageMaker test account (about $0.40 CPU, about $1.80 GPU). It does this only at rungs L2 and L3, at the end of the slice. **Recommended.** It is test infrastructure, like the `aws_stack` fixture, not a product feature.
   - (b) You create and own a small HyperPod cluster, and gpubox tests only in its `gpubox-test` namespace. Kept up, it costs about $110 a month for the frame plus any nodes.
   - (c) No real HyperPod test. The HyperPod layer ships unit-tested and is labelled untested on HyperPod. Plain-EKS parts are still tested for real.
3. **The NAT gateway's public IP (only if 2a or 2b).** The rule says never create public IPs. A NAT gateway's IP is outbound-only: nothing can connect in.
   - (a) Allow it for this test VPC only. **Recommended.**
   - (b) No NAT. That means about 10 interface endpoints (about $0.10/h), ECR pull-through caches for Docker Hub and quay, and a manual nvcr.io mirror. It also means no Hugging Face access.
4. **How the devbox reaches the test cluster's EKS API (only if 2a or 2b).**
   - (a) EKS's public endpoint, IAM-authenticated, limited to the devbox's egress address range, with private access on for the nodes. **Recommended.**
   - (b) A private endpoint only, reached through an in-VPC path (SSM). This is more work, and its bootstrap order is **unverified**.
5. **Quota request in the shared account (only if `L-3308CCC7` reads 0).**
   - (a) Request 2, enough for one CPU and one GPU node. **Recommended.**
   - (b) Don't, and fall back to 2c.

   The type quotas are already enough (section 4.3).
6. **Does gpubox ever create clusters?**
   - (a) Never. gpubox prints a checklist: KubeRay, access entries, Roles, and the Kubernetes version and support-cost warning. **Recommended.** This keeps `docs/product-decisions.md:10`.
   - (b) An opt-in `gpubox cluster create` for HyperPod. This means a new consent class, a long-lived floor cost and admin-wide changes.
7. **Option 2 and option 3 later.**
   - (a) Keep option 2 cut. Queue option 3 after option 1, once the EKS identity question and an R10 exception are decided. **Recommended.**
   - (b) Plan option 3 now, ahead of M4.

## 6. Open questions and what was not verified

The main open item:
1. Whether the Inference Operator's ALB is internal or internet-facing by default, and its security-group rules (section 2.3). It matters only for option 2.

Option 1 items, to settle in the first spike:

2. Whether Kueue admits a RayService's RayCluster when only the RayService has the labels. (AWS already says an admitted RayCluster holds its full declared quota until deleted, section 3.)
3. Whether HyperPod GPU nodes carry a GPU taint by default. `DescribeCluster` shows any custom taints per group.
4. GPU node cold start: the time from a waiting pod to a ready node under Karpenter. Also the time to scale a static group from 0 to 1.
5. Delete times for HyperPod, EKS and the VPC.
6. Whether `CreateCluster` succeeds with Neuron, EFA and MPI turned off in the chart.
7. The root disk size of `ml.t3.*` nodes. If large images don't fit, the EBS quota `L-E13DF72A` (default 0) must rise.
8. Whether a non-HyperPod node (managed node group, Fargate) can host system pods, and whether EKS Auto Mode can be the orchestrator.
9. Whether `DeleteCluster` removes the EKS access entries it created.
10. Whether "full access to pods" in AWS's access policy includes `pods/portforward`.

Smaller items:

11. The instance-group limit: 20 (CLI guide) or 100 (API).
12. Whether EKS orchestration is available in all 18 regions. `ca-central-1` shows `CreateCluster` but is not on the list.
13. The NAT gateway rate in us-east-1, and HyperPod billing granularity (per second or per hour).
14. Through an operator-registered endpoint (option 2 only): streaming, the 60 s timeout, and behaviour at 0 pods. Also whether gpubox's `route=` custom attributes pass through, and any extra charge.
15. The `HyperPodPyTorchJob` schema, and whether a `Failed` condition exists (option 3 only).
16. Whether the `hyp` telemetry can be turned off. It doesn't matter if gpubox never imports it.
17. Spot pricing for HyperPod. The tests skip it.

# EKS (the person's own Kubernetes cluster)

**When:** the person wants the model as a RayService in a namespace of their EKS cluster (KubeRay 1.6+). Ask which
kube context and namespace. Do not pick them. On a cluster gpubox made, the context is the `context` value
of `gpubox status -d <id> --json`. Ask only the namespace.

**First:** run `gpubox doctor --context <ctx> -n <ns> --json` instead of plain doctor. It checks kubectl, the context, KubeRay, the Kubernetes version (extended support bills $0.60/h, not $0.10/h),
`hyperpod`, `autoscaling`, `inference-addon`, the rights below and the private-only quota. On an EKS cluster ARN it
also runs `credentials`, `stack` and `role` in the cluster's region. Only S3 mode needs these three, so they warn.
- A check fails: say so, stop. A missing right or KubeRay is their admin's step.
- `role` warns: the operator role does not trust their identity. Relay its fix: an admin's step, before a deploy.
- A `private-quota` warning carries a ResourceQuota for them.
- `hyperpod-unread`: their session lacks sagemaker:ListClusters, DescribeCluster or ListClusterNodes, so it plans
  as plain EKS. Their admin adds them.
- `amd64-pool-unseen` (Auto Mode): harmless if a pool of theirs allows amd64.

**What their own kube access needs in that namespace:**
- get, list, create, patch and delete on RayServices and ConfigMaps, get and list on RayClusters.
- get, list and watch on pods, get on Services, create on `pods/portforward`, get on `pods/log`, list on events.
- S3 mode: also get, list, create, patch and delete on ServiceAccounts.
- Optional: get and list on ResourceQuotas (else `private-quota` and the plan's `quota-unreadable` warn).
HyperPod: get on `localqueues.kueue.x-k8s.io` (optional, else plan warns `queue-unread`).

A plan without one stops `access-missing` and names it: their admin's step. gpubox prints no Roles.

**How:** Deploy step 2's wake question applies, with no price or cold-start numbers. Keep warm is **Scale** (no
hold). At zero, a call from any pod in the cluster starts a worker, and its node bills.
1. `gpubox init <org/name> --on eks --context <ctx> -n <ns> --json` (or `--blank` for their own code) writes
   `<dir>`. Its `gpubox.toml` holds the context and namespace.
2. `gpubox plan --dir <dir> --no-color`: show it as is. It has no price or cold-start line (the node pool picks
   the node): say so.
3. `gpubox deploy --dir <dir> --json` files the plan, exits 3. Get the approval (Deploy step 5), wait
   (step 6). A first deploy on a new node takes ~10 min. Events pause in `pods-scheduled` (fails past 15 min) and
   `image-pull` (30 min): keep following.
4. `gpubox invoke --dir <dir> --data '<json>' --json` calls it through a port-forward on 127.0.0.1. `gpubox ui`'s
   `/r/<id>/<route>` keeps one open (5 idle min), keyless: any local program can call it.
5. `gpubox status --dir <dir> --json` says `serving`, `scaled-to-zero`, `waking` or `stopped`. At zero,
   `gpubox invoke` sends nothing and fails `zero-copies` (unless wake is traffic). Say so. `gpubox start` wakes it.
6. Each needs approval. `gpubox stop --dir <dir> --json` removes the head and workers. The code stays.
   `gpubox start --dir <dir> --json` starts them again (a cold start of minutes, at zero it sends one call).
7. `gpubox down --dir <dir> --json` (approved) deletes the RayService, S3 mode's ServiceAccount (after the pods are
   gone), the ConfigMap, the Pod Identity role gpubox made and S3 mode's prefixes. Its receipt lists them. Cost is
   "unknown": the nodes bill until the node pool releases them, minutes after the pods go. On a cluster gpubox did
   not make, the admin's Pod Identity role, policy and association stay. The receipt's `pod-identity-stays` warning
   has the admin's lines that remove them. Give those lines to the person for their admin.

**Redeploy:** edit `app/`, deploy again (approved). The plan says which kind:
- Nothing changed: only the smoke (at zero it wakes a worker).
- In place (edited files): Serve restarts the replicas. Pods and nodes stay. ~2 min for the code to sync.
- A new cluster (a new or removed file, a changed toleration): KubeRay builds a second RayCluster beside the
first. The cluster needs room for both (`quota-too-small`). `gpubox down` then deploy is an outage: ask first.

`eks-runtime-stale`: relay its fix. It sets the idle `gpubox.toml` says, not the last `gpubox idle`
(`eks-idle-change`).

**Private:** ClusterIP Services only. From outside, a port-forward with their kube access. No NetworkPolicy:
say once that any pod in the cluster can reach the Ray head and read what the worker can.

**Tracing** (`[eks] tracing`, default on): the CloudWatch add-on (a gpubox cluster has it) puts AWS's
OpenTelemetry SDK in both Ray pods. A request is a span. Bills: Application Signals $1.50/M requests in and calls
out. X-Ray $5/M traces kept (1/s + 5%, 100k/month free). Off: `tracing = false` (a new RayCluster).

**EFA** (`[eks] efa = true`, off): Ray GPU workers ask their type's EFA (free, else `efa-not-on-type`). Other
clusters need AWS's EFA plugin. No Ray serving gain measured: say so. A new RayCluster.

**Training** (target `eks-training`, `gpubox train init --on eks`): one RayJob, as fine-tuning.md "Train on EKS"
says.

**S3 mode** (the default): gated and private models and `requirements.txt` packages work. An app
with no model, packages or run to copy uses ConfigMap mode and needs no bootstrap.
- gpubox stages the weights once (their Hub login) and the deps into the bucket's `bundles/eks/<id>/`. The pods
  copy both at start as ServiceAccount `gpubox-<id>` via EKS Pod Identity. Code goes in the ConfigMap (1 MiB of
  `app/` max).
- It needs the gpubox stack in the cluster's account and region, and a profile there.
- It needs a Pod Identity role for ServiceAccount `gpubox-<id>`: it reads that prefix and the model's revision,
  and writes `jobs/<id>/`. IAM bills nothing for it.
- On a cluster gpubox made, no admin step: the deploy makes the role, its policy and its association with
  their AWS session. The cluster's maker has the IAM and EKS rights. The plan shows the three and what the role reads
  (`pod-identity-role`). A new revision updates the policy. `gpubox down` deletes the three. Before the pods start,
  the deploy waits until the role works. It uses a probe pod `gpubox-<id>-identity-probe` it makes and deletes
  (never runs, no bill). After 3 min: `pod-identity-not-ready`, deploy again. A role of that name
  gpubox did not make: `pod-role-foreign`.
- On another cluster, an admin applies what `gpubox bootstrap print --eks -d <id>` prints. A new revision there:
`pod-identity-policy`. The admin runs its put-role-policy line again.
- S3 storage bills for the copies. Each wake from zero copies again. A redeploy releases old ones once it serves.
- No stack or account: `s3-mode-unavailable`. No association on another cluster: `pod-identity-missing` (show
  their admin the bootstrap lines). `pod-identity-unread`: gpubox cannot see it. A pod that cannot read the
  bucket: `weights-fetch-failed`. The role trusts Pod Identity's session tags: keep them on.
- **ConfigMap mode** (`[eks] ship = "configmap"`, the opt-out): no S3 and no bootstrap. Each pod fetches the
  weights from the Hub at every start, so the cluster needs egress to huggingface.co (else `weights-fetch-failed`).
  No gated models, no packages.

**Scale** (`[scale]`, ask first) in replicas, a worker each: `demo` (default, 0-1), `warm` (1), `auto`
(`min`-`max`), `fixed` (`max`).
- `min` nodes always bill. `max` (1-64) caps it. A multi-GPU type with no `max`: `max` is the copies it holds (`eks-fill`).
- `target`: calls in flight per replica to add one (default 2, LLM sized).
- `idle_after` (15m-24h, default 15m): quiet time to zero, +5 min.
- EKS only: `scale_out_after`/`scale_in_after` (1s-1h, default 30s/10m): how long above/below target before
Serve adds/drops one.
No `routing`/`hold`. A new `max` builds a new RayCluster. The rest is in place.

A pipeline app's deployments can scale on their own ([several models](several-models.md)).

**Idle:** at zero after 20 quiet minutes by default, if `app/config.yaml` lists every Serve deployment (else its
worker stays). The head (**Head**) and its node bill until `stop` or `down`. `gpubox idle off --dir <dir> --json`
keeps one worker running. `idle on` lets all go (approved).

Your own edit of gpubox's RayService: `idle` refuses `foreign-edit`; a deploy takes it back.

**Health check** (`[eks] health_check_s`, default 5): the seconds between a worker's readiness checks (5 to 60).
3 failures take the worker out of the Service. No bill. A new RayCluster.

**Head** (`[eks] head_cpu`, `head_memory`, ask first): the Ray head's request. Default by `max`: 2 CPU, 4Gi,
more past 4. LLM: 4 CPU, 28Gi+ (16 GB nodes thrash). Bills its node while deployed. Raise for heavy
traffic or GCS timeouts: `head_memory = "16Gi"`. Below default: `eks-head-small`. A change builds a new RayCluster.

**GPU:** a model too big for the CPU worker, or `gpus = 1` (or `"all"`), runs its worker on a GPU node pool: amd64
nodes with the NVIDIA driver. Ray CUDA runs CUDA 12. The Ray LLM image runs CUDA 13.0 and needs
driver 580+. Each node has the taint `nvidia.com/gpu:NoSchedule`. The worker tolerates it.
Ask which pool (a gpubox cluster: the type, which init `--instance-type` writes). Its label and any other taint go in `[eks]`:
`node_selector = { "node.kubernetes.io/instance-type" = "g6.xlarge" }` (or `karpenter.sh/nodepool`), `tolerations = [{ key = "...", operator = "Exists", effect = "NoSchedule" }]`,
and optionally `priority_class_name = "<one of the cluster's>"` for both pods
(preemption order, ask theirs, no bill). Absent: `priority-class-missing`. A gpubox cluster defaults to
`gpubox-head`/`gpubox-worker`.

With the type or GPU named, the plan checks the fit, else warns `gpu-fit-unchecked`. Karpenter picks the node
(their price). No GPU node in time: `unschedulable`: show it. The plan refuses an `nvidia.com/gpu` (or keyless
`Exists`) toleration on a CPU app (`cpu-tolerates-gpu`).

**LLM:** a chat or completion model (one vLLM generates) runs on Ray Serve LLM, AWS's Ray LLM image (vLLM 0.26.0),
with no `app/`. `gpubox init <org/name> --on eks ...` writes the chat preset.
- Name the GPU node type (init `--instance-type g6.xlarge`), else plan stops `gpu-unknown`.
- The plan picks the GPUs (`gpus` pins them). A node bills while its worker runs.
`[engine_args]` work as on SageMaker.
- Call it by the deployment ID: `gpubox invoke --dir <dir> --data '{"messages": [{"role": "user", "content": "Hi"}]}'`.
- An architecture vLLM lacks stops `architecture-unsupported`: offer SageMaker (vLLM 0.31.1).
- Too big for a node: a copy spans the fewest (2-8) that hold it (`eks-pipeline-parallel`), billing
together. Scale-out adds that many, each downloading the weights. HyperPod, past 8: `model-too-large`.

**Ingress** (`[eks] ingress_per_copy`, LLM only, default 1): OpenAiIngress replicas per copy: 0.125, 0.25, 0.5, 1,
2 or 4, 1 CPU each on the GPU nodes. 1 was best for an 8B model on A100. Small models or fast GPUs can need more. Example: `ingress_per_copy = 2`. A
change restarts all copies (13 min at 40). Tune it: benchmark.md step 6.

**MIG slice** (`[eks] partition`, the person's choice, ask first): the worker asks one MIG slice of a GPU:
`partition = "mig-3g.20gb"` (NVIDIA's profile name). The admin turns MIG on. On HyperPod: the
group's `nvidia.com/mig.config` label with HyperPod's GPU Operator (`--mig` below). Otherwise: the NVIDIA GPU
Operator, mixed strategy. EKS Auto Mode cannot do MIG. The plan reads the nodes. None offers the slice: `partition-not-offered`.
Also refused: `partition-tp` (`gpus` past 1), `partition-unknown`, `partition-not-supported` (the GPU lacks it),
`partition-too-small`. vLLM sizes on the slice's memory. The node bills whole. Not for training.

**HyperPod:** gpubox finds a SageMaker HyperPod cluster that runs the EKS cluster (the read-only rights above).
Skip the GPU pool ask and the LLM's GPU name: gpubox picks the group. `[eks] node_selector` takes only the
instance-type key (else `hyperpod-node-selector`). Then:
1. Doctor's `hyperpod` names it. `autoscaling`: static groups or Karpenter.
2. The plan puts the worker on the cheapest group that fits, and the head on an untainted CPU group (on a
   gpubox cluster, `gpubox-cpu`). It uses only nodes HyperPod marks Schedulable. Read its lines:
   - `hyperpod-static`: fixed groups bill anyway. gpubox adds no node.
   - `hyperpod-karpenter`: a worker node may be added at HyperPod's rate while the worker runs. At idle it goes.
     If no head node runs, one is added for the head, billed until `gpubox stop` or `down`.
   - `kueue-not-used`, `hyperpod-quota`: gpubox bypasses the cluster's Kueue (team queue, quota). Show it.
3. gpubox uses a group with its own taint (`team=a:NoSchedule`) only when `[eks] tolerations` lists it
   (`tolerations = [{ key = "team", operator = "Equal", value = "a", effect = "NoSchedule" }]`). Ask first: the
   taint keeps other teams off. gpubox never adds it. Never add HyperPod's health taints (`sagemaker.amazonaws.com/...`).
4. While HyperPod checks or replaces nodes, a deploy can fail `unschedulable`: wait, deploy again.
   `gpubox status` shows the worker's group and nodes. `down`'s receipt has `gpu_hours` (an upper bound).

**New private cluster** (only when asked, bills until deleted): `gpubox request cluster create [opts]` files a plan
(exit 3). The card prices it. Approved: ~19 min (25 with `--hyperpod`) as their `[aws] profile` (admin, tools:
doctor, Node.js 22.18+, npm). EKS Auto Mode, private nodes, a NAT per AZ. API public (IAM) + private, via SSM tunnel
127.0.0.1. Tainted pools (amd64, arm64): on-demand `gpubox-cpu`, `gpubox-gpu` (heads, KubeRay, workers).
Spot/on-demand `gpubox-cpu-mixed`, `gpubox-gpu-mixed` for workers if an app sets `[eks] spot = true` (ask first,
bills up to on-demand, AWS may reclaim it). CloudWatch add-on: metrics, pod logs in
`/aws/containerinsights/<cluster>/`, per metric and Logs GB. Ray's GCS: private Valkey cache, $0.092/h floor +
$0.0023/M ECPUs.
- `--name N` (default `cluster`, ID `N-<hex6>`).
- GPU pools (on by default): any g or p type, bound by EC2 quotas. $0 until a GPU worker runs, then each node's
EC2 + 12%. `--no-gpu`: none.
- `--capacity-reservation cr-<id>` (repeatable): their active Linux g/p reservation. The GPU pools use it first,
then on-demand. Paid used or not (+12% a node). Auto Mode then stops using open reservations by itself.
- `--hyperpod TYPE:COUNT` (repeatable, no cap): a HyperPod group, billed until delete (`ml.g5.xlarge` $1.408/h),
and AWS's observability add-on (Prometheus, per sample, no Grafana).
- `--task-governance` (with `--hyperpod`): AWS's add-on, free.
- `--mig all-3g.20gb` (with `--hyperpod`, ask first): cuts each GPU of the HyperPod GPU groups (a config of
HyperPod's chart: `all-<profile>` or `mixed-...`). HyperPod's GPU Operator replaces the device plugin. No fee. No
whole GPU is left, so apps set `[eks] partition`.
- `--log-retention-days 7` (default 30): the days its four log groups keep logs (per GB stored).
- `--vpc vpc-<id>` (`--subnets <a>,<b>[,...]`, 2+ zones): their VPC and private subnets with a NAT route. gpubox
  then adds only its parts and bills no NAT. Without it, gpubox picks the first 3 zones EKS can use, in name order.
  It picks 2 when Elastic IPs are short: the plan's NAT line says why. No flag picks 2.
- `--region`: any EKS region. Always billed (us-east-1), as the plan's `parts` line: EKS $0.10/h, a NAT per zone
with its IP $0.05/h (3 zones, 2 when Elastic IPs are short) + $0.045/GB, t3.nano $0.0052/h, the GCS cache $0.0923/h,
KubeRay's node ~$0.10/h: ~$0.45/h (3 zones), ~$0.40/h (2).
- Interrupted: `gpubox request cluster create -d <id> --json` resumes (a new approval).

Run it without `--json`: it prints the plan (with `--json` it prints none). Relay it. Ask for the approval as Deploy
step 5 says. No read-only plan and no time line: create ~19 min, delete ~10 min, then a first deploy ~4-10 min. The
approval can take a minute to show in `gpubox events` and `gpubox ls`. To wait: `gpubox events -d <id> --follow`
until phase `ready`. Each minute an `apply started stack` line gives the stack's status, resources done of total
and seconds in (`31 of 60 resources, 312 s in (usually about 19 min)`). A growing total is normal. While it
creates, `gpubox status` shows the plan's $/h. Approve a delete with `--command down`. Then `gpubox init --on eks --context
<the `context` value of `gpubox status -d <id> --json`> -n <namespace>`. Not the `eks` value: init refuses it
(`bad-context`). Its kubeconfig entry is in `~/.gpubox/kubeconfig`, never `~/.kube/config`.
Ask which namespace (`default` if they name none). On a cluster gpubox made, the deploy plan lists
`create namespace <ns>` for a missing one, and the approval makes it. `gpubox down` never deletes it. `gpubox cluster
delete` takes it with the cluster (its plan names it). On another cluster, plan stops `namespace-missing` with the
exact `kubectl` line: their admin's step. Another namespace: edit `[eks] namespace` in `gpubox.toml`, plan again.

**Cheap cluster:** `--no-gpu --log-retention-days 1`: no GPU pool (CPU apps only), no HyperPod group, logs kept 1
day, about $0.45/h.

**Tunnel:** each gpubox command opens its own SSM tunnel to the API (127.0.0.1, no bill) and stops it at its end.
Do not hold `gpubox cluster tunnel` in your shell. For kubectl, the person runs it in their own terminal, and stops
it (Ctrl-C) before `cluster delete` (else it exits TargetNotConnected).

**A failed apply:** plan again (`eks-unchanged` if all is in place), then deploy: a smoke only, a new approval.

`gpubox request cluster delete -d <id> --json`
deletes what gpubox made (`cluster-in-use` until each app is down).

**After upgrading gpubox:** the next deploy may run a second RayCluster (both bill) for minutes. Say so.

**Video and image generation** (SGLang, calls: [diffusion](diffusion.md)): init with `--instance-type p4d.24xlarge`.
One node: SGLang beside Ray Serve, a job a replica, `[scale]` and idle as an LLM's, S3 mode only, results in
`jobs/<id>/`. No HyperPod or `partition`. `nodes = 2` in `[eks]` (ask first): one job over 2 nodes on EFA, outside
Ray, billed until `stop` or `down`, with rights on StatefulSets, Services, delete pods
([when](benchmark.md#video-nodes)).
On a gpubox cluster that deploy also makes its own AL2023 node group for those nodes, which `stop` scales to 0 and
`down` deletes. The deploy needs rights on `eks:CreateNodegroup`, `eks:CreateAddon`,
`ec2:CreateLaunchTemplate` and `iam:PassRole` for the cluster's EFA node role, and `get` on `nodeclasses`.

**Not on EKS** (say so, offer SageMaker): the TEI and vLLM pooling engines (an embedding or reranker model runs
on Ray instead), vision chat, speech in and out.

**Logs:** `gpubox logs --dir <dir> --since 15m --json`: the pods' own lines (`source` head, worker, weights),
not Ray's (`kubectl logs`).

**Expose** (`gpubox expose -d <id>`, with `--nlb` (default) or `--alb`, and `--internet-facing`, only when the person
asks to reach the model from outside the cluster): prints one YAML file. Give it to the person to read, fill in and
apply with their own `kubectl`. Never apply it yourself.
- Default: an internal NLB (a Service of type LoadBalancer) with TLS on 443. `--alb`: an internal ALB (an Ingress, with
  its IngressClass and IngressClassParams) in front of the deployment's Serve Service.
- They fill in `<certificate-arn>` and `<allowed-source-cidr>` (and `<waf-acl-arn>` for an ALB). The file never
  allows `0.0.0.0/0`. An unfilled value is refused, so an unedited file opens nothing.
- `--internet-facing` is their explicit choice: ask first. The file then warns that anyone who can reach it can call
  the model. The ALB needs sign-in (OIDC or Cognito, set in the file). An NLB cannot sign users in.
- The model API has no sign-in of its own. Say so every time.
- Needs the AWS Load Balancer Controller (EKS Auto Mode has it). It bills about $0.0225/h in us-east-1 (about $16 a
  month) plus usage, until they delete it.
- `kubectl apply -f expose.yaml` makes it. `kubectl delete -f expose.yaml` removes it. `gpubox down` does not delete
  it: they delete it first.
- Refused: SageMaker (IAM-signed calls), Bedrock, training runs, SGLang jobs, a deployment not deployed yet.
- Example: `gpubox expose -d <id> --json` (the file is the `manifest` field), or `gpubox expose -d <id> > expose.yaml`.

**Never:** port-forward 8265 or 10001, or apply a LoadBalancer, Ingress, NodePort, Gateway or HTTPRoute yourself.
Never create a RayDashboardConnection or a HyperpodRayEndpointAccessStrategy, install the HyperPod Ray Endpoint
Operator, or ask for the AmazonSagemakerHyperpodInferencePolicy access policy. Never edit or delete gpubox's objects
with kubectl yourself: `gpubox down` does it.

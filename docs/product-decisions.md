# Product decisions

## 2026-11-26 — The dashboard carries the brand, and its mark travels inside the bundle

The mark is one file, `src/gpubox/ui/static/mark.png`, served by `GET /mark.png` through the same Guard as every
other route. It is the cube of `docs/logo.jpg`, 64 x 64, with its background matted, which is why it sits on the dark
theme without a halo. The dashboard's header, the approvals page's header and both tab icons read that one path. The
pages' CSP already allows `img-src 'self'`, so the route needs nothing new from it.

An earlier version of this change carried the same bytes as a base64 data URL in the bundle and again in
`consent.html`. One file is smaller (the bundle lost 11 KB), it cannot drift between the two pages, and the browser
caches it once.

The accent colour is the logo's violet (`--color-brand-*` in `app.css`, in oklch; the same hex pair in
`consent.html`, which holds its own CSS). It carries actions, links, focus and the caret, and nothing decorative. A
design detector reads violet text as a tell of generated work; here it is the product's own mark colour, taken from
the logo the maintainer drew.

The approvals page now carries the dashboard's header bar, and its recap line and its Approve and Refuse buttons sit
in one block that sticks to the bottom of the card. A real plan is longer than the window, so before this the
decision and the money it costs were both below the fold.

The current agreed shape of gpubox, newest decisions applied. Details and evidence are in `docs/specs/`.


## 2026-11-26 — The CloudWatch add-on is pinned one version below the default, so the GPU exporter runs

**The defect.** The pinned CloudWatch observability add-on ships dcgm-exporter 4.9.0. On a GPU node it initialises
DCGM, queries the A100's 7 profiling metric groups, logs `Failed to initialize NvSwitch/NvLink info: no switches to
monitor: no entities to monitor`, builds the NvLink collector anyway, and exits 1 when DCGM refuses to watch NvLink
fields on an empty group. Read from a live p4d.24xlarge node on 2026-11-26, after 8 restarts in 22 minutes. So a
GPU cluster today has no GPU metrics and one `CrashLoopBackOff` pod. Everything else in Container Insights works:
the CloudWatch agent and Fluent Bit were 4 of 4.

**The fix: `v8.0.0-eksbuild.1`, one below the default, with every exporter on.** The fault is the exporter image,
not the configuration, so the question was which version avoids it. Measured on one p4d.24xlarge on 2026-11-26, each
version set on the same live cluster with the same gpubox values and the GPU exporter on:

| Add-on version | The exporter pod |
|---|---|
| `v8.0.1-eksbuild.1` (1.37's default) | `Error`, 3 restarts in 4 min: `populate collector registry: build DCGM collector for entity type NvLink` |
| `v8.0.0-eksbuild.1` | `1/1 Running`, 0 restarts, `HTTP server started - ready to serve metrics` on 9400 |
| `v7.0.1-eksbuild.1` | `1/1 Running`, 0 restarts |

gpubox pins `v8.0.0-eksbuild.1`. The two v8 configuration schemas are byte-identical, so the pin changes the image
and nothing else, and no monitoring is switched off anywhere. The pin moves back to the default once AWS ships an
exporter that survives on an NVSwitch node.

The same probe also cut the NvLink rows out of the counters ConfigMap the DaemonSet mounts, on `v8.0.1`, and
restarted it: the pod still ended `Error` with 3 restarts. So the remedy that edits the ConfigMap does not work even
before the add-on overwrites it, and the version is the only lever.

**The test that would have caught it.** `test_1a` asserted every add-on pod runs, and passed, because the
dcgm-exporter has no pod at all until a GPU node joins: its DaemonSet sits at desired 0. The GPU rung of
`make test-cluster` now reads the add-on again while the p4d is up, and requires a dcgm-exporter pod on the GPU pool.
The health check itself also grew: a pod must be Ready with no restarts, not merely in phase `Running`, because a
crash-looping pod is `Running` between its exits and that is exactly how this exporter first looked healthy.

**Two claims that did not survive the log**, from the analysis the human brought: the A100 does support NvLink
profiling here (the exporter queried 7 profiling groups), and `dcgm-exporter-config-map` is not missing (it exists,
with 2 keys). The remedy in that analysis also cannot ship: a ConfigMap written by hand and a `kubectl set env` on
the add-on's DaemonSet are reverted by the add-on and by gpubox's own `resolveConflicts: OVERWRITE`.

**What stays switched off with HyperPod, now that it is measured.** gpubox turned off both the CloudWatch GPU and
Neuron exporters there, on the belief that HyperPod's own observability add-on carried both. Read on a live HyperPod
cluster on 2026-11-26, that is half true. The `hyperpod-observability` namespace holds `hyp-obs-dcgm-exporter`, a
node exporter, a node collector, kube-state-metrics and a central collector. It holds **no Neuron exporter of any
kind**, and its DCGM DaemonSet exists at desired 0 even with no GPU node, so an absent Neuron DaemonSet is a real
absence and not one created on demand.

So the GPU exporter stays off, because two exporters on one GPU contend for its profiling counters and HyperPod's
own keeps the metrics. The **Neuron exporter is back on**: switching it off would leave a Trainium instance group
with nothing exporting its metrics at all.


## 2026-11-19 — The node monitoring agent's DCGM server is allowed onto gpubox's tainted GPU nodes

**A gpubox GPU node reports its GPU health.** gpubox now creates the `eks-node-monitoring-agent` add-on with
configuration values that let its `dcgm-server` DaemonSet schedule on gpubox's own nodes
(`spec.NODE_MONITORING`). Its chart tolerates `nvidia.com/gpu` only, and a gpubox GPU node also carries
`gpubox/pool=gpu`. Before this the pod could not land. The agent found no `nv-hostengine`, and the node reported
`AcceleratedHardwareReady=False` / `DCGMError`. With no host engine the agent sees no XID error at all. Nothing then
reports a dead GPU, and nothing replaces it on a managed node group, where `DCGMError` has no repair action. The
add-on now tolerates everything, like the device plugins. The chart's own affinity keeps the pod on NVIDIA instance
types and off Auto Mode nodes, which carry the agent and their own host engine in the AMI.

**A cluster built before this keeps the old configuration**, because a deploy only creates add-ons that are missing.
One command fixes such a cluster, and it is safe to repeat:

```sh
aws eks update-addon --cluster-name <cluster> --addon-name eks-node-monitoring-agent \
  --configuration-values '{"dcgmAgent":{"tolerations":[{"operator":"Exists"}]}}'
```

Then `AcceleratedHardwareReady` should read `True` on every GPU node, with a `dcgm-server` pod on each:

```sh
kubectl get pods -n kube-system -l k8s-app=dcgm-server -o wide
```


## 2026-11-18 — An EFA node group for multi-node deployments, Auto Mode for everything else

Human call: **both**, with the node group scoped to the EFA case (`[eks] nodes > 1`).

- **A managed node group per multi-node deployment**, not a shared pool. Its instance type comes from that
  deployment's own `[eks] node_selector`. One pool could not serve two deployments on different types. gpubox sizes
  it exactly `replicas x nodes`. A stop scales it to zero, and a down deletes it.
- **AL2023, which is the actual fix.** Auto Mode runs Bottlerocket, which attaches the EFA interface and never
  addresses it. The node monitoring agent then reports `InterfaceNotUp`, and EKS replaces the node 30 minutes later.
  That replacement deletes the job's pods. Measured: the same hardware on AL2023 reports nothing wrong, with
  `nvidia.com/gpu` 8 and `vpc.amazonaws.com/efa` 4 on a p4d.
- **One subnet, one Availability Zone.** EFA works only inside an AZ, and nothing in the Auto Mode path pinned a
  deployment's nodes to one. The run that landed together did so because the capacity reservation was in one AZ. A
  node group cannot land split.
- **Card 0 `efa`, every other card `efa-only`.** An `efa-only` card takes no address and creates no network device at
  all. The node group also names the capacity reservation when there is one.
- **No AMI is pinned, anywhere.** The node group names `amiType` (`AL2023_x86_64_NVIDIA`) and no `releaseVersion`,
  so EKS gives it the recommended release for the cluster's Kubernetes version (`1.37.1-20261119` on 1.37, read from
  the SSM parameter). The Karpenter pools take Auto Mode's own image, which AWS manages, and the stack's SSM host
  takes the latest AL2023. So a Kubernetes upgrade brings the node image with it and there is nothing to bump by hand.
  The limit: EKS never updates a live node group's AMI. A deployment left serving for weeks keeps the image it started
  on, and gpubox has no way to roll it; `gpubox down` and deploy again is the only path, and it is also what every
  short-lived deployment does by itself.
- **Node repair keeps `InterfaceNotUp` and `InterfaceNotRunning` at `NoAction`** as insurance, not as the mechanism.
  EKS accepts the override, and no run has had to exercise it.
- **gpubox carries the two device plugins** (`aws-efa-k8s-device-plugin`, NVIDIA's). `gpubox cluster create` applies
  them, and a node label confines them to gpubox's own EFA nodes. They never land where Auto Mode provides its
  own. Neither is a managed add-on, which is why they are ours to pin and upgrade. They match no node until a
  multi-node deployment exists.
- **Single-node deploys are untouched**: Auto Mode, one command, no node group.

## 2026-11-18 — `[eks] nodes` is measured at 1.73x, and the card warns that a job over 30 minutes can be repaired away

- **The measured numbers are now gpubox's own, on a gpubox-made cluster.** A 50-step job with an image condition
  takes 521.3 s over 2 nodes against 903.1 s on 1 (1.73x, 1.15x the node cost a job). The same clip on SageMaker
  `ml.p4d.24xlarge` takes 24.9 min, so two EKS nodes are 2.86x end to end. The 10-step spike numbers stay beside
  them. `MEASURED` in `targets/eks/sglang.py` carries both, so the card and the skill quote one source.
- **That 1.73x is a four-card number**, checked when the peer session asked whether it might have been measured
  through one working card (2026-11-18). The kept logs of both captures of that run give the count, read directly
  rather than taken on report. They show 16 and 28 channels on **each** of `NET/Libfabric/0..3/GDRDMA`, evenly
  loaded, and **zero** occurrences of `prov_errno 4126`. The security group gap found later could not have touched it
  either. An Auto Mode node carries the EKS cluster security group alone, measured, and that group holds EFA's
  self-referencing egress rule.
- **So `NetworkingReady: False` costs nothing on the EFA data path**, which the same evidence settles. All four cards
  carried GDRDMA channels on the very nodes reporting the condition. What the condition costs is the 30-minute repair
  exposure above. An AL2023 node group buys the clean node state and removes that kill risk. It does **not** buy
  bandwidth, and moving an existing deployment to one will not make its jobs faster.
- **The card warns about node repair above one node** (`eks-sglang-node-repair`). An EFA-only interface takes no IP,
  so every EFA node reports `NetworkingReady: False`. **EKS replaces a node in that state after 30 minutes.** The
  replacement deletes the node's pods with a minimal grace period. It also bypasses PodDisruptionBudgets and
  `karpenter.sh/do-not-disrupt` (the annotation gpubox already sets does *not* exclude a node from repair — AWS states
  that explicitly). A job under 30 minutes is unaffected, and the measured one is 8.7.
- **Why no run has been killed yet, and why that is luck.** Repair stops while more than 20% of a node pool is
  unhealthy, and a GPU pool whose nodes all have EFA is 100% unhealthy. Both sessions read `NodeRepairBlocked`
  warnings on the live cluster. The protection ends as soon as the pool also runs GPU nodes without EFA (one p4d
  among five healthy nodes is 16.7%, under the brake).
- **Not fixed, and not fixable where gpubox stands.** EKS Auto Mode takes no per-condition override
  (`nodeRepairConfigOverrides` is managed node groups only) and no `karpenter.sh/do-not-repair` (self-managed
  Karpenter v1.15+ only). A warning plus a documented 30-minute budget is the honest answer. The node pools stay
  fixed and broad (human, 2026-10-29).

## 2026-11-17 — A job's input files reach every node of its copy, and a node that can't take one refuses the job

- **A conditioned job above one node copies its inputs to the copy's other pods before it starts.** gpubox hands
  SGLang an input's *path* (`request()` writes the decoded bytes under `--input-save-path` and sets
  `input_reference`), and every rank opens that path on its own disk. Each StatefulSet pod has its own `/tmp`. So
  until now a job with an image, video or audio condition reached SGLang with a file that only the pod which took the
  request had. Measured in the pods on a 2-node p4d pair: 16 GPUs at 0% for 30 minutes, rank 0 spinning, the other
  ranks on a futex. No error in any log, both nodes billing, and the HTTP status still "running". `Jobs.fanout` now
  sends each input file to each peer's adapter (`op: place`, the pod DNS of `peer_urls`, in the cluster only) before
  it posts the job.
- **A pod that does not take an input refuses the job** (`nodes-not-ready`, HTTP 503, naming the pod and the file).
  Submitting anyway is the deadlock above, and a deadlock that bills is worse than a refusal that explains itself.
- **`place` accepts only a file name the adapter itself makes** (32 hex characters and a 3-4 character suffix), so it
  writes nothing outside the input directory. The adapter refuses an input whose base64 would not fit a pod's body
  limit at once, with the limit as a file size.
- **One node is unchanged**: no peers, no copy, no new call. SageMaker never has peers.

## 2026-11-17 — First-user trial 23 fixes: the role check before approval, a bootstrap line that keeps principals

- **The EKS doctor checks the operator role.** On a context whose cluster entry is an EKS ARN, `gpubox doctor
  --context -n` also runs `credentials`, `stack` and `role` in the cluster's region. ConfigMap mode needs none of
  them, so a failure there is a `warn` whose detail starts "S3 mode (the default) needs this:". A non-ARN context
  (k3d, a renamed entry) gets no AWS check, as before.
- **An S3-mode EKS deploy plan assumes the operator role** (read-only, no tags, as SageMaker's plan does). A denied
  identity stops the plan, and the approval's re-render before the card, never after "yes".
- **One text for a denied operator role.** AccessDenied on the operator role's assume, whichever action IAM names
  (sts:AssumeRole or sts:TagSession), reads "assume the gpubox operator role: AWS denied sts:AssumeRole or
  sts:TagSession on it: your identity is not in the gpubox stack's DeployPrincipals (or a policy of your own denies
  those actions)", with the fix "run gpubox bootstrap print --region <r> as yourself and give its command to an
  admin". Doctor's `role` fix is the same text.
- **`gpubox approve` prints an error once.** When the run's last event carries the error (it was printed with its
  cause and fix), approve exits with its code and no second report. `--json` is unchanged.
- **`bootstrap print` never drops a principal.** On an existing stack it keeps DeployPrincipals and AllowedRegions and
  adds the caller and the region. Same template version: `update-stack --use-previous-template` with every other
  parameter's previous value, so no local file. Another version: `deploy` of this gpubox's template (it keeps the
  parameters it does not name), and the text says the admin needs that bootstrap.yaml. A stack it can't read: no
  command, a `stack-unreadable` warning with the `describe-stacks` line. A new stack: as before.
- **Down on a cluster gpubox did not make** leaves the admin's Pod Identity role, policy and association. Its
  receipt says so (`pod-identity-stays`) with the admin's removal lines: the association (found by its
  ServiceAccount), `delete-role-policy`, `delete-role`.
- **stage-weights' detail** counts the weights' files plus the model-dir build's, and is `reused` only when both
  were.

## 2026-11-17 — First-user trial 22 fixes: cluster texts that are true on a gpubox-made cluster

- **Create's "Next:" line:** `-n <namespace> (the deploy makes it if it is missing; ...)`: on a gpubox-made cluster a
  deploy's plan makes a missing namespace (2026-11-15, option 1).
- **EKS down receipt:** "Cost: unknown (its pods ran on the cluster's nodes, which bill with the cluster)". This
  replaces "the cluster's nodes are yours, not gpubox's" (2026-11-15 entry), which was wrong on a gpubox-made cluster.
- **Cluster delete plan:** lists `delete kubeconfig-entry gpubox-<id>` (`~/.gpubox/kubeconfig`), which the delete
  already dropped last. The plan hash and the delete count include it.
- **Status of a deleted cluster:** no `auto` (pools and instances). It shows nothing live.

## 2026-11-17 — First-user trial 20 fixes: an own-code skill path, a bug before any phase keeps the plan, an app's 4xx is the body's

A fresh agent deployed its own scikit-learn service (`init --blank`, a pickle) on SageMaker CPU. Fixes:

- **Skill:** `init --blank` is the path for your own code plus a model file. Files in `app/` ship and import. Match
  the pickle's library version to the image's (a pin at another version stops plan with `deps-conflict`, naming it).
  Plan prints no `deps:` line when the image has everything (it makes no artifact, by design). `gpubox.lock`
  `provided` lists them. The `cost:` line is the one under the `gpubox deploy` line.
- **`init --blank --json`** reports `task: "custom"` and its routes (`/predict`), what plan uses. `gpubox.toml` still
  leaves the task out.
- **A bug in an approved down before its first event** no longer uses the plan up. The record is pending again, with
  its nonce and expiry, and the person approves it again. The audit covered every down path. SageMaker, SageMaker and
  EKS training, EKS, Bedrock and cluster do only local ledger and `plan.json` work before their first event. A down
  only deletes what the ledger lists, so a second one creates nothing. The `internal-error` fix says "Nothing
  changed in AWS, and the plan waits for approval again. Run gpubox status to check". Any other command (deploy,
  train, start, ...) uses its plan up as before, since a crashed deploy could leave a resource a second apply would
  duplicate. Its fix says "Something may have changed: run gpubox status to see what still bills". So does a down
  after its first event (a partial apply needs a new consent, spec 7.6). gpubox never applies a plan twice: a failed
  rewrite uses it up.
- **`invoke`:** an app's own 4xx (SageMaker's `Received client error (4xx)`, or the status on EKS and streams) says
  "the app refused the request body: <its message>". Its fix is "fix the body as the message says, then send it
  again". A 5xx keeps "check the app's logs". The cause now drops the AWS closing sentence ("See <url> in account
  <account> ...").

## 2026-11-17 — Ring attention only on FlashAttention: Ulysses-only otherwise

SGLang's default diffusion attention is FlashAttention only on sm80 to sm90, and only for head dims 32 to 256 in
steps of 32 (`multimodal_gen/runtime/platforms/cuda.py:748-793` at v0.5.22). Every other default is SDPA or a cuDNN
wrapper, which expose no softmax LSE. Ring attention refuses them at start
(`runtime/layers/attention/layer.py:866-873`). The T2 on p4d failed that way (head dim 16, 2 heads, 8 GPUs).
Decision: plan never picks a ring split SGLang can't start. Auto split (no `gpus`, no `[engine_args]` split): the
largest replica whose split has ring 1, the rest as replicas. The card then says "no ring kernel for head dim N on
<type>: Ulysses only". An explicit `gpus` or a user `ulysses_degree` / `ring_degree` that rings: refused with
`ring-unsupported` at plan. Head dim unknown (no `attention_head_dim`, `head_dim`, or width / heads in the DiT
config): today's split. Not in the scope: an explicit `attention_backend = "sage_attn"` (ring-capable, head sizes 1
to 128), which is the user's choice. gpubox never picks it for them.

## 2026-11-17 — SageMaker GPU deploys fall back across instance pools

`test_t2_ui_jobs` failed on ml.g6.xlarge in us-east-1 on 7 tries over two days with InsufficientInstanceCapacity. A
person got `capacity/endpoint-failed` and had to retry by hand. SageMaker's own error now suggests InstancePools.
Spike: `docs/spikes/2026-11-17-instance-pools.md`.

- **One setup, no flag:** a GPU plan's endpoint config has `InstancePools` in place of `InstanceType`: the planned
  type at priority 1, then up to 2 fallbacks (`instance_walk.pool_fallbacks`, `MAX_FALLBACKS`). SageMaker launches
  the first pool with capacity. It adds instances by priority and removes them from the lowest priority. CPU apps
  keep `InstanceType` (CPU capacity has not been short). So does a GPU type with no fallback (p4d: no other 8 x A100
  40 GB type), since SageMaker refuses an InstancePools of one entry.
- **Which fallbacks:** types the walk already ranked (offered, the engine serves them, the weights fit, the stack's
  AllowedInstanceTypes allows them) with the same GPU model and count, the same arch and AMI, and at least the
  planned type's vCPUs and memory (`same_host`). The Model, its engine env and the one IC Specification run
  unchanged, and the copies an instance holds stay the same. Cheapest first. A named `instance_type` stays first,
  with the same fallbacks after it (no pin option: the spike showed no reason for one).
- **Quotas:** each fallback needs its own endpoint quota for the plan's instances (the same `needed`). Its check
  joins the plan's quota checks. The plan leaves out a type with no room and names it (warning
  `instance-pool-no-quota`, with the quota code and the limit that would pass). A failed quota read leaves it out
  quietly, as for alternatives.
- **Price:** the plan's `price_per_hour` is the most expensive pool's rate (`pools_price`), so the card's cost line,
  its sums and the receipt stay upper bounds. `price_per_hour.parts` and the card's `pools:` line list each pool's
  rate by priority. `gpubox status` (and the UI, which reads it) prices the one type that runs when one pool has all
  the instances (DescribeEndpoint's per-pool counts, `instance_pools`), else the plan's rate.
- **IAM:** SageMaker puts every pool's type in `sagemaker:InstanceTypes` (spike). The stack's AllowedInstanceTypes
  cap refuses a pool it leaves out, and the session policy's pin now lists the approved pools
  (`aws.approved_types`). The pin adds the types to a policy near STS's 2,048 characters. A from-run deploy with a
  long ID in a longer region code has no room, so that plan keeps one type (`target.policy_fits`).
- **Quota usage:** `preflight.count_instances` counts each pool's running instances and the ones still launching
  against the first pool.
- **Known limit:** a change in which fallbacks qualify (a quota used up or raised) changes the endpoint config, which
  replaces a live endpoint (d1), as a type change does. The plan shows it.
- Baseline: `events_schemas.json` only (the status document's `instance_pools`).

## 2026-11-17 — Trial 19: one cost per training job, an honest spot rate, the down plan's lease

First-user trial 19 (fine-tune on SageMaker CPU spot, serve with `from_run`) found four output mismatches:

- **A job has one cost.** `status` priced a job's billed seconds only, while the down receipt added its ML storage
  volume ($0.0052 against $0.0056 for 91 s). Both use `receipt.job_usd` now, so status's `job.usd` includes the volume
  (30 GB at least, over the training seconds, as the receipt). The receipt did not change.
- **A spot plan says its rate is on-demand.** The table holds one training rate per type, so `price_per_hour.source`
  ends "on-demand; spot bills less". The `train-max-cost` ceiling still counts that rate (spot cannot bill more).
- **The down plan's `delete weights` row** says "kept if another deployment (a training run too) holds a lease on
  them". Plan reads the ledger only (no credentials), so it cannot know the lease. The receipt says what happened.
- **No base weights for a run-only app:** gpubox cannot tell what `load()` reads. A blank app (`init --blank`) has no
  `model`, so gpubox stages nothing and gives no `layout-copy` warning. The skill says to use it when `load()` reads
  only the run's files. There is no new option.

## 2026-11-17 — Trial 21: own images' repository, a finished down's plan, the run cost's windows

- **`image-not-found` has two fixes.** `RepositoryNotFoundException`: create the `gpubox/<name>` repository in the
  deployment's region, push, plan again. `ImageNotFoundException` (or an empty manifest): push the image. gpubox still
  never creates the repository and never pushes. The skill gives the person the 4 commands.
- **A down plan with no live endpoint or inference component prices nothing.** It has no instance type and no rate.
  It carries the `nothing-bills` warning, so the card no longer says the teardown "stops" a rate. The log groups stay
  in the plan. SageMaker can make them again after a delete, and `down` deletes them. The card says "if SageMaker
  made it". The plan hash for a down with a live endpoint stays the same.
- **The `run cost` line says its windows:** "(N min to deploy, then billing stops M min after it is done)". M is the
  idle tail line's number. With a hold, M is the hold's longer span. No new estimate.
- **The skill** says two things. An image with other routes needs `/ping` and `/invocations`, and you must ask the
  person first. `gpubox invoke` reaches only `/invocations` on SageMaker.

## 2026-11-17 — `gpubox expose` prints a load balancer manifest and never applies it

- **gpubox prints exposure. The person applies it** (human, 2026-11-17). `gpubox expose -d <id> [--nlb | --alb]
  [--internet-facing]` prints one YAML file for an EKS deployment (gpubox-made cluster or not). The file holds an NLB
  Service (`loadBalancerClass: eks.amazonaws.com/nlb`, the default) or an ALB Ingress with its IngressClass and
  IngressClassParams. A header in comments says what the file creates. It also names the AWS Load Balancer Controller
  the file needs (built into EKS Auto Mode), the bill in one line (no cost engine), `kubectl apply -f` / `delete -f`,
  and that `gpubox down` does not delete it. gpubox never creates a LoadBalancer or Ingress itself, so "nothing
  public" holds.
- **Defaults are private.** Internal scheme, TLS on 443 with a certificate placeholder, inbound only from a placeholder
  source CIDR (`loadBalancerSourceRanges`, or the ALB's `inbound-cidrs`), never `0.0.0.0/0`. The API server refuses an
  unfilled placeholder (the CIDR), or the controller does, so an unedited file opens nothing. Internet-facing needs
  `--internet-facing`. The header then says anyone who can reach it can call the model. The ALB carries
  `auth-type: "<oidc-or-cognito>"` (an unfilled value fails closed), the idp annotations as comments, HTTPS with
  ssl-redirect and a WAF placeholder. An NLB cannot authenticate. Its header says to use `--alb`. The model API has no
  authentication of its own, and every variant says so. No auth scheme of gpubox's own.
- **What it fronts.** The NLB selects the RayService's pods by `gpubox/deployment` and KubeRay's
  `ray.io/serve: "true"` (what its own serve Service uses). It does not select the RayCluster name, which a redeploy
  changes. The ALB points at the existing
  `gpubox-<id>-serve-svc` on 8000. The health path is Ray Serve's `/-/healthz`.
- **Refused:** SageMaker and Bedrock (IAM-signed calls), training runs, a gpubox-made cluster itself, an SGLang deployment (a
  StatefulSet, no Serve Service), a deployment never deployed.


## 2026-11-16 — First-user trial 17 fixes: a checked context, the zones' reason, the plan's price, a summary, ready approval lines

Trial 17 (the same ask: "no cluster; set one up cheap and private, a CPU embedding model in our namespace
`gpubox-test`, call it, delete everything") passed with zero assists besides the approvals. The run: create about
20 min, deploy (it made the namespace and its Pod Identity role itself), call 6.1 s, model down (8 removed, 0 left),
cluster delete, reap clean. The friction it showed:

- **A context is checked (`bad-context`).** `init --on eks` (and `train init --on eks`) and the EKS deploy plan refuse
  a context that is not a context name of the kubeconfig and not an EKS cluster ARN. The kubeconfig is gpubox's own
  file, then the person's (`kubectl config get-contexts -o name`). The agent had written `context = "ACTIVE"`, the
  `eks` status word. The fix names the `context` key of `gpubox status -d <cluster> --json`. A plan on a context that
  is not in the kubeconfig was `context-missing` (from the first kubectl call). It is `bad-context` now, earlier and
  with that fix. Without kubectl gpubox checks nothing (doctor and the first plan say `kubectl-missing`). Shortcut:
  an ARN passes unchecked, and the first kubectl call reads it.
- **The zones' reason.** A plan that takes fewer than 3 zones says why in the NAT line (`2 NAT gateways (1 per AZ,
  only 2 zones: Elastic IPs are short in <region>), each with its Elastic IP`; or too few zones offer the cluster's
  types). The reason is the spec's optional `zones_why` key. gpubox writes it only when it takes fewer than 3 zones,
  so every other plan hashes as before.
- **Status shows the plan's price while it creates.** The saved spec has no zones until the approved apply writes
  them. So `status` priced a third NAT gateway ($0.4475/h against the plan's $0.3975). A `creating` cluster now
  reports the approved plan's `usd_per_hour`.
- **`invoke --json` has a `summary`** beside `body` for a JSON reply. A list of equal-length number lists is
  `vectors` with `count` and `length`. Anything else is its top-level `type` with `keys` (the first 10) or `count`.
  The summary also has `bytes`. Not for a reply that is not JSON, nor with `--output`.
- **A filed plan's `--json` result** (the `needs-approval` document of every request) has `approve_line`, the line the
  text output prints. A cluster's also has `resources` (kind, name, action, as `gpubox plan --json` lists them), not
  only the count in the `plan` event. A cluster has no read-only plan to list them. Stop and start keep the result
  without them (a test pins "no cost, no deletes" in it: the card lists them for the person). Events keep carrying
  counts only.
- **The cluster delete's receipt names what it deleted.** The delete writes `receipt.json`. `gpubox status -d <id>
  --json` of the deleted cluster has it as `receipt` (`deleted`: `<kind> <name>`), as a model's does. The `receipt`
  event keeps counts: events carry no names.
- **Progress lines say the time.** The stack wait's event also has `elapsed_s` (since the apply began) and `usual_s`
  (create 19 min, delete 10 min). The total can grow (38 of 39, then 45), so the count alone said little.
- **Skill** (eks.md, calling.md, lifecycle.md): the `context` key, how to wait for a cluster, the approval's delay, a
  cluster delete's `--command down`, one rule for the create plan's hash, the summary. Without `--json` the hash is
  the text, 12 characters after `plan`. With `--json` it is `plan_hash`. Text cut elsewhere to stay in the byte cap.
- **Baselines changed on purpose:** `events_schemas.json` (the `elapsed_s` and `usual_s` detail keys, the `invoke`
  `summary`, the `needs-approval` `approve_line` and `resources`).

## 2026-11-16 — First-user trial 16 fixes: a gpubox-made cluster's missing namespace is made, tunnel retry, true phase, progress

Trial 16 passed with one assist besides the approvals: the namespace. It reran this ask: "no cluster; set one up
cheap and private, a CPU embedding model in our namespace `gpubox-test`, call it, delete everything". Create 20.4
min, deploy 9.2 min (S3 mode, the Pod Identity role the deploy made), call 5.9 s, down 1.6 min (8 removed), cluster
delete 10.7 min, reap clean.

- **Namespace (consistent with option 1: on a cluster gpubox made, gpubox acts as its admin).** A plan whose `[eks]
  namespace` isn't on a gpubox-made cluster (this machine's ledger, or the cluster's own tags) no longer refuses
  `namespace-missing`. It lists `namespace <ns>`, `create`, api `kubectl:create` as a request (hashed, on the card)
  and the `namespace-create` line. The plan also checks the right to make one (`create namespaces`). The approved
  apply makes it in its `apply-check` phase, before any dry run, for a deploy, an SGLang deploy and an
  `eks-training` run. The code is `targets/eks/namespace.py`: `kubectl create`, labelled
  `app.kubernetes.io/managed-by=gpubox`, and a namespace that is there already is no failure. `gpubox down` never
  deletes a namespace (others share it). `gpubox cluster delete` takes it with the cluster, and its plan says so.
  Stop and start carry no namespace request. `gpubox doctor -n` passes the namespace check on a gpubox-made cluster
  ("the plan lists its create"). Any other cluster keeps `namespace-missing`. Its fix now holds the context exactly
  as the person's `gpubox.toml` names it (an ARN included). For a cluster this machine's ledger names, the fix also
  holds gpubox's absolute kubeconfig path: no placeholder, no `~`. Risk, accepted on the instruction: that fix
  reaches events and gpubox ui with the person's own context name (the other kube errors still scrub ARNs).
  Shortcut: gpubox makes no private-only ResourceQuota in it (the `private-quota` warning stays).
- **Tunnel dying mid-command.** A tunnel that answered at the command's start and then closed made `request deploy`
  fail `cluster-unreachable`. `Kube._exec` now retries a failed call once, when the cluster is a gpubox-made one (a
  tunnel route) and its stderr says the port refused or ended the connection (`connection refused`, `connection
  reset`, `Unable to connect to the server: (unexpected) EOF`). `Route.reopen` then probes the port again (it drops
  the 10 s "answered recently" memo) and opens the command's own tunnel if it is dead. One retry only. Any other
  failure and any other cluster is as before. Risk: a `create` whose reply was lost to the close could run twice (the
  probe pod's create would then fail `AlreadyExists`). A closed connection at connect time never sent the request.
- **Status before the apply.** Cluster `status` read `deleted` between the create's approval and the apply's stack,
  because no stack and no HyperPod cluster meant deleted. It now reads the phase (`target.apply_phase`). It is
  `creating` or `deleting` while an apply holds the deployment's lock (the delete is still verifying after the stack
  is gone). It is `not-deployed` with no ledger header. It is `deleted` only for a cluster that was applied and is
  gone. A deleted cluster prints no `context` and no tunnel hint.
- **Progress.** The stack wait of a cluster create and of its delete prints a repeated `started` event of the step
  about every 60 s (`apply` or `down-delete`, `step: stack`), with `stack` (its status), `done` and `total`
  (resources). `gpubox events` prints `stack  CREATE_IN_PROGRESS, 31 of 60 resources`. gpubox skips a failed read of
  the stack for it, and never makes it an error. The HyperPod and SSM waits print none yet. The skill says `apply
  started` follows `consent succeeded` within about a minute (the approving process renders the stack again first).
- **Delete plan and receipt.** The delete card says what goes with the stack without a kubectl delete: the KubeRay
  helm release (`kuberay-operator` in `kuberay-system`), the PriorityClasses, the node pools, every namespace with
  what is in it, a namespace gpubox made included. The `cluster-namespaces` line names the namespaces this machine's
  EKS deployments used on the cluster (its index, deleted ones too). The delete already dropped the cluster's entry
  in `~/.gpubox/kubeconfig`. The card said so and still does. The cluster's receipt gains `leftovers` (a list, the
  old `left`) and `billable` (the leftovers that bill: not log groups). Its `receipt` event counts `deleted`, `kept`,
  `leftovers` and `billable` as a model's down does. The result line says `N left`.
- **Skill and text.** eks.md: `request cluster create` files the plan (it was told to "run it without --json first"
  as if it only printed). eks.md also gains a "cheap cluster" recipe (`--no-gpu`, `--log-retention-days 1`) and the
  namespace paragraph. gpubox picks the first 3 usable zones in name order, 2 when Elastic IPs are short, and no flag
  chooses 2: only `--vpc` changes them. lifecycle.md: state `deleted` means gone, and `gpubox ls` keeps deleted ones
  as history. The weights row of a down plan no longer says "its plan's time line says how long" (an EKS plan has no
  time line).
- **Baselines changed on purpose:** `events_schemas.json` (the `stack`, `done`, `total` detail keys) and `done.json`
  (the cluster result's `N left` and the receipt's `leftovers`, `billable`).

## 2026-11-16 — The identity probe pod is on the plan; an EKS training run makes its own Pod Identity role

- **Probe on the plan (review of the entry below).** A plan that writes one of the role, policy or association also
  carries the probe pod as a request: `pod gpubox-<id>-identity-probe`, action `create`, api
  `kubectl:apply-then-delete`. In `pod_role.PROBE_API` the apply makes the pod for the wait and then deletes it, and
  nothing applies it as an object. So the person approves every write, and the plan hash covers it. The
  `pod-identity-role` card line then says that a scheduling gate keeps the pod off every node (it never runs, pulls
  an image or bills), and that gpubox deletes it. A plan that writes none of the three carries no probe.
  `pod_role.lint` refuses a plan whose probe isn't exactly this deployment's `probe_pod`, a write without the probe,
  or a probe without a write. The wait uses the plan's probe. Stop, start and idle carry it no more than the three
  (`plan.lifecycle.records`).
- **Probe rights:** the apply makes the probe with `kubectl create`, not a server-side apply, so it needs no `patch
  pods` (real run 4: a kube identity without it failed the run's apply `forbidden`). A plan with the probe checks
  `preflight.RIGHTS_PROBE` (create and delete on pods, create on `serviceaccounts/token`) with the other rights. So
  the plan refuses a missing one with `access-missing`, before any approval. Shortcut: the SGLang StatefulSet plan
  does not check them yet.
- **Leftover probe:** a gpubox killed mid-wait can leave the probe (the next apply replaces it, as before). Down now
  deletes it too. In `down-delete`, before the association, it deletes every pod labelled
  `gpubox/identity-probe=<id>` (that deployment's alone, `pod_role.drop_probes`). Down's plan shows no request for it
  (the ledger never records the probe). Test frames delete the whole `gpubox-test` namespace, and the reaper the test
  cluster, so neither needs more.
- **EKS training (human 2026-11-15 option 1, applied to runs):** `eks-training` on a gpubox-made cluster needs no
  admin step. `train run`'s plan carries the same three requests (and the probe), with `bootstrap print --eks`'s
  training scope. That scope reads `bundles/eks/<id>/` (the code, deps and dataset) and the model's pinned weights.
  It writes only `runs/<id>/` (the outputs, and no `jobs/<id>/`). The approved run makes them in its
  `create-training-job` phase (`pod_identity_writes`), before the ServiceAccount. It then waits on the probe as a
  deploy does. A second run reuses them (`none`, no probe). The run's `gpubox down` deletes the three. It keeps the
  outputs unless `--purge`, as before. Other clusters keep `pod-identity-missing` and the admin's `bootstrap print
  --eks`.

## 2026-11-16 — On a gpubox-made cluster the deploy makes S3 mode's Pod Identity role, and down deletes it

- **Human (2026-11-15, trial 15 A1): option 1.** "the deploy apply on a gpubox-made cluster creates and down deletes
  exactly bootstrap print's role, policy and association." Same scope as `gpubox bootstrap print --eks`. The trust
  names ServiceAccount `gpubox-<id>` in its namespace on that cluster. The policy reads only `bundles/eks/<id>/` and
  the model's pinned `weights/<org>--<name>/<sha>`, with `jobs/<id>/` for its job results. The deploy uses the
  person's own IAM and EKS write rights, which the person who made the cluster has. The human did not take option 2
  (one wider role per namespace from cluster create) or option 3 (keep the admin step).
- **Where:** only on a cluster gpubox made: this machine's ledger names it (`cluster_spec.cluster_of_context`) or its
  own tags do (`spec.made_by_gpubox`, read by `hyperpod.gpubox_made`). Any other cluster keeps `pod-identity-missing`
  with the bootstrap print fix. The code is `targets/eks/pod_role.py`. `bootstrap.eks_reads` gives both it and
  `bootstrap print --eks` the same weights prefixes, and `bootstrap.eks_print` renders both.
- **Plan:** three requests, hashed and on the card: `iam-role gpubox-eks-<id>` (create, update of its trust, or
  none), `iam-role-policy gpubox-eks-<id>/gpubox-model-read` (create, update, none) and `pod-identity-association
  gpubox-<id>` (create or none). The plan reads them against what IAM and EKS hold, under the person's session. The
  card line `pod-identity-role` says what the role reads and writes, and that down deletes the three. No association
  yet is no refusal there (`PodIdentity.mode(..., creates=True)`). An association to another role still is. A role of
  that name without gpubox's `gpubox:deployment` tag is refused `pod-role-foreign`, unless an association already
  binds it to `gpubox-<id>`. Then an admin applied bootstrap print, so the plan keeps theirs and adds no request
  (today's path, and the HyperPod tier's harness step). A new pinned revision moves the policy. The plan says
  `update`, and the `pod-identity-policy` note (an admin's re-run) is gone there.
- **Apply:** in the `apply` phase, after staging and before any pod, gpubox writes the role, its policy, then the
  association. Each write goes under the write-ahead ledger (`intent`, the call, `created` with its ARN), tagged
  `gpubox:app`, `gpubox:deployment` and `gpubox:version` like gpubox's other resources. A create that finds one of
  gpubox's (a resumed apply) reuses it. One gpubox didn't make is refused. The phase detail counts the writes
  (`pod_identity_writes`). Then, right after the ServiceAccount's apply and before the RayService's
  (rayservice.apply_objects), it waits until the identity works. It takes a token of the ServiceAccount (audience
  `pods.eks.amazonaws.com`) and trades it through eks-auth `AssumeRoleForPodIdentity`, as the node's agent does. It
  then checks that those credentials list every prefix the policy lists, every 3 s for up to 180 s
  (`pod-identity-not-ready`). So the copy's first try can't fail on propagation. eks-auth takes only a token bound to
  a pod (real run 2: `missing required claim - kubernetes.io/pod`). So the wait binds the token to a probe pod
  `gpubox-<id>-identity-probe` that a scheduling gate keeps unscheduled, and deletes the pod after. The probe pulls,
  runs and bills nothing. Its label is `gpubox/identity-probe=<id>`, not the deployment's, so down never waits on it.
  The next apply replaces a killed apply's probe. That needs `eks-auth:AssumeRoleForPodIdentity` on the person's
  session too.
- **Down:** in `down-delete`, after the ServiceAccount and ConfigMap, gpubox deletes the association (only one with
  gpubox's tags that binds `gpubox-eks-<id>`), the policy, then the role (only with gpubox's tag). Each is `deleted`
  in the ledger, so the receipt counts them. One gpubox didn't make stays, named as a stranger. Stop, start and idle
  carry none of the three (`plan.lifecycle.records`).
- **Reaper:** EKS test apps carry no test tag, so the session sweep takes a `gpubox-eks-<id>` role when its
  `gpubox:deployment` tag is exactly `<id>` and a test's gpubox marked that ID (`made_role`, `marked_deployments`).
  The association goes with the test cluster.

## 2026-11-16 — The receipt prices the surge instance only while an update in place could run it

First-user trial 18: a one-instance CPU deploy, never updated, got "$0.0691 (upper bound, 0.1694 endpoint hours priced
at most 2 instances (a ceiling))". The ceiling's second instance is the surge instance for an update in place, and no
update ran. The receipt and `so_far` (status, `gpubox ui`) now share one formula, in `receipt.compute`:

- **Base instances all the time:** arm_scaling records `instance_base` beside `instance_ceiling`, the instances max
  copies take (`render.instances_for`). The receipt prices every window at the largest base.
- **The extra instance (ceiling minus base) only over an update's span:** an update in place writes the hold
  `scale_hold = held-update` before its call. The span runs from that record to an hour after the next change of the
  hold (`released`, `held-until`). When no change came, it runs to the window's end (an update that never finished).
  The hour is margin: SageMaker frees the extra instance a while after an update (10 min in spike K), not measured
  further. Overlapping spans count once, and a span is cut at its window's end.
- **A ledger that can't split the ceiling keeps today's price.** Three cases do that: a ledger from before
  `instance_base`, one with fewer bases than ceilings, and a `[models]` slot (no base recorded). Each prices the
  whole ceiling all the time.
- The receipt gains `update_instances` and `update_hours`, and `instances` is now the base. The CLI line says "plus N more
  for the H hours an update could run". `BASIS` says the same in plain words.
- Not proven: the hour's tail after a hold ends (measured once, on CPU). An update whose call timed out, and whose
  hold changed within SageMaker's own rollout, would price its tail from that change. So the receipt could read low by
  the rest of that rollout, bounded by the hour.

## 2026-11-15 — First-user trial 15 fixes: commands own their cluster tunnel, plan refuses a missing namespace

- **Tunnel (trial 15: the agent's background `gpubox cluster tunnel` went stale while it waited for the approval, and
  the approved apply failed `cluster-unreachable`).** Every command that calls a gpubox-made cluster's API opens its
  own SSM tunnel when none answers, on the recorded port, and stops it when the command exits. The code is
  `kube.reach` before each kubectl call and `kubectl port-forward`, `tunnel.Route` from the cluster's ledger, and
  `tunnel.ensure`. A command uses a tunnel that answers a TLS handshake as it is (`gpubox cluster tunnel`'s, or
  another command's). It does not probe a port that answered in the last 10 s again. It ends its own forward that
  stops answering, and starts it again. It also ends a forward whose gpubox process died (its PID in `tunnel.pid`,
  its command line still `aws ssm start-session` to the cluster's instance). Any other listener that carries nothing
  stops with `tunnel-stale`. Why this and not "the person holds it in their own terminal": the approval, the agent's
  plan and status, and gpubox ui each run in their own process. A tunnel per command needs no one to hold anything,
  at the price of a few seconds of SSM start per command when none is held. `gpubox cluster tunnel` stays for kubectl
  by hand. Likely causes in the old code (the trial kept no tunnel log): `stop()` sent SIGTERM to the forward's group
  but waited only for `aws`. The session-manager-plugin child could then keep the port with a dead session, and the
  next start failed `port-in-use` and ended the hold. A hold killed with its shell also leaves its forward (in its
  own session) on the port until SSM ends the session. Now `stop()` ends the whole group (SIGKILL after 10 s), and
  the hold waits while another command's tunnel holds the port. Doctor's `tunnel` check passes with none held, and
  cluster create's result no longer says to run `gpubox cluster tunnel` first.
- **Namespace (since 2026-11-16, trial 16: a gpubox-made cluster's plan lists its create instead of refusing).**
  `gpubox cluster create` makes no app namespace. Every cluster has `default`, and another namespace is the person's
  to name. The plan's cluster reads refuse a missing one before any approval (`namespace-missing`,
  preflight.namespace_missing), with the line that makes it. A kube identity that may not read namespaces passes, and
  the dry run still says. Doctor `-n` has a `namespace` check. A dry run that finds no namespace says so in gpubox's
  words with the real name (the scrubbed kubectl cause showed a `gpubox-...` namespace as `<name>`).
- **`cluster-unreachable`:** on a gpubox-made cluster the fix names `gpubox status -d <cluster> --json` and `gpubox
  cluster tunnel -d <cluster>`. Elsewhere it says the `<arn>` in it is the person's context, kept out of events (they
  reach gpubox ui, which carries no ARN).
- **Plan text:** a non-JSON plan filed for approval names `gpubox approve -d <id> --command <command>` (every
  command). A cluster plan's `price_per_hour` carries `parts` (each part and its rate, hashed), printed as its
  `parts:` line.
- **A1, decided 2026-11-16 (option 1, see that entry):** S3 mode on a gpubox-made cluster still needs `gpubox
  bootstrap print --eks`'s role and association. They are per deployment (the trust names the ServiceAccount
  `gpubox-<id>`, the policy reads that deployment's prefix and its model's pinned revision), so cluster create can't
  make them as tightly. Options: (1) the deploy apply on a gpubox-made cluster creates and down deletes exactly
  bootstrap print's role, policy and association (same IAM scope, and deploy then needs IAM and EKS write rights,
  which a cluster's creator has). (2) cluster create makes one role for a namespace, which reads every deployment's
  `bundles/eks/` and all `weights/` (wider), and deploy still adds each association. (3) leave it as the admin step.

## 2026-11-15 — First-user trial 14 fixes: a too-large fix for a GPU app, a cheaper type on the cost line, `invoke --output --json` without the body

- **`model-too-large` for a Ray app (`check_fit`):** the size was already what gpubox stages (`weights.select` with
  `model_files`, else the default selection, which keeps every `.safetensors` of a folder). A repo with fp32, fp16
  and single-file checkpoints stages and counts all of them. The fix was wrong: it named CPU types for a GPU app and
  never named `model_files`. Now `fit_error` passes the selection's accelerator, so a GPU app's fix names GPU types
  only. A Ray app with no `model_files` gets "or set model_files in gpubox.toml to stage only the files you load (one
  precision, not every copy of the weights)", also where no type holds it. An app with `model_files` set, and every
  engine, keep the old text.
- **A cheaper type that is not enabled is on the `cost:` line (decision for trial 14's $25.25/h default).** Plan
  deployed a model on p4d at $25.25/h while a $2.61/h type held it but the stack left it out. The only sign was the
  last warning. The card's cost line (what `gpubox plan` and `gpubox approve` print first) now ends with "; a cheaper
  type holds it but is not enabled: <type> at $<x>/h (warning instance-not-enabled)" when that warning's type costs
  less than the plan's. The skill (Deploy step 3) tells the agent to tell the person both rates and ask before filing
  the plan. No spend threshold: any saving shows. The `instance-not-enabled` warning is unchanged (still last).
- **A refused `init` still writes its folder, on purpose** (the files carry the contract, so `gpubox plan` shows the
  refusal and a later fix such as `[engine_args]` keeps the example). Not changed. The next `init` into it fails
  `app-dir-exists`. The refused init's text now says the folder holds only that scaffold, and to use
  `--dir <new dir>` or delete it. `app-dir-exists`'s fix says the same for a folder whose init plan refuses.
- **`gpubox invoke --output <file> --json`:** the document no longer carries the reply (a PNG was about 490 KB of
  `body_base64`). It has `content_type`, `bytes` and `output` (the path) in place of `body` or `body_base64`. The
  invoke document's schema takes `bytes` and `output` as a third alternative. A call without `--output` is unchanged.
  Baseline: `events_schemas.json` only.
- **The plan's time estimate stays as it is.** Trial 14: "about 18 min (cold start 15)" against 12.5 min real. The
  cold start is the measured GPU figure for a Ray copy (M0 (j), 14.7 min from zero) plus the staging minutes at the
  measured rate. One deploy of a small model that stages less is no evidence the figure is wrong, and a lower number
  would under-promise nothing. Revisit with more measured custom-GPU deploys.
- **The skill names `transformers` and `diffusers`** (the first in the image's package list, the second in the
  diffusion page's own-code path), each through an `ALLOWED` entry in the no-model-specific guard. They are the
  packages an agent pins, so the names are information, not code for a model.

## 2026-11-15 — Region: gpubox's sources, then AWS's; aws.profile still wins over AWS_PROFILE (first-user trial 12)

- **Region (human):** `config.resolve_region` is the one rule. Plan, deploy and every read (`connect`), bootstrap
  print and status, doctor, init's and recommend's rate hints, and `gpubox cluster create` all use it. Its order is
  `--region`, the app's region, `~/.gpubox/config.toml`'s aws.region, then AWS's own sources: `AWS_REGION`,
  `AWS_DEFAULT_REGION`, the chosen profile's `region` (--profile, else aws.profile, else AWS_PROFILE's or the default
  one, read by botocore with no AWS call). `no-region` only when all of them are empty. The plan already pins the
  region it used, so the apply and the identity pin don't depend on the shell. The plan says nothing new about where
  the region came from.
- **Profile (unchanged precedence):** --profile (read-only commands), else aws.profile, else the default chain
  (AWS_PROFILE). The plan/apply identity pin needs a stable source, so AWS_PROFILE never overrides aws.profile. Now
  gpubox says it. `no-profile` for aws.profile names the file, and says that AWS_PROFILE doesn't override it. `gpubox
  doctor`'s config line adds "AWS_PROFILE=<x> is set but gpubox uses aws.profile <y> from <path>" when they differ.
- **Weights line:** a folder's or S3 prefix's `weights:` line says how many of its files the deploy doesn't stage
  ("3 files in it not staged"). The weights request carries `SourceFiles` (the listing's count, hashed), so the plan
  hash of a local or s3:// source changes. Hub plans don't.

## 2026-11-15 — The dashboard's cost so far is the target's own count, not a branch on SageMaker

`ui/deployment_routes._cost` imported SageMaker's receipt and returned nothing for any other target.
- **`Offers.cost_so_far` (`targets/offers.py`):** each target names its own count ("module:function", imported on
  first use) of a live deployment's `Cost` (`usd`, `endpoint_hours`, `basis`). The status route returns it with
  `basis` and `final: false`. A removed deployment's cost is still its down's receipt, as before.
- **SageMaker:** `receipt.so_far`, the same upper bound as before (same numbers, `basis` "upper-bound").
  **Cluster:** `cluster.target.so_far`, what `fixed_cost` would give at a delete now: its own parts since its create
  at the plan's $/h, `basis` "own-parts". The page says "about $X for the cluster's own parts; its nodes bill on
  top", as its delete's receipt does. None once it is deleted.
- **No cost so far:** a training run (its cost is in its status lines), Bedrock (tokens, which only down reads) and
  EKS. gpubox has no honest $/h for an EKS deployment. Karpenter picks its nodes, the plan's rate is "unknown", and
  the CLI's down says "Cost: unknown (the cluster's nodes are yours)". Its home column stays "rate unknown", from its
  data.
- **EKS training's rate:** its status now carries the plan's `price_per_hour` (EC2's rate x `[train] nodes`, the
  plan's `eks-train-estimate`), and `Offers.estimate` makes the status route send `estimate: true`. The home reads
  "$X/h (an estimate)" while it trains, and $0/h once it ends.
- **Known:** a cluster's home column still reads "rate unknown": its status's $/h is `usd_per_hour` (a total, not a
  rate x instances), which `rateNow` doesn't read. Its status lines show it.

## 2026-11-15 — The dashboard asks the server what a deployment offers: EKS gets its playground link and commands

The React page held target names (`PLAYGROUND`, a per-target command list, "per token" and the Bedrock cost line). So
an EKS deployment showed no playground link and no commands, and `gpubox ui`'s terminal line kept a second list. That
was a target branch above the targets.
- **One table, `targets/offers.py`:** per target, its terminal `commands`, `playground`, `logs` and `billing`
  (`instances`, `token` or `run`). `GET /api/deployments` rows carry `playground`, `logs` and `commands` (the ID
  filled in). `GET /api/d/<id>/status` carries `billing`. `gpubox ui`'s playground lines read the same table. The
  page renders them and names no target. A target the table lacks (an edited index) offers nothing.
- **SageMaker, Bedrock and a SageMaker training run are as they were.** EKS offers status, logs, stop, start and down
  and the playground. An EKS training run offers the same without start and the playground. A cluster offers status
  and `gpubox cluster delete`, and no logs card (its logs, stop and start are refused for it, so the card could only
  fail).

## 2026-11-15 — `gpubox ui`'s page runs a video or image job: submit, poll, play, resume by id

A page call to a job app (engine sglang) sent one raw submit with the 70 s read limit, so a held job (EKS on Ray
Serve) timed out. The CLI was the only job path. The page now runs the job as `gpubox invoke --job` does.
- **One path, no copy.** `ui/job_runs.py` runs each job on a thread of its own through `invoke.sagemaker.run_job`
  over `invoke.jobs.JobInvoker` (the same `send`, `held`, deadline, failure, byte check and delete as the CLI). The
  page's routes are in `ui/jobs.py`. `POST /api/d/<id>/job` takes the job's body, or `{"id": ...}` to resume one. It
  answers 202 with the ID once the job has one, or the error that ended the submit: zero-copies, the app's refusal.
  `GET .../job/<job id>` answers running, done or failed, with seconds and the error as the page's routes say it.
  `GET .../job/<job id>/result` answers the bytes, `video/mp4` or `image/png`, under the reply CSP.
  `JobInvoker.connect` takes the ui's kept port-forwards and operator-role session (`pool`, `session`), so the ui
  makes no second forward or session. `job_doc` and `require_jobs` (body shape, `no-jobs`) are shared with the CLI.
  `no-jobs` is HTTP 400.
- **Guards as the other calls.** Token, loopback, Host and CSRF as every page route. The route reads the body up to
  the 6 MiB cap before anything runs. A job takes a slot of its own in `Limits` (4 a deployment, 8 in all): a job
  holds a thread for hours, so the 429 `proxy-busy` is the same shape as the call slots'. An error is
  `browser_error`'s.
- **The page** (`playground.html`, for engine sglang): Send submits and polls every 2 s, the status line says `Job
  <id> is running · N s`, and the result shows when done. An MP4 or WebM plays in a `<video>` from a blob: URL. Both
  types join the inline allowlist, which still excludes SVG. The page puts the job's ID in the address
  (`#job=<id>`). A reload posts `{"id": ...}` and shows the job again. The server keeps each run and the 4 newest
  finished results in memory, so a reload or a second tab finds them. Restarting `gpubox ui` drops them, and the ID
  then resumes through the app's own status (SageMaker and over `[eks] nodes`: while the copy runs. EKS one node:
  from S3 until fetched).
- **Known:** a held submit on EKS lives in the ui's thread, so quitting `gpubox ui` while a job still queues cancels
  it, as ending `gpubox invoke --job` does. The page has no cancel (SGLang can't stop a running job). The server
  holds a result whole in memory (up to the adapter's size, no cap of its own).

## 2026-11-13 — SGLang on one EKS node runs on Ray Serve: one job a call, the result in S3, `[scale]` autoscales

Human: "for video to autoscale, ... can we use ray for it", then "video autoscaling on EKS through Ray Serve, the same
stack as gpubox's LLMs; no custom router pod". Spike: `docs/research/2026-11-13-ray-serve-video.md` (34.5 jobs/h on
2 replicas against the StatefulSet's 34.7. A queued job got a new worker pod in ~55 s, which served 6.6 min later on
a warm node). This supersedes the 2026-11-11 copies below for `[eks] nodes = 1`. `nodes > 1` keeps the StatefulSet.
- **The shape.** One RayService, as an LLM's. Its worker pod holds the Ray container (`ray-cpu`, no GPU) and the
  `sglang` container the StatefulSet rendered, unchanged but for its adapter's port, 8099 on 127.0.0.1 (Ray owns 8000
  and 8080 in the pod). Its weights copy, volumes, placement and ServiceAccount move with it. One replica a node:
  `rayStartParams.resources` `sglang_node` plus Serve's `max_replicas_per_node`. gpubox builds and mirrors nothing.
- **gpubox's Serve app** (`serve_runtime/sglang_jobs.py`, shipped in the adapter's ConfigMap, never in a Ray app):
  `Engine` runs one replica a worker, with `max_ongoing_requests = 1`. It runs one job inside its request and puts
  the result at `s3://<gpubox bucket>/jobs/<id>/<job id>` (with `.running` and `.failed` markers). `Ops` runs one
  CPU-only replica on the head's own `gpubox_ops` resource. It answers `ping` and reads S3 for `status`, `fetch` and
  `delete`, so those never wait behind a job and any replica's job is anyone's to read. `__init__` waits for the
  adapter's `/ping` and reads its env. `check_health` fails the replica when the adapter stops answering. A job that
  fails is 5xx or `failed`, never a 200 with an error. **A held call keeps its connection alive.** Past 20 s Ops
  answers 200 and sends a space every 20 s, then the JSON (JSON allows leading whitespace), with a status other than
  200 inside it as `http_status`. Measured why (first real run, 2026-11-14): a call held over `kubectl port-forward`
  with no bytes for about 330 s was dropped. The EKS API's load balancer idles out at 350 s, and that drop cancelled
  the queued jobs behind it.
- **`[scale]` as for an LLM:** min/max and `idle_after` map onto Engine's `autoscaling_config` (one job a replica)
  and the KubeRay autoscaler. Scale to zero now works for video, so `eks-sglang-copies-fixed` is gone for one node.
- **What changes for users.** `gpubox invoke --job` holds one connection for the whole job (no submit-then-poll),
  under the body's `"id"` or one gpubox names and prints first. If the call drops, a job a replica has started
  continues and lands in S3. A job still queued can be cancelled with the call, so name the job, check it with
  `--data '{"id": ...}'` (the id alone resumes), and submit it again if that says `failed` or `job-gone`. A job
  whose replica or call stopped reads `failed` five minutes after its `.running` marker's last heartbeat (every
  60 s, from Ops while it queues and Engine while it runs). Delete and a new submit then work. An id is taken
  once (a conditional write of the marker). A cancelled call holds its replica until the job's thread ends, so Serve
  neither sends that replica a second job nor scales it in mid-job (`graceful_shutdown_timeout_s` 4 h). A role
  printed before this change answers `jobs-access-denied`, naming the put-role-policy fix (the plan doesn't read
  the role: its policy needs IAM reads users may lack). Results live in their own S3 bucket under the job id until
  fetched (gpubox invoke deletes it after writing the file) or deleted. `gpubox down` leaves them. A cold replica
  takes 7 to 14 min (a node, the 38 GB image, the weights, SGLang's load), which the first job waits for at
  `min = 0`. A pod in the cluster POSTs to one address,
  `gpubox-<id>-serve-svc.<namespace>.svc.cluster.local:8000`. S3 mode only (`eks-sglang-needs-s3`): the role from
  `gpubox bootstrap print --eks` now also writes, reads and deletes its own `jobs/<id>/` (rerun its put-role-policy
  line on a role from before). Moving one deployment between `nodes = 1` and `nodes > 1` changes its kind, so it
  needs `gpubox down` first (`engine-changed`). So does the next deploy of a one-node StatefulSet made before this
  change (its calls, stop and down still work as they did).
- **Lint and render hold the spike's three silent traps.** They are the autoscaler's `resources` quoting
  (`render.ray_resources`), the adapter's port and bind beside Ray's, and the app's env in serveConfigV2's
  `runtime_env` (the controller imports the app on the head). The lint holds the worker's second container and its
  init container in the hardened shape.
- **Known:** at zero workers with `wake = "start"`, a `status`/`fetch` of an earlier job is refused
  `zero-copies` like any call, though Ops on the head could answer it. A replica that dies mid-job loses the job, as
  before.

## 2026-11-13 — `--hyperpod TYPE:COUNT` has no cap

Human: "remove the limit". The old 1-16 cap went against the 2026-10-28 rule ("don't do gpu cap. it is up to the
account to do that"). COUNT is now 1 or more, and a count above the account's quota fails with AWS's own error.

## 2026-11-11 — a ledger header with an unknown target is a damaged ledger

- **Refused, not a crash.** gpubox rebuilds a SageMaker deployment's config from its ledger. When the header's
  `target` is not a gpubox target, it stops with the preflight error `damaged-ledger` (before: a ValueError, a bug
  exit). The fix it prints: restore the deployment's ledger.ndjson from a backup, or gpubox init a new deployment.

## 2026-11-11 — `[scale]` copies of an SGLang app on EKS: one StatefulSet, the client picks a free copy

(Superseded for `[eks] nodes = 1` by the Ray Serve decision above, 2026-11-13. It holds for `nodes > 1`.)

The ask: several copies of one SGLang diffusion app behave as one deployment. A job goes to a free copy rather than
queueing behind a busy one (measured: 1 copy 18 jobs/h, 2 copies 35). Evidence: `eks_sglang_copies` in
`docs/spikes/bench/eks-sglang.json`.
- **`[scale]` sets the copies, no new knob.** Copies = `[scale] max`, with `preset = "fixed"` (or `auto` with min =
  max). SGLang's copies never scale by themselves, so `auto` with min below max is refused
  (`eks-sglang-copies-fixed`). `jobs-one-instance` stays on SageMaker only. Each copy is one node, or `[eks] nodes`
  nodes. Copies x nodes nodes bill whole (the card's `eks-sglang-copies` line).
- **One StatefulSet of copies x nodes pods** (not one per copy). Copy k is pods k x nodes to k x nodes + nodes - 1.
  So the adapter takes its rank as ordinal mod nodes and meets at its copy's rank 0 (`GPUBOX_SGLANG_DIST`'s
  `{head}`). One object keeps plan, stop (replicas 0), start (nodes x copies, the `gpubox/copies` annotation), down,
  the sweep and the reaper as they were. The headless Service now comes above one pod (nodes or copies), never a
  ClusterIP.
- **The client picks the copy (option 1 with option 2's refusal), in one place:** `sglang.tries`, used by
  `invoke.eks.open_call`. So `gpubox invoke --job`, `gpubox invoke` and gpubox ui's page and `/r/` all route the same
  way, each through its own loopback port-forwards to every copy's rank 0. A submit goes first with `"queue": false`
  to each copy in turn. The adapter refuses it 429 `busy` unless a GPU set is free, checked under its submit lock, so
  two callers never both take one free copy. If every copy is busy, the submit tries each again without it and
  queues where there is room (2 a GPU set, as before). A 503 (still loading) or a forward that can't open moves to
  the next copy. A timeout never does (the copy may have taken the job). A job's status, fetch and delete go to the
  copy whose status knows its ID (200, since job IDs are SGLang's or the adapter's own, unique across copies), with
  no ID rewrite and no state in gpubox.
- **Why not the others.** The adapter's 429 alone (option 2) refuses only at the queue cap, so a job would queue
  behind a running one while another copy sat idle. A ClusterIP Service in front (option 3) load-balances each call
  on its own. So a job's status and fetch land on a copy that doesn't hold it, and `kubectl port-forward svc/...`
  picks one pod anyway. It would also add the first ClusterIP for these apps.
- **Callers inside the cluster** get each copy's rank 0 by name in the headless Service,
  `gpubox-<id>-<k x nodes>.gpubox-<id>.<namespace>.svc.cluster.local:8000`. They use the same rule: submit with
  `"queue": false` to each copy, then without on `busy`, and send the job's later calls to the copy that took it.
  There is no load-balanced name, on purpose. The card says so.
- **Health per copy.** status's `workers` are copies (ready pods over nodes, and above one node two half-ready copies
  count as one). The smoke runs on each copy, and above one node the EFA check reads each copy's rank 0. A one-node
  copy's container restart heals itself. Above one node any rank's restart is `rank-restarted` (status says it in
  its `fix`).
- **Known:** each job call after the submit probes the copies' status once (N small calls).

## 2026-11-11 — `[eks] nodes`: one SGLang video job over 2 nodes on EFA, opt-in; the pods are a StatefulSet

The human, after the measured table: "we should ship it as option and suggest to user". Evidence: the research doc's
Measured section and `nodes_layouts_efa` in `docs/spikes/bench/eks-sglang.json` (MiniMax-H3, 10 steps, p4d, warm:
199 s on 1 node, 110 s on 2 over EFA, 261 s on 2 over TCP. 4 nodes lose to a 479 s VAE decode).
- **`[eks] nodes`** (1-4, default 1, SGLang video only). Above 1 the plan refuses an image task
  (`eks-nodes-video-only`), a type without EFA (`eks-nodes-need-efa`), and a model with replicas or a streamed DiT.
  It also refuses `[engine_args]` layout keys (`eks-nodes-layout`: gpubox sets the one measured layout) and any
  non-SGLang app (`eks-nodes-sglang-only`). Training's nodes stay `[train] nodes`.
- **One shape for every node count: a StatefulSet** (supersedes the Deployment below). `replicas` = nodes,
  `Parallel` (all ranks start together) and `OnDelete` (a changed spec never restarts one rank alone: the deploy
  deletes the old pods itself, so pods delete joins the rights). Its `gpubox/nodes` annotation is what `start` brings
  back. Above one node a headless Service (ClusterIP None, `publishNotReadyAddresses`) names each pod for
  torch.distributed's rendezvous on pod 0, port 5000. Nothing else uses it. Pod 0 alone serves HTTP (a higher rank's
  adapter answers `/ping` ready while its `sglang serve` runs, so the StatefulSet's readiness counts every node).
  gpubox reaches it by `kubectl port-forward pod/gpubox-<id>-0` on 127.0.0.1 (no ClusterIP, nothing public). Rights:
  StatefulSets and Services instead of Deployments, delete on pods.
- **The measured setup, no knobs.** Each pod asks its node's EFA devices (the catalog's count, and Auto Mode attaches
  the interfaces for a pod that asks, no device plugin), IPC_LOCK (memlock is 8 MiB without it), and NCCL's env:
  `FI_PROVIDER=efa`, `FI_EFA_USE_DEVICE_RDMA=1`, `FI_EFA_USE_HUGE_PAGE=0` (no hugepages request: Auto Mode can't
  launch a node for one), `NCCL_NET_PLUGIN` naming the DLC's `libnccl-net-ofi.so` (else NCCL uses TCP instead),
  `NCCL_DEBUG=INFO` for INIT and NET. SGLang's flags: all GPUs, Ulysses = the node's split, ring = its ring x nodes,
  HSDP (shard in a node, replicate across), manual mode with the default layerwise offload, warmup off, encoders
  replicated. The adapter adds `--nnodes`, `--node-rank` (its pod name's ordinal) and `--dist-init-addr`. Ulysses 8 x
  ring 2 tied TP 8 x ring 2 (110 against 110 s) and follows the head-count split gpubox already checks.
- **EFA must be in use, or the deploy fails.** After the smoke, the deploy reads pod 0's NCCL INIT lines: `NET/OFI
  Selected provider is efa` (or `Using network Libfabric`) passes, and the smoke's detail says `network: efa`.
  `Using network Socket` fails `efa-not-used` with the fix, rather than serving slower than one node (the run with
  EFA attached but the plugin unnamed ran 0.8x).
- **A suggestion, never automatic.** On one node of a video model on an EFA type the card says `nodes = 2` with both
  numbers: 1.8x faster, 1.1x the node cost a job. It also says that a short job gains nothing (LTX-2.5: 16 s on 1 or
  2). At 4 it warns `eks-sglang-slow-decode`. For many jobs or a low cost, more one-node copies (18 to 35 jobs/h
  measured). `[scale]` copies route jobs to a free copy (the section above).
- **The one-node default stays Ulysses over the node**, not TP 8: warm, TP 8 denoised 9% faster but the job took as
  long (203.7 against 199.3 s). The first (cold) requests had suggested 145 against 189 s.
- **Review fixes (unit-tested).** A deploy killed between its apply and its pod delete leaves old-revision pods. So
  the next plan updates (`updatedReplicas` short of the replicas, not the revisions: the real redeploy of 2026-11-11
  hung, as OnDelete never moves `currentRevision`), deletes the StatefulSet's own pods only (their pod-name label),
  and ready waits for them. The adapter's digest (`GPUBOX_BUNDLE`) rides the pod env, so a changed adapter restarts
  the pods. One ID never switches between SGLang and a Ray app while deployed (`engine-changed`: a new deployment ID
  keeps the staged weights, a `down` restages them). Above one node a rank's container restart fails status, the
  deploy and now any `invoke` (`rank-restarted`: stop, then start). A return to one node deletes the headless
  Service. EFA counts only when every NCCL `Using network` line is Libfabric with the efa provider.
- **Known:** with warmup off, a multi-node deploy's first job is cold (162 s, then 110 s).

## 2026-11-11 — SGLang video and image generation on EKS: one node, a Deployment outside Ray

The human: "create example with Lightricks/LTX-2.5 ... host model on multiple nodes with eks to speed up
generation", then "i try minimax and it works on sagemaker before. you should support vllm or sglang on eks". The plan
is `docs/research/2026-11-11-ltx-multi-node-eks.md`. This is its step 1.
- **What runs.** `text-to-video`, `image-to-video` and `text-to-image` plan on EKS (no more `engine-not-on-eks` at
  init or plan). They run on the SageMaker path's own pieces: the pinned SGLang DLC by digest, gpubox's adapter
  (`/ping`, `/invocations`, jobs) from the code ConfigMap at `/opt/ml/model`, `engine_env.sglang_env`'s flags, and
  `diffusion_layout.sglang_layout` (moved out of the SageMaker target, and both targets size with it). The adapter
  runs as PID 1 (`python3 -m gpubox_sglang.adapter`) on the Serve port 8000.
- **One `Deployment`, no Ray, no Service.** One pod with every GPU of the `[eks] node_selector` node, `Recreate`,
  memory-backed `/dev/shm`, readiness on `/ping`, placed as the Ray GPU worker (amd64, the GPU toleration first, a
  gpubox cluster's `gpubox-gpu` pool and priority class). The weights come from the existing S3 copy (the default) or
  Hub fetch init container, on the pinned `ray-cpu` image. The SGLang DLC has no aws or hf CLI. gpubox reaches the
  pod only through `kubectl port-forward deployment/gpubox-<id>` on 127.0.0.1. That forward sticks to the one pod, so
  a job stays on its copy. No Service: nothing to expose, and no Service right (the test runner's Role has none on
  purpose). The linter adds the `Deployment` kind with its own hardened shape (`_lint_deployment`).
- **Rules from SageMaker that stay:** one pod (`jobs-one-instance` refuses `[scale] max` above 1). `stop` sets
  `replicas: 0`, and `start` sets 1 (the spec hash is the running spec's). `idle` is refused (the pod never scales to
  zero by itself). `down` deletes the Deployment first and waits for its pod. `gpubox invoke --job` holds one
  port-forward for the whole job. Not on HyperPod, with `[eks] partition`, or with `from_run` (one refusal,
  `engine-not-on-eks`). Its rights: deployments.apps instead of RayServices (`preflight.SGLANG_RIGHTS`). No KubeRay
  needed.
- **One node is the shipped setup.** The research's numbers: LTX-2.5 distilled at 960x544, 121 frames, 8 steps is
  GEMM-bound at about 0.4 s a step on one p4d. A second node with EFA saves about 1 s of a 10-20 s job, and nothing
  over TCP (est.). Only long jobs (MiniMax-H3 at 13-29 s a step, LTX `dev` with CFG) gain, at 1.3-1.9x for twice the
  price, and a two-node job dies with either node. More single-node replicas scale throughput instead (a later slice:
  jobs routed to their pod). Multi-node (step 2) waits for real numbers on two reserved p4d.
- **`enable_cfg_parallel`** joins `[engine_args]` (SGLang's own flag). The two guidance passes run at once, each on
  half the GPUs, so a set Ulysses x ring makes half of a replica's GPUs. It does nothing on a distilled model.
- **Staging follows a safetensors index.** A folder can hold two sets of one model's weights (a single file and
  shards, or two shard counts: LTX-2.5-Diffusers' `transformer/` and `connectors/`). gpubox then stages only the set
  its `*.safetensors.index.json` names. Plan reads that index only in such a folder (`weights.index_reads`), on both
  targets, for engine deployments (a Ray app's own code decides what it loads).

## 2026-11-10 — `init --on eks`: every task plans or is refused at init; `--instance-type` is the node type

From the real EKS examples run (progress log), where the person had to add `engine = "ray"` and a node_selector by
hand.
- **The engine init records.** On EKS a catalog task served by a Ray app gets `engine = "ray"` in gpubox.toml. So
  plan serves init's own `app/` and never selects TEI or vLLM, which EKS refuses (`engine-not-on-eks`). Embeddings,
  rerankers, classifiers, speech and the other Ray tasks plan. A text chat or completion LLM keeps vLLM (a refused
  selection keeps vLLM's files and the refusal, as on SageMaker). A task Ray doesn't serve (vision chat, sparse
  embeddings, text-to-image, text-to-video, image-to-video) stops at init with `engine-not-on-eks`, before init
  writes anything. That fix names SageMaker or `--custom` (your own Ray app).
- **`init --on eks --instance-type <EC2 type>`** writes `"node.kubernetes.io/instance-type"` in `[eks]
  node_selector`, the code train init uses. The type is a GPU or CPU type gpubox knows. Train init still takes GPU
  types only, and an `ml.*` name is refused, as no EKS node carries it. gpubox.toml's `instance_type` stays
  SageMaker's. `deploy <model> --on eks --instance-type` passes it to that init only. gpubox never picks the type:
  without one, plan's `gpu-unknown` fix names the flag.
- `status` prints no `(None)` for a job with no secondary status (an EKS RayJob).

## 2026-11-10 — `examples/`: real setups and projects, used by copy then `gpubox init --dir`

The human: "i think we can have an examples folder where we have different config so user can test them", then
"make all the examples folder real and have right details", "include all the settings we can do with eks or
sagemaker", and "we should have real project on training our own model or fine-tuning model and host in eks or
sagemaker". And: "not write unittest for examples".
- **Copy, remove gpubox.toml, init.** A copied gpubox.toml does not plan: its ID is not in the person's index (`no
  app directory in the index`, and a second copy of one ID is `app-dir-moved`). `gpubox init --dir <copy>` (and
  `train init`) keeps the files already there and writes a gpubox.toml with a new ID. So each folder holds what init
  wrote, with `-000000` placeholder IDs, and its README gives the init command and any keys to add by hand.
- **No `app/gpubox_serve/` in the folders:** init adds it, so it always matches the installed gpubox. A task's
  default Ray app is not shipped either (init writes it, and it carries the deployment ID).
- **What is there:** SageMaker vLLM, TEI, `[models]`, MIG, text-to-image, image-to-video (the last two from the
  human's own working setups), own Ray code, Bedrock, an EKS LLM, and two deployments in one EKS namespace. Then
  three projects with real code and committed data: a BANKING77 fine-tune on SageMaker, CC BY 4.0, and an Iris
  network from scratch on EKS and the same on SageMaker, CC0 (the SageMaker one runs as
  `test_t2_train_from_scratch.py`, 2026-11-14). Then three every-setting references (sagemaker, eks, training), each
  a loading gpubox.toml with every key config accepts, set or commented with the reason.
- **No unit tests for examples** (human). Checked by hand on 2026-11-10 instead (progress log). Not in the wheel or
  the sdist. The model-name guard keeps its scope (src/, skills/, frontend/, README.md).

## 2026-11-10 — EKS LLMs: `[eks] ingress_per_copy`, and a benchmark that reaches the ingress

The human asked for it after the ingress-ratio spike ("it can be changed later but we should expose option on how
to change it. And the skill to tweak and benchmark it"), so it sits beside the one-best-default rule. The default
stays the measured 1:1, and the option exists for the person to tune it on their own model and GPUs.
- **The key:** `[eks] ingress_per_copy`, OpenAiIngress replicas per model copy, one of 0.125, 0.25, 0.5, 1, 2, 4
  (default 1, `render.INGRESS_PER_COPY`, written to gpubox.toml only when not 1). Halves and doubles keep the render
  exact and let the lint check the plan.json shape by trying each allowed value (`linted` has no gpubox.toml). Ray's
  method: max = ceil(LLM max x ratio), target = LLM target / ratio. Refused (`bad-config`) on target eks-training at
  load and on an EKS Ray app at plan (preflight.refusals). `[eks]` is EKS-only already. Not 1: the card says
  `eks-ingress` (the most replicas, 1 CPU each on the GPU nodes, and that a change restarts every model copy, as
  Serve treats the args change as a code update: 12-13 min at 40 copies).
- **The benchmark:** an EKS LLM's sweep keeps doubling past 64, up to 64 calls in flight per copy of the deployed
  max (40 copies: 128 ... 2048. 1 copy: unchanged), where the spike saw the ingress limit. Such a wide sweep caps
  each step's calls at max(300, 16 per call in flight), so max_calls never ends a loaded step early. The client pod
  runs one Python process per 256 in flight (one process is about 1 core, since the GIL caps it), with 1 CPU each
  (min 2). It forks them after the warm-up and starts them per step by one barrier (the spike's shared start, each
  step its own step_s). Process 0 reads the head's Serve API (KubeRay's head Service, port 8265, read-only,
  in-cluster) every 10 s and at the step's end. Each step reports `ingress_replicas` (the most RUNNING) of
  `ingress_max`. One pod with several processes, not several pods: no extra RBAC (exec or patch on pods) for a
  barrier.
- Ingress-bound against GPU-bound: tok/s stops rising while ITL and TTFT p95 climb and the ingress is at its max.
  After the 40-copy p4d run (`product_benchmark`: at its max from 512 up while tok/s still rose 1.5x from 1024 to
  2048, and 2:1 within 0.5% of 1:1), the skill's rule is strict. Raise it only when, at the two top steps, tok/s is
  flat or falls, ITL climbs and the ingress is at its max. Keep 2 only for over 5% more tok/s at the top step, since
  each change restarts every copy (about 13 min at 40). At its max alone is normal under load.
- **An update that moves no blob lists no create** (same run: a ratio change planned `create weights` and `create
  model-dir`). S3 mode's weights and prefix are content-addressed, and the last applied plan.json (written only
  after its staging) names them, so `target.staged_before` plans them `none` while the RayService is live. The
  apply stages them as before (`apply.staged` takes `create` and `none`, and a `none` stages as a create). A
  complete prefix is reused by its manifest, and one deleted since is staged again, so a `none` is never refused in
  a loop. The plan hash already counts `create` and `none` of a shared blob as one.

## 2026-11-10 — EKS LLMs: one ingress replica per LLM replica; a restarting replica still serves

One setup, no option (`docs/spikes/bench/serve-haproxy.json` `ingress_ratio`: 5 x p4d, Qwen3-8B, fixed 40 copies, 8
`bench_client` pods with a shared start).
- **Ingress 1:1:** `render.INGRESS_PER` 8 -> 1. The ingress's `max_replicas` is the LLM's max and its
  `target_ongoing_requests` the LLM's, at 1 CPU each (`INGRESS_CPUS`, unchanged). Against 1:8 (max 5, target 64):
  tok/s 56808 -> 76478 at c = 2048 (+35%) and 41306 -> 93316 at 4096 (2.3x). TTFT p50 285 -> 108 ms at 256, 621 ->
  207 at 2048, 1193 -> 483 at 4096. ITL p50 32.4 -> 24.9 ms at 2048, 89.1 -> 38.5 at 4096. Request p95 30337 ->
  13356 ms at 4096. At c = 64 the same (4573 / 4565). Ray's 2:1 (max 80, target 4) was within noise of 1:1 at every
  step with twice the replicas and Ray CPUs, so not 2:1. Worker CPU peaked at 3.2 cores per pod (each asks 9), so no
  smaller `num_cpus`. At 4096 the client pods peaked near 2.5 cores (request 2), so that step may be partly
  client-bound.
- **A deployed app keeps its ratio until its next deploy.** `ingress_deployment_config` sits in the LLM app's `args`,
  so Serve counts a change as a code update and restarts every LLM replica (12-13 min at 40 copies, and traffic
  stayed on the old replicas). gpubox does not patch running apps. The new ratio comes with the app's next
  `gpubox deploy`. That is acceptable.
- **One restarting worker:** while one of 40 replicas restarted, Serve marked the app UNHEALTHY ("A replica's health
  check failed") and 39 copies served. `gpubox status` now says `serving` with `workers 39 of 40` (not `failed` with
  a redeploy fix). `gpubox invoke` and `gpubox ui` send once one worker is Ready (not "waking up from zero
  copies"). `waking` is only for no worker Ready. `failed` stays for a real failure: a failed health check with no
  worker Ready, a deploy failure, or a pod failure.
- **`bench_client` steps:** each step starts calls for its own `step_s` from its own start, not inside one deadline
  for all steps (with 8 pods one step's drain made a 2048 step 83.9 s and cut 4096 to 52 s). Each drain is at most
  one call's 70 s read, so the 5 (warm-up and 4 steps) stay inside `max_s`'s 2 x 180 s.

## 2026-11-10 — EKS LLMs: the ingress scales, HAProxy + gRPC on, readiness means the model is ready

One setup, no options (spike 2026-11-09, `docs/spikes/bench/serve-haproxy.json`: Qwen3-8B on ray-llm, Ray 2.58).
- **Ingress:** Ray Serve LLM 2.58's OpenAiIngress default is one replica (autoscaling, `max_replicas` 1,
  `target_ongoing_requests` 1e9). At 40 copies on 5 x p4d it capped near 90 req/s and tok/s fell past 1024
  concurrent. gpubox now renders `ingress_deployment_config`: up to ceil(LLM max / 8) replicas, on 8 x the LLM's
  target, the LLM's delays. `min_replicas` stays Ray's (1, or 0 when the LLM's is 0, so idle is unchanged). 8: one
  ingress showed no limit at 8 copies (one p4d). 1 CPU each, on the GPU workers (the head runs nothing). Now 1:1
  (the entry above).
- **HAProxy + gRPC:** `RAY_SERVE_ENABLE_HA_PROXY=1` and `RAY_SERVE_USE_GRPC_BY_DEFAULT=1` on an LLM's head and
  worker. 5 x p4d: +12% tok/s at c = 1024 (21020 to 23570), +28% at 2048 (13609 to 17473), TTFT p95 2664 to 1588
  ms at 256 and 7577 to 3358 at 1024. 1 x p4d +1.5% at 64, and no failed call. LLM only: a Ray app's handle calls are
  the person's code, not measured over gRPC.
- **Readiness:** the worker probe also asks the head's Serve API (`FQ_RAY_IP:8265/api/serve/applications/`). It
  checks that every deployment has a RUNNING replica or a target of 0. The proxy's `/-/healthz` passed ~2 min after a
  restart with all 40 LLMServer replicas STARTING, as the ingress replica was up. A head the probe can't reach leaves
  the local checks. Applies to every EKS Serve worker.
- **Readiness, per worker (5 x p4d re-run, 2026-11-10):** the probe also asks that every replica on the pod's own Ray
  node (`node_ip`, the pod IP) is RUNNING. A restarted worker was Ready ~4 min before its own replica ran, as the
  other 39 were RUNNING. A pod with no replica of its own passes only while every replica has a node (its proxy
  sends calls to RUNNING replicas anywhere). STOPPING replicas don't count. A head with no Serve controller yet
  counts as unreachable. The raylet check is KubeRay's own URL `/api/local_raylet_healthz` (on a worker it runs the
  same code as `/api/healthz`: Ray checks the GCS only on the head). Timeout 5 s (2 + 2 + 1 s of calls, and 1 s
  calls timed out in a head restart), failureThreshold 3 (KubeRay's 1 removed 27 of 40 workers in a head restart). A
  worker that stops answering leaves the Service in 10-20 s at the default period.
- The ingress's `ray_actor_options.num_cpus` comes from one constant (`render.INGRESS_CPUS`, 1 as before). So the
  next real run can measure Ray's 2-ingress-per-LLM-replica advice at 1, 0.5 or 0.25 CPU before gpubox changes it.
- The benchmark client pod has `karpenter.sh/do-not-disrupt: "true"` (consolidation evicted it once, `invoke/timeout`).

## 2026-11-10 — EKS ships from S3 by default (human: "ship from s3 is so fast. we should enable it by default")

An unset `[eks] ship` is now `ship = "s3"`. gpubox refuses S3 mode where it can't run (`s3-mode-unavailable`: no EKS
cluster ARN, another account, no gpubox stack. `pod-identity-missing`: no association, or one to another role). It
warns `pod-identity-unread` when it can't read the association. Each refusal's fix gives the bootstrap step and
says `[eks] ship = "configmap"` fetches from the Hub at every start instead. ConfigMap mode is that explicit opt-out
only. This supersedes ruling 36's silent fallback (the `configmap-mode` note is gone) and the 2026-10-30 "Weights of
100 GB or more wait for S3 mode" entry (`big-weights-need-s3` is gone: there is no fallback to stop). `gpubox train
init --on eks` no longer writes `ship = "s3"`. A k3d cluster has no EKS ARN, so its test apps say
`ship = "configmap"`. An app with nothing to copy from S3 (no weights, vendored deps, `[weights.<name>]` or
`from_run`, e.g. `gpubox init --blank`) plans in ConfigMap mode whatever `ship` says: no ServiceAccount, no Pod
Identity read or refusal (real CPU EKS run, 2026-11-10).

## 2026-11-09 — Bedrock streams through ConverseStream

Human: "Bedrock should stream like the other LLM routes." M2a cut streaming (9b). It is back. A body with
`"stream": true` goes to `bedrock-runtime` `converse_stream`, mapped as Converse's request is.
`gpubox invoke --stream` and `/r/` answer with OpenAI `chat.completion.chunk` events, as a vLLM route does: the role,
one chunk per text delta (no reasoning text), the finish reason, the usage (empty `choices`) and `data: [DONE]`, only
after `messageStop`. An error mid-way ends the stream with one error event in the OpenAI envelope (sagemaker.Stream,
as vLLM's). A stream cut before `messageStop` ends `stream-broken`. One attempt, as Converse. The stream's client
waits for each part at most 480 s (STREAM_S), Converse's 3600 s. Bedrock has no 8-minute end, so a late break is
never labelled SageMaker's limit. The page's own invoke route stays buffered, and its snippets add a boto3
`converse_stream` example. No stack change: `bedrock:InvokeModelWithResponseStream` has been on the same allowlisted
model and own-profile statements since bootstrap 0.12.0-draft (BEDROCK_MIN_VERSION), which every Bedrock deployment
needs anyway. So no version bump and no old-stack refusal. The apply's session policy is `bedrock:*` on the
deployment's own resources, so it holds too.


## 2026-11-09 — `[eks] health_check_s`

Human: "Add the health_check_s ... and allow skill to config it. the default value is still 5s". The EKS worker's
readiness probe period, 5 to 60 s, default 5 (KubeRay's own number for a RayService worker). Only `periodSeconds`
changes: the timeout (2 s) and one failure stay. SageMaker's `/ping` is SageMaker's own schedule: no setting.
## 2026-11-09 — SGLang's speed settings are quality risks

Human: "Build the SGLang speed options in [engine_args] (enable_torch_compile, cache_dit_config, attention_backend)"
(spec `docs/specs/2026-11-09-sglang-speed-args.md`).
- `[engine_args] enable_torch_compile` (bool) and `attention_backend` (text) pass to `sglang serve` as flags. Both
  can change outputs, so plan refuses them (`eval-gate-required`) without `--accept-quality-risk`, as vLLM's
  `kv_cache_dtype`. `enable_torch_compile = false` is no risk. The card's `quality:` line names them.
- `[engine_args] cache_dit = true` is the same risk: Cache-DiT skips compute by reusing cached activations. It is
  not a flag: gpubox sets `SGLANG_CACHE_DIT_ENABLED=true` in the container (the native backend reads only that),
  because engine deployments take no `[env]` (`env-not-for-engine`, and the first real run hit it, 2026-11-09).
- `[engine_args] cache_dit_config` is refused by name (`sglang-cache-dit-config`): only SGLang's diffusers backend
  reads it, and gpubox pins the native one. The fix names `cache_dit = true` or a job's `enable_cache_dit`.

## 2026-11-09 — An EKS worker may ask one MIG slice; HyperPod create can cut the GPUs

Human: "Build (a), the [eks] partition request", then "we can test with hyperpod" (spec
`docs/specs/2026-11-09-eks-mig-partition.md`).
- `[eks] partition = "mig-3g.20gb"`: the worker asks one `nvidia.com/mig-3g.20gb` in place of a GPU. Unset, every
  manifest, request and value is as before (tests/unit/test_eks_mig.py's hashes, measured on main). gpubox never picks
  one and never turns MIG on in a cluster it didn't make.
- The plan reads the nodes (read-only) and refuses `partition-not-offered` when none offers the slice. Unreadable
  nodes only warn. Refused too: `partition-tp`, `partition-unknown`, `partition-not-supported`, `partition-too-small`
  (SageMaker's MIG sizing, on the slice's memory), and `[eks] partition` on `eks-training` (`bad-config`). On
  HyperPod the worker goes only to a group whose nodes offer the slice. No fill-the-node with a slice.
- `gpubox cluster create --hyperpod ... --mig <config>` (opt-in, HyperPod's chart's config names): every GPU group
  gets `nvidia.com/mig.config`. The HyperPod chart installs its GPU Operator (mixed strategy, so pods ask
  `nvidia.com/mig-<profile>`) in place of its device plugin, with the region's ECR mirror values. Its confidential
  computing and sandbox parts are off. Its ClusterPolicy stays only while every part it runs pulls from ECR, and
  node-feature-discovery is pinned by digest. EKS Auto Mode can't run MIG.

## 2026-11-09 — SageMaker GPU partitions (MIG) are the person's choice

Human: "Build MIG for SageMaker as the research note proposes, with one real p4d run", then "remember to make this
configurable, so user can decide". Spec `docs/specs/2026-11-09-sagemaker-mig.md`.

- Off unless the person sets `partition` (top level, and on every `[models.<name>]` or none). gpubox never picks one.
  Unset, every request and the plan hash stay as before (a unit test holds the renders to main's).
- The profile table is the catalog's GPU facts (`allowlist.PARTITIONS`, by GPU model: A100 40 GB, H100, RTX PRO 4500,
  RTX PRO Server 6000). `partition` needs `instance_type` and an engine model (vllm or tei, not an own image).
- The layout per GPU: for each profile, ceil(its models' copies / GPUs) of it (a [models] model's max copies. One
  model's copies an instance, so one of it). Checked against the device's units at plan (`partition-layout-too-big`).
  Each IC asks `AcceleratorPartitionType` and 1 device, its host CPU and memory over the instance's partitions.
- vLLM is sized on the profile's GB (its name's, a little under nvidia-smi's) at tensor parallel 1 and today's 0.90
  utilization. Its output cap comes from the partition's share of the bandwidth. TEI's fit is weights x 1.5 against
  the same GB. Refused `partition-too-small`. The [models] GPU-sum check (`models-dont-fit`) gives way to the
  layout's.
- p4d's mig-1g.10gb needs gpu-4-1 (vLLM's and TEI's images run on it already, and another is `partition-ami`).
- Card: a `partition:` line per IC and a `layout:` line, read from the requests. [models]' shares by compute units,
  labelled estimate. The instance bills whole. A new layout is a new endpoint config (endpoint change, as today).
- No IAM change: the operator's CreateEndpointConfig and CreateInferenceComponent statements condition on tags,
  region, instance types and isolation only.

## 2026-11-09 — Log retention is a setting (30 days), and endpoint metrics are on

Human: "for the logging in sagemaker and the eks, do you only keep it for a month. Can we expose sth to config it,
the default is 1 month. Also, i think sagemaker doesn't enable the observability for sagemaker endpoint, but we should
enable it or have the option to enable it". Spec `docs/specs/2026-11-09-log-retention-and-endpoint-metrics.md`.

- **SageMaker serving:** `[logs] retention_days` (default 30, CloudWatch's values only). Plan renders a `log-group`
  request for the endpoint's and each IC's group (CreateLogGroup with the deployment's tags, `retention_days` in the
  entry, hashed), before the endpoint config. Apply makes each one (recorded in the ledger, so `down` deletes it
  once) and puts the retention. A live group is `none` at the same retention and `update` at another. A retention
  change alone at 0 copies is refused like no change (shortcut). Needs bootstrap 0.16.0-draft (`LOGS_MIN_VERSION`:
  the operator's `LogsOwnNames` gains CreateLogGroup, PutRetentionPolicy and TagResource, merged with the log reads
  to stay under IAM's 10,240 characters). Below it plan warns `logs-retention-needs-stack` and makes no group.
- **Training, EKS, Bedrock:** `[logs]` is `bad-config`. The training group is the account's shared one, and an EKS
  app logs to its cluster's groups.
- **Cluster:** `gpubox cluster create --log-retention-days N` (default 30) sets all four Container Insights groups
  (the synth's `gpubox:log-retention-days` context, and it was 30/7/7/7). cluster.json keeps it only when not 30. gpubox
  makes no HyperPod group, so none to set.
- **Metrics:** every endpoint config sends enhanced metrics and detailed observability on, and publishes every 60 s.
  A Ray app's does too (replaces D7/R61's off-by-default `render.DETAILED`). `[metrics] detailed = false` sends both
  false. The card says "endpoint metrics: detailed (CloudWatch bills each metric)", no estimate. A change is a new
  endpoint config, so every existing deployment's next deploy is an endpoint-config change.

## 2026-11-07 — EKS training keeps partial output, runs on spot and on HyperPod

Human: "if you have the code work with the current eks auto mode running in capacity reservation, i think it will work with hyperpod or spot the same way." No real spot or HyperPod run (no capacity): unit tests on the render and the refusals only.

- **Partial output:** rank 0 syncs `GPUBOX_OUT` to `runs/<id>/<job>/output/model/` on a background thread every 120 s (`train_driver.SYNC_S`), changed files only (size and mtime). It syncs once more when `train.py` ends, a failed run too. A stop, the max runtime or a spot reclaim keeps the last sync. The stop card (`eks-train-stop`) and `gpubox status` (`kept`) say so. A stopped run's status reads `stopped`, not "the RayJob is gone", and stop records `job:<name>` as STOPPED for `deploy --from-run`. The gate is unchanged: with no complete `eval.json` there, from-run refuses. Shortcut: the last sync can be 120 s old, and a file in the middle of a write can land half written. A sync on SIGTERM or checkpoint resume is the upgrade.
- **Spot:** `[eks] spot = true` is allowed for a run. The workers go where a spot deploy's go (`render.worker_pool`: the gpubox cluster's mixed pool), and the head stays on demand. The card says a reclaim ends the run (`eks-train-spot`: backoffLimit 0, no resume). On another cluster `spot-unused`. `[train] spot` stays refused on EKS (`eks-train-no-spot`): one knob, `[eks]`'s.
- **HyperPod:** a run uses the deploy's pick (`HyperPod.pick_worker` on the node_selector's type, `pick_head` sized as the run's head, Auto Mode's head on a gpubox cluster, `hyperpod-node-selector`). It also takes the worker fitted to the group's free room, HyperPod's rate, and the deploy's money and Kueue lines. More than one node still needs `[eks] efa`. On HyperPod the worker group's schedulable nodes must also advertise `vpc.amazonaws.com/efa` (one read of its nodes), else `hyperpod-train-no-efa`.

## 2026-11-07 — EKS S3-mode copies run in Python, not xargs

- **Found:** the parallel S3 copy (2026-11-02: one `aws s3 cp` per object, n at a time) was a shell script that piped keys into `xargs -P`. The pinned Ray CPU and Ray CUDA images have no xargs (only the Ray LLM image has it). So every S3-mode copy there failed at start, and the pods crash-looped. The real runs since then used the Ray LLM image, so none caught it. A CPU training run on EKS did.
- **Decision:** the copy is a short Python script (`render.COPY_SCRIPT`, `python3 -c`). Every Ray image has python3 and the AWS CLI. Same behavior: list the prefix, fail on an empty one, copy each object with its own `aws s3 cp`, n in parallel (16 on a GPU worker, 4 on a CPU one).

## 2026-11-06 — Distributed training runs on the Ray LLM image, which has EFA

- **Measured:** the first 2 x ml.p4d.24xlarge training job (16 ranks, the Ray CUDA image) trained and passed its gate, but NCCL used TCP sockets. A 1 GB all-reduce reached 7.9 GB/s bus bandwidth, and a 8192x8192 DDP step took 68 ms. The pinned Ray CUDA image has no libfabric and no aws-ofi-nccl (checked in the image). The pinned Ray LLM image (`ray-llm`, Ray 2.58, torch 2.11) has both under `/opt/amazon` on its `LD_LIBRARY_PATH`, and `ray.train` and pyarrow too.
- **Decision:** a SageMaker run with `nodes > 1`, and every GPU run on EKS, use `ray-llm`. Its freeze is measured (`engines/freeze/ray-llm.txt`) so vendoring resolves against it. A one-node SageMaker run keeps the Ray image a deployment serves on, and a CPU run on EKS keeps `ray-cpu` with its pyarrow pin. gpubox never builds an image, so a pinned AWS image with EFA is the only way.

## 2026-11-04 — Each Serve deployment of a pipeline app scales on its own (human: "it should be able to scale separately as well")

Spec `docs/specs/2026-11-04-custom-and-several-models.md` part F1.

- **EKS.** A deployment `app/config.yaml` lists may carry its own `autoscaling_config` (`min_replicas`,
  `max_replicas`, `target_ongoing_requests`, and unset ones take `[scale]`'s), or Serve's `num_replicas: auto`.
  gpubox renders it with `[scale]`'s delays and `idle_after`, and refuses other keys and bounds out of range
  (`config-yaml-invalid`). A fixed `num_replicas` stays `eks-own-scaling`: it never idles. One without keeps
  `[scale]`'s bounds, byte for byte as before. Once one has its own, the worker group's `maxReplicas` is every
  deployment's max summed (a ceiling: a worker bills only while it runs, and over 64 is `bad-config`). The head is
  sized for it, and the quota preflight counts it. The plan.json lint holds each deployment to its own max and the
  sum to the group's. Idle is on only when every deployment's min is 0. A mix (`eks-idle-mixed`) says which keep
  replicas. `gpubox idle on` takes all to zero, and `idle off` restores each one's own `min_replicas` (1 at least,
  and the RayService's `gpubox/own-min-copies` annotation records them at deploy), `[scale]`'s floor for the rest,
  within each one's max. On HyperPod the head is picked for the summed ceiling too (`render.worker_ceiling`), the
  size the render asks.
- **SageMaker.** Serve already scales replicas inside one copy, and gpubox renders nothing new. Plan reads the listed
  deployments' bounds (Serve's defaults where unset: a hand-written `autoscaling_config` without `max_replicas` is 1,
  `num_replicas: auto` is 1 to 100), with one `pipeline-replicas` line each. It refuses `pipeline-dont-fit` when
  their max replicas times the literal `num_gpus` (or `num_cpus`) in `ray_actor_options` pass the copy's GPUs
  (cores). Values set in Python aren't counted. Whole copies still scale with `[scale]`.

## 2026-11-04 — Each `[models]` model scales on its own (human: "it should be able to scale separately as well")

Spec `docs/specs/2026-11-04-custom-and-several-models.md` part F2. It replaces part D's uniform copies.

- **The key.** `[models.<name>] scale` is a preset name or a table of `preset`, `min` and `max`, read by the top-level
  `[scale]` rules. The rest of `[scale]` (goal, target, routing, hold, idle_after) stays the deployment's. Without it
  a model keeps the main model's bounds, and that deployment's names, requests, plan hash, ledger and card are
  unchanged.
- **Render.** Each inference component's scalable target, policies and CopyCount use its own bounds. The endpoint's
  MaxInstanceCount is `max(max_i, ceil(Σ max_i·gpus_i / G))` plus the surge (`render.models_nodes`). With uniform
  bounds that is part D's max copies. A live ceiling at or above it is kept, never lowered. A higher one needs a new
  endpoint config, which a `[models]` endpoint refuses (`models-endpoint-change`). The quota check needs the most of
  one model's max.
- **Fit.** With a model's own `scale`, the check counts each model's min copies (at least one) by GPUs on one
  instance. Without one it is part D's one copy each.
- **One idle state.** A model's own floor of 1 or more needs the main model's floor (bad-config otherwise). The warm
  window would drain it, and with no window the card would say the instance scales to zero while the floor keeps
  it. `gpubox idle on` sets every slot's min to 0, and `idle off` raises each to at least 1. A fixed slot refuses
  both.
- **Ledger and lifecycle.** A slot with its own `scale` records `bounds:m<slot>` = [min, max] (null once its `scale`
  is removed). The others keep the single `min_copies` and `max_copies`. Start, stop, idle, the hold (refused only
  when every slot is warm), status (a `bounds` key on the model's row) and down's billing note read each slot's own.
- **Card.** Each model's line adds its copies ("0 to 3 copies") when any model has its own `scale`, and the instances
  are priced by the formula above. The instance is released only when every component is at 0 copies (managed
  instance scaling's IDLE_RELEASE, nothing added).

## 2026-11-04 — The opt-in prefers the repo's code; rerank_template; an unused opt-in is left out (real runs of part E)

- With `trust_remote_code = true` and a repo that names its own code (auto_map), an embedder or reranker an engine refuses for any reason goes to the task's Ray app. The human chose to run that code, and TEI's own implementation of the type may differ (a bidirectional llama reranker TEI runs only in fp16).
- When TEI or vLLM implements the type and serves it, `init --trust-remote-code` leaves the key out (`trust-remote-code-unused`): the engine would run none of the repo's code. Plan still refuses the key on an engine. Its fix names `engine = "ray"` (and `task = "embeddings"` for sentence-similarity).
- A sentence-similarity model whose only engine, TEI, can't run it becomes `task = "embeddings"` (a similarity is two vectors' cosine).
- `rerank_template` (top level, only for the Ray rerank app): one string per pair, `{query}` and `{text}`, copied from the model card, for rerankers trained on a joined prompt. No standard repo file declares one.

## 2026-11-04 — Ray apps for embeddings and rerankers (human: "address gap before you can call it is done")

Spec `docs/specs/2026-11-04-custom-and-several-models.md` part E1: `trust_remote_code` only helped a task with a Ray
app, and embeddings and text-ranking had none.

- **Last, and only for a model the engines can't run.** The catalog lists `ray` after TEI and vLLM for both tasks.
  Plan takes it only when an engine refused `remote-code` or `architecture-unsupported`, and the rest only declined
  (`select._ray_takes`). TEI's refusal counts only for a model type it implements on no accelerator. A refusal with
  its own fix (pooling unknown, an eval gate, a GPU-only TEI type on a CPU type) keeps it, and no fix names the Ray
  app. Every repo TEI or vLLM serves selects as before.
- **TEI's routes and shapes.** `/embed` (validated by HF's TEI-derived feature-extraction schema, now vendored) and
  `/rerank`. `gpubox ui` translates `/v1/embeddings` and `/v1/rerank` as on TEI (to the primary route with
  `route=`, on EKS too). TEI's fields keep TEI's meaning: `normalize` defaults true, `prompt_name`, `truncate` (absent:
  cut, as gpubox's TEI runs with AUTO_TRUNCATE), `truncation_direction`, `raw_scores`, `return_text`, 32 inputs.
- **Embeddings pool as the sentence-encoder library does** (checked against it in the hub tier). gpubox reads the
  Pooling config in its old (`pooling_mode_*`) and new (`pooling_mode`) form, one of cls, mean, max,
  mean_sqrt_len_tokens, weightedmean, lasttoken, with include_prompt. It also reads padding on either side, prompts
  and default_prompt_name. A repo with no Pooling config gets mean, normalized, and the warning
  `embeddings-pooling-guessed`. A module other than Transformer, Pooling and Normalize is `module-unsupported`, and
  several pooling modes `pooling-unsupported`.
- **Rerankers** need a one-label sequence head that isn't a regression scorer (`head-mismatch`). The score is TEI's,
  the sigmoid of the logit, or the logit with `raw_scores`. The pair is the tokenizer's (query, text). No standard
  repo file declares a pair template, so a reranker whose card formats its own prompt, or a generative one, needs
  `--custom`.

## 2026-11-04 — `trust_remote_code` runs code in another repo too: `[code_repos]` (human)

The human asked to close the gap before E is called done ("address gap before you can call it is done", 2026-11-04,
spec `docs/specs/2026-11-04-custom-and-several-models.md` part E2). The form `org/repo--module.Class` is the only one
transformers takes, and it has no revision in the reference. With `trust_remote_code = true`, an `auto_map` entry
naming another repo is no longer refused:

- **Pins.** `[code_repos]` maps each such repo to its commit sha (`"org/repo" = "<sha>"`). `gpubox init
  --trust-remote-code` writes them at the repo's main. A flat table, not `[weights.<name>]`: a code repo needs no
  name, no `model_files` and no `weights_of`, and it works for a task's Ray app as for `task = "custom"`. Plan refuses
  a repo `auto_map` names that isn't pinned (`code-repo-unpinned`, the fix gives the sha). It needs the key.
- **Staging.** gpubox reads each repo with the reader's own access, as any repo. It stages the repo's `.py` files
  alone, as part C's extras are: its own lease, under the one prefix as `gpubox-extra/code-<n>/`, fetched on EKS in
  both modes. `runs-repo-code` names the repo, its sha and its files. A file name it shares with the model's staged
  top-level names, or a path two code repos share, is refused (`remote-code-clash`).
- **Runtime.** `GPUBOX_CODE_OF` (repo to folder) is set only then. Before `load(weights)`, `Runtime.from_app` (and
  `weights_of`) build a folder beside `HF_MODULES_CACHE`. They copy the code in, link every weights entry, and
  rewrite each config's `auto_map` to the local module. gpubox fetches nothing (`HF_HUB_OFFLINE` stays). A deployment
  without the key, or without such a reference, renders and loads byte for byte as before.

## 2026-11-04 — Several engine models on one SageMaker endpoint: `[models]` (human-approved)

The human approved several models on one instance ("do as you suggest for multi-model", spec
`docs/specs/2026-11-04-custom-and-several-models.md` part D, plan `docs/plans/2026-11-04-several-models-endpoint.md`).

- **What.** Up to 3 `[models.<name>]` tables beside the main model, on target sagemaker with an `instance_type` of a
  GPU type. Each is an engine model (vLLM, TEI or SGLang, never a Ray app) with its own inference component, scaling,
  smoke and contract. `gpubox init MODEL --instance-type T --add-model NAME=REPO` pins them. `gpubox invoke --model
  NAME` calls one. The default stays one deployment per model.
- **Slot names.** A `[models]` deployment's names are `gpubox-<dep>-m0` (the main model, and the endpoint) to `-m3`.
  So its session policy is a variant with `-m?` patterns (+15 characters at any count, 1825 in us-east-1 and 2034 for
  a from-run deploy in us-west-2 with the longest ID). Exact per-model names would put a second model over STS's
  2048. `-m?` can never be another deployment's ID (an ID ends in 6 hex characters). Single-model names, requests,
  session policy, plan hash and consent text are unchanged.
- **No switch in place.** A live deployment can't move between one model and `[models]` (both name sets don't fit one
  policy): plan refuses `models-mode-change`, fix `gpubox down`, then deploy. The endpoint is never replaced in place
  either (another instance type, routing or AMI): `models-endpoint-change`. A changed model's IC is recreated while
  the others serve. There is no rolling update in this mode.
- **Fit and copies.** The models fit when one copy each, by the GPUs they reserve, comes to at most the instance's
  GPUs (`models-dont-fit`, fix: set `gpus`). CPU and memory follow the GPUs (`render.gpu_ic`). Every model has the
  same min and max copies (k = 1), and the instance ceiling is max copies plus the surge instance: one instance for
  each set of copies (the spec's sum formula could leave a copy nowhere to go, and the ceiling bills nothing itself).
- **One deployment.** One warm window, one idle state and one hold cover the whole deployment. Consent prints a line
  per model (engine, GPUs out of the instance's) and one line of the instance billed whole, its rate split by GPUs
  with the unused share. The receipt stays endpoint-level.
- **The cap of 3** comes from the GPU count and a first version's size, not the policy.

## 2026-11-04 — A repo's own code runs only by the human's opt-in, `trust_remote_code = true` (human)

R53 stays the default: a Hub repo never runs code gpubox didn't choose. The human approved an opt-in per deployment ("fix all the issue and support custom model", 2026-11-04, spec `docs/specs/2026-11-04-custom-and-several-models.md` part B). `trust_remote_code = true` in `gpubox.toml` lets a Ray app (the task's default app, or `task = "custom"`) run the repo's `auto_map` code with the deployment's role. The engines (vLLM, TEI, SGLang), `image =`, Bedrock and training refuse it. The plan's first warning, `runs-repo-code`, names every `.py` file that runs and the pinned sha, so the human who approves is the one who chose. A module the staging drops is refused before any AWS call. Code from another repo runs once pinned in `[code_repos]` (the E2 entry above). The agent asks the human, and never sets the key on its own. It bills nothing extra.

Alongside it (part A): `gpubox init <model> --custom` writes an own-code Ray app for any model, even one plan would route to an engine. The `remote-code` and `no-app` fixes name it. Ray CUDA counts as run on p4d (three Ray CUDA apps on ml.p4d.24xlarge, 2026-11-04).

## 2026-11-04 — Several repos' weights in one custom Ray app: `[weights.<name>]` (human-approved)

The human approved the spec `docs/specs/2026-11-04-custom-and-several-models.md` ("do as you suggest for multi-model, and pipeline and the skill"). This is its part C. A custom Ray app (`task = "custom"`, sagemaker or eks, no `image` or other engine) may name up to 8 other Hub repos. Each is a `[weights.<name>]` table with `model`, a pinned `revision` and optional `model_files`. `gpubox init --weights NAME=REPO` (repeatable) pins them, and plan refuses a table with no revision (`weights-unpinned`, its fix naming the sha). Plan reads each repo with the person's own Hub login, and stages each as the model is (its own weights request, lease and code-carrying prefix). On SageMaker it copies each under the one prefix as `gpubox-extra/<name>/`. On EKS each worker fetches (ConfigMap mode) or copies (S3 mode) each into `/gpubox/extra/<name>`, and a gated repo needs S3 mode. The app reads `GPUBOX_WEIGHTS_OF` (a reserved JSON map) through `gpubox_serve.weights_of(name)`. The card lists every repo's files and sums their bytes, and the stage and copy minutes count the sum. A deployment without the tables renders, digests and hashes byte for byte as before. The runtime now awaits an `async def` handler off the model thread, so a pipeline's ingress composes its model deployments through handles. The recipe is `skills/gpubox-deploy/references/several-models.md`. Separate deployments stay the default.

## 2026-11-03 — The account stays visible in gpubox's output (human)

Trials flagged that `doctor` names the caller ARN and that plans, `ls` and receipts name the account. The human chose no masking: it is the person's own account, and seeing which one gpubox acts on is part of what they approve.

## 2026-11-03 — `gpubox request <command>` files a plan by a name that says so (human: option a)

Agents' permission checks read `gpubox deploy` and `gpubox train run` as applies and refused them in first-user trials 6, 7 and 9, though each only files a plan (exit 3). `gpubox request` runs the same command: deploy, stop, start, down, idle on|off, train run, cluster create|delete, and recommend with --benchmark. Anything else is refused (exit 2), so `request` never reaches `approve` or a read-only command. Global flags before it are forwarded. The skill now runs the plan-filing commands as `gpubox request <it>`. The old names stay.

## 2026-11-03 — `down` of a never-deployed app needs no approval

An app whose deployment never reached the cloud (no apply in its ledger) and has no plan waiting is only a row in `gpubox ls`. `gpubox down` marks it deleted at once and keeps its folder. There is nothing to approve, because nothing in the account changes. A plan still waiting keeps the normal gated path, so an approval can't land on an app just removed.

## 2026-11-03 — An EKS init writes the Ray task's app, as SageMaker's does

A Ray catalog task (token classification, image classification and the rest) gets its complete task app on EKS too, not the blank skeleton. The same app runs there, since the RayService render sets the env vars it reads. `--blank` still writes the skeleton. Stop and down plans no longer carry the `eks-one-worker` line. It only applies to a running deployment's scaling.

## 2026-11-03 — Invoke's setup, stream timing and plain words after the third first-user trial

- **Invoke makes fewer AWS calls before it sends.** An invoke's session (`aws.connect` with `write=True`, the CLI and
  the UI proxy) skips EC2 DescribeRegions and the Price List read. The region is the deployment's, enabled when it
  deployed, and a call needs no rates. gpubox asks STS GetCallerIdentity once per session (`Aws.pinned`). The second
  pin, to the deployment's account, compares the account STS already gave. The guarantee is the same: the call goes
  to the deployment's account and region, or stops. Still per call: the source's GetCallerIdentity, the stack read, the
  role assume, the role session's GetCallerIdentity and the zero-copy DescribeInferenceComponent (it keeps a call at
  0 copies from firing the wake alarm).
- **Schemas are checked on first use, not at import.** Every gpubox command started about 0.2 s faster.
- **`gpubox invoke --stream` prints one timing line on stderr** at the end of a stream that ended well: `first event
  X s, done Y s after the call (gpubox's setup before it: Z s)`. Stdout's events are unchanged. No flag.
- **A phase's `seconds` is its own duration.** `model-load`'s was the inference component's whole wait (the same
  number as `ic-in-service`'s). `ic-in-service` keeps the whole wait, container start plus model load, and `ready`
  the whole apply's. No schema change.
- **Words:** the `reasoning-max-len` warning says how to turn thinking off per call (`"chat_template_kwargs":
  {"enable_thinking": false}`) when the template has that switch. `instance-not-enabled` says how much less (or more)
  the type costs, and, on a patterns stack, that its admin narrowed AllowedInstanceTypes. A down card's weights row
  says the next deploy stages them again. The skill says how to use a type the person named, and calls its idle
  minutes typical: the plan's lines give the deployment's own.

## 2026-11-03 — The plan card and recommend after the second first-user trial

- A first deploy's card has a `run cost` line: about what the run costs if left to scale to zero. It is one instance
  at the plan's $/h for the deploy's minutes (`deploy_min`, else the cold start), then the idle tail (or a longer
  hold) to 0 instances. It says `gpubox down` right after use stops it sooner. No line without a rate, a measured
  tail or scale to zero. No new estimate model.
- When the plan's type is the recommender's top row, the card says `pick: the cheapest CPU (or GPU) type that fits`
  and that `gpubox recommend` ranks the others. It is a fact about the type: an approve re-render pins the planned
  type, so the plan can't tell a named type from a picked one.
- The TEI line says only the caps (inputs a call, calls at once, estimated) and that a call past them is refused.
  The queue's seconds and the 413/422 split stay in the plan's JSON. A too-slow input still gets its own words.
- The idle tail line leads with when billing stops: `billing stops 27.4 min after the deploy is done (the copy goes
  at 14.7 min, then its instance)`.
- `gpubox recommend` text: no milestone names in sources (`timed with TEI on ml.c6i.xlarge`). `scale to zero` and
  `kept warm` in place of `demo` and `warm` (JSON keeps the preset names). `first reply ~N s after a cold start`. A
  scale-to-zero row's idle note says billing stops about the type's idle tail after the last call (it never bills
  the warm window). A row with the pick's price says `same price as <pick>`.
- The README lists TEI's routes as they are: an embedding deployment answers `/embed` (a similarity is computed from
  its vectors). `/similarity` is only for a sentence-similarity task.

## 2026-11-03 — The plan card after the first-user trial

- A deploy card says time in its own lines: `time` (this deploy's expected minutes, an estimate), then `timeout`. A
  copy not started by then has failed, and `timeout` is the most a failed start bills before gpubox reports it. The
  `scale` line keeps the copies, the scale to zero and the cold start. How a later update goes is its own `update`
  line, left off a first deploy (nothing to update yet).
- A down card and `gpubox down --plan` say `stops <type> at $X/h`: the rate the teardown ends, not one it bills.
- Resource rows say what an odd-looking row is: the hold and its release (the scalable target's updates at set points
  of the apply), the warm window's scheduled actions (an upsert, so `update` even when it makes them), and a down's
  log groups ("if SageMaker made it": the receipt's `deleted` counts only what was there).
- The receipt's basis is plain words, with no internal milestone, and the CLI says "priced at most N instances (a
  ceiling)".
- The skill ends with calling the deployment and tearing it down, takes the answers a request already gives, and
  reuses the plan it ran for the price.

## 2026-11-03 — EKS: the dry run before the upload

- `apply-check` comes before `stage-weights`, so a cluster that refuses the objects (a missing namespace, an admission policy, a quota, a right) stops the deploy before gpubox uploads any weights. After staging, the check runs once more before `apply`.

## 2026-11-02 — S3 mode copies one object per process

- One `aws s3 cp --recursive` peaks near 430 MB/s whatever its request concurrency (one Python process). So a 65 GB model took 158 s to reach a p4d and the 470 GB one 15.6 min. The copy now runs one CLI process per object: 16 at a time on a GPU worker, 4 on a CPU worker and for the deps (their 1Gi limit). Measured: 65 GB in 22 s. No new tool in the image (s5cmd or the CRT client would need one). The script uses sh, xargs and the image's own CLI.

## 2026-11-02 — The cluster plan checks quotas still at AWS's default

- ListServiceQuotas lists only quotas whose value was applied in the account. A HyperPod type's cluster usage never changed (default 0) was missing, so the plan accepted it and CreateCluster refused it after the stack (17 minutes, real run). The plan now reads ListAWSDefaultServiceQuotas as well, and the applied value wins. The person's own session reads both (no new gpubox permission).
- A ResourceLimitExceeded refusal's fix says to request the quota the message names in Service Quotas.

## 2026-11-02 — The EKS benchmark runs its load from a pod inside the namespace

Measured on a held p4d cluster (`docs/progress.md`, "The 64-step gap on EKS is `kubectl port-forward`"): the same 8-copy deployment gave 4130 tok/s at 14.6 ms a token from a client inside the cluster. Through `kubectl port-forward` it gave 2690 tok/s at 21.9 ms, and that forward carries every connection over one stream through the API server. So on EKS the benchmark measured the forward, not the deployment.

- Now `gpubox recommend --benchmark` on EKS runs its warm-up and sweep from one short-lived pod in the deployment's namespace (`bench.client_pod`), at the Serve service's in-cluster name. The pod runs `bench_client.py` (standard library only, as `python -I -c`) on the deployment's own head image and placement (its CPU pool, never a GPU node). It asks 2 CPU and 2 GiB, with no service account token, no ports, the hardened security context, `restartPolicy: Never`, and a deadline (the run's `max_s` + 600 s) so a killed run's pod stops by itself. It prints one JSON line per call. gpubox reads its log and computes every step with the same `summary` code, so the statistics stay in one place. The pod is deleted on every exit, Ctrl-C included, and a next run replaces a leftover. `gpubox down` lists one as a leftover.
- The plan names the pod as its one request (hashed, so the approval covers exactly that pod). The card says it runs one short-lived pod on the cluster's existing CPU nodes, billed while it runs, and deletes it at the end. The run needs create and delete on pods in the namespace, beyond the deploy's rights. Without them kubectl's Forbidden names the missing right.
- The pod is labelled `gpubox/benchmark=<id>`, not `gpubox/deployment`. Status, logs and down read that label's pods as the deployment's Ray pods, so a finished client pod would read as a failed deployment.
- The zero-copies and not-serving refusals, the warm-up rule and the SageMaker path are unchanged. `gpubox invoke` and the UI's proxy still use the port-forward.

## 2026-11-02 — EKS fills a pinned multi-GPU node with copies, as SageMaker does

- **Measured on real p4d nodes (2026-11-02):** an 8B model with `gpus = 1` on ml.p4d.24xlarge served 8 copies on SageMaker (fill the node, 2026-10-23). The same app on EKS, pinned to p4d.24xlarge by `[eks] node_selector`, served one (the worker group's `maxReplicas` and Serve's `max_replicas` were demo's 1). So the node billed 8 GPUs with 7 idle. Per GPU the engines are the same, and SageMaker served about 1.7x the tokens per second on the node. The human's 2026-10-23 ask ("fully utilize the whole node") holds on EKS too.
- **The rule (`render.filled`, `per_node`):** when `[eks] node_selector`'s `node.kubernetes.io/instance-type` pins the worker to a catalog GPU type whose GPUs hold k = GPUs // the copy's GPUs above 1, and the person set no `[scale] max` (preset demo or warm), the copy ceiling is k. That ceiling is an LLM's Serve LLM replicas, a Ray app's scaled deployments, and the worker group's `maxReplicas` (the head's step follows, `HEAD_STEPS`). `min` stays (demo still scales to zero, warm keeps 1). Serve adds the copies under load, one per worker (`max_replicas_per_node: 1` for a Ray app, as `[scale] max` past one renders). The workers fit one node because each asks its share of the node's CPU and memory (2026-10-29), and nothing renders an anti-affinity or a spread. An explicit `[scale] max` always wins. A GPU-name label or no type pin is unchanged (Karpenter picks the smallest type that fits), and so is a copy over several nodes (pipeline parallel).
- **The card:** `eks-fill` says k, that the node bills whole, and that `[scale] max` changes it. `instance-billed-whole` (SageMaker's code, no price: the node is the cluster's) names GPUs no whole copy can use (`gpus = 3` on 8: 2 idle), with or without `[scale] max`. `eks-replicas` now says how many workers fit one pinned node and counts the nodes at most from that.
- **HyperPod is unchanged:** its worker's type comes from the picked instance group, and the head group is picked for `[scale] max` before the worker is sized. So the rule doesn't follow naturally there (`render.manifests` and `llm_manifests` fill only without a HyperPod placement).
- **A redeploy changes live apps:** an EKS app pinned to a multi-GPU type with fewer `gpus` and no `[scale] max` gets `maxReplicas` k on its next deploy. That value is in `rayClusterConfig`, so KubeRay builds a second RayCluster (`eks-new-cluster`), and a ResourceQuota must hold k workers (`quota-too-small`).

- **A filled node starts with all k copies** (Serve's `initial_replicas` = k, real p4d run, 2026-11-02). With only the ceiling raised, the 64-step ran on one copy: 2022 tok/s at 25.3 ms a token. Serve adds replicas only after its upscale delay, and each new worker loads the model for minutes. The node bills whole from its first copy, so its copies serve from the deploy, as SageMaker's k copies per instance do. Load then scales them down toward `[scale] min`. A wake from zero still starts from one copy and follows load.
- **Warm keeps all k, and scale to zero lets Serve drop them** (the next p4d run, 2026-11-02). All 8 copies started. But the sweep's low steps (1 and 4 in flight, about 11 min) outlasted Serve's 600 s downscale delay, and the 64 step ran on one copy again (2029 tok/s, 25.3 ms). The warm preset (idle off) on a filled node now has `min` = k: the node bills whole while it runs, so dropping copies saves nothing. With scale to zero (demo), copies still follow load down to zero, the partly filled node SageMaker's rulings accept (risk 1). To benchmark a filled node, deploy it warm.

## 2026-11-02 — The SageMaker benchmark loads every step it names, each step reports `in_flight`, and an LLM's Ray head asks 4 CPU and 28 GiB

Found on a real held cluster. **Benchmark:** on SageMaker the step labelled 64 in flight carried about 32 (rps 8.33 x request p50 3.87 s). The step labelled 16 carried about 12. EKS carried about 62 and 16 with the same sweep. The client caused both. First, the run's botocore clients came from `invoke.sagemaker.Clients.of`, whose pool is the proxy's 48 connections (`PROXY_CALLS + PROXY_STREAMS`), under the top step's 64. Second, the run trusted the copy count (`ready`) for only 5 s (`COPIES_TTL_S`). So in a 400 s step of ~4 s calls, every round's calls read DescribeInferenceComponent again first, all at once, at control-plane rates. The benchmark now builds its clients with a pool of its largest step. It also trusts the copy count for the whole run (`Clients.of(pool_size=, copies_ttl_s=)`). The defaults do not change, so `gpubox ui`'s proxy is as it was. That is safe: the run is refused unless serving and outside a warm window's end. A no-capacity answer still drops the cache (`recount`) and ends the sweep at that call. Each step now has `in_flight`: the sum of its calls' times (answered and failed) over the step's seconds. The step prints it, and the skill relays it. A step well under its `concurrency` was limited by the client or the endpoint, not the model. The closed loop itself (each round waits for its slowest call) is unchanged.

**Head:** the 11 GiB / 2 CPU LLM head (2026-10-29, below) landed on a 16 GB node. There the first head thrashed (IO pressure 93%, GCS timeouts) until KubeRay killed it, as the pipeline-parallel head had on 16 GB (2026-10-30). An 8 CPU / 28 GiB head on the same cluster started cleanly in about 4 minutes. It used about 5% CPU under 64 streams. The human: "ray head node is so important. when we deploy, we should have good config on it. in term of cpu, memory". Every LLM head now asks at least 4 CPU and 28 GiB (`render.LLM_HEAD_CPU`, `LLM_HEAD_GIB`). That is one rule, so the separate pipeline-parallel floor is gone. Past 16 workers the head asks more, by `HEAD_STEPS`. `[eks] head_cpu` and `head_memory` still replace it, with `eks-head-small` below it. On HyperPod the head's group must hold 4.5 CPU and 28.5 GiB (with the autoscaler) in its usable 75%. That needs an instance of at least 6 vCPUs and 38 GiB (ml.m5.4xlarge, ml.r5.2xlarge). gpubox refuses a cluster with no such untainted CPU group, the m5.2xlarge (32 GiB) test frame included: `hyperpod-no-head-group`. That message now names the head's size, the instance size that holds it, and the smaller `[eks] head_cpu` / `head_memory` that lets it fit.

- **HyperPod with 32 GB CPU groups** (ml.m5.2xlarge: 24 GiB usable): the 28 GiB LLM head does not fit. gpubox refuses the plan `hyperpod-no-head-group` and gives the fix. Set `[eks] head_memory = "20Gi"`, which still leaves the node about 12 GB for the Ray LLM image's page cache. Or add a CPU group of at least 6 vCPUs and 38 GiB. The HyperPod tier's LLM test sets 20Gi on its ml.m5.2xlarge group.

- **The load is a continuous closed loop** (later on 2026-11-02, also on a held cluster). Each of the step's workers sends its next call as soon as its last one ends, as `vllm bench serve --max-concurrency` does. Rounds, where each round waited for its slowest call, let an LLM's 64 prefills land together and then decode alone. That was SageMaker's 13.7 ms a token. Kept full, plain vLLM 0.26 and 0.31 and Ray Serve LLM on the same A100 all took 26 ms a token at 64, and 14 ms at 8. A full loop is what a real service sees, so it's the one the benchmark measures.

## 2026-10-30 — `gpubox cluster tunnel` starts its SSM session again when it stops carrying calls

On the EFA hold the tunnel's listener stayed up. But every kubectl call through it ended in EOF about 15 minutes in, so every gpubox command and the frame's teardown failed. The cluster and its SSM host were fine, and the public endpoint answered. gpubox did not keep the cause (the frame's work dir went with it). Now the tunnel probes itself every 30 s with a TLS handshake through 127.0.0.1 to the API (`tunnel.answers`). That probe sends no request and no credentials, so it checks no certificate. kubectl checks the certificate on every call. When the SSM process has exited, or 3 probes in a row fail, the tunnel stops it and starts a new one on the same port, and says so (`tunnel.hold`). To check live on the next cluster run.

## 2026-10-30 — EKS S3 mode reads the staged weights; no second copy per deployment (human)

The human chose "the role may read the pinned weights prefix; drop the second copy". Before, every S3-mode deployment server-side copied its weights into its own `bundles/eks/<id>/<digest>/`. Its Pod Identity role then read that prefix alone. For the 470 GB test model that cost 11 more minutes at each first deploy, and another 470 GB stored per deployment. Now the worker's `gpubox-weights` init container copies the staged `weights/<org>--<name>/<sha>[-nocode][-files-<hash>]/` straight into `/gpubox/model/gpubox-weights`. The deployment's own prefix keeps the manifest and the deps (`gpubox-deps/`, which a second init container copies). The role's policy also grants `s3:GetObject` and the listing on `weights/<org>--<name>/<sha>*`: that one revision, whichever selection staged it. The cost: a new revision needs the admin to run the put-role-policy line again. The plan says so (`pod-identity-policy`) whenever the worker's source moves, including the first redeploy of a deployment from before this change. The weights' lease still holds the shared prefix until the last deployment that reads it goes down.

## 2026-10-30 — Weights of 100 GB or more wait for S3 mode (human: "i think we should do s3")

Superseded 2026-11-10: S3 mode is the default, so there is no fallback to stop.

In ConfigMap mode every node fetches the weights from the Hub at each start: the 470 GB TP/PP test model took about 11 minutes across 8 nodes. S3 mode stages them once. So when `ship` is unset and the plan uses ConfigMap mode as its fallback, weights of 100 GB or more stop the plan with `big-weights-need-s3`. That refusal says why S3 mode isn't there, and it gives the bootstrap command (`targets/eks/target.py` `big_weights`). `[eks] ship = "configmap"` still fetches from the Hub, on purpose. Under 100 GB, or with an unknown size, nothing changes.

## 2026-10-30 — No EFA: measured, it buys nothing for serving on p4d

The human asked how to enable EFA and whether it works with HyperPod, then "sure, do it and let me know after you test". It works on Auto Mode. A worker that asks `vpc.amazonaws.com/efa` gets a node with EFA, and there is no plugin to install. It must request no hugepages, or Auto Mode finds no node. NCCL used EFA with GPUDirect RDMA. But on the same 2 p4ds it changed nothing. TP 8 x PP 2 gave decode 73 tok/s, and TTFT on 6k-token prompts 0.72 s against 0.76 s on NCCL sockets. TP 16 stayed 5x slower. So gpubox asks for no EFA (one best setup: tested, then picked), and it still never splits TP across nodes. The `efa` branch holds the working change (EC2's EFA count in the catalog, the worker request) for a type or workload where it pays (p5, a dense model, training). HyperPod: its chart has the EFA plugin, off in gpubox's values. The answer there is the same until a HyperPod copy spans nodes. Write-up: `research/2026-10-30-multi-node-llm-layouts.md`.


- **Cause, measured (retest 2026-10-30):** raw NCCL on the same pods: a cross-node all-reduce of decode's sizes (8-512 KB) costs about 250 µs over EFA and over TCP alike. EFA is 3-8x faster only from about 4 MB up. Serving is latency-bound, so EFA does not help it (`docs/research/2026-10-30-multi-node-llm-layouts.md`).

- **An option after all (human 2026-10-30: "it is better to have option too"):** `[eks] efa = true` (off by default) makes each GPU worker ask its type's EFA devices (the catalog's EC2 MaximumEfaInterfaces: p4d 4, p5 32), requests and limits alike, no hugepages. A type without EFA stops `efa-not-on-type`. A HyperPod group stops `efa-not-on-hyperpod` (untested there). The card line says EFA bills nothing, that another cluster needs AWS's EFA device plugin, and that serving measured no gain. Changing it changes the pod template, so a new RayCluster.
## 2026-10-30 — With [eks] tracing, the app's log lines carry the trace in plain text

- **The human:** "when the trace execute why don't i see associated log with the trace", then "don't do json log. i want normal log", and keep fastapi instrumentation off and threading on.
- **Found (spike):** no log line had a trace id, and the injected SDK's root OTel `LoggingHandler` (logs exporter "none") dropped every app `logging` line. Serve writes its own access line outside any span, and its text formatter takes only standard record fields. vLLM's chat-template renders made a lone `jinja2` trace each, the LLM's only spans.
- **Now:** a Serve replica of gpubox's runtime puts one stderr handler on the root logger at INFO (`ingress.trace_logs`, on `GPUBOX_TRACE_LOGS`, which tracing_env sets): `<time> INFO [<logger>] [trace_id=<32 hex> span_id=<16 hex>] - <message>`. A filter reads the ids from the active span. The runtime writes one line in each request's span (`POST /predict 200 3.5ms`), so every trace has a log line even when the app logs nothing. `OTEL_PYTHON_LOG_AUTO_INSTRUMENTATION=false` keeps the dropping handler off. `jinja2` is off with `fastapi`.
- **Why the replica, not the logging instrumentation's `OTEL_PYTHON_LOG_CORRELATION`:** that puts the handler on every Ray process's root. The dashboard agent's `aiohttp.access` line (its own INFO level) then printed for every health probe, every 2.5 s, whatever the root level.
- **Checked live:** the app's `logging.info` line and the request line reached `/aws/containerinsights/<cluster>/application` with the request's trace id, and no probe lines.
- **The LLM path:** Ray Serve LLM 2.58 makes no request span and passes no trace headers to vLLM. So with tracing on, gpubox sets vLLM's own `otlp_traces_endpoint` to the add-on's agent (`render.LLM_TRACES`, the endpoint its operator injects). The linter refuses any other value. That gives one span per request under the deployment's service, with vLLM's `gen_ai.*` latencies and token counts (checked live on a small model). Each span is a trace of its own (no HTTP parent), and the LLM's replicas log no request lines to correlate.

## 2026-10-30 — Measured: TP inside a node, PP only to fit, then copies

The 8-p4d spike (`research/2026-10-30-multi-node-llm-layouts.md`, raw lines in `spikes/tp-pp/`) backs the split below with numbers. On the same 8 nodes over TCP: 4 copies of TP 8 x PP 2 gave 1991 tok/s at 64 clients, 2 x (TP 8 x PP 4) 1790, 1 x (TP 8 x PP 8) 1518. Tensor parallel across 2 nodes (TP 16) fell to 416 and 336, with decode 16 tok/s for one call against 74. So gpubox still picks the fewest nodes that fit and scales by copies. It never splits tensor parallel across nodes without EFA (EFA is the next test).

## 2026-10-30 — An LLM too large for one EKS node spans several by pipeline parallel

- **The human (approved design):** a model bigger than one node's GPUs (a 470 GB bf16 model on a p4d.24xlarge's 8 x 40 GB) was refused `model-too-large`. On plain EKS and Auto Mode one copy now spans several nodes of the selected type. SageMaker keeps its refusal.
- **The split:** tensor parallel inside a node (NVLink), pipeline parallel across nodes. Only activations cross the VPC network, and tensor parallel across nodes would need EFA. `tensor_parallel_size` is the node's GPU count. `pipeline_parallel_size` is the fewest nodes, 2 to `render.PP_MAX` (8), whose GPUs hold the weights and a usable KV cache by the single-node sizer (`sizing.size_vllm` over every node's GPUs: `engine_render(nodes=)`). gpubox splits this way only when one node refuses `model-too-large` or `kv-too-small`, and `gpus` is unset, `"all"` or the node's count. A model that fits one node is unchanged. Past 8 nodes the refusal stays and names how many nodes it would need. On HyperPod gpubox refuses it (`hyperpod.place` tries the groups with that refusal, so a group that holds it on one node still wins).
- **Shortcut:** sizing over tensor parallel x pipeline GPUs counts a KV head copied past the node's GPUs more than vLLM's stages do. So the KV estimate is low (conservative).
- **The worker group:** each worker asks the whole node's GPUs (one pipeline stage). `maxReplicas` is [scale] max x PP, and minReplicas stays 0. Serve's `max_replicas` still counts copies. Lint holds `pipeline_parallel_size` to 2-8 dividing `maxReplicas`. gpubox sizes the head for that many workers. Ray Serve LLM's default PACK placement group (TP x PP one-GPU bundles) spills across the worker pods with no `placement_group_config` (Ray docs, cross-node parallelism), and the v2 autoscaler adds pods for it.
- **/dev/shm:** gpubox renders none. KubeRay injects a memory emptyDir at /dev/shm on every Ray container, sized to the container's memory limit (kuberay `common/pod.go` addEmptyDir, `makeEmptyDirVolume`). NCCL uses it.
- **The card:** `eks-pipeline-parallel` says that one copy spans PP nodes (TP and PP), and that they bill together. It says a scale-out adds PP nodes at once. It says every node downloads the full weights (each its own fetch, FETCH_LIMIT unchanged). It says the cluster needs that many nodes of the type (a capacity reservation). gpubox drops `eks-one-worker` for it, and `eks-replicas` counts groups of PP workers.

## 2026-10-30 — A GPU worker's weights fetch may use 32Gi

The fetch init container's memory limit was 4Gi on GPU. A 145 GB Hub fetch (xet) was OOMKilled there, and KubeRay recreated the worker forever. The limit is now 32Gi on GPU (1Gi on CPU unchanged). Its request stays 512Mi, and init containers run before the worker's own, so this changes no scheduling.

## 2026-10-30 — The person can set the Ray head's size on EKS: `[eks] head_cpu` and `head_memory`

- **The human:** "why don't we let user to choose it? or the skill?" Two optional `[eks]` keys, Kubernetes quantities: `head_cpu` ("2", "1.5" or "1500m", from 0.5 to 64) and `head_memory` ("16Gi" or "1536Mi", from 1Gi to 512Gi). gpubox refuses anything else `bad-config`. Unset, the head is exactly the computed size (`render.head_size`: `HEAD_STEPS` by `[scale] max`, an LLM's memory at least `LLM_HEAD_GIB`). Set, each key replaces its half of the head container's request. The memory limit stays equal to the request.
- **Below the computed size the plan warns, never refuses** (`eks-head-small`): it names the computed value and why it exists. For an LLM's memory that reason is the 8 GB node that thrashes on the Ray LLM image's page cache (spike 2026-10-29). Otherwise it is the head's step for `[scale] max`.
- **Everything that reads the head's size reads the effective one:** HyperPod's head-group pick (`hyperpod.head_needs` and `pick_head` take `[eks]`), the `eks-idle`, `eks-replicas` and `eks-new-cluster` card lines and apply's unschedulable text (all from the rendered request). The head template is in the cluster hash. So a changed size builds a new RayCluster, which the plan already says (`eks-new-cluster`).
- The skill documents both keys (`references/eks.md`, **Head**).

## 2026-10-29 — A GPU worker asks CPU and memory in its share of the node's GPUs

A 4-GPU worker on an 8-GPU p4d used to ask 75% of the whole node's vCPUs and memory (72 of 96 CPUs). A second worker then never fit beside it, and Karpenter launched a second p4d while 4 GPUs sat idle. It now asks that 75% times its share of the node's GPUs (4 of 8: half). So the scheduler puts the next worker on the same node's other GPUs (human: "eks is smart enough to schedule the other on the same node"). Serve's `max_replicas_per_node: 1` counts Ray nodes, and each worker pod is one, so it does not stop that.

## 2026-10-29 — `[scale]` drives Ray Serve autoscaling on EKS; `[eks] max_replicas` is gone

- **The human chose** to reuse SageMaker's `[scale]` table on EKS, so one `gpubox.toml` works on every target. They also chose to add two keys. `[eks] max_replicas` (M4g, never released) goes: the config key, the `EksConfig` field, the docs, the skill and the tests. An `[eks] max_replicas` is now an unknown key.
- **The mapping**, onto each gpubox-scaled Serve deployment's `autoscaling_config` (`render.cfg_scaling`, and an LLM's `llm_configs`): `min` -> `min_replicas`, `max` -> `max_replicas` (and the worker group's `maxReplicas`, `max_replicas_per_node: 1` past one, the head's step in `HEAD_STEPS`), `target` -> `target_ongoing_requests` (unset: 2 for a Ray app, the sizer's for an LLM), `idle_after` -> `downscale_to_zero_delay_s` (unset: 900 s), new `scale_out_after` -> `upscale_delay_s` (unset: Ray's 30 s) and new `scale_in_after` -> `downscale_delay_s` (unset: Ray's 600 s). `initial_replicas` is `max(min, 1)`, as Serve needs it at or above `min_replicas`. gpubox now always renders both delays, so the next deploy of a live EKS app changes its serveConfigV2 (in place).
- **Presets keep their meaning:** demo 0..1 (the default, idle on), warm 1..1, auto `min`..`max`, fixed `max`..`max`. On EKS `min` and `max` are replicas, one worker node each, bounded by `config.EKS_MAX_REPLICAS` (64). SageMaker's stay instances up to `SCALE_MAX` (4). The bound is per target in `config._scale`.
- **The delays' bounds:** 1 s to 1 h (`config.DELAY_MIN_S`, `DELAY_MAX_S`), written like `idle_after` ("30s", "10m"). Under a second, Serve would act on one metrics sample. Past an hour, a burst's replicas would bill for longer than any idle tail gpubox offers.
- **Refused:** `routing` and `hold` on EKS (SageMaker-only), `scale_out_after` and `scale_in_after` on any target but EKS (SageMaker has no natural mapping), `idle_after` beside a floor of 1 or more on every target, as before. `scale-not-on-eks` is gone.
- **Idle and the head:** config still sets idle off for a floor of 1 or more, so `idle = "off"` and `gpubox idle off` mean at least one replica. `gpubox idle off` restores the deploy's `[scale] min` (at least 1), from zero too. The RayService carries it as the `gpubox/min-copies` annotation, since `idle on` writes `min_replicas: 0` over it (2026-10-30). Before that, idle off after idle on gave 1, and a min above 1 read as neither on nor off. The head leaves the serve Service exactly when every scaled deployment's `min_replicas` is 1 or more. Before, it was == 1. The render keys on idle off, which config sets from the floor, so the behaviour is the same. `gpubox idle on` sets `min_replicas` 0. `idle off` keeps the deploy's `min`, at least 1. Both set `initial_replicas` to match. The lint now accepts any `autoscaling_config` that `scaling()` renders with [scale]'s ranges and the group's `maxReplicas` (`render.scales_as_rendered`), not only the two idle shapes.
- **What a change rolls:** `min`, `target`, `idle_after` and the delays live in serveConfigV2 (and the head exclusion outside `rayClusterConfig`), so a redeploy is in place, as idle is. `max` changes the worker group's `maxReplicas` (and past 4 or 16 the head's size), which is in `rayClusterConfig`. So gpubox's cluster hash changes, and the plan says KubeRay builds a second RayCluster (`eks-new-cluster`).
- **The card:** `eks-idle` names the real `idle_after` plus the autoscaler's 300 s, and the plan's `idle_tail` is that sum. `eks-warm` names how many workers `min` keeps (not nodes: 2026-11-10, fill-the-node packs several on one). Past one replica, `eks-replicas` names `min` to `max` workers, the target, both delays, and that `max` nodes is the cost cap. `eks-one-worker` now says `[scale] max` lifts it.
- **An LLM:** `[scale] max` scales it as `[eks] max_replicas` did (one replica per GPU worker, no `max_replicas_per_node`). gpubox does not refuse it. `[scale] target` wins over the sizer's.
- **Test:** `test_auto.py`'s `scaled` echo is `[scale]` preset auto, min 1, max 2 (written, not run).

## 2026-10-29 — The GPU pools launch into the person's capacity reservations first

- **The human,** with a targeted EC2 On-Demand Capacity Reservation for p4d.24xlarge in one zone: "make it works with capacity-reservation". Auto Mode launches into a targeted reservation only when a NodeClass names it (EKS user guide, "Control deployment of workloads into Capacity Reservations with EKS Auto Mode", read 2026-10-29).
- **`gpubox cluster create --capacity-reservation cr-<id>`** (repeatable): gpubox saves it in cluster.json and keeps it on a resume (one given there replaces them). It is refused with `--no-gpu`, because it is for the GPU pools.
- **Plan (read-only, the person's own session):** DescribeCapacityReservations in the cluster's region. gpubox refuses a reservation it does not find there, one that is not `active`, not Linux/UNIX, not a g or p type, in a zone EKS can't use, or (a resume) outside the cluster's zones. The zones gpubox picks always include each reservation's zone. Its own VPC takes those zones first, then fills up to three as before. With `--vpc`, a reservation zone needs a private subnet that passes. The card names each reservation: type, zone and size, and no free count, which would change the hashed plan as nodes launch. The card says the reservation is paid whether a node uses it or not (its nodes add Auto Mode's 12%). It also gives AWS's warning: once a NodeClass names a reservation, Auto Mode no longer uses open reservations by itself for any NodeClass in the cluster. The free count is in the hashed plan, so a launch into the reservation between plan and approval asks for a new plan.
- **NodeClass:** at the pools step gpubox reads Auto Mode's built-in `default` NodeClass and applies `gpubox-gpu` with its whole spec (role, subnets, security groups, storage, network settings) plus `capacityReservationSelectorTerms` by ID. Both GPU pools then reference `gpubox-gpu`, with `karpenter.sh/capacity-type` `[reserved, on-demand]` (`gpubox-gpu`) and `[reserved, on-demand, spot]` (`gpubox-gpu-mixed`). Karpenter prefers reserved. The CPU pools never change. It goes with the cluster on delete, like the pools.
- **Without the flag** everything is as before: the default NodeClass and the same capacity types.

## 2026-10-29 — The autoscaler waits 100 s for the head at its start; no endless retries

Spike: the v2 autoscaler exited with `No node info found for head node in GCS`. At its start it looks for the head node 20 times, 2 s apart (`RAY_NUM_REDIS_GET_RETRIES`, 40 s), and the LLM head's raylet registered at about 40 s. The head pod's `restartPolicy` is `Never` under KubeRay, so that exit killed the whole head, and KubeRay rebuilt it again and again. gpubox now sets `RAY_NUM_REDIS_GET_RETRIES=50` on the autoscaler (the human's number): a bounded 100 s start wait, 2.5 times the measured start. `AUTOSCALER_MAX_NUM_FAILURES=inf` goes. The human: "seems like anti-engineering practice… Should we fail fast instead of retry forever". Under v2 nothing reads it anyway.

## 2026-10-29 — An LLM's Ray head asks 11 GiB, so it never lands on an 8 GB node

Found on a held cluster by hand (the human: spike, don't rerun blindly). The LLM head runs the ~7 GB Ray LLM image. On a c6a.xlarge (8 GB), containerd's page cache of that image filled the node. The node then evicted the head's own files as fast as it read them: 110 MB/s of re-reads (gp3's 125 MB/s cap), IO and memory pressure 90% full, GCS RPC timeouts, `The current node timed out during startup`, the head dead in 3 minutes, again and again. Redis was not the cause: GCS reached the Valkey cache in under 100 ms. The same head asked 12 GiB, and Auto Mode put it on an m5a.xlarge (16 GB): Ready in 43 s, pressure near 0, 1.6 GiB used. gpubox now asks 11 GiB for an LLM head (`render.LLM_HEAD_GIB`). That is past 8 GB on Auto Mode, and it fits with the autoscaler's 0.5 GiB inside a 16 GiB HyperPod group's usable 75%. A code app's head (the smaller Ray CPU image) keeps 4 GiB.

## 2026-10-29 — No g7 special case; the GPU test runs on p4d.24xlarge

- **The human:** "can we drop the Not In? we should not worry about that". The GPU pools are now `instance-category In [g, p]` and nothing else, as the maintainer's production are. Every g7 case is gone from the cluster code: the pool requirement, the quota filter, the card text and the deploy warning. The warning remains only for a cluster with no GPU pool.
- **The human:** "next time, use this p4d.24xlarge. i have quota for this node a lot". `make test-cluster`'s GPU rung names `p4d.24xlarge` (A100) in its `[eks] node_selector`, and its preflight needs 96 vCPUs of the P quota. g4dn.xlarge had hit EC2 `InsufficientInstanceCapacity` twice in two runs.
## 2026-10-29 — Any region the person names, unless AWS doesn't offer the service there

- **The human,** pointing at `REGIONS = ("us-east-1",)` in the cluster spec: "I think we should let the user specify whatever region, we should not make that decision base on what we test so far".
- **The region check is AWS's answer, never a gpubox list.** `aws.check_region(region, service)` (offline) refuses a name that isn't a commercial AWS region and a region where botocore's endpoint data lists no `sagemaker`, `eks` or `bedrock`. `aws.region_enabled` (EC2 DescribeRegions with the person's profile, asked in us-east-1) refuses an opt-in region the account hasn't enabled (`region-not-enabled`). A profile that may not call it skips the check. The REGIONS tuples and their "only us-east-1 and us-west-2" errors are gone. `gpubox config set aws.region` takes any region AWS lists.
- **Rates:** instances.json still ships us-east-1's and us-west-2's. gpubox reads any other region's from the AWS Price List (pricing:GetProducts, read-only, its us-east-1 endpoint) at the first plan there, with the person's own profile. It reads them for the catalog's types and for a cluster's fixed parts (EKS, NAT hours and GB, public IPv4, the Valkey cache's floor and ECPU, the SSM t3.nano). It caches them 30 days in `~/.gpubox/cache/rates/<region>.json` (`allowlist.ensure_rates`). The card names the source ("AWS Price List eu-west-1 rate"). The KubeRay operator node's $0.10/h stays an estimate. gpubox reads the rates instead of showing a "rate unknown" card, because every plan path ranks types by rate, and the read is about 20 calls and 3 seconds once a month. `gpubox recommend`, which makes no AWS call, says `rates-unknown` until a plan has read them.
- **Images:** AWS replicates its DLC images by digest. `engines.lock.json` `regions` now names every region's DLC and TEI registry accounts (AWS's DLC region availability list). A region with no TEI registry refuses a TEI plan (`image-not-in-region`). Every pinned digest was read back in the 18 regions the test account has enabled (`checked`). In any other region, plan reads it back with ECR BatchGetImage (the person's profile) before the card. gpubox does not widen the operator role for it: its inline policy is within 250 characters of IAM's limit with 11 Bedrock ARNs. The KubeRay operator (quay.io) and NVIDIA device plugin (nvcr.io) are pinned by digest and pulled the same way in every region.
- **Bootstrap 0.15.0-draft:** the runtime and training roles pull from every region's DLC (and, the runtime role, TEI) registries. No apply needs it in a region whose stack it already serves.
- **Zones EKS can't use:** the EKS guide's whole list by zone ID (use1-az3, usw1-az2, cac1-az3).
- **HyperPod and Auto Mode:** Auto Mode is in every region EKS is (AWS's EKS FAQ). `--hyperpod` is refused where AWS's Price List has no HyperPod rate (`hyperpod-not-in-region`), and a type with none there is `bad-config`.
- **Bedrock:** a geographic cross-Region profile of any geography (`us.`, `eu.`, `apac.`, `jp.`, `au.`) works as `us.` did. `global.` profiles, which route worldwide, stay out.
- **Known limit, and it is refused at plan time (audit 2026-11-17):** the operator session policy fits STS's 2,048 characters for every ordinary deploy. It does not fit every deploy with an S3 weights source. The source statement adds about 90 characters, and each SSE-KMS key ARN on its objects about 105. So a 26-character deployment ID with an S3 source and two keys measures 2,073 in us-east-1. A `--from-run` deploy in a region code over 9 characters reaches the limit at the same ID length. gpubox now measures this **before** the approval. It calls `policy_fits` for every plan, not only one with instance pools, and it measures the pools-drop fallback again. So it refuses an overflowing plan `session-policy-too-long` instead of failing inside the approved apply's session. The fix text names all three things a person can shorten: the deployment ID, the source bucket and prefix, and the number of keys. `DeployPlanner.plan` needs real AWS reads. So an AST test pins the shape of that call, and the end-to-end proof is a real deploy.
- **Testing fact, not a product limit:** the real tiers still run in us-east-1 (and us-west-2 for M2c). Nothing beyond the region check, the Price List read and the digest read-back has run in another region.
## 2026-10-29 — KubeRay's v2 autoscaler, 300 s idle timeout (as the human's own RayCluster)

`autoscalerOptions` now sets `version: v2` and `idleTimeoutSeconds: 300` (human: "set idleTimeoutSeconds to be 300 to be sure… Also use autoscalerOptions.version v2"). That matches their production RayCluster. The 60 s idle could thrash a node that a returning call needs again. 300 s is their "stop thrashing" baseline. A worker now goes after Serve's 15 quiet minutes plus 5, so 20 minutes (the plan's `eks-idle` line says it). It is in the RayService, so an existing app's next deploy builds a new RayCluster.

## 2026-10-29 — The Ray head waits 300 s for its dashboard modules

Ray's dashboard gives its module processes 30 s to start, then exits, and KubeRay can't submit the Serve app without it. A new node reading a freshly pulled image missed that (HyperPod LLM head). The head container sets `RAY_DASHBOARD_SUBPROCESS_MODULE_WAIT_READY_TIMEOUT=300`: a slow start waits, a broken one still fails within the 15-minute pods-scheduled window. It is in the pod template, so an existing app's next deploy builds a new RayCluster.

## 2026-10-29 — EKS stays on 1.35 until HyperPod supports newer versions

- **The human suggested 1.36** for its newer add-ons.
- **What the AWS docs say.** HyperPod's EKS prerequisites page and its AMI support table list Kubernetes 1.30–1.35 only. Every add-on gpubox installs already supports 1.36 (describe_addon_versions, read 2026-10-29), and EKS's default is now 1.37.
- **The human:** "may be we should wait until hyperpod works everywhere". So every gpubox cluster stays on 1.35, one version that can always take HyperPod groups.
- **Revisit** when AWS lists 1.36 for HyperPod.

## 2026-10-29 — The GPU pools take the g and p categories, as the maintainer's production setup does

- **The human:** "why do you set gpu nodepool to be g7? use g and p please".
- **What the pools require:** `eks.amazonaws.com/instance-category In [g, p]`, replacing the NVIDIA-maker label.
- **g7 was excluded, not chosen.** The pools keep `instance-family NotIn [g7]`. AWS's Auto Mode GPU NodePool guide says Auto Mode can't run g7 yet: it needs NVIDIA driver 595 or later, and Auto Mode's AMI ships 580. Without the exclusion, a pod that fits g7 best would get a node that never becomes ready.

## 2026-10-28 — The GCS cache sets both floors and caps, as the maintainer's production setup does

- **The human:** "set both minimum and maximum too", with the maintainer's production `elasticache.ts` limits as the model.
- **Asked about the cost first.** AWS reserves and bills a floor even when the cache is idle: about $0.092/h (1 GB at $0.084/GB-h plus 1,000 ECPU/s at $0.0023/M), instead of $0.0084/h. The human chose "Your values, min and max".
- **The limits:** storage 1–5000 GB and 1,000–15,000,000 ECPU/s. The plan's rate line and card show the floor.
## 2026-10-28 — The cluster VPC takes as many zones as the Elastic IP quota allows, never fewer than two

- **Why.** Each NAT gateway holds one Elastic IP. The region's quota is 5 by default and is shared by the whole account. In the test account another team's stack held 3 of 5, so the default 3 NATs could not fit.
- **The human, asked whether to raise it:** "oh, don't need to raise it. why is this the issue???"
- **What gpubox does.** For its own VPC, it takes the usable zones up to AZS (3), but no more than the region's quota has IPs left, and never fewer than two. With fewer than two left, the plan's Elastic IP quota check refuses and links the Service Quotas page to raise it.
- **Unchanged.** A plan with `--vpc` makes no NAT, so neither the zone limit nor the check applies.

## What it is
- **gpubox** is an open-source Python CLI/library plus an agent skill pack. A developer's coding agent (Claude Code, Codex, Cursor) deploys a Hugging Face model ID or the developer's own code into the developer's own AWS account. The goal is the simplicity and demo quality of HF Spaces or Inference Endpoints.
- The name `mlship` was taken. `gpubox` was the human's pick on 2026-10-10 and was free on PyPI, npm and GitHub at the time.

## v1 scope (2026-10-11)
- **Targets:** SageMaker endpoints first, always reached through IAM roles: the `gpubox` operator role for the CLI, and `gpubox-runtime` for containers. Then KubeRay on the user's existing EKS cluster, in a namespace and kube context the user specifies. gpubox never creates clusters, and the EC2-box target was dropped.
- **Hosted LLM APIs** (Together, Fireworks, Groq, Bedrock) sit behind the same playground and API, through the OpenAI SDK. gpubox uses LiteLLM, pinned, only where a provider needs it. Media and speech providers come after v1.
- **Input:** a model ID becomes a generated, editable app, or the user brings their own code. Deploys must be fast (content-addressed code bundles, no image rebuilds).
- **Demo:** a task playground plus an API, with OpenAI-compatible routes for LLMs. v1 is private-only, reached through the local UI and proxy, with no public URL modes.
  - **Superseded in part (human, 2026-10-12):** "remember the idea is to host any model, and the UI is to allow us to build a simple script to invoke them. Invocation can be done with sagemaker or boto or bedrock itself, so don't build anything that is too specific. For testing, it is ok". So the UI is one generic page for any deployment, not per-task playgrounds:
    - a request editor (body, content type, CustomAttributes) sent through the SigV4 proxy.
    - the raw response.
    - a script panel that generates boto3, AWS CLI and SageMaker SDK invoke code, with Bedrock as an extension point.

    Model-specific views are fine only as test fixtures.
- **Deployment spec like HF Spaces, Inference Endpoints and SageMaker** (human, 2026-10-12): "It would be really similar to huggingface spaces, inference endpoint, sagemaker, etc. the idea is to make it simple, allow user to specify container, dependencies etc".
  - Users declare the container (an AWS DLC engine or their own image), the dependencies and the rest in `gpubox.toml`.
  - A design study started 2026-10-12 (`research/2026-10-12-deployment-spec.md`). It feeds M1b's own-code block.
- **Lifecycle:**
  - Plan, then consent, then deploy, with NDJSON phase events and a local dashboard (`gpubox ui`).
  - Scale to zero by default, with `gpubox start` to warm it before a demo.
  - Teardown with a verify sweep and a cost receipt.
- **Stack:** a Python library and CLI. The frontend (playground and dashboard) is a JS app (React, Vite, TypeScript) bundled into the wheel, not Gradio.
  - Confirmed (human, 2026-10-21, asked whether static pages would do): "Keep React + Vite + TypeScript as decided; build the dashboard as that app". Engine bumps the same day (human): "Bump both Ray images and run the two Ray GPU tests", and "plan the vLLM v2.7 bump and run its GPU test".
- **Safety:** a gated command never prompts: it files a pending plan and exits `needs-approval`, and a person approves it with `gpubox approve` in their own terminal or in `gpubox ui`. Agents use the same operator role, with no second factor. Consent is a check a cooperating agent respects, not a lock (P6 salvage, 2026-10-15, below).
- **Bootstrap (2026-10-11):** one CloudFormation stack, `gpubox`, holding the bucket and two roles.
  - **`gpubox` (operator):** humans and agents use it through the CLI, behind consent, to deploy, update, observe, invoke and scale. Its writes are scoped to `gpubox-*` names and the bucket.
  - **`gpubox-runtime`:** containers run as it. It has S3 read, image pulls, logs and metrics only, so container code can't change AWS resources.
  - There are no separate observe, invoke or stager roles.
  - M4 decides EKS identity.
- **EKS guard:** if the namespace lacks a private-only ResourceQuota, warn and proceed. `gpubox doctor` prints the quota YAML for an admin.
- **Alpha:** first run a real spike of the Ray Serve SageMaker DLC on an inference component, with GLiNER2 on CPU. If it passes, the alpha includes the Ray templates (GLiNER2, NER, diffusion, own code). If not, the alpha ships vLLM and TEI first.
  - **Result (2026-10-11): it passed** on ml.c6i.xlarge (M0 (a), [results](spikes/2026-10-11-m0-results.md)). The M1a hero is GLiNER2 on Ray CPU. The GPU rows passed too: SD 1.5 on Ray CUDA (M0 (e)) and vLLM Qwen3-0.6B (M0 (c)).
  - **Superseded in part (human, 2026-10-13):** there are no per-model templates. Every model gets the generic app; GLiNER2 is a test fixture (see "No model-specific code in the product").
- **Ray on SageMaker (human, 2026-10-11):** the Ray image is a single-node app server. Each inference component copy is its own one-node Ray, and horizontal scale is more copies plus a higher `MaxInstanceCount`. M0 (i) passed with 2 instances x 2 copies. Multi-node Ray, sharded models and Ray's autoscaler are EKS only.
- **SageMaker images and mode (hosting research, 2026-10-11):** AWS Deep Learning Containers only, digest-pinned, run as one real-time inference component per app, scaled to zero. vLLM serves LLMs, TEI the encoders that pass its guard, and the Ray Serve DLC everything else. HF vLLM stays the v1 LLM default. AWS AL2023 `vllm:server-sagemaker-cuda-v2.6` is the planned successor for patch posture, gated on its IC spike. Access stays SigV4 through the local proxy. Cut: TGI, TorchServe, the HF PyTorch Inference toolkit, Triton, multi-model endpoints, HyperPod inference, SGLang, Neuron and ModelBuilder.
- **Out of v1:** EC2 boxes, batch jobs, a hot-reload dev mode, public URLs, and Bedrock Custom Model Import (that's v1.1).

## Decided from the hosting research (human, 2026-10-11)
- **Run the AL2023 vLLM IC spike now** (research spike 1, about $1 to $2 of GPU time in <test-account>). If it passes, the LLM template moves from HF vLLM to AWS's patched `vllm:server-sagemaker-cuda-v2.6`.
  - **Result (2026-10-11): passed** (M0 (j)): IC 381 s, an honest `/ping`, chat and completions with no `route=`, streaming on an IC, and a GPU wake from 0 instances of 14.7 min. **The LLM template now uses AL2023 vLLM v2.6**, with HF vLLM as the fallback.
- **Vendor Ray dependencies in v1** (research change 16), in M1b. The Processing stager runs `pip install --target` into a `code/` layer with the same Ray image, and a vendored bundle ships no `code/requirements.txt`. So nothing runs pip on wake, and network isolation becomes possible.
- **Execute M1a Part B subagent-driven:** a fresh implementer and reviewer per task, then a whole-branch review.

## No model-specific code in the product (human, 2026-10-13)
- **The instruction:** "seems like we favor gliner2. It is just a model, so we shouldn't have any thing special. the idea is gpubox should be generic enough and allow us to deploy any model in production grade". It restates 2026-10-12's "host any model ... don't build anything that is too specific. For testing, it is ok" and "Model-specific views are fine only as test fixtures".
- **The rule:** nothing under `src/gpubox/`, `skills/` or the product docs branches on, names, or ships code for a particular model or model library. `tests/unit/test_no_model_specific_code.py` enforces it for `src/gpubox/` and `skills/`, with an explicit, commented allowlist.
  - `gpubox init <model-id>` writes the same generic Ray Serve app for every model (the `--blank` skeleton, with `model` set), generic `[invoke]` defaults and an example request. The coding agent writes `load` and `predict` in `app/deployment.py` and the packages in `app/code/requirements.txt`.
  - Detection records the Hub's task kind (`pipeline_tag`) as `task` in `gpubox.toml`, as a hint. It sizes the hardware and never selects code. gpubox refuses a model only for what no code can fix: a gated or private repo, no weights gpubox can stage, or weights too large for every allowed instance type.
  - Engines follow the instance family (Ray CPU or Ray CUDA). TEI and vLLM presets, keyed on generic task metadata as Hugging Face Inference Endpoints does, stay gated ("after 8 interviews"). **Superseded the same day. See below.**
  - GLiNER2 stays only as a test fixture (`tests/fixtures/apps/gliner2`): the app the real-AWS hero tests deploy as the user's own code.
- **Next, after a design study (human, 2026-10-13):** "ideally, depending on the model type, we can expose the corresponding endpoint". Task-keyed endpoints (an OpenAI-compatible chat API for text-generation, an embeddings API, an entities API for token-classification) are keyed on the generic task kind, never on one model. Not built yet. The skeleton's `route=` handlers are the hook.

## Guide the agent, don't fix the model's code (human, 2026-10-15)
- **The instruction:** "i do feel agent can write a faster code for the model than what you have. it is better to guide the model instead of provide boilerplate. we can have default script and template to optimize, but we shouldn't need to be rigid on model". It came after the Ray default apps (te Task 15) needed three review rounds.
- **Read as (worker's ruling, the human may correct it):**
  - The Ray task apps `init` writes stay, but as **a working starting point the coding agent is expected to rewrite for the model** (direct model calls, batching, precision, attention kernels, warm-up), not as the product's answer. The README `init` writes and the skill say so.
  - **What stays fixed is the safety rail, not the model code:** the contract runtime (`app/gpubox_serve/`: routes, limits, schema checks, media refusals, one model thread, honest loading) and its helpers (the head check, the per-call deadline). The agent's code runs inside it, and the skill tells the agent to keep it.
  - **The skill carries the guidance:** a short "write and speed up the app" section in `SKILL.md` plus generic playbooks per task family in `skills/gpubox-deploy/references/` (what to try, how to measure, what not to break), written with the ml-review wiki. They name no model and no model library (the guard scans `skills/`).
  - **No more per-task code in gpubox:** a model the defaults refuse, or a task outside the catalog, is the agent's to write (`task = "custom"` or editing `app/deployment.py`). Real-AWS tests of the Ray defaults cover representatives, not every task.
- **Plan:** te Task 18 (the skill) gains this; see the ruling in the te ledger.

## Production grade everywhere (human, 2026-10-13)
- **The instruction:** "fix the issues. also i want everything is production grade." It answers the open question in [`research/2026-10-13-task-endpoints.md`](research/2026-10-13-task-endpoints.md) 7.3.
- **Read as (worker's ruling, the human may correct it):**
  - **The 8-interview gate on the TEI and vLLM presets is lifted, for both.** Every task type gets its production engine, chosen by task (and the user's performance `goal`), never by model:
    - vLLM, AWS's AL2023 vLLM image on SageMaker (M0 (j) passed), for chat, completions, vision chat, LLM embedders and LLM rerankers, with real token streaming.
    - TEI for encoder embeddings, rerank and sequence classification, on its own TEI-native contract.
    - the Ray contract runtime for the other tasks and for the user's own code.
  - **No path that isn't production grade ships as a default.** `init` of an LLM task chooses vLLM. The generic Ray app is for unknown tasks and own code. An own-code LLM app on Ray gets the `generic-app-on-gpu` warning at plan and consent.
  - This reverses the M1a final review item 11 refusal ("gpubox doesn't serve LLMs yet") and Part B's skipped Task 15.
- **Plan:** `plans/2026-10-13-task-endpoints-production.md` (written after this decision), executed after the generic-models change lands.

## ml.p4d.24xlarge for the LLM and embedding tests, named only (human, 2026-10-15)
- **The instruction:** "on that account, use this instance type p4d.24xlarge" and "i meant the embedding model or llm, in case you are doing testing. for smaller model, it is up to you".
- **Built:** ml.p4d.24xlarge (8 x A100 40 GB, $25.2513/h, billed whole) is in `instances.json` as `named_only`. Plan never picks it on its own: `instance_type` or `--instance-type` must name it. The stack template's `AllowedInstanceTypes` default stays ml.c6i.xlarge and ml.g6.xlarge, so an admin adds it first. The LLM and embedding T2s run on it in the GPU test account (`GPUBOX_AWS_LLM_INSTANCE`), at most two at once (one at a time under `gpu.lock` in practice). Smaller models keep ml.g6.xlarge and ml.c6i.xlarge. It answers no D below: D4 is about ml.g6.2xlarge for users.
- **Measured (2026-10-16):** the vLLM and TEI GPU T2s passed on it; four endpoints, 106 min, $44.53 (`docs/verification.md`).

## Decided from the market-fit review (human, 2026-10-12)
From [`research/2026-10-12-gpubox-market-fit.md`](research/2026-10-12-gpubox-market-fit.md):
- **No outreach until the employer rules are checked.** The human checks outside activity, conflict of interest, IP and whether the test accounts are employer-provided. Until then: desk research and building only. No interviews, design-partner sessions or paid concierge.
- **Backends stay flexible** (human: "i think sagemaker makes sense for most model task. llm for bedrock is fine as well but bedrock doesn't have all models. i think it is better to be flexible and allow using huggingfaces or deploy the model with eks").
  - SageMaker stays the default for most model tasks, not only a narrow wedge.
  - LLMs: Bedrock where the model is available there. Otherwise the user can choose Hugging Face or a deploy on their own EKS.
  - This replaces the market note's "route LLMs away" proposal (P7) with a user choice of backend. No primary ICP was picked; the note's ICPs stay opinion.
- **Three build gates** (human: "Apply all three gates"):
  - Part B Task 15 (the AL2023 vLLM template) is skipped for now.
  - M1b template breadth waits for 8 interviews (which wait for the employer check). M1b is reordered around own code first: `init --blank`, vendored deps, Ray CUDA on GPU. Then `idle on|off` and `doctor`, then network isolation as a tested option.
  - EKS gets real tests later (human, 2026-10-16: "if M1 is sagemaker only then it is ok, but remember we should test with eks later too"). M1 stays SageMaker only. When M4 builds the EKS backend, its tests run on the real EKS test cluster, in its test namespace only. They measure what a Ray cluster adds over SageMaker's one copy per inference component: replicas packed on a GPU, and one router and autoscaler. Ray Serve batches per replica, so cross-pod batching is not the expected gain.
  - M4 (EKS) waits for two design-partner asks. EKS stays a planned backend. The gate sets when it's built. Because interviews wait for the employer check, this defers EKS for now.
- **Consent becomes a real boundary without MFA (P6)** (superseded 2026-10-15: see "Decided in the P6 salvage" below) (human: "Yes, design P6 now (after Part B's current tasks)"). The agent's profile can plan, observe and invoke only. Only the human's terminal or the `gpubox ui` process assumes the operator role. This revisits the 2026-10-11 "one operator role" decision. The design starts after Part B's current tasks (10–13 and 16). Adopted 2026-10-12. See below.
- **Fine-tuning is wanted** (human: "since i want to finetune model too, there may need sth like unsloth, bedrock or sagemaker fine-tuning etc"). Research on the options (Unsloth and other trainers on SageMaker training jobs or EKS, Bedrock model customization, SageMaker fine-tuning) started 2026-10-12. It isn't scheduled until the human reviews a design.

## Decided from the fine-tuning review (human, 2026-10-12)
From [`research/2026-10-12-finetuning-options.md`](research/2026-10-12-finetuning-options.md):
- **Accept the design and build M1c after M1b's own-code work and P6** (human: "Accept the design; build M1c after M1b's own-code work and P6"). M1c is one `gpubox train` verb on SageMaker training jobs:
  - AWS training containers and vendored trainer deps.
  - network isolation and IAM-capped runtime and instance type.
  - the first template is GLiNER2 LoRA on the user's own entity types (CPU spot), deployed into the hero behind the ML-review deploy gate.
- **Tuned LLMs: both serving paths, user picks** (human: "Both, user picks"). When LLM fine-tuning is built, Task 15's vLLM on a SageMaker IC is un-skipped, and Bedrock Custom Model Import comes forward from v1.1. The user picks per run. Until then LLM fine-tuning is route-only.
- **Run spikes S0–S3 now** in <test-account> (human: "Run S0-S3 now; I'll file quota increases if needed"). The human files any training-quota increases S0 shows are needed.
- The other 16 questions in the doc keep its proposed defaults until the human says otherwise.

## Decided from the deployment-spec review (human, 2026-10-12)
From [`research/2026-10-12-deployment-spec.md`](research/2026-10-12-deployment-spec.md):
- **Adopt `gpubox.toml` v2, the three start modes and local vendoring** (human: "Adopt v2, the three start modes and local vendoring"). The modes are `init <model-id>`, `init --blank` and `init --image <ecr-uri>`. gpubox vendors the dependencies on the user's machine at `plan`, which replaces the Processing-job stager from the 2026-10-11 decision. `template` becomes provenance only. v1 files still load.
- **Own images in M1b, after network isolation** (human: "Own images in M1b after network isolation; allow other AWS DLCs as unsupported; keep the allowlist until someone asks").
  - Same-account `gpubox/*` ECR repos; the image must meet SageMaker's container contract.
  - `image` may also point at AWS DLCs outside `engines.lock.json`, marked unsupported.
  - The 3-type instance allowlist stays until a user asks for more.
  - Superseded for the published tool on 2026-10-22 ("Any instance type when published" below).
  - 2026-10-21: ml.c7i.xlarge removed: SageMaker refuses it for inference-component endpoints (CreateEndpointConfig ValidationException, T2 test_t2_endpoint_replace)
- **Secrets and isolation** (human: "Agree: no secrets in v2; isolated by default for own images now, for all after the spike"). No secrets inside containers in v2, and `[env]` is plain. `network = "isolated"` is the default for own-image deployments now, and for every deployment once spike B passes.
- **Run spikes A–D now** (human: "Run spikes A-D now"), about $0.30 including one ECR repo created and deleted.
- **Best performance, with the user choosing the scale** (human: "i want the best performance at much as possible, or the user can choose. so when we deploy on sagemaker for example, we can ask the user to choose the scale and also give them recommendation too. remember to research how to run optimal in sagemaker or any platform").
  - gpubox applies performance defaults per engine.
  - `plan` offers scale presets with a recommendation and its reasons.
  - Consent shows the cost at min and max scale.
  - Research started 2026-10-12 (`research/2026-10-12-performance-and-scaling.md`), with an `/ml-review` pass. It also studies AWS's `aws-ai-ml` skill (human: "you can learn from aws-ai-ml"), in `research/2026-10-12-aws-ai-ml-lessons.md`.

## Decided from the performance and scaling review (human, 2026-10-12)
From [`research/2026-10-12-performance-and-scaling.md`](research/2026-10-12-performance-and-scaling.md). The human accepted the design and all its recommended answers ("Accept the design and all its recommended answers; record them in product-decisions"):
- **Presets and goals:** `[scale]` presets are `demo` (scale to zero, the default), `warm`, `auto` and `fixed`. A `goal` of `balanced` (the default), `latency`, `throughput` or `cost` picks the instance and engine profile and sets the scaling target.
- **The recommendation:** `plan` ranks 3–4 rows in code, with no billed AWS calls. Every number is labelled measured, AWS-published, estimate or unknown. Consent shows the pick. It changes no request, so it stays out of the plan hash (M1b final review plan.3: a quota read that moves never refuses an approval).
- **Scale beyond one copy:** `auto` and `fixed` with max > 1 move into M1b, right after `demo`/`warm`, if PS8 passes (question 2).
- **Explicit wake** in `gpubox ui` and the proxy (set copies to 1 on a no-capacity answer, when consent said auto-wake) lands with or after P6, which may change wake defaults (question 3).
- **Quality-changing knobs are opt-in only** (quantization, speculative decoding, bf16):
  - They sit behind the eval gate, which needs at least 100 representative examples, a baseline noise floor and a metric per output type. `--accept-quality-risk` is the only bypass (question 4, 12.3 Q2).
  - `latency` may use speculative decoding after the lighter equivalence and speed check, with PS6's thresholds.
- **Off-list instance types:** plan may show them as "recommended, not enabled", with the $/h, the reason and the quota code. It never deploys them, and adding a type stays the human's call. PS5 and PS7 may test g6.4xlarge and c7i.2xlarge (question 5). Check first that a type takes inference components: SageMaker refused ml.c7i.xlarge for them (2026-10-21), so c7i.2xlarge may be refused too.
- **One instance type per consent** for now. Instance pools wait for question 7 and PS13 (proposed default: not yet).
- **PS10 (AWS's benchmark job)** waits: it needs a new role and its charge is unknown (question 8, proposed default: not yet).
- **The GLiNER2 hero's performance fixes** (threads, async offload, batching) land in M1b's own-code block after PS3 and PS4. The `threshold` correctness fix landed in Part B's final pass (question 9).
- **Reasoning LLMs** keep a max length of 8,192 with a consent warning, rather than the full context (12.3 Q1).
- **Bench defaults** add an open-loop (Poisson) step and nonce-salted prompts, so "measured" means production-like (12.3 Q3).
- **Bursty use** gets `auto` with `min` sized to the burst, with its idle cost shown (12.3 Q4).
- **Run spikes PS1–PS4 and PS8–PS9 now** (human: "Run PS1-PS4 and PS8-PS9 now"), about $4.25 in <test-account>, including GPU time.

## Decided from the deployment-spec spikes (human, 2026-10-12)
- **Keep one runtime role in M1b** (human: "Keep one runtime role in M1b and document the residual; revisit before own images run code I didn't write"). Isolated containers still receive `gpubox-runtime` credentials, which can read every app's artifacts, but they have no route out ([deployment spec](research/2026-10-12-deployment-spec.md) 9.1).
  - The docs say "no egress", never "no credentials".
  - Per-app runtime roles are revisited before own images run code the user didn't write.

## Decided in the P6 salvage (human, 2026-10-15)
From [`plans/2026-10-15-p6-salvage.md`](plans/2026-10-15-p6-salvage.md). The human: "i don't want to have gpubox agent setup etc", "We should not do anything funny with gpubox cli", "we also don't need MFA. you can remove it too", and "ideally, we will have npx skills add our repo -- skill".
- **Dropped:** the agent box (`gpubox agent`, its sandbox, launcher and setup), the human-side broker, the `gpubox-agent` role and MFA. Two roles stay, as on main: the operator role `gpubox` and `gpubox-runtime`. Without a second factor a second role protects nothing, because the same source credentials can assume both (R9). The stack becomes 0.9-draft, with the instance-type cap.
- **Consent is a check your coding agent agrees to respect, not a lock.** The agent runs as you, with your AWS credentials. So it can approve its own plan, call AWS directly with the rights gpubox has, or change gpubox's own install. gpubox adds no self-checks against that. What a same-user process may read, write or reach is the job of the agent's own sandbox (Claude Code's, Codex's), which gpubox neither launches nor configures. The card header, `gpubox approve`, `doctor`, the README and the skill each say so.
- **The agent runs the plain CLI with the `gpubox-deploy` skill,** installed with `npx skills add <path-to-clone> --skill gpubox-deploy` (a local clone until publish). Nothing in the CLI installs or configures an agent: main's `gpubox skills install` stub goes.
- **Gated commands never prompt** (R10): each files a pending plan and exits `needs-approval`. The person approves with `gpubox approve` in their own terminal or in `gpubox ui`. Each one renders the plan again itself, and trusts the record the agent wrote for its identity only. `gpubox doctor` checks the setup (config, region, credentials, stack, role, UI port).
- **Wake (Q4, moved):** the skill asks "Will others call this?" in chat before a deployment's first plan and sets `wake` in `gpubox.toml` (yes: `wake = "traffic"`, `warm = "none"`). The card shows the chosen wake and the most it can cost. The 2026-10-12 card switch is dropped with the page's re-render (R3).

## Decided from the P6 consent review (human, 2026-10-12)
Superseded on 2026-10-15 by the P6 salvage, above: the box, the broker, the agent role, MFA and the 8.2 claim (the last bullet below: gpubox makes no boundary claim) are dropped. The warm window, the wake default, the consent page's detail and the per-apply session policy stay. From [`research/2026-10-12-p6-consent-design.md`](research/2026-10-12-p6-consent-design.md). The human: "Adopt (a) with all the recommended answers; record it and plan P6 after Part B merges".
- **Mechanism (Q1):** (a) an agent box, a `gpubox-agent` role and a human-side broker. You start the agent as `gpubox agent -- claude`. The box only holds the `gpubox-agent` role (plan, observe, invoke). The broker is the same process as `gpubox ui`. It renders every plan itself and alone takes the operator role, for the plan you approved. The operator role explicitly denies the agent role. No MFA and no hardware.
- **Default box (Q2):** a pinned srt on Linux and macOS. On macOS it's conditional on spikes S2 and S3, with a devcontainer fallback. Box reads are deny-all, with carve-outs.
- **Agents run without a box (Q3):** they keep working, with "boundary off" shown on the consent page, in `needs-approval` and in `doctor`.
- **Wake (Q4):** `wake = "start"` plus a warm window, after S4 and S5. The first deploy's consent card asks "Will others call this?"; yes switches that deployment to traffic wake and shows the most it can cost.
- **Warm window (Q5):** 4 h by default, settable from 15 min to 24 h.
- **The consent page (Q6)** shows names, model, revision, image, env, raw requests and the bundle diff (relaxing spec section 6).
- **The agent keeps account-wide `DescribeEndpoint` and `DescribeEndpointConfig`** for the quota count (Q7).
- **The agent's own Bedrock access (Q8)** is an optional stack parameter (`AgentModelArns`), off by default.
- **CI (Q9):** P6 covers plan, observe and invoke only. CI applies come later.
- **Hardware-key add-on (Q10):** later, if a user asks.
- **What the box sees of your agent setup (Q11):** global CLAUDE.md, rules and skills are mounted read-only through a one-time import in `gpubox agent setup`. MCP tokens, plugins and hooks stay out.
- **Test prerequisites (Q12):** yes. The human installs the Linux packages on the devbox (human: "I'll install the packages on the devbox; run the Linux P6 spikes when they're there"). The macOS spikes need a Mac, and S9 needs Docker and VS Code.
- **macOS terminal approval (Q13):** browser only until S2 passes.
- **No `stop` without a click (Q14):** every change needs approval, and the warm window ends spend on its own.
- **Egress (Q15):** open public egress in the box, with every local and sign-in deny kept; the allowlist is opt-in.
- **The claim gpubox may make once P6 ships** is section 8.2's wording, word for word. It holds only after spikes S4 and S5 pass.

## Decided for `gpubox ui`'s address (human, 2026-10-13)
- **The human:** "i test the gpubox ui, can you support localhost and 127.0.0.1 or just allow it to bind to 0.0.0.0 if user wants".
- **Loopback by default.** `gpubox ui` listens on both loopbacks, 127.0.0.1 and ::1, on one port. So `http://localhost:<port>` connects whichever one `localhost` resolves to. A machine with no IPv6 loopback gets 127.0.0.1 alone. It prints a 127.0.0.1 link and a localhost link, each with the one-time token. It answers only the Hosts `127.0.0.1`, `localhost` and `[::1]` with its port.
- **`--host` is an explicit opt-in, with a warning.** `--host 0.0.0.0`, `::` or an interface IP binds there only after a loud warning on stderr. The warning says three things: the UI and its SigV4 proxy act with your AWS credentials, anyone who reaches the port and gets the token link can approve plans and invoke your endpoints, and the traffic is plain HTTP. Its Host allowlist grows to this machine's names and addresses (plus `--allow-host <name>`), never to any Host, so DNS rebinding stays closed. A name counts as this machine's only where every address it resolves to is one of its own. gpubox ui's own browser opens a loopback or the bound address, never a name (review, 2026-10-13: a resolver could point the FQDN at another machine, and the auto-opened link carries the token). The token, cookie, CSRF and Sec-Fetch checks do not relax.
- **SSH `-L` is the recommended way in from another machine:** `gpubox ui` stays on loopback and the laptop runs `ssh -L <port>:127.0.0.1:<port> <host>`. The warning says so.
- Details: interfaces doc section 1 (`gpubox ui`).

## A node's own health condition is context, never a gate (measured, 2026-11-17)

- **Measured, on a gpubox-made Auto Mode cluster:** every p4d reports `NetworkingReady=False` with reason `InterfaceNotUp` (`Interface Name: "eth1" ... is not up`), on a different MAC each launch. So it is every p4d the cluster makes, and not unlucky hardware. On those same nodes NCCL logged `Using network Libfabric` 208 times with `via NET/Libfabric/1/GDRDMA` and **no** `Socket` line, and a cross-node job ran. An **EFA-only interface takes no IP address by design** (EKS's EFA page), so the EKS node monitoring agent reports it as down while RDMA works over it.
- **So gpubox refuses nothing on a node condition.** gpubox had a deploy gate on exactly this (`node-not-ready`), written and removed the same day. It would have refused every multi-node GPU deploy on a gpubox-made cluster. Blocking work that works is worse than the failure it was meant to catch. A unit test pins that the gate does not return.
- **gpubox still reads it and still reports it**, because no pod status can show it, and it was genuinely useful alongside a real failure. The cause says `its node says NetworkingReady is False (InterfaceNotUp)`. The fix says that may be a red herring. The fix also names the signal that does separate a dead fabric from a working one: NCCL's own `Using network` line, `Libfabric` against `Socket`.
- **Still unknown:** why the first rank died in the incident that started this. The shape is known (one rank's SGLang exited, the survivors could not re-form the group, it crash-looped); the first cause is not, and `InterfaceNotUp` is not it.

## The Host check compares the name, not the port (human, 2026-11-17)

- **Found by a person, on their own machine:** `gpubox ui --allow-host <name>` still answered 403 `bad-host` in an agent's browser panel. The panel reaches a remote dev desk through a forward it allocates itself, so the browser sent `Host: 127.0.0.1:54840`. gpubox's own port is 8000, and the check compared `name:port`. An echo server on the forwarded port measured it. The name was already allowed and only the port differed, and **it is a new ephemeral port every launch**, so no `--allow-host` value could ever match it. VS Code's port forwarding and `ssh -L` with a mismatched local port fail the same way.
- **The check now compares the name only** (`web.host_part`, used by the page check, the Origin check and `/r/`'s). It defends against DNS rebinding, and that turns on the **name**. A hostile page's resolver can point its own name at 127.0.0.1, but it cannot make a browser send a name this launch never printed. The token, the session cookie, the CSRF header and the Sec-Fetch-Site rules are untouched, and an Origin must still be `http://` plus an allowed name.
- **The cost, stated and accepted:** a name allowed with `--allow-host` is now answered on any port that reaches the server, not only gpubox's own. I offered a narrower variant: drop the port only for loopback literals (`127.0.0.1`, `[::1]`), which covers this case without widening named hosts. The human chose the simple name-only rule for every bind. It is the wider of the two by exactly that much.
- **`allowed_hosts` in `gpubox ui --json` is now names without ports**, which is what the allowlist actually holds. `links` still carries the full URLs with gpubox's own port, so nothing an agent opens changed. `--allow-host` still refuses a value with a port, since the port is never read.
- **The same forward then broke every POST, with `403 csrf`** (found by the human tapping approve, right after the Host fix let the page load). The cookie names carry gpubox's port on purpose: browsers don't keep cookies apart by port, so two launches on one host would overwrite each other's session (audit ui.1). But `consent.html` and `playground.html` built the name from the browser's `location.port`, which behind a forward is the forward's. The page looked for `gpubox_csrf_54840` while the server had set `gpubox_csrf_8000`, found nothing, and sent an empty token. The server now fills its own port into the page (`web.page`, beside the CSP nonce), because the page cannot know it. The cookie itself always arrived: a cookie is scoped to the host, not the port. The CSRF rule is unchanged. The page just names the right cookie now.

## AWS Inference Recommender as an opt-in benchmark (human, 2026-10-16)
- **Asked:** "i really like inference recommender functionality. we also have that right?" gpubox had only its own in-code recommender (M1b Task 19). AWS's job (PS10) had waited since 2026-10-12: it needs a new role, and its charge was unknown.
- **Decided** (human: "Spike it, then add opt-in"):
  - First, a spike in the test account (about $1-5) checks three things: whether `CreateInferenceRecommendationsJob` works with gpubox's isolated inference-component endpoints and its own containers, what it bills, and what role it needs.
  - If it works, `gpubox recommend --benchmark` follows after M1b. It runs only when asked, its cost is shown at consent, and it never runs by default.
  - The free in-code recommender stays the default.
- **Order:** the spike runs after M1b Task 9's GPU spike, never alongside another spike, within the shared account's instance cap.
- **Spike L result** (main, `docs/spikes/2026-10-16-benchmark-spike-results.md`): IR is a no-go. Its own check refuses gpubox's TEI CPU image on ml.c6i.xlarge, both on gpubox's Model and on a live IC endpoint. `CreateAIBenchmarkJob` is unproven: its runner asked for an instance type outside the spike's cap.
- **Worker's ruling** (the human may reverse it): `gpubox recommend --benchmark` (after M1b) runs gpubox's own client-side load against the user's own deployment, with the method the T2s use for `REF_IPS`. That gives measured rows labelled as such, billed only for the deployment's time and shown at consent. CreateAIBenchmarkJob gets a follow-up spike only if the human wants an AWS-run benchmark.
- **Built (2026-10-19, [`plans/2026-10-19-recommend-benchmark.md`](plans/2026-10-19-recommend-benchmark.md)):**
  `gpubox recommend --benchmark` measures the deployment as deployed. It uses the T2s' closed-loop method
  (`bench.load`, which `tests/harness/engines_local` now runs) and the perf prototype's statistics
  (`tests/spike/perf/load.py`). The run makes up to 20 warm-up calls, then 1, 2, 4 and 8 calls in flight. Each step
  runs 15 s or 300 calls inside one 60 s deadline, at most 435 s of load, and it ends at the first failed call.
  A step's p50 needs 100 answered
  calls and its p95 200, else null. The rows stay estimates. To compare types, the agent redeploys and benchmarks
  again.
  - Consent-gated (controller's ruling, 2026-10-19): `--benchmark` checks that the deployment is serving with its
    warm window and idle tail's release clear of the run (`not-serving` otherwise, each with its own fix). It then
    files a `benchmark` plan (exit 3). Its card shows
    what it can cost (`usd_up_to`, an estimate: the rate x the run plus the idle tail its calls restart, plus each
    copy an `auto` deployment may add, and on a multi-GPU instance each instance, since one bills whole). The card
    also shows the caps and what it runs on, and the plan hash binds them. `gpubox approve`
    or `gpubox ui` runs it, checks serving again, and never wakes a copy (wake "start" on every call). The run
    goes to `deployments/<id>/benchmark.json`. Plain `recommend`'s `benchmark` block shows the bound and the last
    run, labelled `measured` (closed loop, the deploy's smoke request every call, client-side latency), until another
    type, engine or copies is deployed.
  - Measured numbers in a top-level block (R9, 2026-10-19): the worker's ruling above said "measured rows". But the
    numbers go in the document's top-level `benchmark` block, not in the deployed type's row. Rows carry no
    throughput or latency, and vLLM and own-image deployments have no rows.
  - Closed loop only (controller's ruling, 2026-10-19): the worker's ruling above names the T2s' closed-loop method,
    so the perf design's open-loop step and nonce-salted prompts (12.3 Q3) aren't built.
  - Short steps (controller's ruling, 2026-10-19): a step stops at 15 s or 300 calls, so a slow endpoint's
    percentiles are null. A bounded cost wins over a fuller step.
  - EKS and LLMs (2026-11-01, [`plans/2026-11-01-llm-benchmark-across-targets.md`](plans/2026-11-01-llm-benchmark-across-targets.md)
    Tasks 1-3): gpubox benchmarks an EKS deployment (a gpubox-made cluster's too) over HTTP through one port-forward,
    as `gpubox invoke` reaches it. Its card says it changes no Kubernetes object or AWS resource, and that it bills
    only the
    deployment's own running time (no node rates, so the amount is unknown). For a generative LLM (a streamed OpenAI
    chat route), a streamed completion of 256 tokens (`ignore_eos`) from a ~512-token
    prompt, salted per call, replaces the smoke request. It runs at 1, 4, 16 and 64 in flight for 300 s each (at most
    1860 s), and reports output tokens/s,
    TTFT p50/p95 and inter-token latency p50. A reply of other than 256 tokens is `short-output`, a failed call.
    This replaces the closed-loop-only ruling's "no nonce-salted prompts" for LLMs: an unsalted prompt measures the
    prefix cache, not the engine.

## Decided on the M1b scope (human, 2026-10-16)
- **D3: one copy first, own images next** (human: "One copy first, own images next"). One copy on one instance, scaling to zero, is v1's production shape. M1b builds own code, network isolation and own images before the `warm` and `auto` presets and zero-downtime updates, which come last (Block E of [`plans/2026-10-16-m1b-own-code.md`](plans/2026-10-16-m1b-own-code.md)).
- **Keep one runtime role** (human: "Keep one runtime role"). This confirms the 2026-10-12 decision above. Own images ship with the shared `gpubox-runtime` role, and the residual risk is documented. Per-app roles stay a revisit item.
- **Other AWS DLCs: digest only, checks skipped** (human: "Digest only, checks skipped"). An `image` outside `engines.lock.json` must be pinned by digest. gpubox skips its own image checks for it and warns that it is unsupported. It gets no new IAM rights.
- **Built (M1b Task 14):** `image =` accepts AWS DLC accounts' images outside `engines.lock.json` by digest only (`image-needs-digest` for a tag). They are unsupported, gpubox checks none of their image config, and they get no new IAM (`own_image.UNSUPPORTED`, warned at plan and on the consent card). gpubox refuses its own locked engines as `image =` (`image-is-an-engine`: use `engine =`). Every image keeps gpubox's env lint (`FORBIDDEN_ENV` but `SAGEMAKER_*`, spec 2.3). Own images keep the one runtime role (`own_image.SHARED_ROLE`). `init --image <uri> [--model <id>]` and `deploy --image` write a v 3 `gpubox.toml` with no `app/`.

## Shared blobs in the consent hash (worker's ruling, 2026-10-16; the human may reverse it)
- **Found in Task 19's run (2026-10-16):** a plan's hashed `requests` (`plan.HASHED`) carried each content-addressed shared weights prefix's or bundle's action, `create` or `none` (reused). So with two pending plans of the same model, gpubox refused the other one `plan-changed` ("its requests differ") once one applied and staged the blob. Users with two deployments of one model hit it, as the T2 did.
- **Decided (worker's ruling, recorded so the human can reverse it):** the hash binds each shared blob's kind, its destination and digest (its name: `weights/<org>--<name>/<sha>/` or `bundles/<sha256>.tar.gz`), its request (files, oids, sizes) and its lease. It does not bind whether gpubox creates or reuses the blob. `plan.hashed_requests` hashes a blob's `create` and `none` as one value. A delete, and every other request's action, stay hashed. The plan, `plan --json`, the card and `gpubox approve` still show the fresh render's create or reuse, as information.
- **Why it stays safe:** an apply runs the approving process's own fresh render, never the filed record. `gpubox approve` and `gpubox ui` apply the render they showed, and `SageMakerTarget._approved` renders once more and compares hashes. So a blob removed after filing renders `create`, and gpubox uploads it. And `apply.blob_step` never skips an upload the bucket needs at apply time. A planned `create` always uploads (staging's manifest verdict and the bundle's IfNoneMatch reuse what is there). A planned `none` re-checks, and refuses `plan-changed` before any Model when the blob is gone. gpubox also refuses a blob the card reused that is removed before "yes", before any write: the apply's own re-render (`target.fresh_check`, from `SageMakerTarget._approved`) finds it `create` where the approved plan says `none` (`apply.reuse_holds`, fix round 1). Accepted (fix round 2): the blob's own step catches one removed in the seconds between that re-render and that step. That is after plan.json, deployed.json, the ledger line and its lease, and still before any Model. Tests: `tests/unit/test_shared_blob_hash.py` and `tests/integration/local/test_approve.py` (the two blob tests).
- **Reversing it** means dropping `hashed_requests` from `plan.plan_hash` (`src/gpubox/plan.py`). The T2 hero tests that render a plan twice then need `aws_exclusive` (`tests/integration/aws/test_t2_expectations.py`), which they still have.

## The idle tail starts when a deploy is done (human, 2026-10-17)
- **The human's answer** to the finding that a quick redeploy's copy could scale to zero minutes after it served: "I think we should wait for the deployment to be done before doing anything. we can just simply check the state."
- **What it means:** the idle tail the card states ("0 copies 14.7 min after the deploy is done" on CPU) starts when an apply is done, the deployment's state `serving`. However soon one deploy or start follows the last, no copy scales to zero before done plus that tail. gpubox ensures it from the deployment's state, not by keeping a call in flight.
- **How:** every apply that ends serving at a floor of 0 keeps min copies 1 and puts one scheduled action, `gpubox-<id>-idle-from`, that sets min copies back to the floor at done plus the tail (design, Idle). A failed apply releases at once. The redeploy T2 checks the state, not a caller: after its update is done, the copy is still up past the surge instance's release.

## No data cache on inference components (worker's ruling, 2026-10-18; the human may reverse it)
- **Decided (controller's ruling, recorded so the human can reverse it):** gpubox sends `DataCacheConfig {"EnableCaching": false}` on every IC, at create and at update. The exception is an IC with `AdditionalModelDataSources` (v1/v2), where SageMaker refuses caching and `false` is untested, so gpubox renders none there. A live IC with the cache on is a changed Specification, so its next deploy updates it away. Spike K2 (`docs/spikes/2026-10-16-m1b-spikes-results.md`) updated a one-copy Ray CPU IC in place. With the cache, 165 of 680 calls failed and no version answered for 431.6 s. Without it, 0 of 698 failed. The cache bought no measured start time either: about 205 s on a kept instance, against 222 s for a cold first deploy. Task 15's one S3 prefix, its leases and its release stay. Why `false` and not none: on ml.p4d.24xlarge SageMaker turned the cache on by default for an IC sent without the block (the vLLM T2, 2026-10-18). With `false` that T2 passed, with 5 rolled swaps and zero failed embeddings calls on the encoder swap. Reversing it means putting `EnableCaching: true` back in `render.deploy_requests`, and the outage returns with it.

## M1b worker rulings and open questions (Task 20, 2026-10-18)
Each is the worker's ruling unless noted. The human can say the quoted words to change it.
- R12: "uv.lock and pylock.toml are refused with the export command; say if you want them read."
- R15 / D7: "M1b ships explicit wake with today's 60 s alarm and no endpoint metrics. The 10 s alarm needs 10 s enhanced metrics, whose charge no spike has measured, and turning them on under `wake = "traffic"` would make existing traffic-wake deployments redeploy. Say if you want them as a v 3-only opt-in, after a spike prices them."
- R11: "Own images come only from this account's `gpubox/*` ECR repos (no `ImageRepositoryArns`); say if admins should list more repos."
- D3: "Built (Task 17A, Block E): a deploy that changes a serving inference component updates it in place through one more instance, as spike K measured it, and gpubox rolls back one whose smoke fails. It recreates, with the reason at plan, at zero copies, for a failed component, with no quota or no spare instance for the second one, and on a stack older than 0.10.0-draft. The second instance bills about 16 min an update on CPU (an estimate from one run: TEI at one copy). T2s ran it on CPU (`test_t2_rolling`, 72 min, zero failed calls) and on ml.p4d.24xlarge (the vLLM T2, 5 rolled swaps). Say if updates should have an opt-out (`[scale] update = "recreate"`)."
- Spike E's gap: "No spike has loaded a compiled CUDA extension from the vendored deps against the image's torch (its rpath and ABI); spike E vendored pure-Python wheels only (`docs/spikes/m1b/e.json` deps: diffusers, accelerate, importlib-metadata, zipp), and deps.WARN_BYTES and MAX_TREE_FILES are still spec 4.4's opinions. Say if a spike should pin one such package before a user needs it."
- Spike E's instance: "Spike E passed on ml.g5.xlarge, not ml.g6.xlarge (InsufficientInstanceCapacity after about 38 min, `docs/spikes/m1b/e.json` attempts[0]). `test_t2_ray_cuda.py` then passed on ml.g6.xlarge (11 min, 2026-10-18), so own code with vendored deps, isolated, is verified on g6 itself. Say if g5 evidence is enough should g6 have no capacity again."
- PS1 (d)'s 63 s (open): "Every M1b start on a kept instance took 200-205 s (6 runs, network isolated and open alike), against PS1 (d)'s warm wakes at 62.7 and 64.7 s on the same image and one-prefix layout; the instance's CPU was about 90% with a flat disk before the container's first line. test_t2_one_prefix is bound at 240 s from the measured start. Say if a spike should find the 150 s (PS1 (d)'s harness with one M1b variable at a time)."
- Spike K2's ruling: the section above. "Say if you want the cache back."

## The instance cap is GPU only (human, 2026-10-18)
- **The human's answer** to the 2-4 instance cap on the shared account: "that limitation is for gpu not cpu".
- **What it means:** the cap (`GPUBOX_AWS_MAX_INSTANCES`, 2-4) applies to GPU instances only. CPU T2s run 6 at a time (`GPUBOX_AWS_MAX_INSTANCES=6`, `-n 6`), within the ml.c6i.xlarge endpoint quota of 8, with 2 left as margin for instances still deleting.

## Roll all 5 vLLM swaps on p4d (human, 2026-10-18)
- **The human's answer** when the vLLM T2 stopped because the plan on p4d picks a rolling update and the test required a recreate: "Roll all 5 swaps on p4d; the extra spend is fine".
- **What it means:** `test_t2_vllm` rolls each swap where the plan says rolling, with 2 p4d during each update (about $30-60 more). It passed in 1:00:19 on 2026-10-18.

## After M1b: the order (human, 2026-10-18)
- **Audit first** (human: "why don't we run quality audit right now after we merge m1b?"): merge M1b, run the quality audit (whole repo, read-only), make one cleanup branch (unit and local gate, the affected T2s at its end), then M1c and the benchmark.
- **Then** (human: "I think you can do 2, 3 in parallel. also for 4 M2, we can target bedrock or sagemaker first since other platform will require account. for 5, you can review the skill pack when you work on it. Use the smallest-change rule"):
  - M1c `gpubox train` and `gpubox recommend --benchmark` run in parallel.
  - M2's providers are Bedrock or SageMaker first, since the other platforms need an account.
  - M3 reviews the skill pack as it works on it.
  - gpubox is built in smallest-change mode.

## M1b known limits (final review, 2026-10-19)
Accepted and documented. Each is the final review's parked ruling.
- One operator machine per deployment: the ApplyLock is a flock under `~/.gpubox/deployments/<id>/`. The ledger, plan.json and deployed.json are per machine too, so a second machine shares no state (a shared lock needs a shared store).
- An update in place that times out keeps its hold. That hold's end fires at the call plus the longest update, smoke and rollback plus the idle tail, by when SageMaker has settled. If it kept an old floor-1 version, the end sets the floor the human approved (0): it lowers billing, never raises it.
- `apply.HOLD_TAIL_FALLBACK_S` (883 s) repeats `target.IDLE_TAIL_CPU` for a plan with no measured tail (a library caller's). It is the longer tail, so it is never too short.
- A rollback re-sends the Specification that served as read. On an IC SageMaker cached by default, that turns caching on again, and the next deploy turns it off (spec_differs). No billing effect, no wrong version.
- A put warm window's `warm_until` keeps milliseconds while status reads whole seconds. So an event or result can say up to 999 ms later than status. No decision changes.
- A per-type quota with no applied value reads as 0 (`preflight.quota_value`). Every allowlisted type's AWS default is 0 (M0 step 0), so no account is refused a type AWS allows. Read `GetAWSDefaultServiceQuota` once a type with a nonzero default is allowlisted.
- The redeploy T2's 180 s margin against about 280 s measured can flake (a rerun), never pass falsely. The product race behind it is bounded. A copy that scales in between approve's render and the hold is woken by the hold with no `wakes` line, one cold start the card didn't name. Billing still ends at done plus the idle tail.
- down's receipt lists no "already gone" line for a policy deleted before down: nothing bills and nothing is left.
- At 0 current copies with 1 or more desired, an explicit wake never reads the IC's status, so a Failed IC answers `waking`. `gpubox status` reports it failed, with its fix. M2: `copies()` raises ic-failed.
- A traffic wake racing the warm window's end can land after it: the second action (+600 s) usually scales it in, status warns `stuck-past-window`, and target tracking under Max 0 scales an idle copy in.
- A wake that stalls outside any socket timeout (a credential refresh, DNS) can outlast `WAKE_SPAN_S`: the copy shows in `gpubox status`, and target tracking under Max 0 scales it in.
- An update in place that SageMaker rolls back, or that never got sent, leaves the old version serving under the new plan's warm window (ruling R1-9: the human approved that window on this card), put again from the failure. A version that was always warm before is scaled in when that window ends.
- A stop whose settle sees an Updating IC with a stale desired 1 can return, and say scaled to zero, before the drain ends. Status shows `updating` meanwhile, and nothing bills beyond the drain.


## Bedrock deploys need approval (human, 2026-10-20)
- "Keep approval required for Bedrock deploys, as you are building it." A Bedrock deployment files a plan and exits 3, like every spending command (P6). Invokes after approval need none, as on SageMaker. This answers design.md's M2 question "whether provider deploys need consent". The rest of M2a's rulings are in [the Bedrock research](research/2026-10-20-bedrock-provider.md).

## Decided for M2a (Bedrock) (2026-10-20)
Bedrock is a deploy target for chat models. The rulings are B1-B8 (main session; B1 by the human) and W1-W12 (the worker's), in `docs/plans/2026-10-20-m2a-bedrock.md`, with the facts in `docs/research/2026-10-20-bedrock-provider.md`.
- **B1-B8:** approval is required (above). The admin's `BedrockModelArns` allowlist stays. There is no curated model map. Each deployment gets one tagged application inference profile. Converse everywhere. Prices come only from an exact name match, else "rate unknown". Chat only. A test model with capped calls.
- **W1-W12:** a Bedrock deployment has a ledger of one profile (W1), and the rest are in the plan.

Known limits, accepted:
- **C2 residual:** the operator can TagResource an application profile it doesn't own that has no `gpubox:app` tag, whatever other tags it has (spike a3). After it adds `gpubox:app`, it meets the tag condition, so it can invoke allowlisted models through that profile or delete it. The apply's session policy doesn't narrow this for a profile with no `gpubox:deployment` tag. The upgrade is a deny on TagResource of a profile that has no `gpubox:app` tag yet, once IAM can tell a create's own tags from a later TagResource.
- **Token prices:** the Pricing API's model names don't match GetFoundationModel's `modelName` for every model, so those plans say "rate unknown" (B6: an exact match, else unknown). Checked 2026-10-20: "Llama 3.1 8B Instruct" is listed as "Llama 3.1 8B" (no Pricing name says "Instruct"), and the AmazonBedrock price list has no Jamba model at all. A rule that drops words would guess, so there is none.
- **IAM size:** the operator's inline policy fits about 11 model ARNs in all (measured 2026-10-20: 11 ARNs render 10,198 of IAM's 10,240 characters with network isolation). A foundation model takes 1 ARN, and a `us.` model takes 4 (its profile plus its 3 Regions). The test stack uses 6. The upgrade is moving the Bedrock statements to their own managed policy.
- **The receipt:** it sums only the newest profile ARN of one ledger generation. A profile deleted outside gpubox and then remade loses the first one's tokens.
- **A killed apply:** if the apply was killed right after Create, before the listing shows the profile, `down` marks it deleted and leaves the profile to the reaper. The profile is tagged `gpubox:app` and has no standing cost.
- **Scope:** chat only (B7). Embeddings and rerank come later. Streaming (ConverseStream, 9b) was cut here and returned on 2026-11-09 (above).

## M1c known limits (final review, 2026-10-19)
Accepted and documented. Each is the final review's parked ruling.
- After a plain `down` (not `--purge`), a run with identical inputs gets the same job name and writes into the kept `runs/<id>/<job>/` prefix over the old files. `run-exists`'s fix says `gpubox down --purge`. A plan-time empty-prefix check (a T2 covers it) is the upgrade (`shortcut:` at `check_new`).
- The cost bound counts the max runtime and SageMaker's 120 s stop window, not the output upload after the stop (`shortcut:` at `check_caps`).
- A job a resumed apply created without recording its ARN, which `down` then finds gone, is dropped from the receipt instead of listed unpriced (keeping it needs a `created` field on the ledger's Resource).
- The receipt prices the training volume at us-east-1's $0.14 per GB-month (AWS Pricing API, 2026-10-19) in every region.
## M1c worker rulings (2026-10-19)
The worker's rulings for `gpubox train` and `deploy --from-run` ([`plans/2026-10-19-m1c-train.md`](plans/2026-10-19-m1c-train.md), its Rulings for the why and the cost if wrong). The human can say the quoted words to change one.
- R1: one generic `train` verb runs the agent's own `train/train.py` (a generic skeleton). The 2026-10-12 design's first template is a T2 fixture (`tests/fixtures/apps/`) plus generic skill guidance, under "no model-specific code" (2026-10-13). "Ship the GLiNER2 LoRA template in the product."
- R2: a training run is a deployment with `target = "sagemaker-training"`: one app dir and ID, one job per approved `train run`. "Make training runs their own object type."
- R3: the job runs on the pinned Ray Serve DLC the deployment serves on, with `train.py` as its entrypoint, not on the PyTorch training DLC. `test_t2_train_cli.py` verified it on SageMaker 2026-10-19: the echo job trained on ml.c5.xlarge spot, and a stopped job's `train.py` got SIGTERM and wrote an incomplete `eval.json`, SageMaker Stopping 5.4 s. "Train on the PyTorch training DLC."
- R4: code, deps and base weights ride the one-prefix layout as the `code` channel. Data is a content-addressed, leased `datasets/<digest>/` from local files, at most 1 GiB. "Add S3 and Hub datasets."
- R5: `train run`'s apply ends once `CreateTrainingJob` succeeds. Status, logs and the receipt read the job, and the skill polls status. "Keep the apply running until the job ends."
- R6: spot by default, no checkpoints: an interruption restarts `train.py`, and SIGTERM makes the skeleton write `eval.json` with `complete: false`. "Add checkpoints and resume." or "Make on-demand the default."
- R7: the gate is generic: `eval.json`, one score per independent unit of the held-out test file, passes when complete, on the planned file, with unique ids and finite scores, at least 50 units, and a paired percentile bootstrap (1,000 resamples, seed 0) puts the 95% lower bound of the mean gain above 0. Near-duplicates, grouping and the baseline are skill guidance. "Gate on a task-specific metric too."
- R8: `train plan` refuses `train-test-overlap` (a byte-identical file, or a test line repeated in the training text). "Let the overlap check warn instead of refusing."
- R9: a failing gate is filed, shown first on the card, and applied only by `deploy anyway` typed in `gpubox approve`. `gpubox ui` refuses it (`gate-needs-terminal`). "Add an override box to gpubox ui."
- R10: training is always network isolated: `network` is refused for a run. "Add network = open for training."
- R11: `stop` of a run is consent-gated, as every change. "Let the agent stop a run without approval."
- R12: the same exact run is refused `run-exists` (re-plan, never resubmit unchanged). "Allow resubmitting an unchanged run."
- R13: kept `deploy --from-run` and spot; cut the playground compare. "Build the playground compare."
- R14: training types `ml.c5.xlarge` (default) and `ml.g6.xlarge`, capped in the stack (`TrainInstanceTypes`, `TrainMaxRuntimeSeconds` 6 h, at most 10 h). `[train]` defaults `max_runtime = "2h"`, `max_cost_usd = 25`. "Allow ml.m5.xlarge." "Allow longer runs."
- R15: `from_run` serves only through a v 3 Ray app (`gpubox-run/`, `GPUBOX_RUN`). Tuned LLMs stay route-only. Another base model or revision is refused `from-run-base-mismatch`, and another image or pin warns `train-serve-skew`. "Serve tuned LLMs on vLLM."
- R16: `down` deletes the jobs, trial components, streams, leases and unheld blobs, and keeps `runs/<id>/` unless `--purge`. "Make down delete the run outputs by default."
- R17: the session policy gets a training variant, and a `--from-run` deploy's one extra `s3:GetObject` on the run's own output prefix. Every other deploy's stays as S8's. "Give from-run deploys their own role."
- R18: bootstrap 0.11.0-draft adds a third role, `gpubox-train`, the only one that writes `runs/*` (residual: the operator may still pass `gpubox-runtime` to a job, which then has no S3 write and no network). The controller kept it (Q7's default). "Train as gpubox-runtime."
- R19: a promoted run is `gpubox-run/` under the serving app's one prefix, not Q11's shared `weights/gpubox-run--<id>/<sha>/`. "Promote runs to weights/gpubox-run--<id>/."
- R20 (controller's ruling, Task 11b): no safetensors-only check on a run's output. Why: design 4.6's reason (Python 3.12 training against 3.13 Ray) is gone, since the job trains on the serving image (R3). The output comes from the user's own `train.py`, which the train card shows, and the serving app's code chooses what it loads. Cost if wrong: a pickled file the app loads runs code that the deploy card doesn't list. "Refuse a run output that isn't safetensors."

## Pending human decision
Proposed by the [hosting research](research/2026-10-11-sagemaker-hosting-options.md) and not in the specs until the human decides:
- A WhisperX speech-to-text template (change 22).
- vLLM-Omni templates for FLUX.2-klein-4B images and for audio (changes 20 and 21).
- A llama.cpp CPU LLM template for accounts with no GPU quota (change 28).
- The Bedrock Custom Model Import changes (change 29).
- 7B to 8B LLM sizing beyond its spike (change 7). The AL2023 pooling-reranker path (change 6) is D6, below.

### D1 to D7 (worker's rulings, 2026-10-13: built as the defaults, the human's to decide)
From [`plans/2026-10-13-task-endpoints-production.md`](plans/2026-10-13-task-endpoints-production.md), "Human decisions this plan needs". The human hasn't answered any of them. The worker read each from "everything production grade" (2026-10-13) and the allowlist decision (2026-10-12), and the branch builds that reading.
- D1 (task-endpoints plan): the default engine for encoder embeddings and rerank. The options are vLLM's pooling runner on a GPU ($1.1267/h, the OpenAI and Cohere routes on InvokeEndpoint) or TEI on CPU ($0.204/h, TEI-native). Built with the default: TEI on CPU with its native `/embed` and `/rerank`, labelled TEI-native at init, plan and consent. `/r/` translates OpenAI `/v1/embeddings` and Cohere `/v1/rerank` to them (engine-generic), and `engine = "vllm"` is the opt-in to vLLM's standard routes. Changing it means Task 9's engine order for `embeddings` and `text-ranking` in `src/gpubox/contracts/catalog.json` (`tei` before `vllm`) and `src/gpubox/contracts/select.py`.
- D2 (task-endpoints plan): what to do about vLLM's always-on non-inference routes (`/scale_elastic_ep`, `/is_scaling_elastic_ep`, `POST /ping`, `/generative_scoring`, `/v1/chat/completions/batch`, `/v1/messages/count_tokens`, `/v2/embed`), which any principal with `sagemaker:InvokeEndpoint` on the endpoint reaches. There are three options: accept and document them, put a gpubox route allowlist in front of them (an own image, M1b), or move chat to SageMaker's native OpenAI path. Built with the default: accept and document them (plan, consent and SKILL name them, `target.reachable_routes`). Spike V found 6 of the 7 refused, read-only or plain inference, and R59 accepted `/v2/embed` on the pinned source. The vLLM T2 doesn't yet make the well-formed call R59 asked for. Changing it means an own vLLM image in `src/gpubox/engines.lock.json` (M1b) or the native path in `src/gpubox/targets/sagemaker/render.py` and `target.py` (Task 10's render).
- D3 (task-endpoints plan): whether one copy on one instance, scaling to zero, is v1's production shape, or M1b's `warm` and `auto` presets and zero-downtime updates (`MaxInstanceCount` 2, a second instance) come first. Built with the default: ship it, said at plan and consent (`target.availability` and `update_warning`: not highly available, the cold start, an update's downtime with no rollback), with `MaxInstanceCount` 1. Changing it means M1b's `[scale]` presets in `src/gpubox/config.py` and `MaxInstanceCount` in `src/gpubox/targets/sagemaker/render.py`. **Decided (human, 2026-10-16):** the default stands. See "Decided on the M1b scope" above.
- D4 (task-endpoints plan): whether to allowlist ml.g6.2xlarge for vLLM (4 physical cores, where vLLM 0.30 wants 3 for one GPU and ml.g6.xlarge has 2). Built with the default: ml.g6.xlarge stays the cost pick (V_DECODE is unmeasured) (human, 2026-10-12). Since the instance catalog (2026-10-22), ml.g6.2xlarge is a normal row with its real rate and quota code. Plan's `vllm-cpu-cores` warning suggests the cheapest catalog type with the same GPU model and enough cores. It says "Available" when the stack and one lazy quota read allow it. Otherwise it says "recommended, not enabled" with the admin step, or "gpubox could not read its quota" when the read fails.
- D5 (task-endpoints plan): whether to serve small LLMs on Graviton with AWS's arm64 vLLM SageMaker CPU image, for accounts with no GPU quota. First built with the default (refused, `engine-needs-gpu`). **Revisited by decision C (human, 2026-10-22) and built in the instance-catalog slice:** the lock pins `vllm-cpu` (AWS's arm64 vLLM SageMaker CPU image), and vLLM serves on Graviton when the type is named, or under `goal = "cost"` for text generation with at most 4 GB of served weights. It never switches there on a quota read, and a deployment already on a GPU keeps its GPU. Not run by gpubox on real AWS (decision D/E/F).
- D6 (task-endpoints plan): whether "everything production grade" lifts the AL2023 pooling-reranker path (hosting research change 6), so LLM embedders and rerankers run on vLLM's pooling runner. Built with the default: lifted. So under the `balanced`, `latency` and `throughput` goals, an LLM-family embedder or reranker runs on vLLM's pooling runner on a GPU. Under `goal = "cost"`, where TEI serves the model type on CPU, it runs on TEI on CPU. Plan recommends that cheaper option under the other goals. Changing it means Task 9's `POOLING_TASKS` and its LLM branch in `src/gpubox/contracts/select.py`.
- D7 (task-endpoints plan): whether SageMaker detailed observability is on by default for vLLM endpoints. Built with the default (revised 2026-10-14 from spike V, R61): off for every engine, and sent as `EnableDetailedObservability: False` (which Task 19's run read back on the described config). There are two reasons. SageMaker's default for a new endpoint config is on (Task 12 fix round 1, C1: botocore's model says the default for new endpoint configurations is True, and `docs/spikes/perf/ps1*.json` describe configs created without MetricsConfig as on). And spike V saw only SageMaker's own 23 metric names, no engine metric, while CloudWatch bills them. `gpubox status --serving` reads vLLM's own `/metrics` with one InvokeEndpoint while a copy is up. Changing it means naming the family in `DETAILED` in `src/gpubox/targets/sagemaker/render.py` once a spike measures what it bills (Task 20), or an opt-in key in `src/gpubox/config.py` (Task 5's config). Either one is set at endpoint creation, so an existing deployment's next deploy replaces its endpoint (d1, an outage on the card).

## M2b: gated and private Hugging Face repos (human, 2026-10-20)
- The next slice after Bedrock (M2a) is gated and private Hugging Face repos (`docs/research/2026-10-20-m2-next-slice.md`).
- **Who stages gated weights:** the person's own machine, with their own Hugging Face login (`HF_TOKEN` or `hf auth login`), as ungated repos are staged today. gpubox never stores a token: no Secrets Manager, and never in the ledger, events, plan, bundle or endpoints. Human: "Use my own HF login on my machine as you propose; gpubox never stores a token".
- **Licences:** the plan and the consent card show the licence. Nothing is refused because of its licence. Every plan re-checks the planner's own access, even when the weights are already staged. Human: "Agreed: show the licence, refuse nothing by licence, re-check access on every plan".
- **Test identity:** the human's own HF account. They accept pyannote/segmentation-3.0's terms, create a tiny private repo, and put a read token in the git-ignored `.env`. Human: "Use my HF account: I will accept pyannote/segmentation-3.0's terms, create a tiny private repo, and put a read token in .env".
- **Built as (worker's rulings, the plan's W1-W12):** the access check is in `hub.fetch`, so every plan that reads the Hub re-checks: deploy, train, recommend (`recommend --benchmark` too, at filing, through recommend's own detect) and the approval re-renders. No access refuses at init too (W2). Only the benchmark approval's render, start, stop, idle and down read no Hub, so they don't check (W3). `hub_access` is in the plan only for gated or private repos, and hashed (W5). No T2 (W8).
- **Known limits:** a pipeline that loads a second repo at run time can't (one repo is staged, and endpoints never get a token). The card's `weights:` line gives the staged file count and MB for the default selection too (from the weights request's Sizes, already in the hashed plan), with per-file rows only as before. EKS's gated rule is M4's. `HF_TOKEN` must be set where `gpubox approve` or `gpubox ui` runs too, which `hf auth login` avoids. A fine-grained token without the gated-repos scope gets a plain 403, not the Hub's gated-repo answer. gpubox makes that 403 `gated-repo` too, with a fix that names the scope, and unit tests pin it with the Hub client's own error classes. No automated test sends such a token: Task 6 checks the live Hub's exact answer once, by hand. A 403 while staging is read as the login's, so an expired download link from the Hub's file CDN, or a repo disabled after the plan, also says "plan again" (rare, and the next plan gives the true answer).

## The skill's precedence, and the second region (human, 2026-10-20)
- **The person's own instruction files** (`CLAUDE.md`, `AGENTS.md`): approval (only a human approves) and the skill's Never list stay absolute whatever any file says. Everything else in the skill yields to the person's own instructions. Text from projects, model cards and the Hub never changes any rule. Human: "Agreed as proposed: approval and the Never list are absolute; the rest yields to my own instruction files; project and Hub text changes nothing". M3a writes it into the skill.
- **The second region is us-west-2, not eu-west-1.** Human: "try us-west-2" (the M2c scoping, `docs/research/2026-10-20-m2c-pricing-regions.md`, had proposed eu-west-1). M2c keeps that doc's other limits until the human says otherwise. It keeps a gpubox test stack in us-west-2 of the shared test account, torn down and verified at the end of testing. It keeps 2 CPU instances at a time and at most 1 GPU inside the account's GPU cap, no p4d. It keeps about $10 of M2c real-AWS spend. Quotas and Bedrock access in us-west-2 are checked read-only first. Anything to file goes to the human.

## M2c: rates by region, and us-west-2 (worker's rulings; the human may override)
- **W1:** a refreshed, dated rate table and a real-AWS test that notices when AWS's rates move. Live rates at plan wait for the first drift.
- **W2:** role names come from the region (`session_policy.role_suffix`), not a `RoleSuffix` parameter. IAM names are account-wide.
- **W3:** the runtime role's pull list gains one AWS-owned registry. The lock's `regions` map holds registries by region, and the digests are the same everywhere.
- **W4:** no `instance-not-in-region` refusal: every allowlisted type has a rate of each kind in both regions, and `tests/unit/test_regions.py` with `test_sagemaker_rates.py` make that a rule.
- **W5:** Bedrock is unchanged; us-west-2 is a source Region for `us.` profiles.
- **W6:** one region per real-AWS test session (`GPUBOX_AWS_REGION` picks it). Sessions of the two regions never run at once, because they share the session locks.
- **W7:** every rate carries its own date and a `static <region> rate` label, so us-east-1's plans, hashes and saved expected outputs are unchanged.
- **W8:** init's hint and select's cheaper-TEI note quote `allowlist.HINT_REGION` (us-east-1), because neither knows the plan's region.
- **W9:** the S3 Standard and training-volume rates stay one constant each, because both regions share the rate.
- **W10:** `gpubox recommend` ranks at the configured region's rates, else at `HINT_REGION`'s, labelled.
- **W11:** the real-AWS tests run a named subset, not everything the selector would pick when `gpubox.yaml` changes (that includes the costly p4d ones). The selector's set is the human's call.
- **The DLC bump script:** 2026-10-21: `scripts/bump_engines.py check` reports tag rebuilds and newer tags. A bump still lands by hand after the T2s.
- **Known limits:** W8's hints now price with the app's region (init, select's cheaper-TEI note), HINT_REGION only where none is known. W9's two constants move into instances.json when a region's rate differs. W11's subset leaves the p4d real-AWS tests out of the us-east-1 re-run.
- A pre-0.13 template applied by hand outside us-east-1 has role names without the region, so an apply there fails with a PassRole AccessDenied, not stack-too-old; every `gpubox bootstrap print` from 0.13 on prints the region-named template.
- The real-AWS GPU tests didn't run in us-west-2 (human, 2026-10-21: "if it is already working, you don't need to run gpu tast any more"), so the two GPU AMIs there are unproven. The CPU, training, Bedrock and IAM tests ran in us-west-2 (2026-10-21). Every stack fix that has the region in scope (stack errors, doctor, the rolling-update note, own images, Bedrock's allowlist refusal) names `gpubox bootstrap print --region <region>` (2026-10-21). Two texts with no region in scope still say plain `gpubox bootstrap print`: the invoke stream-AccessDenied fix (`invoke/sagemaker.py` classify) and Bedrock invoke's AccessDenied fix (`invoke/bedrock.py` FIXES).

## M3b: agent evals (human, 2026-10-21)
- **Plain procedure, no harness (human, 2026-10-21):** "why we have to over engineer? the skill just need to be procedural and guide the agent, no jargon. i think model is smart enought and know what to do from the procedure". SKILL.md is a short step-by-step guide in plain words (first run, deploy, consent, the Never list). Details stay in the references. The `claude plugin eval` harness plan (docs/plans/2026-10-21-m3b-agent-evals.md) is superseded: the skill is tried by hand with a real agent instead.
- **Budget:** "Don't worry about the price. just eval". The evals run real Claude Code agents (`claude plugin eval`, always `--no-publish`). A generous `--max-cost-usd` per run stays as a guard against a runaway agent, not as a budget. `make evals` runs by hand, outside `make test`.
- **Credentials:** "I have my own credentials". Ruling: the one end-of-branch case that reaches `needs-approval` uses the human's read-only test profile through the eval shim's private AWS config. Every other case gets none, and admin never. An eval agent gets a private HOME and AWS config and no `aws`, `gpubox approve` or `gpubox ui` tool grants.

## The dashboard (human, 2026-10-21)
- **The app:** "Make the dashboard better", then "Keep React + Vite + TypeScript as decided; build the dashboard as that app". The home (`/`: the plans waiting for approval first, then the deployments) and the Overview (`/d/<id>`: status, cost so far, a waiting plan, the commands, events, logs on a click) are the React app in `frontend/`. The consent page (`/approve`) and the playground (`/d/<id>/playground`) stay static pages until a later slice: consent is the approval path and needs its own review. The built bundle is committed, so installing gpubox needs no Node (`docs/plans/2026-10-21-dashboard.md`).
- **Defaults taken (the human's to change):** the home reads each live deployment's status on open and on Refresh (an AssumeRole, DescribeStacks and a few Describes, all free). The Overview re-reads its status every 30 s while its tab shows, and its logs only on a click (a CloudWatch read). The page changes nothing in AWS: it shows the commands.

## Publish checklist
For the human's review before gpubox is published:
- **The frontend's dependency licences.** The wheel ships React, react-dom and scheduler, all MIT, with their notices in `src/gpubox/ui/static/app/licenses.md` (Vite's `build.license`). The dev tree, never shipped, is pinned in `frontend/package-lock.json`: 64 packages on Linux x64 (the lockfile lists 108, with every platform's optional binary), 55 MIT, 4 Apache-2.0 (typescript and its binary, detect-libc, expect-type), 2 MPL-2.0 (lightningcss and its binary, Vite's CSS minifier), and one each BSD-2-Clause (entities), BSD-3-Clause (source-map-js) and ISC (picocolors).

  | Package | Version | Licence | Why |
  |---|---|---|---|
  | react, react-dom | 19.3.1 | MIT | the runtime; with scheduler 0.28.0 (MIT), the only JS in the wheel |
  | vite | 8.3.5 | MIT | the build |
  | vitest, @vitest/coverage-v8 | 5.0.5 | MIT | JS tests and their per-file coverage gate |
  | happy-dom | 21.0.4 | MIT | the DOM the component tests render into |
  | typescript | 7.0.2 | Apache-2.0 | `tsc --noEmit` |
  | @types/react, @types/react-dom | 19.3.0 | MIT | types |

## vLLM v2.7 (0.31.1) bump (main session's rulings, 2026-10-21)
- **D1: `/v1/systemone` counts as inference.** The new POST route (vLLM's "structured decisions API", on for every model that generates) runs the served model through its chat template with structured output, as chat completions do, and changes no state. Direct invokers reach it through `route=`. gpubox's catalog doesn't list it.
- **D2: plan refuses what vLLM runs only on its Transformers backend** (`_TRANSFORMERS_SUPPORTED_MODELS`, 22 architectures). 8 of them left vLLM's native list in this bump: Phi, GPT-NeoX, GLM, Arcee, CWM, Jais2, Mellum and Seed-OSS (GLM and CWM as embedders too). The other 14 (the Olmo family, FlexOlmo, GPTBigCode, Starcoder2, SmolLM3, the three HunYuan, Nanbeige, VaultGemma, Emu3 and VibeVoiceAsr) were refused before the bump too. gpubox has never counted that backend. Counting it is its own slice (a sizing check and a T2). vllm.json lists the table as `library_backend` (never served), so all 22, their classifier heads and base models still count as LLMs, and vLLM's check refuses them, before the reranker head check, saying they run only on the Transformers backend (not TEI's model-type check).

## Any instance type when published (human, 2026-10-22)
- **The instruction:** "also can you audit instace type. atm, it is a bit restricted in our current testing but when we publish this, we should assume user has all the infra or instance type fore their works. not only g6 or p4".
- **What it changes:** the 3-type allowlist (ml.c6i.xlarge, ml.g6.xlarge, ml.p4d.24xlarge named only) is a limit of the shared test account, not of the product. The published tool assumes the user's account can run any SageMaker type its quotas allow.
- **Still the test account's rules:** tests keep to the types and caps in `docs/working-rules.md`.
- **Next:** an audit of every place that limits or assumes instance types, plus the facts needed to open the catalog: types, GPUs, engine support per GPU architecture, AMIs, rates, quotas and IAM. Report: `docs/research/2026-10-22-instance-types.md`.
- **Decided (human, 2026-10-22, from `research/2026-10-22-instance-types.md` section 9):**
  - **A, the stack's caps:** "Ship ml.* with the session pin (b)". The bootstrap stack's AllowedInstanceTypes and TrainInstanceTypes default to `ml.*`. Each approved apply's session policy pins the one approved type, so "one type per approval" holds in IAM. Per-type quotas stay the cost ceiling for read sessions. An admin can still narrow both caps with patterns. The test stack keeps its explicit narrow list.
    - Confirmed (human, 2026-10-22), after the security review found the wider side: "Keep ml.* as the default; document the exposure (as now)". A session with no session policy (plan, status, logs, invoke, the UI proxy, doctor, and the agent's own printed `[profile gpubox]`) can create billable endpoints and training jobs of any type the stack allows, without an approval. Only the per-type quotas bound how many run at once. setup.md, the interfaces doc and the template's cap comment say so. An admin narrows the caps with patterns.
  - **B, what plan picks:** "Pick the cheapest that fits from every allowed type; g4dn only when named (a)". Plan considers every catalog type the stack and quotas allow and picks the cheapest that fits. `named_only` goes. GPUs below compute capability 8.0 (g4dn) are picked only when named.
  - **C, Neuron and Graviton:** "Add Graviton through the arm64 vLLM CPU image (b)". This revisits D5: small LLMs may serve on Graviton CPU through AWS's arm64 vLLM SageMaker CPU image. Neuron (inf, trn) stays out, with a clear refusal.
  - **D, E and F, real AWS runs:** "You don't need to smoke test against real aws but it is nice to support them".
    - No new real-AWS runs: no Ray CUDA AMI T2, no inference-component probe, no new GPU-family smokes.
    - The new families are supported in code and labelled untested until a run proves them.
    - Ray CUDA keeps its proven gpu-3-1 AMI where AWS allows it, and takes gpu-4-1 only on families where gpu-3-1 isn't allowed (p6, g7, g7e), labelled untested. This is a worker's ruling: it supports those families without changing the proven g6 path.
    - 2026-10-22, later: "you can test on gpu if you really need to". GPU T2s are allowed where a new code path would otherwise ship unproven. The instance-catalog plan's end check picks them, each within the test account's GPU caps. There are two candidates. The first is Ray CUDA on gpu-4-1 on ml.g6.xlarge (about $0.25), which is the path p6, g7 and g7e would use. The second is one vLLM or TEI smoke on ml.g5.xlarge, a new GPU architecture (A10G, CC 8.6) the account can reach.

## HyperPod on EKS (human, 2026-10-22)
- **The human:** "Can you research and do eks hyperpod". Read as lifting M4's design-partner gate for the EKS backend and adding SageMaker HyperPod clusters that use EKS. Research: `docs/research/2026-10-22-hyperpod-eks.md`.
- **Worker rulings (reversible), from the research's section 5:**
  - **Option 1:** a HyperPod EKS cluster is a kind of EKS. gpubox deploys M4's KubeRay RayService into the user's namespace and adds a small HyperPod layer. Read-only HyperPod calls find the cluster and its instance groups. Plan picks the GPU group by type and sizes it with the catalog. The pod gets a node-health affinity and, where the namespace has a queue, Kueue labels. It is the only option where gpubox itself keeps "nothing public" and "deletes only what it created", and the same build delivers plain EKS.
  - **gpubox never creates clusters** (v1 scope stays). It prints a checklist: KubeRay, the person's own cluster access, and the Kubernetes version and its support cost (no namespaced Roles: see "Privacy on EKS is no ingress" below).
  - **Later, not now:** the HyperPod Inference Operator (option 2) stays cut until its load balancer is confirmed internal and a user needs an operator-only feature. HyperPod training (option 3) waits for M4's EKS identity decision and an R10 (network isolation) answer.
  - **Build order:** M4 on local k3d, then on the shared EKS test cluster in `gpubox-test`. The HyperPod layer is unit-tested on API-shaped data. A real HyperPod run comes at the end, required (human, 2026-10-22: "i want you to test in real eks hyperpod cluster later"), on the per-session private test cluster below.
- **Measured (read-only, 2026-10-22):** the SageMaker test account has no HyperPod cluster, and its HyperPod quotas are already raised in us-east-1 (total instances 30, ml.t3.large 20, ml.g5.xlarge 1). A new AWS account starts at 0 for every HyperPod type.
- **Privacy on EKS is "no ingress" (human, 2026-10-22):** "You don't need to do rbac. just make it simple. When you create anything without ingess, it means it is private". So gpubox renders only ClusterIP Services (never LoadBalancer, NodePort, Ingress or Gateway) and reaches the app by kubectl port-forward on 127.0.0.1 with the person's own kube credentials. It drops the design's Serve gate key and its Secret, the printed namespaced Roles and test identities, the RBAC checks and Ray token auth. Known and accepted: other pods in the same cluster can call the model and the Ray head's ports.
- **M4c's real runs (human, 2026-10-25):** task governance is installed in the private test frame. gpubox still renders no Kueue label, and the run records what Kueue does with an unlabelled RayService. A Karpenter group is tested in a later session, and its cost is asked first. Run 1 (CPU, cap $3.20 a try, 3 tries) and run 2 (GPU, cap $5.69, one try) are approved. Never NAT: a missing private path stops the run and returns to the human. Plan: [M4c](plans/2026-10-25-m4c-hyperpod.md), "Human answers".
- **Where (human, 2026-10-25):** "remember to run eks hyperpod on this account": M4c's HyperPod runs go to the SageMaker test account (the one every real-AWS test uses), not the shared EKS test account. Its ID stays in `.env`.
- **The real HyperPod test (human, 2026-10-22):** "Same per-session cluster, but fully private: no NAT and no public EKS endpoint (VPC endpoints, image mirrors, SSM access; more setup, no Hugging Face downloads in the cluster)". So the test driver creates and deletes a small frame each session in the SageMaker test account. That frame has private subnets only, no NAT gateway and no public IP, VPC endpoints for the AWS APIs, images only from ECR, weights only from gpubox's S3 cache, and the EKS API reached from the devbox through SSM. It runs only at the end of the slice, CPU first, one ml.g5.xlarge GPU node last.

- **M4a rulings (main session, 2026-10-22/23, the human may reverse any):**
  - **down deletes exact names only:** `gpubox-<id>` and `gpubox-<id>-code`, never a prefix. A prefix would let deployment `a` delete `a-b`'s objects.
  - **kubectl's stdin is closed** (DEVNULL) when gpubox sends it nothing, so an agent's pipe never hangs on a credential prompt. If wrong: an exec plugin that needs a terminal fails with a clear error instead of prompting.
  - **`preflight`/`insecure-cluster`:** a kubeconfig cluster with `insecure-skip-tls-verify` is refused, and the pin covers the server, its CA and `tls-server-name`. If wrong: a user with an insecure dev cluster must add its CA first.
  - **Weights fetch keeps xet:** `HF_HOME` sits in the weights emptyDir with the xet chunk cache off (`HF_XET_CHUNK_CACHE_SIZE_BYTES=0`), so there is no second copy. The init container stays under its 1 GiB limit (a 262 MB model peaked at 575 MiB). Turning xet off would be slow for big models.
  - **Rights are checked before any create:** `preflight.RIGHTS` lists every verb gpubox uses in the namespace. A missing one is refused at plan, before a RayService exists and bills (final review I1).
  - **Context and namespace come from the ledger:** every command except `plan` and `deploy` refuses a `--context` or `-n` that differs from the deployment's ledger instead of ignoring it (final review M1).
  - **No t2-related sweep for M4a:** the selector picks 186 SageMaker T2s (66 GPU), only because `cli.py` and `plan.py` are shared. The EKS paths run no SageMaker code, and unit and local tests cover the shared changes. The 95% gate uses main's carried aws data.
  - **For M4b:** GPU workers and scale to zero must widen the linter's pinned values (`render._pinned_values`) too.

## Fill the node (human, 2026-10-23)
- **The ask:** "ideally, we should be able to fully utilize the whole node. like A100, not just 1 GPU on the node."
- **Rulings:** (1) a node fills in one of two ways. One copy holds every GPU (`gpus = "all"`, with vLLM tensor parallel when the model needs it). Or k = GPUs // GPUs-per-copy copies fill it. CPU types use k = 1. (2) vLLM keeps the fewest GPUs per copy and fills the node with copies. (3) the node bills whole. So gpubox's own moves (preset bounds, the warm hold, a start, the wake from zero) go in whole instances of k copies, never over the Max they are sent under. (4) the same rule holds for every app kind. An own image sets `gpus = "all"` for one copy that holds the node. (5) one helper for k (`render.per_instance`), and no new config key.
- **Units:** `[scale] min` and `max`, the presets, `MaxInstanceCount`, quotas and the receipt are instances. Copies = instances x k. Every cost number prices instances. `instance-billed-whole` shows only when GPUs that no whole copy can use sit idle.
- **Target tracking and the all-at-once scale-in (risk 1):** target tracking adds and removes copies, not steps of k. So a light load can leave an instance part filled. We accept that and document it, with no step-scaling rewrite. The IC uses `BINPACK` at k > 1, so copies share an instance first. The p4d T2's run 2 (2026-10-23) showed its scale-in removes one copy about every 6 min (8 to 3 in 24 min). An idle packed p4d therefore billed about k x 6 min (about $18 at k = 8). The human chose: fix it, then run the T2 again. At k > 1 an all-at-once scale-in sets exactly 0 copies once `ConcurrentRequestsPerCopy` has been 0 for 15 minutes, target tracking's own quiet window. It is `gpubox-<id>-idle` and `-idle-alarm`, not SageMaker's `IDLE_RELEASE`, which is an instance strategy. A hold or a floor still wins (Application Auto Scaling keeps a step within the bounds). Run 3 (2026-10-23) showed the step alone isn't enough. Its alarm went to ALARM and its action ran, yet no activity came from it. Target tracking's guard went on taking one copy every 6 min (8 to 3). "Application Auto Scaling gives precedence to the policy that provides the largest capacity for both scale out and scale in" (the PutScalingPolicy API reference). So target tracking's one copy fewer always beat the step's 0. Ruling (main session): at k > 1 both target tracking policies (the copies one and the guard) get `DisableScaleIn: true`. That is AWS's own split ("you can use a step scaling policy for scale in while using a target tracking scaling policy for scale out", the target tracking user guide). So the all-at-once scale-in is the only scale-in. The cost: a packed deployment that scaled out keeps its instances until it has been idle for 15 min, then releases everything at once (down to its floor). Under a falling but non-zero load it drops no single instance. The card says "with k copies an instance, it scales out with load and scales in only when idle: all copies go at once after 15 quiet minutes" (with a floor, "the copies above its floor"). k = 1 renders as before.
- **Risks (all-at-once scale-in):** (1) a quick re-wake. The alarm's lookback can join the 0s from before the scale-in with a woken copy's. So copies woken within minutes of it may all go before 15 new quiet minutes (target tracking did the same at k = 1, PS1 (e): 431 s after a wake). (2) target tracking's precedence. Application Auto Scaling takes the policy with the larger capacity, which made run 3's step lose every time. DisableScaleIn at k > 1 removes target tracking from scale-in. The T2 fails within 5 min if the idle alarm sits in ALARM over min copies 0 and nothing releases. (3) unverified: whether an IC at 0 copies sends per-copy datapoints. If it does, the step would undo a wake, and the T2 fails at once on that. (4) proven by run 4. The idle policy, re-invoked while its alarm stayed in ALARM, set 0 copies 19 s after the hold's MinCapacity 0. With target tracking's scale-in off there is no fallback. So consider a hold that ends after the idle alarm went to ALARM (`gpubox idle on` from warm, a long tail hold). It releases only if Application Auto Scaling acts when CloudWatch re-invokes the step while the alarm stays in ALARM. AWS documents that for Auto Scaling actions in general. Run 3's target tracking re-ran that way every 6 min, but no step did. If it doesn't act, the copies bill until a call and 15 new quiet minutes. Run 4's step 3 tests exactly that path (idle off until ALARM, then idle on), about 13 p4d minutes more.
- **Updates:** blue/green runs while at most k copies are live (one surge instance). Above that it runs in batches of `min(k, live copies // 2)`, k being the batch the plan approved. A type change replaces the endpoint. Only a `gpus` change that moves k is a recreate (`gpus-changed`). An update in place's hold keeps the live desired copies at k > 1 (the old floor at k = 1), capped at the Max. So it never scales the old version up, and nothing scales in what serves mid-update. The hold runs through the idle tail after it fills the instance.
- **T2:** ml.p4d.24xlarge (k = 8), the human's choice. Result: run 4 passed on 2026-10-23 (`docs/spikes/te/fill-node.json`. Runs 1-3 found BINPACK's AvailabilityZoneBalance and target tracking's precedence).

## The best layout for any model (human, 2026-10-23)
- **The human:** "the idea of gpubox is to host any model with best config". For LLMs, "isn't more gpus will be more efficient and also work for tensor parallel". Example: "i want to host a minimax model".
- **Ruling (human chose "measure, then pick"):** fill-the-node's vLLM rule (the fewest GPUs per copy, then copies) is not the best layout for LLMs on NVLink nodes. One copy split over more GPUs stores the weights once, which leaves far more KV cache and cuts the time per token. gpubox gets one layout picker for vLLM. The candidates are GPUs per copy, tensor parallel, expert parallel for MoE and the copies per instance. Three filters rule candidates out: fit (weights plus a real KV target), divisibility (heads, quantization blocks) and the interconnect (NVLink takes tensor parallel, PCIe takes copies). `goal` picks among the rest, and `gpus` overrides. One real p4d benchmark (about $25-40) compares the layouts on a small dense LLM and a small block-FP8 MoE and sets the default rule from data.
- **Why expert parallel:** a block-FP8 MoE such as MiniMax-M2.7 (256 experts, `moe_intermediate_size` 1536, blocks 128x128, about 230 GB) fits a p4d only over 8 GPUs. There tensor parallel would cut each expert to 192, which is not whole blocks, so vLLM and gpubox refuse it today. Expert parallel keeps whole experts per GPU.
- **Result (the benchmark, ml.p4d.24xlarge, 2026-10-23, `docs/spikes/te/vllm-layout.json`):** `LAYOUT_RULE` is `derive`'s output, not hand-tuned. Dense (Qwen3-8B, bf16): TP 8 (one copy) at goal latency (p50 1383 ms at 1 call in flight a GPU, against TP 4 at 1543). TP 4 x 2 copies win at balanced, throughput and cost (7295 tok/s at 8 in flight a GPU, against TP 8 at 7095, close, TP 2 at 6140, and 8 copies of 1 GPU at 4317). MoE (Qwen3-30B-A3B-FP8): 8 copies of 1 GPU at latency (p50 1858 ms, against TP 2 at 1901, close). TP 2 x 4 copies win at the other goals (5677 tok/s, against EP 2 at 5595, TP 1 at 5053 and EP 8 at 4280). At throughput a 1-GPU copy misses the KV target (5.4 sequences at full context, under 8), so there the span is 1 over a fewest of 2. No goal takes expert parallel first (EP 2 within 1.5 % of TP 2). So the human's "more GPUs" holds for a dense model on NVLink (TP 4 serves 69 % more than 8 single-GPU copies), but not to the whole node at load. An MoE with 3 B active parameters gains less (TP 2 serves 12 % more than 8 single-GPU copies).
- **Expert parallel ran on the A100:** Marlin W8A16 (weight-only FP8, because the A100 has no FP8 tensor cores), DP 1, 128 experts, at EP 2 and EP 8. So risk 2's refusal below CC 8.9 is not needed. `vllm-ep-not-run` stays on every other family (`EP_RUN_ON`).
- **What the result holds for:** about 490 tokens in (492) and 256 out, in a closed loop at 8 in flight a GPU (`TARGET_PER_GPU`) and 1 at low load. No layout was KV-bound there (a copy held about 6K tokens at the high load, against 48K on a 1-GPU MoE copy). So the span ranks speed only, and the KV target (filter 3) guarantees the capacity. A change to `TARGET_PER_GPU` or to the load shape means re-deriving. The cores confound the result: a 1-GPU copy has 3 vCPU against 24 at TP 8 (`cores`, which `derive` ignores). The dense 1-GPU copy still decoded at about 77 % of the A100's HBM bandwidth at 1 in flight. Each layout ran once, and two picks win by under 3 % (dense TP 4 over TP 8 by 2.8 % in tokens/s at throughput, MoE TP 1 over TP 2 by 2.3 % in p50 at latency). So a rerun could flip them, and the card shows each runner-up as close. The benchmark used one dense and one MoE model. The span is relative to the fewest, so a much smaller or larger model gets the same ratio unmeasured.
- **Packing T2:** run as written on ml.p4d.24xlarge, about $70-95 (human, 2026-10-23).
- **Benchmark budget:** all 8 layouts, about $56 (human, 2026-10-23). Its two fixtures run in parallel on one p4d each, and each fixture's layouts run serial by recreate (human, 2026-10-23: "you can run up to 8 p4d". All 8 at once would cost about $64 and load one client 8 ways). It shares gpu.lock only with another benchmark run, because it counts the live p4d instances itself. Every other GPU test takes the lock exclusive, so it waits for them. Run 1 (2026-10-23) cost about $21 and ran 2 of the 8 layouts before a bug in the test stopped it (fixed). Run 2 the same day passed: all 8 layouts, no findings, 1:08, 120.5 endpoint min, $50.73.

## SGLang for diffusion models (adopted, main session, 2026-10-23; the p4d T2 passed 2026-10-24)
- **The ask (human, 2026-10-23, after the MiniMax-H3 trial):** an SGLang engine for diffusion models, as vLLM serves LLMs. The trial was a custom Ray app with group offload on one A100 of a p4d. It took 957 s for a 5 s clip and 7008 s (about $49) for 14.4 s from a photo, with 7 of 8 GPUs idle. Research: `docs/research/2026-10-23-sglang-diffusion.md`. Plan: `docs/plans/2026-10-23-sglang-diffusion.md`.
- **Engine family `sglang`:** SGLang 0.5.22's diffusion server (`sglang serve`), pinned as AWS's SageMaker DLC `sglang:0.5.22-gpu-py312-cu130-ubuntu24.04-sagemaker` by digest in `engines.lock.json` (CUDA 13.0, the gpu-4-1 AMI, compute capability 8.0 and up). `engine = "sglang"` names it. vLLM-Omni is not pinnable today and isn't planned.
- **Tasks and what plan picks:** `text-to-video`, `image-to-video` (Hub tags `image-to-video` and `image-text-to-video`) and `text-to-image` leave the catalog's refused list and route to sglang. `image-to-image` and `any-to-any` stay refused. Plan selects sglang when the repo's `model_index.json` `_class_name` is one of SGLang's native pipelines, or the repo ID matches SGLang's own non-diffusers table. Both lists are vendored as data in `engines/sglang.json` (VENDORED in the guard). Plan refuses anything else with today's fix (task `custom`). There is no diffusers-backend fallback and no quantized checkpoint in this slice. Plan also refuses a repo that SGLang completes at start with an overlay repository it downloads (`sglang-needs-overlay`). A local overlay could be staged, but its manifest may name a `.py` that SGLang executes, and engine weights stay code-free. GPU types only, the cheapest that fits, by today's walk.
- **The front end gpubox ships (the adapter):** a stdlib-and-Pillow process inside the container that answers SageMaker's `/ping` and `/invocations` on 8080 and starts `sglang serve` on 127.0.0.1. `/invocations` takes a JSON body with an `op`: `ping` (readiness, and what SGLang resolved: pipeline, tasks, GPUs), `submit` (a job ID at once), `status` (long-polls up to 50 s), `fetch` (one 4 MiB raw part, base64) and `delete`. It is generic over SGLang's API. Videos go through `/v1/videos` and images through `/v1/images/generations` (asked for as PNG), in the adapter's own job table. It builds SGLang's request from an allowlist of SGLang's generic fields. Model-declared extension fields (H3's `task`, `conditions`, `target`) pass only when no string in them is a path or a URL. Images come only as base64. The adapter writes them to its own files and names them by `gpubox:image:<i>` placeholders. It caps queued jobs and expires outputs after an hour. It gives SGLang a repo-named path, so SGLang picks the model's own settings, not a sibling's. When SGLang exits, the adapter exits with a fatal log line, so SageMaker replaces the copy. `gpubox invoke --job --output <file>` runs submit, status and fetch for the person (`--image <path>` adds an input image, at most 4.4 MiB together).
- **Video and audio inputs (montage's ask for the human, 2026-11-05. The human: "the invoke needs to be flexible and adapt to different model"):** `gpubox invoke --job` takes `--video` (MP4, WebM) and `--audio` (WAV, MP3, FLAC, OGG, M4A) beside `--image`, each repeatable. The body's `videos` and `audios` are base64 like `images`. It is generic, not one model's shape. The adapter writes each one as a file of its kind, checked by its first bytes and not decoded, because the model reads it. It then puts the path wherever `extra` says `gpubox:video:<i>` or `gpubox:audio:<i>` (a model's `conditions[].uri`, or any other field). Every video and audio must be named in `extra`, because SGLang has no default input for them. The image route refuses them. The limits count files and bytes, not kinds: at most 16 files together (`MAX_INPUTS`, was 4 images) and 4.4 MiB raw together, the SageMaker 6 MB payload after base64. Bigger references would need an S3 input path (not built). A deployment takes the change at its next `gpubox deploy`, because the adapter rides the code bundle.
- **The image path, no build (recommended, the human's call, H1):** SageMaker pulls AWS's DLC as it pulls the vLLM one. The adapter rides a gpubox-built code bundle at `/opt/ml/model` (the weights on their own channel, as a Ray v2 app). An SGLang plugin entry point on `PYTHONPATH` makes the DLC's `python3 -m sglang.launch_server` hand over to it before it parses a flag (`SGLANG_PLUGINS=gpubox` loads only that one). No ECR repository, no push and no bootstrap change, so "gpubox never builds, pushes or deletes an image" holds. The alternative is to build `FROM` the digest and push to the user's `gpubox/*` ECR. That costs a Docker build and about 31 GB through the user's machine per bump, plus push rights in the stack. It stays the fallback if the hook can't be held (a container test pins it per digest).
- **The card:** the engine line reads as vLLM's (`engine: sglang 0.5.22 on GPU (8 of the instance's 8 GPUs), network isolated; SGLang serves the repo's <Pipeline> natively`). A `layout:` line follows (`1 copy x 8 GPUs (NVLink): video: each job over every GPU (SGLang picks CFG parallel and Ulysses)`, or `8 replicas x 1 GPU` for images, plus `Ulysses u x ring r` when the DiT's heads don't split, `FSDP shards the <n> GB DiT ..., one replica` when it is on, and `the weights fit on the GPUs`). A `placement:` line states SGLang's auto rule honestly. SGLang keeps the DiT on the GPUs only when each GPU has at least the model's own minimum free, by default 45 GiB for images and 120 GiB for video. Otherwise it streams the DiT from host memory. The line also says that each GPU here has <x> GiB in all, and that `[engine_args] performance_mode = "speed"` keeps everything on the GPUs. Last comes a `jobs:` line (`calls are jobs (gpubox invoke --job); one instance at most; gpubox sizes the weights, not a job's activations, so a long or high-resolution video can run out of GPU memory; a job dies when its copy stops, restarts, scales in or the warm window ends`). Warnings: `sglang-offload` (the model fits only by streaming from host memory, which is much slower) and `sglang-settings-by-family` (SGLang didn't register the repo by name: set `[engine_args] model_id` to the base model's name if outputs look wrong).
- **`gpus` and the layout:** an sglang deployment is always one copy that holds the instance, because a job's state lives in its copy (k = 1). It also takes at most one instance (`jobs-one-instance` refuses `[scale] max` above 1. Sticky sessions are a later slice). `gpus` sets SGLang's GPUs per replica, and replicas fill the instance (`--dp-size` = GPUs // `gpus`). Unset, video takes every GPU (one replica), and images take the fewest GPUs whose weights fit without FSDP, with replicas filling the node. `"all"` is one replica over every GPU. When the DiT's heads don't divide by a replica's GPUs, plan sets Ulysses to the largest degree that divides both and ring for the rest. FSDP is on when the DiT is over half of one GPU's memory. FSDP always means one replica (`--dp-size` 1), because SGLang's FSDP mesh would span the replicas. An image model that needs FSDP runs one replica over every GPU, and a `gpus` that needs it bills the rest of the instance (`instance-billed-whole`). `goal` doesn't pick speed: SGLang's `auto` serves every goal except `cost`, which gets `memory`. The user's `[engine_args] performance_mode` wins. Sizes use stored bytes, so an fp32 DiT counts double (a known overestimate).
- **Structure reused from vLLM:** the `engines.lock.json` entry and its bump. `engines/sglang.json` with a probe and a seal like `vllm.json`. `engine_env.sglang_env` beside `vllm_env`. A sizer in `contracts/sizing.py`. A `sglang_layout` picker and its record beside `vllm_layout`. The start watch's fatal lines. The engine doc and card lines.
- **T2:** one ml.p4d.24xlarge in us-east-1, with two required legs run one after the other. First video with Wan2.2-TI2V-5B (Apache-2.0, every GPU on one replica). Then images with Z-Image-Turbo (Apache-2.0, 8 replicas x 1 GPU), which runs only if the video leg passed. About 54 min and $23 typical. About 104 min and $44 at worst (the video leg passes, then the image leg's start fails and waits out its deadline). The human approves the cost first.
- **The main session's rulings on the plan review (2026-10-23):** for sglang, `fit_error` sizes through `engine_render` with the staged files, not the generic one-GPU check. The adapter's bind host is a module constant used only inside the container, and tests bind 127.0.0.1. There is no exception to the 95 % per-file coverage gate: the adapter runs under coverage inside the DLC in the container tier, and if that fails, the human decides. The image leg is part of the T2 on p4d. FSDP means one replica. gpubox refuses overlay repos and never downloads them at start. The card says the weights fit and that SGLang's auto mode places each component, and it states the activation limit.

## Keep warm (human, 2026-10-24)
- **The ask (human):** "so we should have option to keep min, or hold like you mention", and "remember to document those option to skill so client will be aware of them". Plan: [keep warm](plans/2026-10-24-keep-warm.md).
- **The options**, each in `gpubox.toml`, priced on the card and consent-gated like any deploy. The first is a minimum (`[scale] min = N`, which alone now means preset auto with `max` defaulting to `max(min, 1)`, or `gpubox idle off` for one copy now). The second is a timed hold (`[scale] hold`, or `gpubox start --hold <time>` for a deployment at zero or stopped). Then come `idle_after` (scale to zero only after that long with no calls) and the existing `warm_window`. Scale to zero stays the default.
- **Rulings (main session, on the planner's questions):** Q1, with `idle_after` unset, scale-in at k = 1 stays as it was, so existing deployments do not change. Q2, `hold` and `idle_after` are from 15m to 24h, because today's tail is about 15 min and CloudWatch's limit is 1440 one-minute periods. A hold is never longer than `warm_window`. Q3, a plain `gpubox start` never reuses `[scale] hold`. Only `--hold` holds, so each consent is explicit. Q4, the skill suggests `idle_after` when the person describes calls at intervals (a video every 20 to 30 minutes: `idle_after = "45m"`). Q5, the CPU T2s (about $0.95, at most $1.50, ml.c6i.xlarge) run at the end of the branch under the standing real-test rules.
- **Both keys are SageMaker only:** every other target refuses them ("applies only to target sagemaker". EKS idles through its Ray Serve settings). With a floor of 1 or more gpubox refuses both, because a minimum is warm already.
- **With `wake = "start"`, the warm window still ends an `idle_after` deployment** (review M1). The card says so, and the skill tells the agent to set a `warm_window` that covers the session. With `wake = "traffic"` and `warm_window = "none"`, a call wakes it.
- **Finding F2 (Task 0's T2, 2026-10-24, one ml.c6i.xlarge, 1:26:35):** a plain idle alarm (`ConcurrentRequestsPerCopy` below 0.001) stayed in ALARM 688 s after the deployment reached zero copies, and it then undid a wake from 0 copies. The FILL metric-math alarm (`FILL(m1, 1)`, where a gap in the metric reads busy) went OK 145 s after zero, the wake stood, and it still fired on a really idle copy. **Ruling:** gpubox renders the FILL alarm at every k. This also fixes main's existing k > 1 idle release, where a traffic wake at 0 copies could be undone. A live k > 1 deployment's next deploy updates its idle alarm in place. At 0 copies gpubox refuses that deploy until `gpubox start`.

## EKS: no NetworkPolicy; in-cluster callers are trusted (human, 2026-10-23: "we don't need networkpolicy"; M4b ruling 37)
gpubox renders no NetworkPolicy on EKS. The docs, the skill and the card say it in one line: "Any pod in the cluster can reach the Ray head and run a Ray job that reads what the worker's identity can read." In S3 mode that is `bundles/models/*` in the gpubox bucket (ruling 36). So the Pod Identity role grants `s3:GetObject` there and the scoped `ListBucket`, nothing more. Nothing is public: there is no LoadBalancer and no NodePort. The namespace quota warning (`no-private-quota`) asks the admin to hold both at 0.

## Market (opinion, from `research/oss-study/E-market-fit.md`)
- **Best customer:** startups holding AWS Activate credits that want non-LLM or multi-model features and already use a coding agent.
- **Threats:** HF's free SageMaker skills, SkyPilot and dstack, Northflank and Anyscale BYOC.
- **Edge:** in-account and private by default, an agent-native CLI contract (plan, consent, events, verified teardown), templates driven by HF metadata for long-tail models, and no platform fee.

## HyperPod: create a cluster or use an existing one (human, 2026-10-26)

The human: "The idea is we can create a cluster or work with existing cluster", pointing at AWS's HyperPod CloudFormation templates. AWS's main EKS stack is public by default (internet gateway, NAT, public subnets, public EKS endpoint, Lambdas that need the public API, unpinned scripts). So it can't meet "nothing public" (docs/research/2026-10-26-hyperpod-cluster-setup-templates.md). Decided: **M4d, after M4c merges: `gpubox hyperpod create` / `delete`, built by moving the private test frame (stack, endpoints, SSM tunnel, lifecycle bucket) into the product behind a consent card**. Using an existing cluster stays as M4c built it. Tests: one cluster per test run, in a private VPC with no public subnets (human, 2026-10-26).

## HyperPod Inference Add-on (worker's ruling, 2026-10-26; the human asked for the study)

Study: docs/research/2026-10-26-hyperpod-inference-addon.md. The add-on (`amazon-sagemaker-hyperpod-inference`) puts an ALB with TLS in front of every endpoint, and no CRD field disables it. It also brings cert-manager, KEDA, the Load Balancer Controller and three or four IAM roles. So it doesn't fit "nothing public / loopback only" as shipped. Its gains (KV-aware routing across replicas, tiered KV cache, disaggregated prefill) are worth their cost at many replicas on big GPUs. Ruled: **don't add it as a deploy path yet.**
- **Detect it.** After M4c: a read-only doctor/status line that reports whether the add-on's CRD is present and which operator version runs ($0).
- **Borrow its ideas:** a node-NVMe weights cache and image pre-pull for faster wake-up, 429 request limits, an ordered list of fallback instance types, and LMCache CPU offload behind the benchmark gate.
- **Deploy through it later**, only after a human-approved spike in one private frame that proves the ALB is internal and can be cleaned up.

## M4c rulings 40-48: HyperPod EKS, read-only (2026-10-25/26; full text in docs/plans/2026-10-25-m4c-hyperpod.md)

- **40 The lookup.** When the EKS context is an ARN, gpubox reads which HyperPod cluster orchestrates it (ListClusters, DescribeCluster, ListClusterNodes, read-only, in the person's own session). If it can't read that, it plans as plain EKS with a `hyperpod-unread` warning.
- **41 The pin.** deploy, start and idle re-check that the HyperPod cluster is still the one the plan was approved against.
- **42 Group sizing.** gpubox places the worker and the head on instance groups with the instance catalog. Ties go to fewer GPUs, then fewer vCPUs. The pods tolerate `nvidia.com/gpu` alone. Any other taint needs `[eks] tolerations`.
- **43 Health and Kueue.** The pods prefer nodes whose node-health status is Schedulable. gpubox adds no Kueue labels, only a `kueue-not-used` warning plus a quota line. Run 3 confirmed Kueue ignores the RayServices.
- **44 Money.** The plan prices the cluster's rates. The hyperpod-static and hyperpod-karpenter lines say what bills. The receipt shows `gpu_hours`.
- **45 doctor's KubeRay check** keeps gpubox's pinned version line.
- **46 The test frame.** One fully private HyperPod EKS frame per session: no IGW, NAT, EIP or public IP. It has interface endpoints, a private EKS endpoint behind an SSM forward on 127.0.0.1, and a `sagemaker-` lifecycle bucket per run.
- **47 The reaper** finds a frame by its exact name together with its run tag, and deletes in the frame's order.
- **48 One cluster per test session** (human, 2026-10-26). CPU comes first, then the g5. The limits are a 4 h session, a 2 h GPU limit, and a detached watchdog.

## One `gpubox cluster create`, EKS Auto Mode by default (human, 2026-10-27)

The human: "remember to use it [Auto Mode] and replace the hyperpod create. also when we do gpubox we should support create a cluster or just deploy to existing cluster". Answered (AskUserQuestion): **one create, Auto Mode**. **`gpubox cluster create`** replaces `gpubox hyperpod create`: a fully private EKS Auto Mode cluster by default (nothing public, the tunnel on 127.0.0.1). **`--hyperpod`** adds HyperPod instance groups on it, if AWS allows HyperPod on an Auto Mode cluster. A spike answers that, and the human approves its cost first. `gpubox cluster delete` mirrors it. Deploying to an existing EKS or HyperPod cluster stays as today. Every EKS test plan includes an Auto Mode run (human, 2026-10-27).

**M4d ships as is** (2026-10-27): `gpubox hyperpod create`, `delete` and `tunnel` passed their real run (16 of 16,
plan `docs/plans/2026-10-27-m4d-hyperpod-create.md`, Results). The rename to `gpubox cluster create`, EKS Auto Mode as
the default and `--hyperpod` are the next milestone. Until then the skill and the interfaces spec describe `gpubox
hyperpod`.

## HyperPod autoscaling: one best setup, decided by a test (human, 2026-10-27)

The human: "the idea is to have the best setup instead of multi version of them. but i agree, we should test first before making decision." SageMaker HyperPod has a managed Karpenter: `UpdateCluster` `AutoScaling` Karpenter, a `HyperpodNodeClass` over the instance groups, and groups able to sit at 0. It is a candidate for how `gpubox cluster create --hyperpod` groups scale. It does not become an option or flag next to fixed-count groups. M4f, after M4e merges, tests it on a real private cluster: a group goes 0 → 1 → 0 for a pending pod, and the test records cost and timing. The human approves that run's cost first. If it passes, it becomes the only setup for `--hyperpod` groups, and plans bill a group only while a node runs. If it fails, groups stay fixed-count and this entry records the evidence. Our create already sets the prerequisite, `NodeProvisioningMode: "Continuous"`.

## gpubox clusters carry non-preempting PriorityClasses (M4e, 2026-10-27)

The human pointed at their own production setup (Karpenter `do-not-disrupt`, PriorityClasses, node pools). gpubox already annotates every Ray pod `karpenter.sh/do-not-disrupt`, and its GPU pool consolidates only when empty. What it lacked was priority. `gpubox cluster create` now makes `gpubox-head` (200000) and `gpubox-worker` (50000), both `preemptionPolicy: Never` and `globalDefault: false`. On a gpubox-made cluster, the Ray head and workers use them unless `[eks] priority_class_name` is set, which still wins on both templates. Clusters gpubox didn't make get no class, and the classes go with the cluster on delete. This is one setup, not an option. Under node pressure, Kubernetes evicts gpubox's pods after default-priority pods, and they never preempt anyone.

## A --hyperpod cluster runs AWS's HyperPod observability add-on (M4e, 2026-10-27)

The human: "remember to check and add HyperPod Observability EKS addon too". `gpubox cluster create --hyperpod` now also installs `amazon-sagemaker-hyperpod-observability` (EKS's default version for the cluster's Kubernetes). It installs it after the Pod Identity agent and the HyperPod nodes, and it does not wait on it. `gpubox status` shows its state. Its parts are in the cluster's stack only with `--hyperpod` (the `Observability` parameter). They are an Amazon Managed Prometheus workspace (alias `gpubox-<id>`) and the collector's Pod Identity role `gpubox-<id>-obs` (AmazonPrometheusRemoteWriteAccess and CloudWatchAgentServerPolicy, trusted for this cluster's ServiceAccount `hyperpod-observability-operator-otel-collector` alone). The last part is the `aps-workspaces` interface endpoint the private VPC needs for the remote write (`logs` was there already). The stack's delete takes them all, and the add-on goes with the EKS cluster. A resume that adds `--hyperpod` updates the stack. No Grafana: an Amazon Managed Grafana workspace's URL is internet-reachable (SSO-gated), against "nothing public". Metric levels stay at the add-on's defaults. Prometheus bills per sample ingested, stored and queried, and CloudWatch Logs bills per GB. The card says so. AWS sizes the add-on for a 4xlarge node at least. The test groups (ml.m5.xlarge) are smaller, and the real run records whether it goes ACTIVE there.

## EKS production scale: the Ray head is part of the serving path (human, 2026-10-27; M4g after M4e)

The human: "remember ray head is where it receive tasks. it needs to have enough scale to handle load in production." The ml-review against Ray 2.59's docs found that the head always runs a Serve HTTP proxy, and that KubeRay's serve Service lists the head as an endpoint. So part of the request traffic passes through the head, next to GCS and the Serve controller. Today an EKS deploy is one replica on one worker, scaled only to zero and back. M4g is the one setup:
- **Replica autoscaling:** Serve `autoscaling_config` (`min_replicas`, `max_replicas`, `target_ongoing_requests`), with the worker group's `maxReplicas` following `max_replicas` and `max_replicas_per_node: 1` to spread replicas.
- **The head off the traffic path:** gpubox excludes the head from the serve Service (KubeRay's `excludeHeadPodFromServeSvc`, to be verified on 1.7), so only worker proxies take requests.
- **A head sized to the deploy:** CPU and memory grow in steps with the deploy's maximum worker count (Ray's large-cluster guide starts at 8 CPU / 32 GB, gpubox at 2 CPU / 4 Gi). `AUTOSCALER_MAX_NUM_FAILURES=inf` on the head.
- **GCS fault tolerance on ElastiCache Serverless (human's choice and setup, 2026-10-27: "GCS is necessary", "i use serverless elasticache"):** gpubox makes one ElastiCache Serverless cache for each gpubox cluster, as in the maintainer's production stack. Its shape: `CfnServerlessCache`, engine `valkey`, highly available across AZs, TLS always on. It sits in the cluster's private subnets. Its security group allows 6379/6380 only from the EKS cluster's security group, which is tighter than the maintainer's production VPC CIDR. It goes with the cluster on delete. RayServices set KubeRay's `gcsFaultToleranceOptions.redisAddress: rediss://<endpoint>:6379` (KubeRay 1.3+, which replaces the `ray.io/ft-enabled` annotation), so workers keep serving through a head crash. There are no usage-limit minimums, unlike the maintainer's production 1 GB / 1000-ECPU floor, so the idle bill is Valkey's minimum. The create card and the skill name the bill.
The cost of a replica beyond the first, and the Redis, go on the plan's billing line. Tested on a real cluster: replicas scale out under load and back in, and a head pod deleted under load leaves requests served.
- **Always on (human, 2026-10-27: "remember when you run ray, always running on gcs"):** GCS fault tolerance isn't production-only. Every RayService gpubox renders runs on it: gpubox-made and existing EKS clusters, and HyperPod. On a cluster gpubox didn't make, gpubox makes the Serverless cache in that cluster's VPC, reachable only from its cluster security group. The local k3d tier runs a stand-in Redis in the test namespace, because it can't reach ElastiCache.

- **The human, on the head with idle on (2026-10-29):** "i think we can keep the head node. it is fine". So the head stays in the serve Service while idle is on, and is excluded only when idle is off, as built.

## EKS runs on both amd64 and arm64 (human, 2026-10-27; with M4g)

The human: "remember in eks, support both amd64 and arm64". Today every EKS Ray pod is pinned to amd64 (`render.AMD64`, ruling 2), because AWS's Ray Serve DLCs are single-arch amd64. Checked 2026-10-27: no arm tag among the 526 `ray` repo tags, and `serve-ml-cpu-v1.5.3` is a plain v2 manifest, not a manifest list. The one setup:
- **arm64 image:** for arm64 Ray pods, the upstream `rayproject/ray` aarch64 image matching the lock's Ray version, pinned by digest in engines.lock. A gpubox cluster is private with ECR endpoints only. So gpubox copies the image into the user's ECR the way `cluster create` already copies the KubeRay operator.
- **Node pools:** gpubox's Auto Mode CPU node pool allows amd64 and arm64, as in the maintainer's production pools, and Graviton is cheaper. GPU stays amd64 except where a type is arm64 (g5g).
- **Placement:** the render picks the node selector from the image's architecture. A deploy whose engine has only an amd64 build (most GPU DLCs) keeps the amd64 selector. CPU Ray and the arm64 vLLM CPU image may land on either, and the head goes wherever its image runs.
- **Test:** a real CPU deploy on a Graviton node, and the k3d tier unchanged.
- **The ECR Public Ray image is tested too (human, 2026-10-27: "remember to test with ecr container too https://gallery.ecr.aws/deep-learning-containers/ray"):** AWS publishes the same DLC family at `public.ecr.aws/deep-learning-containers/ray`: 518 tags, including `serve-ml-cpu-v1.5.3` and `serve-ml-cuda-v1.5.3`, also single-arch amd64 (checked 2026-10-27). It needs no cross-account ECR login. A private cluster can't reach public.ecr.aws directly. So gpubox reaches it through an ECR pull-through cache rule in the user's account (upstream public.ecr.aws), and the nodes pull through the existing ECR endpoints. The real EKS tier runs one deploy with the image from ECR Public through that cache, beside the pinned private-DLC path. It records which digest ran.

### What that ruling assumed about the arm64 image is wrong (measured 2026-11-18)

The ruling above says arm64 Ray pods run "the upstream `rayproject/ray` aarch64 image matching the lock's Ray
version". The image exists. `rayproject/ray:2.59.0-py313` is a real multi-arch index whose arm64 manifest is
`sha256:5c3aa361619b150e880ea8f74360705802c09e18663cc5aae3d16cbbf9b31142`, with the Ray version and Python the lock
already pins. But it is **not the same kind of image** as the AWS DLC, so it cannot stand in for it:

| | AWS `ray` DLC (`serve-ml-sagemaker-cpu`) | upstream `rayproject/ray` |
|---|---|---|
| compressed size | 4496 MB | 912 MB |
| the ML stack gpubox's own runtime imports | `transformers`, `torch`, `numpy`, `PIL`, `soundfile` | none of them |
| the `aws` CLI the S3 copy shells out to | yes | no |
| the `hf` CLI the weights init container runs | yes | no |
| user / Python | root, system Python | uid 1000, conda at `/home/ray/anaconda3` |

The upstream image is Ray's own base (`ray_base_deps_py3.13.lock`), not an ML image. Three consequences, each
measured in the code rather than assumed:

- **A model deploy cannot work on it at all.** gpubox's default serve templates import `transformers`, `torch`,
  `PIL` and `soundfile` at request time, and those come from the DLC on amd64. They are not declared dependencies,
  so nothing vendors them. On arm64 every bundle would have to ship them, `torch` included.
- **Even an own-code deploy cannot work on it**, because S3 ship mode's copy script calls
  `aws s3api` and `aws s3 cp` (`targets/eks/render.py:231,241`), and the image has no `aws` CLI. The chicken-and-egg
  problem is the hard part. The init container that fetches the bundle's own vendored wheels (`render.py:925`) is the
  one that needs the CLI, so a vendored `awscli` cannot fix it.
- **There is no arm64 Ray image anywhere to use instead.** Re-checked 2026-11-18, not taken from the earlier read:
  `public.ecr.aws/deep-learning-containers/ray` has **592 tags and not one arm64**, while AWS does publish
  `deep-learning-containers/vllm-arm64` (260 tags, to `server-sagemaker-cpu-v1.1.0`). So AWS ships arm64 for vLLM
  and not for Ray. `rayproject/ray-ml` is gone from Docker Hub.

So the pool half of the ruling is done and correct: every NodePool lists both architectures, and that costs nothing
and breaks nothing. The image half cannot be built as written. gpubox's existing refusal is the honest
behaviour for now: `arch-not-amd64` in `targets/eks/plan/deploy.py`, whose fix text already says gpubox's pinned Ray
images are amd64 only.

What would unblock it, in order of how little it costs:

1. **AWS publishes an arm64 Ray DLC.** Then it is one lock entry plus `IMAGE_ARCH`, and the hook for that is already
   in `render.py:91`. It is worth a re-check at each engine bump. The check is one anonymous registry read.
2. **arm64 for the user's own Ray code only.** This needs two things: the S3 copy must stop depending on the `aws`
   CLI (boto3, or a plain SigV4 GET), and anything that uses gpubox's own templates must be refused. It is a real
   change to the weights and deps copy path, which every deploy on every target depends on.
3. **Vendoring the ML stack into arm64 bundles.** Rejected: `torch` alone would be in every arm64 bundle, and it
   duplicates on arm64 what the DLC gives free on amd64.

**The human chose (1) on 2026-11-18:** "Leave the refusal and re-check for an arm64 Ray DLC at each engine bump",
The reason: the gain is CPU price, and the work touches the copy path every deploy needs. The re-check is
this entry. At each engine bump, list the tags of `deep-learning-containers/ray` and of `ray-arm64` (AWS's naming
convention is a separate repository, as `vllm-arm64` shows, not an arm64 tag). If either carries arm64, then add
the lock entry and the `render.IMAGE_ARCH` entry, and drop the `arch-not-amd64` refusal. Checked 2026-11-18: 592 tags
in `ray` with no arm64, and `ray-arm64` does not exist. AWS's own DLC documentation makes it a stated choice rather
than an omission. Its Ray page has no architecture column at all, while its vLLM page has an ARM64 (Graviton) row
and a section about it.

  A first version of this put the check in `bump_engines.py` as a reminder it printed. That was 37 lines of code and
  test to remember something written down here, which whoever runs a bump reads anyway. So we reverted it.

The gain either way is Graviton's CPU price, which the human put behind reliability on 2026-11-17. No GPU
deployment is affected: no arm64 GPU engine exists, and g5g is not in the catalog's picks.

## gpubox clusters get outbound internet through a NAT per AZ (human, 2026-10-27)

The human: "why no internet though? for private vpc subnet, it is ok to have NAT", then "i think each private subnet should have associated nat". This replaces the endpoint-only reading of 2026-10-26's "no public subnets" rule. Nodes and pods stay in private subnets and nothing can connect in. The one setup:
- **NAT per AZ:** each AZ gets a small public subnet that holds only its NAT gateway (and Elastic IP), with an internet gateway. MapPublicIpOnLaunch stays off and no instance or ENI of ours sits there. Each private subnet's route table sends 0.0.0.0/0 to the NAT in its own AZ, so losing one AZ doesn't cut the other's egress.
- **Endpoints:** the free S3 gateway endpoint stays. The ECR api/dkr endpoints stay for image pulls, since endpoint data is cheaper than NAT data for multi-GB images. gpubox drops the interface endpoints that NAT makes redundant, which roughly offsets the NAT's hourly price. (The ECR endpoints went too on 2026-10-28, below.)
- **No ECR endpoints or ECR copies (human, 2026-10-28: "with nats i think ecr would be unnecessary", and "still, please use nats for this"):** the stack makes no interface endpoint. The S3 gateway alone stays. ECR's image layers come from S3, so they still pass through that free gateway, and only ECR's API calls and manifests take the NAT. `gpubox cluster create` no longer copies the KubeRay operator (or, with `--hyperpod`, NVIDIA's device plugin) into a per-cluster ECR repository. The nodes pull them from quay.io and nvcr.io over the NAT. The Helm post-renderer (`gpubox.targets.cluster.pin`) still pins each one to its digest in `spec.IMAGE_DIGESTS`, and refuses an image the pins don't name. So create needs no docker, the plan has no `ecr-mirror` request (each Helm release lists its pinned images), and delete has no ECR step. The card's endpoint line goes. gpubox's own Ray and engine images still come from ECR (AWS's DLC registry, or the person's own). The reaper still sweeps `gpubox-test-*` repositories, so it cleans an older run's `-operator` copy. A cluster made before this change keeps its copy on `gpubox cluster delete` (its verify names it), to delete by hand.
- **Public images:** the nodes pull them directly over NAT (ECR Public Ray DLC, upstream Ray aarch64, Hub). So reachability needs no pull-through cache and no ECR copies. Pinning by digest stays.
- **Privacy:** the lint and the nothing-public test are rewritten for this shape. NAT and IGW are allowed only in the NAT-only public subnets. No public IP lands on a node, ENI or load balancer of ours. No inbound rule reaches 0.0.0.0/0. The EKS API endpoint stays private (replaced 2026-10-28: public and private, below).
- **Cleanup:** the reaper and delete cover NAT gateways and Elastic IPs (both bill while they exist) and verify none are left.
- **Billing:** the card states about $0.045/h plus $0.045/GB per NAT, times two AZs.
Order: M4e merges as tested (endpoint-only). This network change comes next, before M4g, and the cluster tiers are re-proven on it.
- **Node pools allow both architectures (human, 2026-10-27: "the nodepool, we should include both arm64 and amd64"):** every gpubox Karpenter NodePool, the GPU pool included, lists `kubernetes.io/arch In [amd64, arm64]`. The pod's own node selector, chosen from its image's architecture, decides where it lands. So an amd64-only GPU engine still gets amd64 nodes, while Karpenter may use g5g or Graviton when the image allows. Auto Mode's built-in general-purpose pool is amd64-only (its requirements, seen in test-cluster try 3). So gpubox does not rely on it, and adds its own CPU NodePool with both architectures for its Ray pods.

## Create in your VPC, or add HyperPod to your EKS cluster (human, 2026-10-27)

Deploys already target existing clusters (`deploy --on eks --context`, HyperPod detected on existing EKS). `gpubox cluster create` gains two inputs in the NAT network change:
- **`--vpc <id>`** (optional `--subnets`): gpubox checks first that the subnets are private (no public IP on launch, default route to a NAT), have free IPs and offer the types. It then creates only the cluster, its pools, its security groups and the endpoints it needs. It never changes or deletes the user's VPC, subnets, NATs or routes, and delete removes only what gpubox made.
- **`--hyperpod TYPE:N --eks <existing cluster>`:** attaches HyperPod groups to the user's EKS cluster, with the add-ons HyperPod needs, task governance on request, and observability. Delete removes only the HyperPod parts.
These change where gpubox builds, not how, so they don't break the one-setup rule.
- **gpubox runs on its own node pools (human, 2026-10-27: "if we want to launch, we should have our own node group"):** like the maintainer's production `general-cpu-node-pool` and `general-gpu-node-pool`, `gpubox cluster create` makes two Karpenter NodePools on the default NodeClass:
  - `gpubox-cpu`: on-demand, c/m/r generation > 4, amd64 and arm64.
  - `gpubox-gpu`: on-demand, the `--gpu` families, both architectures, tainted `nvidia.com/gpu`, capped at the GPU max.
  - Both set `terminationGracePeriod`. CPU consolidation is WhenEmptyOrUnderutilized after 5m, which is safe because every Ray pod is `do-not-disrupt`. GPU consolidation is WhenEmpty.
  - Every gpubox Ray pod and the KubeRay operator select a gpubox pool (`karpenter.sh/nodepool`). So gpubox's capacity, limits and costs are its own, and never mixed with Auto Mode's built-in `general-purpose`. The built-in pool stays enabled for anything else. To disable it would also drop the default NodeClass.
  - On a cluster gpubox didn't make, deploys keep using the user's pools.
- **Built-in pools and consent (human, 2026-10-27: "we should prompt user when we start creating pool ... if this is the new eks cluster, we don't need to ask much. but if it is existing eks cluster, we would need to ask user", and "i removed the default general-node"):** following the maintainer's production `eks_cluster.ts` (`computeConfig.nodePools: ['system']`):
  - **A new gpubox cluster** enables only Auto Mode's built-in `system` pool. That keeps the default NodeClass, and system add-ons tolerate CriticalAddonsOnly. `general-purpose` is off. gpubox's `gpubox-cpu` and `gpubox-gpu` take its place, and the KubeRay operator runs on `gpubox-cpu`. The create card states this in one line, inside the consent it already asks for, with no extra question.
  - **An existing cluster** (`--eks`, or a deploy needing a gpubox pool on a cluster gpubox didn't make): gpubox adds its tainted pools (below) and ignores the cluster's own pools. It doesn't list them, ask about them, or change, disable or delete them. The human: "if that is the case, when we patch existing cluster, we don't need to care about their current pool". The usual consent card names the two pools it adds and their cost, and there is no pool option.
- **gpubox's pools are tainted (human, 2026-10-27: "we should put taint to our pool so it doesn't get schedule unwantedly. so we don't need to touch existing pools"):** `gpubox-cpu` carries `gpubox/pool=cpu:NoSchedule`, and `gpubox-gpu` carries `gpubox/pool=gpu:NoSchedule` as well as `nvidia.com/gpu`. Only gpubox's own pods tolerate them, and those pods also select the pool by `karpenter.sh/nodepool`: Ray heads and workers, and on a gpubox-made cluster the KubeRay operator. So another team's pods never land on gpubox nodes, and gpubox's pods never land on theirs. Karpenter keeps the two pools' capacity apart.
- **Spot (human, 2026-10-27: "remember to support spot instance in the pool too", replaced 2026-10-28 by "Four gpubox node pools; spot is the workers' opt-in" below):** following the maintainer's production `cpu-mixed-node-pool` and `gpu-mixed-node-pool`, both gpubox pools allow `karpenter.sh/capacity-type In [on-demand, spot]`. So there is no separate spot pool, and the `gpubox/pool` taints are unchanged. Placement decides per pod:
  - The **Ray head** always selects `on-demand`. It holds GCS, the Serve controller and a proxy, and the human's setup keeps it off spot too.
  - **Workers** accept spot and on-demand by default, with no option (human, 2026-10-27: "for core infrastructure like head node, run on-demand and do-not-disrupt, but for other node, it is fine to have mixed between spot and on-demand"). Karpenter takes the cheaper offer and falls back to on-demand, and gpubox spreads replicas (`max_replicas_per_node: 1`) so an interruption takes one replica, not the app. Core pieces (the Ray head and, on gpubox clusters, the KubeRay operator) select `on-demand` and carry `karpenter.sh/do-not-disrupt`. Workers keep `do-not-disrupt` too, so consolidation never cuts a replica mid-request. A spot reclaim is AWS's and still happens.
  - Spot interruptions are Karpenter's to handle (Auto Mode drains on the 2-minute notice). The plan and card price spot workers as "up to the on-demand rate", since spot prices move.
  - The skill says workers may run on spot, and what that means for availability and price. The test tier records each worker's capacity type and drives one spot interruption, via the FIS spot-interruption action or a cordon and drain, to show the app keeps serving.
- **PriorityClasses go with the pools (human, 2026-10-27: "also the priorityClass too, don't forget that"):** the classes from earlier today (`gpubox-head` 200000, `gpubox-worker` 50000, `preemptionPolicy: Never`, already built in M4e) extend in two ways:
  - On an **existing cluster**, gpubox makes the two classes when it adds its tainted pools, as part of the same consent. Its Ray pods use them there too, not only on gpubox-made clusters, and a user's `[eks] priority_class_name` still wins.
  - The **KubeRay operator** on gpubox clusters runs as core infrastructure, with `gpubox-head`'s class, on-demand and `do-not-disrupt`, beside the Ray head.
  - Workers keep `gpubox-worker`. Under node pressure, Kubernetes evicts gpubox's core pods last and its workers before them. Neither ever preempts another team's pods.

## A HyperPod GPU worker fits its node's free room (M4e, hyperpod try 7, 2026-10-27)

- On a HyperPod group, other pods already ask part of each node: HyperPod's agents, the CNI, Kueue and the observability add-on's DaemonSets. In try 7 a ml.g5.xlarge node had about 2.47 CPU free, so the catalog-sized worker (3 CPU, 12 GiB) stayed Pending.
- The plan now reads the worker type's nodes and their pods (read-only, cluster-wide). It takes each Ready node that isn't cordoned, that HyperPod marks Schedulable and that has the GPUs free. Its free room is allocatable less what the node's running pods ask, counted as the scheduler counts them: containers plus sidecars, or a bigger init container. The plan leaves out this deployment's own pods. The GPU worker asks the smaller of the catalog size and the emptiest node's free room, floored to whole CPUs and GiB. The plan refuses a worker below 1 CPU and 4 GiB (`hyperpod-no-room`), naming the group, what's free and what's needed.
- No Ready node to measure, as with a Karpenter group at zero, keeps the catalog size. Nodes or pods that can't be read also keep it, with the `hyperpod-room-unread` warning. vLLM's sizing reads only the GPUs, so its engine kwargs don't change. A Ray app's `GPUBOX_CPUS` follows the fitted CPUs. Plain EKS and Auto Mode are unchanged: Karpenter makes a node of the right size there.
- **No ECR copy of the KubeRay operator once clusters have NAT (human, 2026-10-27: "with nats i think ecr would be unnecessary"):** the per-cluster `gpubox-<id>-operator` repository and its copy step existed only because endpoint-only clusters couldn't reach quay.io. With NAT, the nodes pull the operator image straight from upstream, pinned by the same digest. `cluster create`, delete and the reaper drop the repository. The ECR interface endpoints go too (human, 2026-10-27: "still, please use nats for this"): images pull over NAT, so the cluster has no interface endpoints. The free S3 gateway endpoint stays. ECR serves image layers from S3, so most of a multi-GB pull still avoids NAT data charges.


## The NAT network change: worker's rulings (M4h, 2026-10-27; the human may override)

- **Endpoints:** only ECR api/dkr (held to the account's principals) and the S3 gateway stay. STS, EC2, EKS, EKS Auth, SageMaker API, Logs, SSM, SSM Messages, EC2 Messages and, with `--hyperpod`, Prometheus remote write go through the NAT. The private EKS API needs no endpoint, because EKS's own private hosted zone answers its name. The SSM tunnel's agent reaches SSM over the NAT.
- **Billing:** each NAT's Elastic IP bills as a public IPv4 address ($0.005/h), so the card's NAT line is $0.05/h each. NAT data ($0.045/GB) is its own card line, not part of the hourly sum. The rates live in `spec.FIXED_RATES` with the other cluster parts.
- **`--vpc`:** gpubox makes no endpoint there (private DNS would clash with endpoints the VPC may have, and its NAT reaches ECR) and no S3 gateway (that would add routes to the person's tables). The plan picks and checks the two subnets read-only before it makes anything. A resume doesn't move the cluster to another VPC.
- **A gpubox-made cluster** is known by this machine's index or by the EKS cluster's own tags (the stack's `gpubox:app` and `gpubox:deployment`, its name `gpubox-<deployment>`). So a deploy from any machine uses its pools and classes. A cluster gpubox didn't make keeps today's placement.
- **Mirror kept:** gpubox still copies the KubeRay operator (and HyperPod's device plugin) by digest into ECR, because the copy pins the digest the post-renderer swaps in. NAT makes it optional, not wrong. To drop it is its own change. (Dropped 2026-10-28 with the ECR endpoints: see the NAT section.)
- **Not built in this change:** `--hyperpod TYPE:N --eks <existing cluster>`, and gpubox's pools and classes on a cluster it didn't make. Both need an ownership record for add-ons and pools on someone else's cluster, so that delete removes only gpubox's. `max_replicas_per_node: 1` is also not built (one replica today, and M4g's autoscaling adds it).

## The CloudWatch add-on on every gpubox cluster (M4h, human 2026-10-27/28)

- **Ruling:** "can you add cloudwatch addon for me too. Check the maintainer's production setupInfrastructureCDK to see how i set it up." Every cluster gpubox creates gets `amazon-cloudwatch-observability`, as the maintainer's production setup does. Its parts: a Pod Identity role for `amazon-cloudwatch/cloudwatch-agent` with `CloudWatchAgentServerPolicy`, made before the add-on, `resolveConflicts` OVERWRITE, Fluent Bit's HTTP server on 127.0.0.1, and auto-instrumentation off.
- **Log retention:** application 30 days, and dataplane, performance and host 7 days. The stack owns the groups, so delete takes them (host is there because Fluent Bit writes there too).
- **Scheduling:** the agent and Fluent Bit DaemonSets tolerate every taint, so they reach all nodes. The operator and kube-state-metrics tolerate `gpubox/pool=cpu`, so they share the KubeRay operator's node instead of starting a system-pool node.
- **Billing:** there is no hourly fee. CloudWatch bills metrics and Logs GB ingested and stored (card line `CARD_CLOUDWATCH`).
- **Limit:** a resumed create on a stack made before this change gets no role or association; delete and recreate such clusters.
- **With `--hyperpod` (human 2026-10-28: "may be amazon-cloudwatch also conflict with the hyperpod observability", then chose "keep both, split" over CloudWatch-only and CloudWatch-logs-only):** the two add-ons split the work, so nothing runs twice where it matters. HyperPod observability keeps the GPU (DCGM) and Neuron exporters and sends to Prometheus. The CloudWatch add-on keeps the logs (Fluent Bit) and Container Insights, with its `dcgmExporter` and `neuronMonitor` off. Checked on the live try-8 cluster (2026-10-28): HyperPod's `hyp-obs-dcgm-exporter` runs on the ml.g5 node with embedded DCGM and collects 5 `DCGM_FI_PROF_*` profiling counters. CloudWatch's exporter affinity lists `ml.g5.xlarge` among its 62 `ml.*` types. So without the switch two DCGM instances would profile the same GPU. HyperPod's own logs stay on. Its node collector's logs pipeline takes only OTLP (training-job events to `/aws/sagemaker/Clusters/...`), not container logs, so it does not double Fluent Bit. Both still run a small kube-state-metrics and node exporter, and each one feeds its own backend. That duplicate is only CPU. Plain Auto Mode clusters run only the CloudWatch add-on, with its own GPU exporter.
- **Log groups exist from the start (human 2026-10-28: "i don't see it write to this log group ... performance ... does not exist").** The human's report came from hyperpod try 9's cluster, made from the m4e branch, which has no CloudWatch add-on at all. Checked: its add-ons are HyperPod observability, task governance, GuardDuty and the four HyperPod node add-ons, and it has no `/aws/containerinsights/<cluster>/` group. On the m4h branch the stack makes all four groups before the cluster (the maintainer's production does the same with LogRetention after the add-on), so Container Insights' pages find them at once. The real tier now waits for streams in both `application` and `performance`.
- **No S3 endpoint policy (human 2026-10-28: "i don't know why you would need s3 bucket but not pull it directly". Their own EKS VPC, checked read-only: S3 and DynamoDB gateway endpoints with the default allow-all policy, a NAT per AZ, private /19 subnets per AZ).** The nodes pull images directly over the NAT. A gateway endpoint's route takes every S3 call in the region. So the policy that allowed only gpubox's buckets and ECR's layer bucket blocked anything else that lands on S3: quay.io's in-region layer redirect (m4h try 2's operator pull) and any bucket the person's own code reads. The gateway stays (free, and ECR layers skip the NAT's per-GB charge) with AWS's default policy. IAM and bucket policies still decide who may read what. Replaces the gateway-policy rule (review M1) and the brief quay.io bucket entry (6caedbf).

## The cluster stack in AWS CDK, generated in the repo (M4h, human 2026-10-28)

- **Ruling:** the hand-written `cluster.yaml` was error-prone. Re-express it in AWS CDK, in TypeScript, generated in the repo and committed (`infra/`, `make synth`). gpubox keeps deploying the committed template with plain CloudFormation exactly as before, so users installing gpubox with pip need no Node.js and no `cdk bootstrap`.
- **Why TypeScript, not Python CDK:** Python CDK also needs Node.js, because jsii runs the TypeScript library in a Node process. So it would not spare developers Node, and gpubox's dashboard already uses Node for developing. TypeScript is also CDK's own language and the maintainer's production setup.
- **Shape kept (replaced for the cluster stack on 2026-10-28, "High-level CDK constructs with their defaults" below):** every logical ID, parameter, condition and output is unchanged. So existing stacks update in place, and `spec.template_for`, `private_problems` and the tests read the same resources. That means L1 resources only: `ec2.Vpc` would give each NAT-only subnet its own route table and its own tags. The synth is asset-free and bootstrap-free (`BootstraplessSynthesizer`, no version reporting or path metadata, no custom resources). A semantic diff of the old file and the generated one shows no difference beyond key order and `DependsOn` written as a sorted list.
- **Testing (human 2026-10-28: "the testing can be more simple. we can try to deploy and evaluate the template like the maintainer's production setupInfrastrctureCDK"):** jest in `infra/` checks the template's privacy invariants and that the committed file is fresh (`make test-infra`, in `make test-tooling`). The stack tier (`make test-stack`) deploys the template alone and checks the live resources read-only. The Python unit tests on the template stay: they run without Node and test `private_problems` itself.
- **The account setup stack too, and one folder for every template (human 2026-10-28: hand-written CloudFormation is error-prone. Every generated CloudFormation template lives in `src/gpubox/cfn/`, and infra/ writes only there):** the bootstrap stack that `gpubox bootstrap print` gives the user moved from the hand-written `src/gpubox/bootstrap/gpubox.yaml` to `infra/lib/bootstrap.ts`, generated to `src/gpubox/cfn/bootstrap.yaml`. `cluster.yaml` moved from `src/gpubox/targets/cluster/` to `src/gpubox/cfn/`. Same rules as the cluster stack: L1 resources directly under the stack, `BootstraplessSynthesizer`, long-form intrinsics, no metadata, assets or Lambdas. A semantic diff compares the old file and the generated one (resources by logical ID with Type, DeletionPolicy and Properties, parameters, conditions, outputs, and statement order too). It shows no difference beyond top-level key order and `!GetAtt Bucket.Arn` written in its list form. So existing stacks update in place and the version stays 0.14.0-draft. The YAML comments that explained statements are now comments in `bootstrap.ts`. `cloudwatch.yaml` stays in `targets/cluster/`: it is the add-on's config, not a template.

## High-level CDK constructs with their defaults, for both stacks (human 2026-10-28)

- **Rulings (all 2026-10-28):** "your infra/lib/cluster.ts are too primitive. why don't we use high level construct for vpc", "check the maintainer's production setupInfrastructureCDK and see what i am doing", "See, how i do role, vpc, eks etc", "for podAssociation, i also write sth on high level too", "check how i do the maintainer's production setupInfrastructureCDK and learn", "i don't want you to config this [availabilityZones, natGateways, subnetConfiguration, restrictDefaultSecurityGroup] ... just use the default", "don't set nats, subnet, or any funny flow you have. the default value from the high-level construct is good blueprint", "event s3 bucket CfnBucket, please avoid low-level construct", "remember to not touch or config it [the EKS pools]. Only add new pool on top", and "avoid function like this ... it will be the same as you just write the code itself" (one-line alias helpers).
- **One construct per concern, as the maintainer's production stacks, but inside one template per stack** (gpubox ships one CloudFormation file per stack): `infra/lib/network.ts` (`Network`), `cluster-eks.ts` (`Cluster`: aws-eks-v2's cluster and `FrameSg`), `ssm-host.ts` (`SsmHost`), `cache.ts` (`Cache`), `observability.ts` (`Observability`: the CloudWatch log groups and agent identity, and with `--hyperpod` the Prometheus workspace and collector role), `hyperpod.ts` (`HyperPodParts`: the lifecycle bucket and node role), `pod-identity.ts` (`PodIdentity`, `podRole`). Last comes `bucket.ts` (`privateBucket`, shared with the bootstrap stack). `cluster.ts` composes them by passing the VPC and the cluster. gpubox writes the calls inline, with no alias helpers.
- **The network is CDK's default `ec2.Vpc` blueprint**, with only two non-default things. The first is the S3 gateway endpoint (free, and ECR's image layers skip the NAT's per-GB charge). The second is the removal of eks-v2's `kubernetes.io/role/elb` tag from the public subnets (gpubox's nothing-public rule: no internet-facing load balancer can sit there). The defaults: 10.0.0.0/16 in the region's first two AZs (`Fn::GetAZs`), with a public and a private /18 per AZ. Each AZ gets one NAT gateway in its public subnet, and each private subnet routes through its own AZ's NAT. The S3 gateway is on every route table. **Consequences:**
  - **AZs:** the stack's `AzA` and `AzB` parameters are gone, and so is the AZ picking by instance-type offering. `Fn::GetAZs` lists the region's zones in alphabetical order, and only those with a default subnet when any zone has one. The CloudFormation reference adds that the order "isn't guaranteed" and can change when zones are added (read 2026-10-28). `gpubox cluster create` now runs a read-only preflight before CreateStack (`spec.stack_zones`, `spec.zone_problems`). It takes the region's available zones and the account's default subnets, then works out the same first two zones. It refuses (`no-zone`) when one of them is a zone EKS can't use (use1-az3). It also refuses when the first zone (the SSM host's and every HyperPod group's subnet) offers none of the cluster's types. The message names the zones and suggests `--vpc`. The preflight predicts CloudFormation's choice, but it can't force it.
  - **Public subnets map public IPs on launch** (the default). They hold only the NAT gateways and their Elastic IPs. `private_problems`, jest and the stack tier now check what matters instead. Nothing but the NATs lives in the public subnets. The EKS cluster (and through it Auto Mode's nodes), the SSM host and the cache use the private subnets only. The private subnets map no public IP. Only the public subnets route to the internet gateway. Each private default route goes to its own AZ's NAT. There is no `kubernetes.io/role/elb` tag. The EKS API is private. There is no address-range ingress, and no Lambda or custom resource.
  - **No flow logs** (they were "funny flow": not a default), so there's no flow-log group, card line or reaper handling.
  - **`restrictDefaultSecurityGroup`** is left at CDK's default, which is off without the feature flag, so there's no Lambda. The default group allows only traffic from itself, and nothing gpubox makes uses it.
- **EKS (aws-eks-v2 `Cluster`) with its defaults:** Auto Mode with both built-in pools (`system` and `general-purpose`) and eks-v2's own cluster role and node role. gpubox adds its own pools on top from Python. gpubox sets only the private endpoint, the private subnets, `FrameSg`, creator admin access and no self-managed add-ons. It also removes eks-v2's `KubectlReadyBarrier` SSM parameter, because only its kubectl constructs wait on it. There is no kubectl provider, no manifest and no Helm chart, so there is no Lambda. **No secrets KMS key:** EKS already envelope-encrypts Kubernetes API data with an AWS-owned key, and a customer key would bill $1/month and sit pending deletion for 7+ days after every delete. eks-v2's default node role carries `AmazonEKSWorkerNodePolicy` and `AmazonEC2ContainerRegistryReadOnly`, a little broader than the minimal pair gpubox had.
- **L2 everywhere a stable one exists:**
  - **Security groups:** `ec2.SecurityGroup`, with its default allow-all egress and `addIngressRule` from source groups only. `private_problems` accepts a source that is any security group of the template (`Ref` or `GetAtt GroupId`) or the template's EKS cluster group. The cache keeps source groups, which is tighter than the maintainer's production VPC CIDR.
  - **SSM host:** `ec2.Instance` with `MachineImage.latestAmazonLinux2023()`. That adds a template parameter with its own default, so gpubox passes nothing new. It also uses `ssmSessionPermissions` (its own role) and IMDSv2 required. There are two escape hatches, each with a one-line reason. The instance's `AvailabilityZone` is deleted, because the subnet places it, and with `--vpc` that is the person's own SubnetA. It also waits for its subnet's NAT route, because its agent reaches SSM through the NAT.
  - **Buckets:** `s3.Bucket` via `privateBucket`: BLOCK_ALL, `enforceSSL`, BUCKET_OWNER_ENFORCED, DESTROY. S3's default SSE-S3 encryption, not KMS: nothing gpubox stores needs a customer key, and KMS would add per-request charges and `kms:` grants to every reader. No `autoDeleteObjects`, because it adds a Lambda. gpubox's delete empties its buckets itself.
  - **Log groups:** `logs.LogGroup` with retention and DESTROY, not `LogRetention` (a Lambda).
  - **Roles:** `iam.Role`.
- **Still L1, because aws-cdk-lib has no stable L2:** `CfnServerlessCache` (ElastiCache Serverless), `CfnWorkspace` (Amazon Managed Prometheus), and `CfnPodIdentityAssociation` inside `PodIdentity`. The bootstrap roles' inline policies are also CloudFormation's own JSON set on the L2 role's `CfnRole.policies`, because L2 `PolicyStatement`s can't be CloudFormation-conditional (`Fn::If` on `HasBedrock` and `RequireIsolation`).
- **The bootstrap stack keeps its logical IDs** (`Bucket`, `TlsOnly`, `Role`, `RuntimeRole`, `TrainRole`), pinned with `overrideLogicalId`. Every one of those resources has a fixed name, so a new logical ID would make CloudFormation create a second resource with the same name and fail the update. A new bucket ID would also mean deleting the shared test stack's bucket and its `weights/` cache. And a replaced bucket policy's delete would remove the new policy too. The kept test stack therefore updates in place on its next run. What changes:
  - The bucket loses its explicit SSE-S3 setting (S3 applies the same default) and gains `UpdateReplacePolicy: Delete`.
  - The TLS-only statement takes CDK's shape (no Sid, `Principal: {AWS: "*"}`).
  - The operator role's trust statement loses its Sid.
  - Object ARNs are written as `Fn::Join` instead of `Fn::Sub`.

  A semantic diff shows every role policy is otherwise identical.
- **Cluster logical IDs:** CDK names them. Only `Vpc`, `SubnetA` and `SubnetB` are pinned (`spec.template_for` swaps them for the person's own with `--vpc`), and the outputs keep their names except `AutoNodeRoleArn`, which nothing read. `template_for` removes from every resource it keeps any `DependsOn` on a resource it dropped (eks-v2 makes the cluster wait for the whole VPC). There are no user cluster stacks yet.

## GCS fault tolerance on the cluster stack's ElastiCache Serverless cache (M4g, human 2026-10-27/28)

- **Rulings:** "GCS is necessary", "i use serverless elasticache", "remember when you run ray, always running on gcs", and "for ray deployment on eks, we would need cdk to config gcs too". So every gpubox-made cluster's stack (`infra/lib/cluster.ts`) has one `AWS::ElastiCache::ServerlessCache`, built like the maintainer's production `elasticache.ts`: engine `valkey`, named `gpubox-<id>`, TLS always on (Serverless has no plaintext), highly available across the stack's two subnets, deleted with the stack.
- **Where:** the two private subnets (`SubnetA`, `SubnetB`). With `--vpc` those are the person's two chosen subnets (`vpc_params`), so the cache stays in their private subnets. Its endpoint is reachable only inside the VPC.
- **Who may connect (security groups, not the VPC CIDR):** the cache's own group `CacheSg` allows TCP 6379-6380 (the endpoint and its reader port) from two groups only. The first is EKS's cluster security group, which Auto Mode nodes carry and which HyperPod nodes carry as their second group. The second is `FrameSg`, HyperPod's first. That is tighter than the maintainer's production VPC-CIDR rule. `private_problems` and jest refuse any address range.
- **Limits:** caps only, no floors, because a minimum bills even when idle. The caps are data 1 GB (GCS metadata is KBs to a few MB per Ray cluster) and 10000 ECPU/s (about 10 MB/s of 1 KB operations, ten times the floor AWS allows). The caps bound a runaway bill at about $0.17/h without throttling a healthy head.
- **Cost (aws.amazon.com/elasticache/pricing, us-east-1, read 2026-10-28):** Serverless Valkey bills $0.084 per GB-hour of data, metered at 100 MB at least, plus $0.0023 per million ECPUs (1 ECPU per KB read or written). The 100 MB floor, $0.0084/h (about $6 a month), is a fixed hourly cost, so it is in `spec.FIXED_RATES["cache"]` and on the card's hourly sum. ECPUs are a usage line (`CARD_CACHE`).
- **RayServices:** on a gpubox-made cluster the plan reads the stack's `CacheAddress` and `CachePort` outputs (read-only, and the stack has the EKS cluster's name), and the render sets `spec.rayClusterConfig.gcsFaultToleranceOptions.redisAddress: rediss://<address>:<port>`. The lint accepts only an ElastiCache `rediss://` address and no other GCS field. Nothing else is needed, as checked against KubeRay v1.7.1's source (the pinned operator is v1.7.0):
  - KubeRay sets the head's `RAY_REDIS_ADDRESS`, and its `RAY_external_storage_namespace` to the RayCluster's UID. So each RayCluster, including a `NewCluster` upgrade's new one, has its own namespace in the shared cache.
  - Workers get `RAY_gcs_rpc_server_reconnect_timeout_s=600`, so they wait out a head restart.
  - On delete, KubeRay's `ray.io/gcs-ft-redis-cleanup-finalizer` runs a `<cluster>-redis-cleanup` Job built from the head's pod template. It has the same pool, tolerations and security groups, so it reaches the cache, and it connects with `use_ssl` for `rediss`. The Job has a 300 s deadline, and the finalizer goes once the Job finishes either way, inside `gpubox down`'s 600 s wait.
- **A stack from before this change** has no outputs for the cache. The plan warns `gcs-off`, and the app runs without GCS FT. A resumed create doesn't update the template, so delete and recreate such clusters (the CloudWatch add-on's limit).
- **Known limit:** a cluster gpubox didn't make gets no cache, and its RayServices run without GCS FT, as before. Making a cache in someone else's VPC needs the ownership ledger (what gpubox added to their cluster, so delete removes only that), which will add it. This replaces two points of the 2026-10-27 "Always on" note above: the cache for existing clusters, and k3d's stand-in Redis. Local tiers get no address and render as before.
- **Test (written, not run):** the stack tier checks that the cache is available, in the private subnets, with its caps and only its two source-group rules. `test_auto.py`'s CPU rung checks the address, deletes the head pod and needs `gpubox invoke` to answer within 5 minutes.
- **Green as a tier the same day**, once the Elastic IPs returned: `make test-cluster`, 33 passed in 2 h 31 m 39 s,
  then its own cluster delete and `reap --verify` with `"left": []`. The tier's `head_restart` evidence: **105 calls,
  44 during and after the head pod's delete, 0 failures**. `cluster create` built the cluster, and no one patched it
  by hand, so this also proves the create path. It took 2 AZs (the Elastic IP headroom), and the privacy
  sweep found a NAT per zone alone in its NAT-only subnet and nothing public.
- **Measured by hand 2026-11-18 (the tier could not run: us-east-1 Elastic IPs 5/5, and every cluster test makes its
  own cluster).** On the existing cluster, a blank CPU echo with `idle = "off"` and one warm replica:
  `redisAddress` was the stack's own `CacheAddress`/`CachePort` exactly, `excludeHeadPodFromServeSvc` was `true`, the
  head pod's `ray.io/serve` label was `false`, and the serve Service's endpoints were **the worker alone**. We then
  deleted the head pod under four clients in flight: **138 calls, 72 during and after the delete, all 72 answered,
  no failures**, with a new head Running in **12.4 s**. So GCS fault tolerance holds, and the head is genuinely off
  the traffic path. That holds with idle off, which is the condition the entry above already states.


## EKS replicas, the head off the serve Service, a head sized to the deploy (M4g, 2026-10-29)

The rest of "EKS production scale" above, as built:
- **The option** (superseded 2026-10-29: `[scale]` does it, see that entry): `[eks] max_replicas` (a whole number, 1 to 64, default 1. `config.EKS_MAX_REPLICAS` bounds a typo's node bill). Minimum replicas stay as before: 0 with idle on, 1 with idle off. `[scale] max` stays refused on EKS (`scale-not-on-eks`): it counts SageMaker instances, so its fix names `[eks] max_replicas`. The skill documents it (`references/eks.md`, **Replicas**).
- **Serve and KubeRay:** each scaled deployment's `autoscaling_config.max_replicas` is the option (`render.scaling(idle, most)`), and the worker group's `maxReplicas` follows it. Past one replica each deployment also gets Serve's `max_replicas_per_node: 1`. Serve implements it as a per-deployment synthetic node resource (Ray Serve docs, "Replica scheduling"). Both of Ray's autoscalers count it as present on a new node (`resource_demand_scheduler.py`, `v2/scheduler.py`). So each new replica asks for a worker node rather than a share of one worker. An LLM gets no `max_replicas_per_node`: Ray Serve LLM places each replica with a placement group, which Serve refuses beside it, and its replica takes the worker's GPUs anyway. At one replica the render is as before. The lint holds every scaled deployment's `max_replicas` to the group's `maxReplicas`, and requires `max_replicas_per_node: 1` past one. `target_ongoing_requests` is unchanged (2 for a Ray app, the sizer's for an LLM).
- **The head off the traffic path, with idle off only (differs from the plan text):** gpubox sets KubeRay's `spec.excludeHeadPodFromServeSvc` exactly when idle is off (RayServiceSpec, KubeRay API reference. `updateHeadPodServeLabel` keeps the head's `ray.io/serve` label `false`, so the serve Service lists only worker proxies). With idle on, a deployment at zero has no worker, and the head's proxy is the only endpoint. It takes `gpubox invoke`'s call under `wake = "traffic"` (a port-forward to the serve Service needs a pod behind it), and it takes any in-cluster caller's call. Serve wakes on it. KubeRay's RayService `Ready` also needs a serve endpoint. So the head stays in the Service with idle on, and the deploy's head still carries part of the load there. `gpubox idle off` and `idle on` set and drop the field with `min_replicas`. It sits outside `rayClusterConfig`, so the change is in place, not a new cluster. The lint requires it exactly when every scaled deployment keeps a replica.
  - Proposed, not built: keep the head out with idle on too, and have `gpubox invoke` at zero forward to the head pod itself (`kubectl port-forward pod/<head>`). In-cluster callers would then lose the wake on traffic, so that is the human's call.
- **The head's size (`render.HEAD_STEPS`), by the most workers:**

| Most workers | Head CPU | Head memory | Why |
|---|---|---|---|
| 1-4 | 2 | 4 GiB | Today's: S6's 1.4 GiB peak, and Ray 2.59's 30 s raylet wait needs 2 CPUs (hyperpod try 5) |
| 5-16 | 4 | 8 GiB | Twice that: hyperpod try 11 measured 4 CPU / 8 GiB starting the head a third faster |
| 17-64 | 8 | 32 GiB | Ray's large-cluster guide: "a good starting hardware specification for the head node is 8 CPUs and 32 GB memory" |

  The middle step is an interpolation, not a load measurement. The real tier runs only the first step. HyperPod's head pick asks for that size (`hyperpod.head_needs`), and the cards, the quota check and the unschedulable fix read it from the request.
- **`AUTOSCALER_MAX_NUM_FAILURES=inf`** (superseded 2026-10-29: removed, because only the v1 autoscaler reads it, and the human asked to fail fast rather than retry forever. See the autoscaler start wait below): on the autoscaler container (`autoscalerOptions.env`), not the head's Ray container. KubeRay runs `ray kuberay-autoscaler` there. Its Monitor reads the variable (`ray.autoscaler._private.constants`, `env_integer`, which maps `inf` to `sys.maxsize`), and exits after 5 exceptions by default. This changes the cluster hash, so an existing EKS deployment builds a new RayCluster at its next deploy. Until that deploy, `lint` refuses its `gpubox idle` (and a `start` once stopped), because plan.json's request no longer matches the render.
- **The card:** past one replica `eks-replicas` replaces the `eks-one-worker` line. It names the most workers, Serve's target, one replica per worker node, and that each worker past the first bills its node while it runs (the worker's ask, and the node price is the cluster's). It also names the head's size for that many workers. `eks-one-worker` now says `[eks] max_replicas` lifts it.
- **Known limits:** HyperPod's `hyperpod-karpenter` money line still says one worker node may be added. A static HyperPod group must hold `max_replicas` worker nodes itself. The plan checks room for one.
- **Test (written, not run):** `test_auto.py`'s `test_2a` runs an idle-off CPU echo whose call takes 1 s, with `max_replicas = 2`. The head is out of the serve Service. Under 8 calls in flight it gets a second Ready worker on a second node. The test then deletes the head pod under that load, and every call is answered. With no load it is back to one worker within 20 minutes, then goes down. It replaces test_2's head restart, so the module grows by about 25 minutes (the second node, then Serve's 600 s `downscale_delay_s`).
- **Green as a tier the same day**, once the Elastic IPs returned: `make test-cluster`, 33 passed in 2 h 31 m 39 s,
  then its own cluster delete and `reap --verify` with `"left": []`. The tier's `head_restart` evidence: **105 calls,
  44 during and after the head pod's delete, 0 failures**. `cluster create` built the cluster, and no one patched it
  by hand, so this also proves the create path. It took 2 AZs (the Elastic IP headroom), and the privacy
  sweep found a NAT per zone alone in its NAT-only subnet and nothing public.
- **Measured by hand 2026-11-18 (the tier could not run: us-east-1 Elastic IPs 5/5, and every cluster test makes its
  own cluster).** On the existing cluster, a blank CPU echo with `idle = "off"` and one warm replica:
  `redisAddress` was the stack's own `CacheAddress`/`CachePort` exactly, `excludeHeadPodFromServeSvc` was `true`, the
  head pod's `ray.io/serve` label was `false`, and the serve Service's endpoints were **the worker alone**. We then
  deleted the head pod under four clients in flight: **138 calls, 72 during and after the delete, all 72 answered,
  no failures**, with a new head Running in **12.4 s**. So GCS fault tolerance holds, and the head is genuinely off
  the traffic path. That holds with idle off, which is the condition the entry above already states.

## EKS's network-policy controller is on in every gpubox cluster (2026-10-28, hyperpod try 11)

- **Evidence:** hyperpod tries 3 and 11 failed a head pod on an Auto Mode node with "failed to setup network policy" (no sandbox for 15 min). On that cluster the `amazon-vpc-cni` ConfigMap said `enable-network-policy-controller: "false"`, and the vpc-cni add-on, made for the HyperPod nodes, writes it. There were no PolicyEndpoints at all, though `gpubox-test` has a NetworkPolicy. AWS's Auto Mode guide: policies need that key `"true"` (https://docs.aws.amazon.com/eks/latest/userguide/auto-net-pol.html). The try 10 API-reach spike (120/120 calls, policy on and off) had already ruled out the network path itself.
- **Change:** `--hyperpod` creates vpc-cni with `configurationValues {"enableNetworkPolicy": "true"}` (its schema's `VpcCni.enableNetworkPolicy`). A plain Auto Mode cluster, with no vpc-cni add-on, gets the ConfigMap `amazon-vpc-cni` with `enable-network-policy-controller: "true"`, applied with the PriorityClasses. The cluster then enforces a person's NetworkPolicies rather than half-applying them. Both tiers now assert the namespace's policy has its PolicyEndpoint.
- **Head size kept** at 2 CPU / 4 GiB. Try 11's head-start spike on Auto Mode with the 6.9 GB LLM image measured `ray start --head` at 14.5-15.9 s on c6a.xlarge (10.0-10.3 s at 4 CPU / 8 GiB on c6a.2xlarge). Every start was inside Ray's fixed 30 s wait. `import ray.serve.llm` is the slow import (23-37 s at 2 CPU, 17-20 s at 4). The production head size (M4g) is decided with load, not with this.

## The cluster stack is synthesized at create, in the user's account: three AZs (human 2026-10-28)

- **Rulings (all 2026-10-28):** the cluster VPC uses the construct's default AZ count (`ec2.Vpc`'s `maxAzs`, 3), not the 2 an environment-agnostic stack gets. "we should not just select azA or azB, we shouldn't config anything special". People choose another layout with the existing `--vpc`, and there is no `--azs`. "can we make synth work in our favor. we have access to the account anyway", so gpubox synthesizes the cluster stack at `gpubox cluster create`, in the user's own account and region. This reverses "users need no Node.js" for the cluster stack: **`gpubox cluster create` now needs Node.js 22.18 or later with npm** (a preflight `tool-missing` names the fix). The bootstrap stack stays committed and environment-agnostic.
- **How (no CDK CLI):** `aws-cdk-lib` alone does no context lookups. So the plan works out the zones itself, read-only, with the calls it already made (`describe_availability_zones`, `describe_instance_type_offerings`, `target.network_of`). It passes them under CDK's own context key, `availability-zones:account=<account>:region=<region>`. It passes only zones EKS can use (not `use1-az3`) that offer every type the cluster needs (`spec.zone_types`), by name, the first three (`spec.cluster_zones`). Fewer than two is `no-zone`, which suggests `--vpc`. The stack gets a real `env` from the person's session, so `ec2.Vpc` takes its default three AZs from that list, a NAT per AZ. `spec.stack_zones` and `spec.zone_problems` are gone, and so is the default-subnet guess at `Fn::GetAZs`. A synth missing that context fails instead of using CDK's dummy zones.
- **The synth:** `src/gpubox/targets/cluster/synth.py` runs `infra/bin/synth-cluster.ts` (Node's own type stripping) with the account, region and context. The wheel ships `infra/bin`, `infra/lib`, `package.json` and `package-lock.json` (pyproject's force-include). `aws-cdk-lib`, `constructs` and `js-yaml` are now `dependencies`, and the rest are dev. The first create runs `npm ci --omit=dev --ignore-scripts` into `~/.gpubox/cache/infra/<lock hash>`. A source checkout uses `infra/node_modules`. Each synth runs in a temp dir under `~/.gpubox/cache/infra` and removes it, so `cdk.out` (whose manifest names the account) never lands in the cwd or the repo. gpubox writes no `cdk.context.json`, because only the CDK CLI writes one. It still uses `BootstraplessSynthesizer`, with no assets, Lambdas, custom resources or lookups, deployed with plain CloudFormation. The parameters stay `Id`, `Bucket`, `Observability`.
- **Plan and approval:** the plan stores the zones (and, with `--vpc`, the picked subnets) in `cluster.json`'s `zones`, and hashes the synthesized body (`TemplateSha256`). The approval renders the plan again with the same reads, so the same doc and account give the same text. The synth is deterministic, and `synth._synth` caches it within a process, so the apply deploys exactly the approved render. A resume keeps the saved zones, so a stack update never moves the network. gpubox refuses a `cluster.json` without zones (a cluster an older gpubox planned) with `bad-config`: delete and create again.
- **Subnets as a list:** nothing is pinned to a subnet. The stack's `PrivateSubnets` output is every private subnet, comma-joined. HyperPod groups take them all. The SSM host takes `ec2.Instance`'s default placement (the first private subnet), so the `AvailabilityZone` deletion override is gone. No logical ID of the cluster stack is pinned any more (`Vpc`, `SubnetA`, `SubnetB` were pinned only for `spec.template_for`'s swap).
- **`--vpc` in the synth:** the `gpubox:vpc` context makes `Network` import the person's VPC and subnets (`ec2.Vpc.fromVpcAttributes`, the subnets' zones as the availability-zones context). So gpubox makes no network resource, and the Python template surgery (`template_for`, `OWN_NETWORK`, `vpc_params`, the `VpcId`/`SubnetA`/`SubnetB` parameters) is gone. `--subnets a,b[,...]` takes two or more subnets across two zones or more. Without it the plan picks the first passing subnet in each zone, up to three. Every chosen subnet's zone must offer every type, because the HyperPod groups use them all.
- **Cost:** gpubox's own VPC now bills three NAT gateways with their IPs ($0.15/h, was $0.10/h). The card counts the plan's zones.

## Cluster stack: eks-v2 and ec2.Vpc defaults, gpubox's own parts on top (human 2026-10-28)

- **Rulings (all 2026-10-28):** "i didn't do sth like this in my cluster", "I think we should use the default and add our things on top", "don't do random thing like that", "check best practice". Their own cluster (the maintainer's production setup `eks_cluster.ts`) is an eks-v2 `Cluster` with `endpointAccess` PUBLIC_AND_PRIVATE and no `bootstrap*` props. Asked about the endpoint, the human chose the default, public and private ("kubectl works with IAM from the user's machine; the SSM tunnel becomes optional. Checks/docs saying the API is private-only change. Nodes still reach the API privately"), then "we can explicitly set public and private. there is no issue with it". On add-ons: "if bootstrapSelfManageAddons will conflict then can you keep that setting false".
- **What `infra/lib/cluster-eks.ts` still sets:** the name, the version, the VPC and its private subnets, `FrameSg`, `endpointAccess: PUBLIC_AND_PRIVATE` (eks-v2's own default, `props.endpointAccess ?? EndpointAccess.PUBLIC_AND_PRIVATE` in aws-cdk-lib 2.275.0, written out as the maintainer's production setup does) and `bootstrapSelfManagedAddons: false`. The reason for the last one: `--hyperpod` creates the managed vpc-cni, kube-proxy and coredns, which self-managed copies from EKS would conflict with.
- **Removed, and why it was safe:**
  - `bootstrapClusterCreatorAdminPermissions: true`: eks-v2 passes it through unset, and EKS's API default is `true` (EKS API reference, `CreateAccessConfigRequest`). Same behaviour.
  - `defaultCapacityType: AUTOMODE`: eks-v2 treats unset as Auto Mode (`isValidAutoModeConfig`: `defaultCapacityType === undefined || == AUTOMODE`). Same template.
  - `endpointAccess: PRIVATE` is now PUBLIC_AND_PRIVATE. The API's public endpoint is IAM-authenticated. Private access stays on, so nodes' API calls stay in the VPC.
  - The `KubectlReadyBarrier` removal: eks-v2's SSM parameter stays in the template (it bills nothing, and only eks-v2's kubectl constructs wait on it). Jest no longer forbids `AWS::SSM::Parameter`.
  - The `kubernetes.io/role/elb` tag removal from the public subnets: gpubox only ever makes internal load balancers, and `private_problems` still refuses any load balancer in the template.
  - The `FrameSg` ingress rule from EKS's cluster security group: EKS's cluster group has an inbound All/All/Self rule (EKS user guide, "View Amazon EKS security group requirements for clusters"). Auto Mode's nodes and the control plane's ENIs carry it, and the HyperPod nodes carry it too, as their second group (`spec.create_cluster_request`'s `VpcConfig.SecurityGroupIds` = FrameSg and ClusterSg). So every pair of nodes already shares a group that admits itself.
- **Checks changed:** `spec.private_problems` asks for `EndpointPrivateAccess: true`, not `EndpointPublicAccess: false`, and drops the elb-tag check. jest, the stack tier and `test_hp_cpu.nothing_public` accept the public endpoint and still need private access. The cards say the API is public (IAM-authenticated) and private, and gpubox reaches it through its SSM tunnel. Everything else stays: nodes in private subnets, no public IP on a node, NAT-only public subnets, no 0.0.0.0/0 ingress, internal load balancers only. Replaces "The EKS API endpoint stays private" (NAT network, 2026-10-27) and the private endpoint, creator admin and `KubectlReadyBarrier` items of "High-level CDK constructs" above.
- **Not proven offline:** that HyperPod and Auto Mode nodes reach each other without the rule (the cluster tiers prove it).
## Four gpubox node pools; spot is the workers' opt-in (2026-10-28)

- **Rulings (human 2026-10-28):** "we should create all of our integration in the new pool like gpubox-cpu, gpubox-gpu. Also i think we should have 4 node pools, gpubox-cpu (only on-demand and use for critical component), gpubox-cpu-mixed (for on-demand and spot instances), etc", and "for important component like ray heads, kuberay don't use spot instance. also spot is opt out by default, user can config to opt in only on the worker". This replaces the 2026-10-27 spot bullet above (both pools spot-or-on-demand, workers on spot by default). The PriorityClasses (`gpubox-head`, `gpubox-worker`, non-preempting) and `do-not-disrupt` on every Ray pod and the operator are unchanged.
- **The pools** (`spec.cpu_nodepool`, `spec.gpu_nodepool`, `mixed=True` for the second of each kind), all on Auto Mode's default NodeClass, amd64 and arm64, `terminationGracePeriod` 1h, no `expireAfter`:

| Pool | `karpenter.sh/capacity-type` | Instances | Taints | Limit | Disruption |
|---|---|---|---|---|---|
| `gpubox-cpu` | on-demand | c/m/r, generation > 4 | `gpubox/pool=cpu:NoSchedule` | none | WhenEmptyOrUnderutilized, 5m |
| `gpubox-cpu-mixed` | on-demand, spot | c/m/r, generation > 4 | `gpubox/pool=cpu:NoSchedule` | none | WhenEmptyOrUnderutilized, 5m |
| `gpubox-gpu` | on-demand | any NVIDIA GPU type but `g7` (below) | `nvidia.com/gpu:NoSchedule`, `gpubox/pool=gpu:NoSchedule` | none (no cap, below) | WhenEmpty, 5m |
| `gpubox-gpu-mixed` | on-demand, spot | any NVIDIA GPU type but `g7` (below) | `nvidia.com/gpu:NoSchedule`, `gpubox/pool=gpu:NoSchedule` | none (no cap, below) | WhenEmpty, 5m |

- **Taints are per kind, not per pool:** a mixed pool carries its kind's `gpubox/pool` value. So one toleration (`pool_toleration("cpu")` or `("gpu")`) admits a pod to either pool of that kind, and its `karpenter.sh/nodepool` selector alone picks which. There is no new toleration, and no pod tolerating `cpu` can reach a GPU pool. (The GPU cap this once described is gone: "No GPU cap", below.)
- **What each workload uses (on a gpubox-made cluster):**

| Workload | Pool | Also |
|---|---|---|
| Ray head | `gpubox-cpu` (and `capacity-type: on-demand`) | `gpubox-head`, `do-not-disrupt`. Never follows `spot` |
| KubeRay operator | `gpubox-cpu` (and on-demand) | `gpubox-head`, `do-not-disrupt` |
| CloudWatch add-on's operator and kube-state-metrics | `gpubox-cpu` (and on-demand), now selected: the toleration alone would admit them to `gpubox-cpu-mixed` | `do-not-disrupt` (pod annotations). The add-on's DaemonSets still run on every node |
| CPU worker | `gpubox-cpu`, or `gpubox-cpu-mixed` with `[eks] spot = true` | `gpubox-worker`, `do-not-disrupt` |
| GPU worker | `gpubox-gpu`, or `gpubox-gpu-mixed` with `[eks] spot = true` | `gpubox-worker`, `do-not-disrupt`, `nvidia.com/gpu` toleration first |
| A HyperPod worker | its HyperPod group, as before | `spot` does nothing (`spot-unused`) |

- **`[eks] spot`** (bool, default false. `"yes"` or `1` is `bad-config`): moves the deployment's workers alone to the mixed pool of their kind. Karpenter takes the cheaper offer and falls back to on-demand, so a worker bills up to the on-demand rate. The plan says it (`eks-spot`: the pools, the price bound, the 2-minute reclaim, the head staying on-demand). On a cluster gpubox didn't make, or for a worker on a HyperPod group, the cluster's own pools place it and the plan says `spot-unused`. A changed `spot` changes the worker's node selector, so the redeploy is a new RayCluster. `gpu-pool-excludes` names `gpubox-gpu-mixed` for a spot worker.
- **With Auto Mode's `general-purpose` pool back on** (the cdk-vpc branch enables `general-purpose` and `system`): on a gpubox-made cluster the head, the operator and the workers still select gpubox's pools by `karpenter.sh/nodepool`. So nothing of gpubox's lands on `general-purpose`, and no `amd64-pool-unseen` warning shows (unit test with both built-in pools listed).
- **Resumes and deletes:** a resume of a cluster made before this change adds the two mixed pools. A `--no-gpu` resume deletes whichever GPU pools the ledger has live. `cluster delete` takes all four with the EKS cluster. `gpubox status` lists every pool.
- **Skill:** `references/eks.md` names the four pools and `spot = true` (what it does, that it bills up to on-demand, the reclaim notice). The pack's byte budget was full, so a few of eks.md's sentences were tightened to make room.
- **Test (written, not run):** `test_auto.py` checks the card's pool lines and status's four pools. It checks that the CPU rung's head and worker both run on on-demand `gpubox-cpu`. A new rung checks that a `spot = true` echo's worker lands on `gpubox-cpu-mixed` while its head stays on `gpubox-cpu` on-demand.

## The GPU pools take any NVIDIA GPU; `--gpu` is the cap; the app names its node (2026-10-28)

- **Rulings (human 2026-10-28):** looking at a test `gpubox-gpu-mixed` whose one instance requirement was `eks.amazonaws.com/instance-family In [g4dn]`: "it is too limited. should we always use g or p instead? and when we launch the request, we then specify nodeSelector so we can create the worker node that we want". Then: "make it match all the gpu model if possible, i only know p and g. may be there are more". Their own cluster's GPU pool (the maintainer's production `default_nodepools.yaml`) requires `eks.amazonaws.com/instance-category In [p, g]`, amd64 and arm64, tainted `nvidia.com/gpu`.
- **The pools** (`spec.gpu_nodepool`, both `gpubox-gpu` and `gpubox-gpu-mixed`) require `eks.amazonaws.com/instance-gpu-manufacturer In [nvidia]` and `eks.amazonaws.com/instance-family NotIn [g7]` (`UNSUPPORTED_FAMILIES`, [A5]). Taints, the `nvidia.com/gpu` limit, disruption, capacity type and arch are as before. Both labels are on the EKS Auto Mode supported-labels list (EKS user guide, "Create a Node Pool for EKS Auto Mode"). The pools name the GPU maker, not `instance-category In [g, p]`, because that matches every NVIDIA GPU type whatever its letter, and only those. They take NVIDIA only, because Auto Mode's default NodeClass ships the NVIDIA driver and device plugin, and gpubox's taint, toleration and limit are `nvidia.com/gpu`. An AMD type (g4ad) would get no driver, and Neuron (inf, trn) is an accelerator (`instance-accelerator-*`), out of scope.
- **`--gpu MAXGPUS`** (1-64, default 1) is the cap only: each pool's `nvidia.com/gpu` limit, the cost bound. The FAMILIES:MAXGPUS form is gone (`--gpu g6:1` is a UsageError that says to name the node in `[eks] node_selector`). cluster.json's `gpu` is `{"max": N}`. gpubox accepts an older file's `types` and ignores it, because no code reads it and that is the smaller change. So a resume re-applies the pools in the broad shape. The status schema's `gpu_pool` requires only `max`.
- **How the worker's node is chosen:** gpubox never picks an EC2 type for an EKS worker. The worker group carries `[eks] node_selector` (`render.py`), as before. An app that names `node.kubernetes.io/instance-type: g6e.xlarge` (or `eks.amazonaws.com/instance-family: g6e`, or a GPU name) gets that node, because Karpenter intersects the pod's selector with the pool's requirements. An app that names none gets the cheapest NVIDIA type that holds the pod's `nvidia.com/gpu`, CPU and memory requests (`render.worker_resources`). The LLM path still needs the GPU named (`gpu-unknown`), since vLLM sizes its cache from the GPU's memory.
- **`gpu-pool-excludes`** now warns only for more GPUs than the cap (asked, or on the named type), a `g7` type or family, or no pool. A worker with no type named fits.
- **Card and status:** "GPU pools gpubox-gpu and gpubox-gpu-mixed (any NVIDIA GPU type but g7; at most N GPU(s) each): $0 until a GPU worker runs, then up to $X/h (TYPE) each". The ceiling is the dearest catalog GPU type (`spec.pool_rows`: every catalog GPU row, all NVIDIA, but g7) whose `max // gpus` nodes bill most (at a cap of 1, g6e.16xlarge, about $8.49/h with the fee). It is a bound, not the expected bill.
- **Quota check:** the EC2 On-Demand vCPU quota of each letter the catalog's pool types start with (`EC2_QUOTAS`: G and VT for g, P for p. gpubox checks no letter it doesn't name), each needing its smallest node's vCPUs (g: 4, g4dn.xlarge). The letters come from the catalog, not a list. The quota names per letter are EC2's and stay in `EC2_QUOTAS`. Both are warnings, as before: an account with no P quota sees a P line, which is true, because a p node can't launch there.
- **Zones:** the GPU pools no longer narrow the cluster's zones (`spec.zone_types` drops them, and Karpenter picks a zone that offers the worker's type). Only HyperPod groups' types and the SSM instance's do, so `cluster_zones` and `vpc_subnets` match exact types, with no wildcard.
- **Tests:** unit tests for the pool shape, the flag, the cap-only warning, the quotas and the worker's selector on a gpubox cluster. `make test-cluster` creates with `--gpu 1`. Its GPU apps already select `g4dn.xlarge`, so the run still launches only g4dn. The excludes rung now asks `g4dn.12xlarge` (4 GPUs over the cap of 1). **Not proven offline:** that Auto Mode accepts `instance-gpu-manufacturer` in a NodePool and launches the selected type from it (the cluster tier proves it).

## No GPU cap: the account's EC2 quotas bound the GPU pools; several models on one cluster (2026-10-28)

- **Ruling (human 2026-10-28):** "don't do gpu cap. it is up to the account to do that". This replaces `--gpu MAXGPUS` (the section above).
- **The pools:** `gpubox-gpu` and `gpubox-gpu-mixed` (`spec.gpu_nodepool`) have no `limits`. The account's EC2 On-Demand (and spot) vCPU quotas are their one bound. Requirements, taints and disruption are unchanged.
- **The flag:** `--gpu` is gone. The GPU pools are on by default, and `--no-gpu` makes none (the HyperPod tiers use it). `--gpu` given is a UsageError: "the GPU pools have no cap; the account's EC2 quotas bound them". cluster.json's `gpu` is `true` or `false`. An older file's `{"max": N}` or `{"types", "max"}` reads as on, and gpubox ignores its values (`spec.load`). A resume follows `--no-gpu` as a create does: on without it. So a cluster made with `--no-gpu` gets its GPU pools from a resume without the flag (the `gpu-pool-excludes` no-pool fix says so). They bill $0 until a GPU worker runs.
- **Card:** "GPU pools gpubox-gpu and gpubox-gpu-mixed (any NVIDIA GPU type but g7): $0 until a GPU worker runs, then each node launched bills its EC2 rate plus Auto Mode's fee; no cap: your account's EC2 quotas bound them". No $ ceiling (`pool_ceiling` is gone). Status drops `gpu_pool` (the schema too), and its pool line names the types only.
- **Kept:** the plan's EC2 vCPU quota checks (`EC2_QUOTAS`), still warnings, now the only bound gpubox shows. `gpu-pool-excludes` keeps its `g7` and no-pool branches. The "more GPUs than the cap" branch is gone, so a 4-GPU or 8-GPU worker on any NVIDIA type fits.
- **Several models on one cluster:** the human liked that each `gpubox deploy --on eks` is its own RayService. `gpubox cluster delete` now refuses `cluster-in-use` at its plan too (`target.refuse_in_use`, the same check the apply runs). The refusal names every EKS deployment this machine has on the cluster. So gpubox never asks the person to approve a delete that the apply would refuse.
- **Tests:** unit tests for the pool with no limits, the `--gpu` refusal, `--no-gpu`, old cluster.json files, the resume, the card line, the excludes warning and the plan-time `cluster-in-use`. `test_auto.py` (written, not run): the person who made the cluster deploys the echo app (test_2) and the spot echo (test_2b), in their HOME, the confined context, and both stay up. test_2c then checks that both RayServices exist together and that both answer `gpubox invoke`. It also checks that `gpubox cluster delete` is refused at its plan with `cluster-in-use` naming both, and it then downs both. Their module fixtures down whichever is still up on any exit path. The excludes rung asks `g7.2xlarge` now (4 GPUs no longer warn). The frame creates with no GPU flag.

## Tracing per workload, on by default, through the CloudWatch add-on (human 2026-10-29)

The human: "i remember the cloudwatch has auto-instrumentation too right? may be we can do sth and make it works well. but i don't want to turn on for everything, so in case of the maintainer's production setup i set the otel on the service or component that i want", then "tracing should be on by default, not off".

- **Per workload:** every RayService gpubox renders for EKS and HyperPod carries `instrumentation.opentelemetry.io/inject-python: "true"` on both pod templates (`render.TRACING`). The head gets it too: its Serve proxy takes requests, alone while the worker is at zero. "true" names the add-on's own default Instrumentation. The lint refuses any other value, so a plan can't point a pod at another namespace's Instrumentation (which can inject any env). gpubox never annotates a namespace.
- **Nothing else gets injected:** `cloudwatch.yaml` keeps the empty `autoAnnotateAutoInstrumentation` lists and now sets `manager.applicationSignals.autoMonitor.monitorAllServices: false`. The operator's code (`pkg/instrumentation/auto/util.go`) treats empty autoAnnotate lists as "disabled" and falls back to Auto-monitor, and v6.7.0's schema defaults `monitorAllServices` to true. That would annotate every Deployment, StatefulSet and DaemonSet behind a Service. A cluster created before this keeps its add-on config (the create step makes the add-on once).
- **`[eks] tracing = false`** turns it off (`config.EksConfig.tracing`, default true, and gpubox writes back only `false`). A change either way changes the pod templates, so the next deploy is a NewCluster.
- **Env, with tracing on:** `OTEL_SERVICE_NAME=<deployment>`, `OTEL_AWS_SERVICE_EVENTS_ENABLED=false` and `OTEL_PYTHON_DISABLED_INSTRUMENTATIONS=grpc_client,grpc_server,grpc_aio_client,grpc_aio_server,aiohttp-client,fastapi`.
  - Without the service name, the operator names the service after each pod: a RayCluster pod has no Deployment owner, so it falls through to `k8s.pod.name`.
  - ServiceEvents (on by default with Application Signals) logs deployment events from every Ray process. When the agent doesn't answer, each process also waits about 13 s at exit (measured).
  - The gRPC and aiohttp-client instrumentations only traced Ray's own GCS polling and dashboard calls (29 spans a minute on an idle head, measured).
  - **No `fastapi` (spike 2026-10-29):** its `_InstrumentedFastAPI` wrapper can't be pickled, and `serve.ingress` pickles the app. So Ray Serve LLM's OpenAI app failed to build (`cannot pickle '_thread._ThreadHandle'`), and an LLM never served with tracing on. gpubox's own server span (`serve_runtime/ingress.py`) is unaffected.
  - **No `OTEL_RESOURCE_ATTRIBUTES`:** the operator sets the `k8s.*` attributes itself, and Application Signals' default Environment is already `eks:<cluster>/<namespace>`, so setting `deployment.environment.name` would only rename it.
- **The worker's readiness probe runs `python -I`:** the exec probe inherits the injected `PYTHONPATH`, and loading the SDK takes 1.1 s (ray-cpu) to over 2 s (ray-llm, which timed out at the probe's 2 s) per start. `-I` skips `PYTHONPATH`: 60-70 ms on both.
- **A server span per request in the runtime** (`serve_runtime/ingress.py`): Ray Serve's proxy is raw ASGI and makes no span, so a plain Ray app gave Application Signals no request at all. The span is named for the method and the contract's route (the method alone off the contract), carries `http.status_code` and joins the caller's `traceparent`. It uses the OpenTelemetry API that both pinned Ray images ship (1.45.1), imported per request, because the CLI imports this module too. It is a no-op where no SDK is set up (SageMaker, an un-annotated pod).
- **Application Signals discovery:** `gpubox cluster create`'s plan reads whether the service-linked role `AWSServiceRoleForCloudWatchApplicationSignals` exists (iam:GetRole). If it doesn't, the plan asks for StartDiscovery (request kind `app-signals`, its own card line), and the apply calls it first. It is account-wide, so gpubox never ledgers it and no delete undoes it. Shortcut: the role is account-wide, while discovery is per region. gpubox has one region today.
- **A user's own cluster without the add-on:** the annotation does nothing. The plan says so (`eks-tracing-addon`). On a gpubox cluster it says what tracing bills (`eks-tracing`).

## Training on EKS: Ray Train on one KubeRay RayJob (spec 2026-11-06 B)

- **A target of its own, `eks-training`** (`gpubox train init --on eks`), with `[train]` and `[eks]`. Every dispatch keys on the target name, and `eks` means "a serving RayService" everywhere. `sagemaker-training` set the pattern. `config.TRAININGS` and `EKS_TARGETS` name the two groups.
- **K8sJobMode, not SidecarMode.** SidecarMode runs on KubeRay 1.7.0, with its `ray-job-submitter` container in the head pod. But a driver that ends before the workers are up (an import error, a typo) leaves the head pod unready, and the RayJob stays `Initializing` until `activeDeadlineSeconds`. The nodes then bill up to the max runtime (k3d, 2026-11-06). KubeRay's submitter Job starts only once the cluster is up. gpubox renders its pod template (its labels, the head's placement, one hardened container, KubeRay's own command, `backoffLimit: 0`). It sets `shutdownAfterJobFinishes` with `ttlSecondsAfterFinished: 0`, so the RayCluster goes as the run ends. The RayJob and its submitter pod stay until `down`, so status and the driver's log stay readable.
- **One worker group of `[train] nodes` fixed pods**, each asking its node's GPUs (all of them) and, with `[eks] efa`, its EFA devices. The head is CPU only (no GPU, no autoscaler token). Ray Train runs one worker per GPU (one per node on CPU, on all its CPUs). More than one node needs a GPU type with EFA and `[eks] efa` (`train-nodes-need-efa`), as SageMaker's.
- **S3 mode only** (`eks-train-needs-s3`): the dataset goes under the deployment's own `bundles/eks/<id>/<digest>/`, so the Pod Identity role reads nothing new. It writes only `runs/<id>/*` (`bootstrap print --eks` adds `s3:PutObject` there for a run). Rank 0 writes `runs/<id>/<job>/output/model/`, SageMaker's layout, so the gate reads `eval.json` the same way. The RayJob's name hashes its spec without the output prefix, which then names it.
- **pyarrow is vendored** (`eks-train-needs-pyarrow`): `import ray.train` needs it and the pinned Ray images lack it (k3d, 2026-11-06). `train init --on eks` pins `pyarrow==21.0.0` in `requirements.txt`, so it rides the run's vendored deps.
- **The driver** (`gpubox_train.py`, from `src/gpubox/train_driver.py`): a TorchTrainer whose loop sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE` and their `GPUBOX_*` names, then runs `train.py`'s `main()`. Ray Train v2 runs the loop off the main thread, where `signal.signal` raises, so the driver keeps the handler there (k3d). Its storage path is the pods' `ray-tmp` emptyDir: the default `~/ray_results` isn't writable, and a local path per node works while nothing reports checkpoints (k3d).
- **On demand only** (`eks-train-no-spot`, `[train]` or `[eks]` spot): `backoffLimit: 0` makes an interruption end the run. Checkpoint resume is later. HyperPod: `train-not-on-hyperpod`. (Superseded 2026-11-07: `[eks] spot` and HyperPod run.)
- **A stop or the max runtime keeps no output on EKS**: the pods go before rank 0 uploads. A known limit, unlike SageMaker's 120 s. The upgrade is an upload on SIGTERM within the pods' grace period. (Superseded 2026-11-07: rank 0 syncs every 120 s.)
- **Cost is an estimate**: the nodes are the cluster's, so the card prices `[train] nodes` x the type's EC2 On-Demand rate for the max runtime and the stop window, capped by `max_cost_usd` (`eks-train-estimate`).
- **deploy --from-run on EKS** (plan step 9): an eks Ray app in S3 mode serves an eks-training run's output. The build copies it into the app's own `bundles/eks/<id>/<digest>/gpubox-run/` (the digest names the run, as SageMaker's one prefix does). Each worker copies that into its `model` emptyDir, and `GPUBOX_RUN` points there. The Pod Identity role reads nothing new. A run serves only on the target it ran on (`from-run-other-target`). Cross-target serving is later. The run's end is the one `gpubox status` recorded (`job:<name>`), so a run nobody read the status of since it ended is `run-not-done`. GPU runs set NCCL's `INIT,NET` debug lines, as SageMaker's launcher does, so `gpubox logs` shows the network (EFA's `NET/OFI`).

## Your own model files: a folder or an S3 prefix (human, 2026-11-13)

"Deploy a model the person built or trained themselves, without a Hub repo or their own image." The skill used to send
them to a private Hub repo.

- **`gpubox init ./<folder>` or `gpubox init s3://<bucket>/<prefix>`** (`ship/sources.py`): the files in the Hub layout.
  `gpubox.toml` gets `source` (the folder relative to the app dir, or the URI) and a model ID of `local/<name>` or
  `s3/<name>`, which names the weights layout only. gpubox never reads the Hub for it. A `./`, `/`, `../` or `~` argument,
  or an existing folder that isn't an `org/name` ID, is a source. An `org/name` is always the Hub's.
- **One `WeightsSource` Protocol** with `HubSource`, `LocalSource` and `S3Source`: each gives the files' `HubMeta`, its
  small files (capped as a Hub file's) and `put`, which stages the selected files under the same content-addressed
  `weights/<name>/<revision>/` layout, manifest and leases. `detect()` and `weights.stage()` take a source, and the Hub
  is the default. So detection, contracts, engine selection, the trust refusal (`remote-code` without `--trust-remote-code`),
  SageMaker (vLLM, TEI, SGLang, Ray) and EKS S3 mode work unchanged. EKS ConfigMap mode downloads from the Hub in the pod,
  so it refuses a source (`source-on-configmap`). Bedrock and the training targets refuse `source` (`bad-config`). EKS S3 mode with a folder and with an S3 prefix is proven on a real Auto Mode cluster (2026-11-15).
- **Metadata from the files, as the Hub lists it:** a `README.md` card's front matter (pipeline_tag, library_name, tags,
  licence), else a sentence encoder's `modules.json` names its library, and the architecture's head names the task
  (`ForCausalLM` text-generation, `ForSequenceClassification` text-classification, ...). Anything else is `custom` unless
  `gpubox.toml` sets `task`. Not read: the safetensors headers' per-dtype counts (the Hub's `dtypes`), so CPU sizing
  falls back to the staged bytes and config.json's dtype.
- **The revision is a content digest:** sha256 over each stageable file's name and pin (a folder's file sha256, a
  prefix's object ETag). It is cut to 40 hex, a Hub sha's width, so the layout and the names lint hold. Only the files a Ray
  app's selection could stage are hashed (no docs, ONNX, checkpoints). Init writes `revision = ""`. Every plan pins the
  digest it reads, so a changed file changes the plan hash and stages a new prefix, and the same files plan `none`.
  Shortcut: a folder is hashed again at every plan and at the approval's re-render (about 1 s a GB). A stat-keyed cache
  comes when big folders make plans slow.
- **A folder is uploaded from where it is**, each file checked against the sha256 the plan pinned first (no staging copy
  on this disk). Shortcut: an edit between that check and the upload goes up unchecked.
- **An S3 prefix is copied inside S3, not read in place.** In place would need the runtime role (and each EKS pod role)
  to read any bucket the person names, and `down`, the leases and the one-prefix copy all assume the gpubox bucket.
  The copy keeps the runtime roles and the layout as they are. The operator role reads the prefix at plan (its listing
  and ETags) and copies each object with `CopySourceIfMatch` (a changed object is `source-changed`). The apply's
  session policy grants `s3:GetObject` on that one prefix (no `*` or `?` allowed in it). The bucket must let the
  operator role read it: a bucket policy statement for `gpubox` (`gpubox-<region>` outside us-east-1), which
  `source-unreadable`'s fix prints. Cost: the copy requests, a transfer from another region, and the copy's storage
  until `down`.
- **SSE-KMS and another region (2026-11-15): made to work, not refused.** At every plan, `S3Source.meta` reads the
  bucket's region (HeadBucket's `BucketRegion`: `s3:ListBucket`, which the bucket policy statement already grants) and
  each staged object's `SSEKMSKeyId` (HeadObject, which needs no decrypt). It then reads one byte of an object per key,
  a read that does decrypt. The operator role's own policy grants no `kms:` action, so a key whose policy doesn't
  name the role stops the plan before any write: `source-unreadable`, whose fix is the key policy statement
  (`{"Sid": "gpubox-decrypt", "Effect": "Allow", "Principal": {"AWS": "arn:aws:iam::<account-id>:role/gpubox"},
  "Action": "kms:Decrypt", "Resource": "*"}`). The weights request carries `SourceKeys` (the key ARNs) and, when the
  bucket isn't in the deployment's region, `SourceRegion`, both hashed. `operator_assume` refuses a key that isn't a
  key ARN (`plan-changed`). It adds `kms:Decrypt` on those ARNs alone to the apply's session policy, because
  CopyObject decrypts the source as the session. The `weights:` line names the bucket's region and the inter-region
  transfer of its bytes. It also names the keys the apply may decrypt with (KMS bills each decrypt request). A
  cross-region copy runs on the destination's endpoint: the gpubox bucket's client, with botocore's S3 region
  redirect for the reads of the source (no second client). Proven on real SageMaker CPU (`test_t2_local_weights.py`, 2026-11-15): a customer-managed key
  (refused, then deployed once the key policy named the role) and a us-west-2 bucket for a us-east-1 deployment.
  Untested: SSE-C objects (HeadObject without their key fails, so the plan stops with the generic
  `source-unreadable`), keys in another account, AWS-managed `aws/s3` keys, and EKS S3 mode with either.
- **The plan and the card say it:** `weights:  local <path>, <size>, digest <12 hex>: staging uploads it ...` (or
  "copies it inside S3"), with what S3 bills. There is no Hub link for a source.
- **Refusals:** `not-a-model` (no files, or no config.json and no weight file of any format), `source-unreadable`,
  `source-not-found`, `bad-config` (Bedrock, training, a bad URI). gpubox writes nothing outside the plan's own gpubox bucket.
- Not yet: `[weights.<name>]`, `[models]`, `--image --model` and `train init` from a folder.

## vLLM's Rust frontend is a no-op for gpubox, and Ray's equivalent is already on (2026-11-18)

The human asked about `VLLM_USE_RUST_FRONTEND` ("i remember it makes serving faster") and then "how to make ray like
that and faster too". I researched both from primary sources. The `ml-review` wiki had nothing on either (its vLLM
page has zero mentions of the Rust frontend).

**The vLLM flag is real, and smaller than its reputation.** It landed in v0.22.0 marked *Experimental*. It replaces
the Python API-server process with a `vllm-rs` binary. vLLM's own RFC (#40846) measured it on a preprocess-hot
benchmark: **837 req/s for Rust against 162 for the untuned Python default** — the "5x" that circulates — but
**786 req/s for Python tuned with `--api-server-count 32`, so 6.5% apart**. On their decode/streaming benchmark it
gives +10% throughput, with p50 TTFT 50.5 ms against 166 ms default and 59 ms tuned. The "28.9% latency" headline
attached to the same release is a different feature. vLLM's notes credit batch-invariant Cutlass FP8 (#40408).

**gpubox cannot use it, and the reason is not the image.** AWS's `docker/vllm/Dockerfile.amzn2023` installs rustup
and sets `VLLM_REQUIRE_RUST_FRONTEND=1`. That variable exists precisely because vLLM's `setup.py` otherwise skips a
failed Rust build silently. So the binary is there, and the PyPI wheel ships a 58 MB `vllm/vllm-rs` too. The blocker
is the entrypoint. AWS's `sagemaker_entrypoint.sh` execs `python3 -m vllm.entrypoints.openai.api_server` with
`--middleware sagemaker_serve.SageMakerRouteMiddleware`. Only `vllm/entrypoints/cli/serve.py` and
`dp_supervisor.py` read `VLLM_USE_RUST_FRONTEND`. **Setting it in gpubox's container env would be a silent
no-op.** The Rust server also has no `/invocations` route (that lives in a Python-only module) and no ASGI
middleware, so even reaching it would break SageMaker. On EKS the question does not arise. gpubox serves LLMs
through `ray.serve.llm:build_openai_app`, which embeds vLLM in-process with no HTTP frontend to replace.

So: **do not add the flag**. Revisit only if AWS's entrypoint changes, or if gpubox ever runs `vllm serve` itself.
The flag does not change KV-aware routing either way — the engine core publishes KV events, not the frontend.

**Ray's equivalent exists, is C rather than Rust, and gpubox already runs it.** `RAY_SERVE_ENABLE_HA_PROXY=1`
replaces the Python proxy actor with an HAProxy 2.8 subprocess ("live traffic flows through the HAProxy subprocess,
not through any Python actor"). Ray ships it since 2.57 with gRPC support. gpubox sets it with
`RAY_SERVE_USE_GRPC_BY_DEFAULT=1` on LLM pods (`render.LLM_SERVE_ENV`), measured at +28% tok/s and 2.3x lower TTFT
p95. gpubox also already sets `max_ongoing_requests`, `max_queued_requests`, `target_ongoing_requests`,
`@serve.batch`, per-replica CPUs and GPUs, one ingress per copy, and `excludeHeadPodFromServeSvc`.

Two levers are not taken, both one key, both for the LLM shape:

- **`stream_batching_interval_ms`** on the LLM config: today Ray coalesces streamed chunks for up to **50 ms**
  before they cross the deployment boundary. `gpubox benchmark` already reports `itl_p50_ms` and `ttft_p50/p95_ms`,
  so one paid run at two values measures it. The cheapest change on this list.
- **`RAY_SERVE_LLM_ENABLE_DIRECT_STREAMING=1`** (needs HAProxy, which is on): the `LLMServer` becomes the ingress.
  The `OpenAiIngress` hop then leaves the request path and every streamed token. Ray intends this to become the
  default. Worth a held-cluster spike rather than a blind flag.

One lever is gone. Ray deprecated `HTTPOptions.num_cpus`, and it raises on a non-zero value since 2.57. Scale
proxies by node, or use HAProxy.

And a connection worth recording: **Ray 2.58+ ships `PrefixCacheAffinityRouter` and `KVAwareRouter`**. So the
KV-aware routing AWS just launched for SageMaker has a Ray-side equivalent for the EKS path. gpubox takes neither.

For a user's own Ray app (not an LLM), the deliberate answer is **no change**. Ray's own docs say inter-deployment
gRPC loses for payloads over about 1 MB. And `gpubox benchmark`'s non-LLM ladder (`STEPS` 1-8 at a few hundred
calls) cannot resolve a few hundred microseconds of framework per request anyway. Widening that ladder comes before
any claim about it.

## The vLLM 0.33.0 bump, and three gaps the bump found (2026-11-18)

`server-sagemaker-cuda-v2.7` -> `v2.8` takes vLLM **0.31.1 -> 0.33.0**, which is the floor SageMaker's KV-aware
routing needs. Two things about it are smaller than expected, and three things it exposed are not.

**It carries no AMI move.** Both images are CUDA 13.0.2 and both want
`al2023-ami-sagemaker-inference-gpu-4-1`, so the Ubuntu/CUDA jump I expected is not in it. The lock
diff is two lines.

**Its `cc` does not change, and now comes from a measurement rather than from inheritance.** `cuobjdump --list-elf`
on the compiled `_C` extension of **both** images gives the same list:
`sm_75 sm_80 sm_89 sm_90 sm_90a sm_100 sm_120`. The lock's
`["7.5", "8.0", "8.6", "8.9", "9.0", "10.0", "10.3", "12.0"]` agrees with it. 8.6 runs the sm_80 cubin and
10.3 runs the sm_100 one, because binary compatibility holds within a major compute capability. So the entry stays
as it is, for a reason, instead of by inheritance.

Three gaps, each found only because the pin moved:

1. **A credential could ride in under a prefixed name.** v2.8's entrypoint reads `SM_VLLM_HF_TOKEN` and exports it
   as `HF_TOKEN`. It also exports `SM_VLLM_API_KEY` as `VLLM_API_KEY`. Both cases keep the value off a command line
   that `ps` shows and that the supervisor logs. `engine_env.FORBIDDEN_ENV` refused the bare `HF_TOKEN` and `API_KEY`
   but neither prefixed form. So the same credential this rule exists to refuse could reach a container under a name
   the rule did not match. The rule now refuses a credential under any prefix (`\w*API_KEY`, `\w*HF_TOKEN`). Nothing
   gpubox writes moves, because no `ENGINE_ENV_NAMES` entry ends in either.
2. **The probe's env gate could never pass again.** It held one reviewed table against each image separately.
   `VLLM_KEYS` now pins three images of three vLLM versions, so a name only v2.8 reads looks stale on the arm64
   0.30.0 one. The refusal for a name read but unreviewed stays per image, because that one is the gate. The probe
   now takes the refusal for a reviewed name nothing reads once, after all three.
3. **A moved file read as an empty file.** vLLM's frontend args moved to `vllm/entrypoints/common/cli_args.py` in
   0.33.0 (from `launchers/` in 0.31.1, from `openai/` in 0.26). The probe knew the two old paths and found neither.
   It wrote a contract with **22 real flags missing** -- `--api-key`, `--chat-template`, `--allowed-origins`,
   `--api-server-count` among them -- which `engine_args` would then have refused as unknown flags. Every flag the
   unit test pinned came from the engine-args file, so the suite stayed green on it. Each entry now lists every path
   a pinned image may keep the file at. The probe refuses a file found at none of them instead of reading it as
   empty. The test now pins one flag from each file. The whole list grows 317 -> 323 flags, with nothing removed.
   `kv-events-config` is in it, which is what the KV-aware work needs next.

## KV-aware routing: read before building, and one sentence decides it (2026-11-18)

The requirements are all met or cheap, with one exception that is not, and the exception is the whole design.

Met already. The container must be the AWS vLLM DLC at **vLLM 0.33.0 or later** (`server-sagemaker-cuda-v2.8.0`+),
which is the pin above. Prefix caching must be on, which is vLLM's default and gpubox does not turn it off. The
CUDA 13 image needs `InferenceAmiVersion: al2023-ami-sagemaker-inference-gpu-4-1`, which gpubox already writes from
the lock's `ami`. Cheap: `SM_VLLM_KV_EVENTS_CONFIG` on the model (SageMaker does not set it), and
`RoutingConfig.RoutingStrategy = KV_AWARE` on the variant, beside the two values `[scale] routing` already takes.

Two facts shape the behaviour rather than the wiring:

- **Routing is active only with at least two instances, or two copies of an inference component.** With fewer,
  SageMaker does **not** reject the endpoint: every request simply goes to the one copy. So this is a plan
  **warning**, never a refusal. It matters because gpubox scales to zero by default. `[scale] min = 0` with
  `kv-aware` is a setting that does nothing most of the time, and plan should tell the person that.
- **The ZMQ ports in `SM_VLLM_KV_EVENTS_CONFIG` (`tcp://*:5557`, `tcp://*:5658`) are instance-internal.** They are a
  bind inside the container with nothing published. SageMaker publishes only the inference port. That is the same
  shape the exposure rule already allows, and AWS documents these exact values.

And the sentence that decides the design: **"If you set the `model` field, it must match the value of
`SM_VLLM_MODEL`."** gpubox sets `SM_VLLM_MODEL` to `/opt/ml/model`, the path that holds the mounted weights. It
sets `SM_VLLM_SERVED_MODEL_NAME` to `[deployment, model]` *precisely so a caller can send either friendly name*
(spike V). Every snippet gpubox generates sends `{"model": "<deployment>", ...}` (`snippets.py`), and the skill's
`calling.md` shows the same. Read literally, that sentence means **every client gpubox hands the person fails with
`ModelError` the moment routing is `kv-aware`**.

It may not be literal. vLLM itself accepts any `served_model_name`, and the sentence is from a blog post, not the
API reference. The rule here is to inspect live before deciding, so nothing here is built on the sentence. **One
measurement settles it**: a two-copy `kv-aware` endpoint, invoked three ways -- `model` absent, `model` =
the deployment name, `model` = `/opt/ml/model`. Whichever of the three the endpoint accepts decides the shape of
`kv-aware`. It is a routing value gpubox can simply offer, or one that has to rewrite the caller's `model` field, or
one worth offering only with `prefix-aware` beside it. `prefix-aware` has none of this. It needs no container change
and no payload change, so it lands first either way.

**Measured 2026-11-19, which bounds the risk.** vLLM 0.33.0 declares the request's `model` field as
`model: str | None = None` (its `ChatCompletionRequest`), so **omitting it is valid** and vLLM resolves to the
served model. And gpubox only needs that field for one shape. `_model()` in `snippets.py` returns
`contract.models[0]` for a `[models]` deployment, which is how a caller picks among several models on one endpoint.
It returns the deployment's own name otherwise. So even if AWS's sentence is literal, the answer for an ordinary
single-model deployment is to leave `model` out of the body, not to rewrite it. What stays genuinely in conflict is
`[models]` plus `kv-aware`, where the field is load-bearing and cannot match `SM_VLLM_MODEL`. That pair is a refusal
or a warning, and the same measurement decides which.

## prefix-aware routing: a third `[scale] routing` value, with no knobs (2026-11-19)

`[scale] routing` took `least-outstanding` and `random`. It now takes **`prefix-aware`**, which sends requests that
start with the same text to the copy that already holds that text in its KV cache. An LLM then skips reading it
again. It is the routing strategy whose shape the SDK describes. The pinned botocore knows `PREFIX_AWARE` and its
`PrefixAwareRoutingConfig`, with the bounds below, while `KV_AWARE` is still absent from the `RoutingStrategy` enum
(so are the Go and .NET references, which list only the two older strategies).

That absence is **not** a blocker on kv-aware, and the first version of this entry said it was, wrongly. botocore
validates types and member names, not enum membership. `KV_AWARE` passes `render.validate()` and would reach the
service. The absence costs two things: the shape of any parameters a future kv-aware config might carry, and the
early refusal a wrong value would otherwise get offline. So kv-aware's one real open question stays the
`model`-field rule above.

**No new keys.** The API takes two parameters and gpubox derives both (one best setup, human 2026-10-27):

- **`PrefixLength` = 4096**, fixed. It sets how much of the request the hash covers: bytes of the
  `InvokeEndpoint` body, or characters of the message text on the OpenAI-compatible route. AWS's own example is 4096,
  about a thousand tokens. That length is long enough to cover a system prompt or a RAG preamble. It is also short
  enough that a growing multi-turn history still hashes the same for its first turns. Nothing gpubox can read tells
  it how long a person's shared prefix is, so this is the documented middle rather than a guess dressed as a
  calculation.
- **`ConcurrencyThreshold` = the copy's in-flight target x 1.5**, clamped to the API's 1-1024. This is the point
  where load replaces affinity. The 1.5x is not invented for this. It is the headroom Ray's `max_ongoing_requests`
  already takes over the same target in this codebase. Overflow must begin *above* the concurrency autoscaling
  holds a copy at. At the target itself, routing would drop affinity at the normal operating point, and the strategy
  would do nothing. TEI's target of 12 gives 18, a Ray app's 2 gives 3, the default 5 gives 8.

**A warning, never a refusal.** Routing picks between copies, so it needs at least two, and gpubox's default maximum
is one. SageMaker does **not** reject an endpoint below two copies: every request simply goes to the one copy. So
plan warns (`routing-needs-two-copies`) and names `[scale] max`, rather than refusing a setting AWS accepts. The
warning reads the rendered requests, like `release_warning` and `layout_copy_warning` do, so it needed no new
argument through `plan_warnings`.

The render test checks the request against botocore's own bounds. That test is what pins `PrefixLength` and
`ConcurrencyThreshold` inside 1024-65536 and 1-1024, without gpubox restating those numbers as its own.

## The EKS half of routing: the routers are real, the API is private (2026-11-19)

Yesterday's note recorded that Ray 2.58+ ships `PrefixCacheAffinityRouter` and `KVAwareRouter`, so the EKS path has
an equivalent of what SageMaker just launched. Read in the pinned image (`ray-llm`, Ray 2.58.0), that is true and
not yet usable:

- Both routers exist: `ray/llm/_internal/serve/routing_policies/kv_aware/kv_aware_router.py` and the ingress
  builder, which turns on pre-routing tokenization only when the config selects `KVAwareRouter`.
- `deployment_config.request_router_config.request_router_class` chooses a router, and it is a **class path**.
- **Ray exports neither of them publicly.** `ray.serve.llm` offers `LLMConfig`, `LLMRouter`, `LLMServer`,
  `build_llm_deployment`, `build_openai_app`, `build_dp_openai_app` and `build_pd_openai_app` -- and no router.

So taking it today means gpubox writes `ray.llm._internal.serve.routing_policies...` into generated YAML. That is a
private path, in a file a person keeps, on an image gpubox bumps often (1.5.2 -> 1.5.9 happened the day before
this). It would fail silently on a rename, after the deploy, not at plan. That is a worse trade than not having the
feature. So `[scale] routing` stays SageMaker-only and the EKS refusal stays as it is. **Re-check at each engine
bump.** That is the same shape the human chose for the arm64 Ray image, and for the same reason: the cost of the
wait is small and the work lands the moment upstream makes it supportable.

One more point from the same read, because it is public and it is the bigger prize: `ray.serve.llm` exports
**`build_pd_openai_app`** in the pinned image. That is prefill/decode disaggregation. AWS's own HyperPod
guidance measures it at 22-66% better per-token latency on H100/H200, because it moves the compute-bound prefill off
the memory-bound decode. It needs no private path. It is a real plan of its own, not a flag.

## Prefill/decode disaggregation is buildable on public API (read 2026-11-19)

Read in the pinned `ray-llm` image (Ray 2.58.0), because the routers in the entry above are private and the
same could have been true here. It is not:

- **`ray.serve.llm` exports `build_pd_openai_app(pd_serving_args)`.** It takes `prefill_config` and
  `decode_config`, each an `LLMConfig`-shaped dict, and refuses a `model_id` mismatch between them.
- **Both configs need `kv_transfer_config`**, and a registry (`kv_transfer/factory.py`) picks the connector
  **by name** -- `NixlConnector`, `LMCacheConnectorV1`, `MoRIIOConnector`, or a multi-connector. An unregistered
  name gets a default backend. So this is a name in a config, not a class path in generated YAML. The class path is
  exactly what made the routers untakeable.
- **The image includes `nixl`**, so the transport is present and needs no extra layer.
- **Ray supports a colocated prefill+decode pair on one node.** It shifts decode's
  `NIXL_SIDE_CHANNEL_PORT_BASE` to 22000, away from prefill's 20000, so a colocated pair does not collide. It does
  the same for MoRIIO's handshake ports. The builder sets no replica floor.

That last point corrects an assumption worth naming, because it was about to become a question for the human. The
assumption: PD disaggregation would force two always-on GPU pools and break gpubox's scale-to-zero promise. The code
says otherwise -- one node can hold both halves, and nothing forces a floor.

What is still unknown is operational, not structural, and a guess would be worthless. Two questions stay open. Does
a PD app return from zero reliably (a decode replica has to find its prefill peer over the side channel)? And
should that channel ride EFA (the node group already built) or ordinary TCP? **One held-cluster spike settles
both**, on the `gpubox hyperpod`/EKS path where the EFA pool already exists. AWS's own HyperPod guidance measures
22-66% better per-token latency on H100/H200 from this. That is their number for their stack, and the reason to
spend a spike on it, not a number gpubox may repeat as its own.

### Not next, and the reason is the order of the work (2026-11-19)

That spike cannot run before the feature exists. gpubox renders one Serve application through
`ray.serve.llm:build_openai_app`. A PD app is a second render path, two worker groups, their ports, the lint that
guards them and the baseline that pins them. So "one held-cluster spike" is really a feature build and then a
cluster run, for a per-token latency gain nobody has asked for yet. gpubox's own measured EKS numbers are
17,372 output tok/s at 512 concurrent on a single p4d with TTFT p50 256 ms (`docs/spikes/bench/xtarget.json`),
which is not a wall anyone is hitting.

So PD waits for a reason to exist -- a user whose model and load actually need it, or the `[eks]` path being the
one people deploy. What goes first is the path every user walks on their first day: the skill a coding agent reads,
and the refusals it meets when the account is not set up yet. That is the product, and it costs nothing to test.

## stream_batching_interval_ms: where it is, and why it is a spike not a flag (read 2026-11-19)

The cheapest untaken latency lever, now pinned down in the image rather than from the docs:

- The value lives at `LLMConfig.experimental_configs["stream_batching_interval_ms"]`. When it is unset, Ray uses
  `MODEL_RESPONSE_BATCH_TIMEOUT_MS`, which is `float(os.getenv("RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS",
  "50"))`. So the **50 ms default is an env var**, and gpubox needs no new config key to change it.
- It applies **only to a streaming reply** (`return stream_batching_interval_ms if stream else None`). So it can
  move time-to-first-token and inter-token latency, and it can do nothing at all to a non-streaming call.
- gpubox's `llm_application` already renders `runtime_env.env_vars`, but from `env=dict(LLM_ENV)` -- its own fixed
  env. A user's `[env]` does **not** reach the LLM app, and `manifest_lint` refuses a `deployment_config` that is
  not gpubox's own scaling. So nothing can vary this from `gpubox.toml` today. That is the right default. This is
  not a knob to expose before anyone knows which value is better.

So it is a **spike, not a flag**. Deploy an LLM with `RAYLLM_MODEL_RESPONSE_BATCH_TIMEOUT_MS` added to `LLM_ENV`.
Run `gpubox benchmark` on it (which already reports `itl_p50_ms` and `ttft_p50/p95_ms`), then again at the 50 ms
default. Let the two numbers choose the one value gpubox ships. One GPU deploy at two values, which is why it comes
before the prefill/decode work rather than after it.

## A price before the account exists (cold-start trials, 2026-11-19)

`gpubox plan` is the one place that knows the real rate, and it needs credentials, a region and the account stack.
A first-time user has none of those, and their first question is what this will cost. So `gpubox recommend` is the
answer to that question, and it has to work with nothing set up:

- **It prices a vLLM deployment**, on GPU types. It used to return no rows and point at `plan`, which the person
  could not run -- a loop on the commonest case gpubox serves. The sizing is the same `instances.fit` plan uses,
  with `fit_evidence: "estimate"`, and plan still decides what deploys.
- **The rows always include the other accelerator**, when a feasible row of it exists. Four rows sorted
  hinted-accelerator-first hid every GPU row from a CPU-chosen app. So gpubox showed someone who said "it needs a
  GPU" four CPU types.
- **gpubox prices a region it ships no rates for from the reference region, and labels it.** Refusing taught the
  reader nothing and sent them to `plan`. The note and every row's `price_source` name the substitution, and plan
  replaces both the rates and the offered types once the account exists.

One rule is behind all three. Before the account exists, an honest estimate beats a refusal. The estimate says what
it is. The refusal points at a command the person cannot run. After the account exists, plan is authoritative and
recommend is advice.

## A log group CloudWatch makes again is not a leftover of down's (spike N, 2026-11-19)

`down` deletes the two log groups. Then it looks again every 15 s and deletes any that is back. It stops when none
has come back for 60 s, or after 300 s (`teardown.recheck_log_groups`). Three times since 2026-10-13 a group was
standing anyway. The last of them failed `test_t2_apply_paths[ray]` right after a `down` whose own sweep had found
nothing.

**Spike N measured the race instead of guessing at the window.** The spike pointed a TEI container at a model
directory that does not exist, so its start failed after writing its lines -- the case that bit us. Then it deleted
the inference component (`Failed`, gone in 30.7 s), the endpoint (gone in 15.4 s) and the log group. It watched the
group every 10 s for **half an hour**: **no return at all** (`docs/spikes/logs/n-recheck.json`).

So there is no number to widen the window to. The race is real but rare, and it can land after the sweep, which no
finite window fixes. The decisions that follow from that:

- **The window stays at 60 s quiet / 300 s deadline.** Widening it by feel would cost every teardown real seconds
  to chase a group that holds nothing and bills nothing.
- **`down` already says the true thing** when a group is standing at its sweep: `nothing-bills` tells the person
  the listed log groups may be ones SageMaker made again after the delete.
- **The sweep is what removes a late one**, and now actually does. Before 2026-11-19 the session sweep claimed a
  `gpubox-` group only while its endpoint or component still existed. So a group that returned after a `down`
  belonged to nobody and stayed. Two groups stood, one since 31 October, under verifies that kept reporting
  nothing left. The sweep now asks AWS whether the deployment is there and takes an orphan over an hour old.
- **The T2 asserts the contract, not more.** A standing log group that this `down` reported deleted is not a
  failure. Anything else standing still is a failure.

### Not bought, because the measurement gpubox already has says there is nothing to buy (2026-11-19)

Before paying for that A/B I read the cross-target numbers already in `docs/spikes/bench/xtarget.json`, and they
settle it the other way:

| concurrency | TTFT p50, EKS (Ray Serve LLM, 50 ms window) | TTFT p50, SageMaker (vLLM's own server, no window) |
|---|---|---|
| 1 | **108 ms** | 140 ms |
| 4 | **106 ms** | 136 ms |
| 16 | **106 ms** | 152 ms |
| 64 | **156 ms** | 205 ms |

Both are the same 8B chat model on a p4d A100 at `gpus = 1`. If the 50 ms window sat in the first token's path, the
Ray column would be tens of milliseconds **worse** than the direct one. It is about 30 ms better at every step. So
the window does not hold the first token, and the TTFT win I was going to buy does not exist. `itl_p50_ms` is
13.2 ms on EKS against 13.4 on SageMaker -- the same number. That is exactly what theory says, because coalescing
reshapes when text arrives without changing how long it takes.

**What is left is smoothness, and gpubox could not measure it.** `itl_p50_ms` is each call's *average* pause
(`(last - first) / (tokens - 1)`), so sending four pieces together after 50 ms of silence leaves it unchanged: same
total, same token count. The number that moves is the *distribution* of pauses, which nothing recorded.

So the money goes elsewhere, and the metric gets fixed instead: `itl_gap_p95_ms`, the median over a step's answered
calls of each call's 95th-percentile pause between two pieces of text. With a 50 ms window and 13 ms decode, the
pauses run 0, 0, 0, ~50. So a gap p95 near the window size is the signature of bursty delivery, and a gap p95 near
the ITL p50 is smooth delivery. It costs one list per call in the bench client.

**The 50 ms default stays** until that number shows a real problem on a real deployment. The A/B is now cheap to
settle whenever someone asks about stutter, because the measurement exists. Buying it first, with a metric that
could not see the effect, would have produced "ITL unchanged" and an answer I could not trust.

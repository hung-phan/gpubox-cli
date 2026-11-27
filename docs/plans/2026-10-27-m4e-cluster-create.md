# M4e: `gpubox cluster create` / `gpubox cluster delete`: a private EKS Auto Mode cluster, `--hyperpod` on top, Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

Written 2026-10-27 on branch `m4e-cluster-create`, from main `e4e4117` (M4d merged). Smallest-change mode: the smallest complete change. Every implementer brief says so. Each brief also gives these rules:

- Filter output with `rg`/`head`/`tail`.
- Never print `.env`.
- Keep scratch only under `<worktree>/.scratch/<task>/`. The agent deletes it.
- Make no AWS or kubectl calls outside the tasks that name them.
- Put no account IDs, ARNs, profiles or cluster names in any tracked file.

**Goal:** `gpubox cluster create` builds a fully private EKS Auto Mode cluster in the person's account. It runs behind a consent card, on their own admin session. The cluster gets a gpubox GPU NodePool that bills only while a GPU worker runs. `--hyperpod` adds SageMaker HyperPod instance groups to the same cluster, if AWS accepts an Auto Mode orchestrator. `gpubox cluster delete` mirrors create. Deploying with `gpubox deploy --on eks` onto it, or onto any existing EKS or HyperPod cluster, works as today.

**Architecture:**
- M4d's code is the base. `src/gpubox/targets/hyperpod/` moves to `src/gpubox/targets/cluster/` (target id `cluster`), and `gpubox hyperpod create|delete|tunnel` becomes `gpubox cluster create|delete|tunnel`. create reuses M4d's parts unchanged: the private VPC, the 11 endpoints, the SSM tunnel on 127.0.0.1 and the `~/.gpubox/kubeconfig`. It also reuses the ledger, the consent card and the ownership rules (name plus both tags).
- `cluster.yaml`'s EKS cluster turns Auto Mode on (`ComputeConfig` with the built-in `general-purpose` NodePool, block storage, load balancing) and gains the Auto Mode node role. With no `--hyperpod`, create skips the lifecycle script, the four EKS add-ons, the HyperPod chart and `CreateCluster`. Auto Mode brings networking, DNS, kube-proxy, Pod Identity and the NVIDIA plugin itself.
- create applies one Karpenter NodePool, `gpubox-gpu` (amd64, on-demand, the `--gpu` families, a `nvidia.com/gpu` limit, tainted `nvidia.com/gpu`), after KubeRay. The Ray head and CPU workers land on `general-purpose`. A GPU worker's `[eks] node_selector` (an instance type) and its existing `nvidia.com/gpu` toleration land it on `gpubox-gpu`. `render.py` needs no change for plain EKS.
- `--hyperpod TYPE:COUNT` (repeatable) runs M4d's HyperPod steps on the Auto Mode cluster. On such a cluster the head goes to Auto Mode's `general-purpose` (`eks.amazonaws.com/compute-type: auto`), so HyperPod groups are only for workers (amends M4c ruling 42).
- A spike (Task 2, billed, human-approved) answers whether `CreateCluster` accepts the Auto Mode orchestrator, before any `--hyperpod` code is written.

**Tech stack:** Python 3.10+, typer, boto3 (the person's session), the AWS CLI with the Session Manager plugin, `helm`, `docker`, `git` and `kubectl`. `docker` mirrors the KubeRay operator image, and with `--hyperpod` the NVIDIA device plugin too. `git` is needed only with `--hyperpod`, for the HyperPod chart. gpubox uses Karpenter's `karpenter.sh/v1` NodePool API as EKS Auto Mode serves it.

**Spec:**
- `docs/product-decisions.md`: "One `gpubox cluster create`, EKS Auto Mode by default (human, 2026-10-27)" (binding). Also "HyperPod: create a cluster or use an existing one", "Privacy on EKS is no ingress", "EKS: no NetworkPolicy" and M4c rulings 40-48.
- `docs/plans/2026-10-27-m4d-hyperpod-create.md` rulings 49-58 and its Results, and `docs/spikes/hp/results.md`.
- `docs/verification.md` "EKS tier", "HyperPod tier" and "Reaper", and `docs/working-rules.md`.
- The AWS documentation read for this plan (2026-10-27, through the AWS documentation tool), cited where used below as [A1]-[A12]:
  - [A1] SageMaker HyperPod EKS prerequisites, https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-prerequisites.html
  - [A2] EKS add-ons, "Considerations for Amazon EKS Auto Mode", https://docs.aws.amazon.com/eks/latest/userguide/eks-add-ons.html
  - [A3] Enable or disable built-in NodePools, https://docs.aws.amazon.com/eks/latest/userguide/set-builtin-node-pools.html
  - [A4] Deploy an accelerated workload (Auto Mode GPU NodePool), https://docs.aws.amazon.com/eks/latest/userguide/auto-accelerated.html
  - [A5] Create a GPU NodePool using CLIs, https://docs.aws.amazon.com/eks/latest/userguide/ml-inference-gpu-nodepool-cli.html
  - [A6] Deploy private clusters with limited internet access, https://docs.aws.amazon.com/eks/latest/userguide/private-clusters.html
  - [A7] VPC networking and load balancing in EKS Auto Mode, https://docs.aws.amazon.com/eks/latest/userguide/auto-networking.html
  - [A8] Amazon EKS pricing (Auto Mode, example 4), https://aws.amazon.com/eks/pricing/
  - [A9] Amazon EKS Auto Mode cluster IAM role, https://docs.aws.amazon.com/eks/latest/userguide/auto-cluster-iam-role.html, and Create an Auto Mode cluster with the AWS CLI, https://docs.aws.amazon.com/eks/latest/userguide/automode-get-started-cli.html
  - [A10] Create a Node Class for Amazon EKS, https://docs.aws.amazon.com/eks/latest/userguide/create-node-class.html
  - [A11] Delete a cluster, "Considerations for EKS Auto Mode", https://docs.aws.amazon.com/eks/latest/userguide/delete-cluster.html
  - [A12] AWS::EKS::Cluster ComputeConfig and KubernetesNetworkConfig (CloudFormation reference)

## What the AWS docs say, and what only the spike can answer

| Question | The docs | Settled? |
|---|---|---|
| Does `CreateCluster` accept an Auto Mode EKS cluster as orchestrator? | [A1] lists the EKS requirements: Kubernetes 1.30-1.35, `API` or `API_AND_CONFIG_MAP` auth, VPC CNI 1.18.3 or later ("the only CNI supported by SageMaker HyperPod"), private subnets. It never mentions Auto Mode, for or against. [A2]: a cluster that "combines Auto mode with other compute options like self-managed EC2 instances, Managed Node Groups" still needs the VPC CNI, kube-proxy and CoreDNS add-ons. AWS gave those add-ons "anti-affinity rules that automatically ensure add-on pods are scheduled only on supported compute types". So AWS supports mixing for other compute. The CNI that HyperPod needs can still run on the non-Auto nodes. | **No: the spike answers it.** |
| Auto Mode's built-in networking vs HyperPod's VPC CNI | [A7]: Auto Mode "includes the Amazon VPC CNI as a fully managed component" on its own nodes, and does not support "alternate CNI plugins". [A2]: the `vpc-cni` add-on stays for other compute and avoids Auto Mode nodes. So the two should coexist: Auto Mode's own on its nodes, the add-on's `aws-node` on HyperPod nodes. | Likely. The spike confirms where `aws-node`, `kube-proxy` and CoreDNS run. It also confirms that DNS and pod-to-pod traffic cross the two node kinds. |
| Does Auto Mode work with no NAT and private endpoints only? Which endpoints? | [A6] has no Auto Mode section. It needs the private API endpoint (so nodes can register), images from an in-VPC registry (ECR), and endpoints for what pods call: `ec2`, `ecr.api`, `ecr.dkr`, `s3`, `sts`, `eks-auth` (Pod Identity), `logs`, `eks`. M4d's template already has all of these (11 interface endpoints and the S3 gateway). | Likely. The spike confirms that an Auto Mode node joins with exactly these. |
| Are Auto Mode nodes in private subnets? | [A7]: Auto Mode supports "nodes and pods in public or private subnets". [A3]: the built-in pools use the `default` NodeClass. [A10]: nodes spread over the subnets the NodeClass selects. Our only subnets are the two private ones (`MapPublicIpOnLaunch: false`, no internet gateway). | Yes for placement. The spike records each node's subnet, and that it has no public IP. |
| The built-in pools | [A3]: `general-purpose` is amd64 only, untainted, on-demand, C/M/R families, generation 5 or newer. `system` is amd64 and arm64, tainted `CriticalAddonsOnly`. Neither has GPUs ([A4], [A5]). | Yes: gpubox enables `general-purpose` only and adds a GPU NodePool. |
| GPU drivers | [A5]: the `default` NodeClass picks a Bottlerocket AMI with the NVIDIA driver and device plugin. AWS doesn't support `g7` yet, because it needs driver 595. `g7e` runs on driver 580. Driver 580 is CUDA 13.0's floor (M4b risk 1). | Yes: no device plugin from gpubox on Auto Mode nodes. |
| The HyperPod chart on Auto Mode nodes | The pinned chart (`c550d82`, read-only clone): the NVIDIA device plugin's and the health agent's DaemonSets require `node.kubernetes.io/instance-type` In a list of `ml.` types only (`values.yaml:144-175`, `charts/health-monitoring-agent/templates/health-monitoring-agent.yaml:67-75`). Auto Mode nodes carry the EC2 name (`g6.xlarge`), so these DaemonSets never land on them. | Yes from the chart. The spike checks `hyperpod-patching` too. |
| Delete | [A11]: deleting an Auto Mode cluster deletes its nodes (the EC2 managed instances) and its load balancers. | Yes. The spike records which tagged resources outlive the delete. |
| Cost | [A8] example 4: the Auto Mode fee is 12% of the EC2 On-Demand rate for each of its four types. Two of them: c6a.2xlarge $0.306 and $0.03672, m5a.xlarge $0.172 and $0.02064. AWS bills the fee per second, independent of Spot or Savings Plans. EKS costs $0.10/h per cluster. | Yes, with the 12% read as a rule only for those four types (Task 5 shortcut). |

**So:** the docs settle Auto Mode's private networking, its pools and its GPU AMI. That is enough to build the default path without a spike of its own. They don't settle HyperPod on an Auto Mode orchestrator. So the spike shrinks to one private cluster with one CPU HyperPod node: no GPU, about an hour.

## Global Constraints

- Nothing public. The cluster has no internet gateway, egress-only gateway, NAT gateway, Elastic IP or public IP. It has no `MapPublicIpOnLaunch: true`, ELB-tagged subnet, peering, transit or VPN gateway, route out of the VPC, or internet-facing load balancer. `spec.private_problems(template) == []` stays a unit test on the shipped template. Auto Mode's load balancing capability is on, because Auto Mode's three capabilities go together, as AWS's CLI guide enables them [A9]. Even so, gpubox renders only ClusterIP Services. No subnet carries an ELB role tag, and there is no internet gateway.
- Every listener binds 127.0.0.1 (the SSM forward is checked with ss or lsof, as in M4d).
- No mocks of AWS, Kubernetes or the Hub. Pure functions take the API's own response dicts. The real tier covers the impure steps, and k3d covers a step that is Kubernetes-only.
- One cluster per test run, private, us-east-1, in the SageMaker test account (`GPUBOX_AWS_ACCOUNT`, human, 2026-10-25/26). IDs live only in `.env`.
- Tear down and verify after every run. The reaper finds resources by exact name plus tag. It finds Auto Mode's instances by the `eks:eks-cluster-name` tag of a cluster the reaper already proved its own.
- No account IDs, ARNs, profiles or cluster names in git. `tests/unit/test_no_account_info.py` stays green.
- Coverage at least 95% per file, total line and total function. Smallest-change mode. No model-specific code (the guard test).
- Every user-facing option goes into the gpubox-deploy skill (`skills/gpubox-deploy/references/eks.md`): what it does, what it bills, an example.
- `cluster create` and `cluster delete` are consent-gated and refuse `--profile` (`cli._no_profile`). `cluster tunnel` and `status` are read-only and take `--profile`.
- The person's own admin session creates and deletes the infrastructure. `gpubox bootstrap`'s template and the operator role are unchanged.
- Every EKS test plan includes an Auto Mode run (human, 2026-10-27): this tier is one.

## Rulings (59-70)

59. **The command.** `gpubox cluster create [--name N] [--gpu FAMILIES:MAXGPUS | --no-gpu] [--hyperpod TYPE:COUNT ...] [--task-governance] [--region R] [-d ID]`. The other two forms are `gpubox cluster delete -d ID` and `gpubox cluster tunnel -d ID [--profile P]`.
    - `--name`: the default is `cluster`. The ID is `ids.new_id(name)`, e.g. `cluster-3f9a1c`.
    - `--gpu`: the `gpubox-gpu` NodePool. FAMILIES is a comma list of EC2 GPU families or exact types (`g6,g6e` or `g6.xlarge`). Each item needs a GPU row in the catalog with an EC2 rate. gpubox refuses `g7` (`[A5]`). MAXGPUS (1-64) is the pool's `nvidia.com/gpu` limit, so at most that many GPUs bill at once. **The default is `g6,g6e:1`** (ml-review, below). `--no-gpu` makes no GPU pool.
    - `--hyperpod TYPE:COUNT`, repeatable: one HyperPod instance group per flag, a catalog type with a `Cluster:` rate, CPU or GPU, COUNT 1-16, each type once. The group's name is the type with dots as dashes (`ml-g5-xlarge`). Off by default. Build it only after the spike says yes (Task 2). If the spike says no, nobody builds the flag.
    - `--task-governance`: only with `--hyperpod` (refused `bad-flag` without it). Off by default.
    - `--region`: us-east-1 only, as M4d (`cluster-region`).
    - `create -d ID` re-plans (the resume), and also adds `--hyperpod` groups to a cluster created without them, since the cluster is the same Auto Mode cluster either way. Changing the groups of a live HyperPod cluster stays refused (`hyperpod-groups-changed`).
    - **ml-review on the defaults:**
      - GPU pool `g6,g6e`: L4 (24 GB) and L40S (48 GB) cover the small and mid models gpubox's tests and skill point at. gpubox measured Qwen3-0.6B on A10G. An 8B model at bf16 needs about 16 GB of weights plus KV cache, so L4 is the floor and L40S the headroom. These two families have the lowest $/GPU-hour of the families Auto Mode supports (heuristic). See `(wiki: ml-training/inference-optimization)` §"Reach for this when": size the GPU to the model and context first. gpubox excludes the `p` families by default, for cost and quotas. `--gpu p4d:8` opts in.
      - On-demand only: a spot reclaim kills a serving replica and vLLM's cold start is minutes (heuristic, and M4b's `DO_NOT_DISRUPT` already keeps Karpenter off serving pods).
      - `MAXGPUS` 1: the pool bills nothing at rest, and the cap is the only bound on a mistaken `node_selector` (opinion: raise it with `--gpu`).
      - `consolidationPolicy: WhenEmpty`, `consolidateAfter: 5m`: a GPU node goes once its worker scales to zero (M4b's idle tail), and a running worker is never moved.
      - The Ray head (2 CPU, 5 GiB) and CPU workers fit `general-purpose` (amd64, C/M/R, gen 5+ [A3]). gpubox adds no CPU pool of its own.
      - With `--hyperpod`, no HyperPod CPU group by default: the head goes to `general-purpose` (ruling 66), so HyperPod groups hold GPU workers only. M4d's measured `ml.m5.xlarge:2` group was there only for the head and a CPU worker.
60. **The target is `cluster`.** Run `git mv src/gpubox/targets/hyperpod src/gpubox/targets/cluster`. The index entry is `{"target": "cluster", "app": name}`. The other keys are `HEADER_TARGET_FIELDS["cluster"]`, `BUILTIN["cluster"]` and `MILESTONE["cluster"] = "M4e"`. Rename the error codes about the cluster: `hyperpod-region` to `cluster-region`, `not-for-hyperpod` to `not-for-cluster`, `hyperpod-failed` to `cluster-failed`, `hyperpod-in-use` to `cluster-in-use`. HyperPod-only codes keep their names (`hyperpod-groups-changed`). The test tier's directory stays `tests/integration/hyperpod` (renaming it buys nothing).
61. **Remove `gpubox hyperpod`, with no alias** (we have no users). `gpubox hyperpod ...` then fails as any unknown command does. The skill, the interfaces spec and `docs/verification.md` say `gpubox cluster`.
62. **`cluster.json` v2:** `{"v":2,"name","region","gpu":{"types":[...],"max":N}|null,"hyperpod":[[type,count],...],"task_governance":bool}` (0600). A v1 file (M4d's) is refused `bad-config` with the fix "gpubox cluster delete -d <id>, then create again" (no users: no migration code).
63. **The template.** `cluster.yaml`'s `Eks` gets `ComputeConfig: {Enabled: true, NodePools: [general-purpose], NodeRoleArn: <AutoNodeRole>}`, `StorageConfig: {BlockStorage: {Enabled: true}}` and `KubernetesNetworkConfig: {ElasticLoadBalancing: {Enabled: true}}` [A12]. `BootstrapSelfManagedAddons` stays false. `EksRole` trusts `sts:AssumeRole` and `sts:TagSession`. It carries `AmazonEKSClusterPolicy`, `AmazonEKSComputePolicy`, `AmazonEKSBlockStoragePolicyV2`, `AmazonEKSLoadBalancingPolicy` and `AmazonEKSNetworkingPolicy` [A9]. A new `AutoNodeRole` (`gpubox-<id>-auto`) trusts `ec2.amazonaws.com` with `AmazonEKSWorkerNodeMinimalPolicy` and `AmazonEC2ContainerRegistryPullOnly`. EKS makes its access entry itself [A10]. Version stays 1.35 (HyperPod's ceiling [A1]), so a later change can add `--hyperpod`. Everything else is unchanged: the VPC, the subnets, the 11 endpoints, the SSM instance, the HyperPod node role and the lifecycle bucket. There is one template and no Conditions. The unused HyperPod role and empty bucket cost nothing.
64. **Create order.** M4d ruling 53 with the HyperPod steps only when `doc["hyperpod"]`:
    1. the STS pin.
    2. the stack and the image mirror, in parallel. The mirror takes the KubeRay operator, plus the device plugin with `--hyperpod`.
    3. *(hyperpod)* the lifecycle script.
    4. SSM Online.
    5. the forward and the kubeconfig.
    6. *(hyperpod)* the four add-ons.
    7. *(hyperpod)* the `aws-hyperpod` namespace.
    8. *(hyperpod)* the HyperPod chart.
    9. *(hyperpod)* `CreateCluster`, InService, nodes Ready, GPUs allocatable.
    10. KubeRay 1.7.0 (`--wait`). Its pod lands on a `general-purpose` node, which proves Auto Mode joins nodes.
    11. the `gpubox-gpu` NodePool (`kubectl apply`), when `doc["gpu"]`.
    12. *(hyperpod, `--task-governance`)* the add-on until ACTIVE.
    13. the kubeconfig entry.
    14. the forward stops.
65. **Delete order.** M4d ruling 55's order. The ledger drives it, so delete skips a step with nothing recorded. The steps: task-governance quotas, `DeleteCluster` (HyperPod), the lifecycle bucket, the stack pre-step, `DeleteStack`, the ECR copies, the HyperPod log group and the kubeconfig entry. The stack's EKS cluster delete deletes the Auto Mode nodes [A11]. **Verify** adds Auto Mode's instances: `ec2.describe_instances` with `tag:eks:eks-cluster-name=<N>` and state not `terminated`/`shutting-down` must be empty. Those instances carry no gpubox tag, so the tagging API check alone would miss them. Verify retries with the tagging API's 5 min. The spike confirms the tag key (Task 2 S6) before anyone writes Task 8.
66. **The head on an Auto Mode orchestrator.** The EKS plan may find a HyperPod cluster whose EKS cluster has Auto Mode with `general-purpose` (it reads `computeConfig` in the same lookup). Then the head's nodeSelector is `{"kubernetes.io/arch": "amd64", "eks.amazonaws.com/compute-type": "auto"}`, and the plan picks no HyperPod group for the head. The plan puts the worker on a group, as M4c ruling 42 says. HyperPod's nodes are untainted (spike results), so without that selector the head could sit on a GPU node. Plain EKS clusters (the shared one included) are unchanged. Build this only if the spike says yes.
67. **The GPU pool and the worker.** gpubox doesn't pick the GPU type for plain EKS: the person's `[eks] node_selector` names it (`node.kubernetes.io/instance-type: g6.xlarge`), as on any EKS cluster. On a gpubox-made cluster, the EKS plan warns `gpu-pool-excludes` (pure, from `cluster.json`) in two cases. First, the worker asks for GPUs and its instance-type is not in the pool's types or families. Second, the worker asks for more GPUs than `max`. In both cases Karpenter would leave the worker Pending. With no instance-type selector, the warning says the plan can't size the worker (today's behaviour) and names the pool's types.
68. **Money.** The card prices every always-on part: EKS $0.10, 11 endpoints $0.11, the `t3.nano`, and one small `general-purpose` node for the KubeRay operator (estimated). The card also prices, on its own line, what the GPU pool can bill at its cap. That is the dearest catalog type of its families with at most `max` GPUs, at its EC2 On-Demand rate plus Auto Mode's 12% fee [A8]. The card prices HyperPod groups as M4d prices them. EC2 rates come into `instances.json` through `scripts/sagemaker_rates.py` (the Pricing API, `AmazonEC2`, Linux, shared tenancy, On-Demand), dated.
69. **Status and doctor.** `gpubox status -d <id>` adds the Auto Mode lines: the pools (`general-purpose`, and `gpubox-gpu` with its families and cap), and the running Auto Mode instances by type. It reads the instances with `describe_instances` by the `eks:eks-cluster-name` tag, and makes no Kubernetes call. doctor's `hyperpod-tools` becomes `cluster-tools`: `git` is needed only when a cluster deployment has `--hyperpod` groups. The `tunnel` check's fix says `gpubox cluster tunnel -d <id>`.
70. **The reaper learns `auto-node`.** The reaper terminates EC2 instances tagged `eks:eks-cluster-name=<a frame name the reaper proved its own>`. It does so after the frame stack's delete was sent, and it verifies they went with the stack. `--verify` names any still running. Whatever else the spike finds outliving the delete becomes a kind here too.

## Review Focus

1. **An Auto Mode instance outlives the delete** (the stack's delete fails half-way, or the instance is still terminating). Expected: `cluster delete` fails `left-over`, naming `ec2 instance (Auto Mode)`, and the reaper's `--verify` names it. Pinned by Task 8 `test_auto_nodes_left_counts_only_live_instances` and Task 10 `test_auto_node_found_only_for_an_owned_frame`.
2. **A GPU worker whose `node_selector` names a type the pool excludes** (`g5.xlarge` on a `g6,g6e` pool), or more GPUs than `max`. Expected: the plan warns `gpu-pool-excludes`, naming the pool's types and cap, instead of a deploy that stays Pending for 15 min. Pinned by Task 9 `test_gpu_pool_excludes`.
3. **`--gpu g7:1`, `--gpu p4d` (no `:N`), `--gpu ml.g6.xlarge:1`, `--gpu c6i:1`, `--gpu g6:0`, `--task-governance` without `--hyperpod`, the same `--hyperpod` type twice.** Expected: a `bad-flag` UsageError naming the rule, before any AWS read. Pinned by Task 4 `test_bad_pools` and `test_bad_hyperpod_flags`.
4. **The head lands on a HyperPod GPU node** when the orchestrator is Auto Mode (HyperPod nodes are untainted). Expected: the head's selector pins `eks.amazonaws.com/compute-type: auto`. Pinned by Task 9 `test_head_goes_to_auto_mode_on_a_mixed_cluster`, and in the real HyperPod rung by the head's node label.
5. **A v1 `cluster.json` left by M4d's `hyperpod create`.** Expected: `bad-config` with the delete-then-create fix, never a KeyError. Pinned by Task 4 `test_v1_spec_refused`.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `src/gpubox/targets/cluster/` | `git mv` from `targets/hyperpod/` | the package (spec, steps, target, tunnel, mirror, cluster.yaml) |
| `src/gpubox/targets/cluster/cluster.yaml` | modify | Auto Mode on, the Auto Mode node role, the cluster role's policies |
| `src/gpubox/targets/cluster/spec.py` | modify | `pool`, `hp_group`, `doc_of` v2, `gpu_nodepool`, `rate_lines`, `requests_for`, `card_lines`, `auto_nodes_left`, `pool_excludes` |
| `src/gpubox/targets/cluster/steps.py` | modify | conditional HyperPod steps, `_nodepool`, the mirror list, verify's Auto Mode instances |
| `src/gpubox/targets/cluster/target.py` | modify | target id, plan's quotas (EC2 G vCPU), status lines |
| `src/gpubox/targets/__init__.py`, `config.py`, `ledger.py`, `plan.py`, `state.py`, `doctor.py`, `events.py`, `cli.py` | modify | the rename, `cluster_app`, and `hyperpod_app` removed |
| `src/gpubox/targets/sagemaker/allowlist.py`, `instances.json`, `scripts/sagemaker_rates.py` | modify | `ec2` rates and `ec2_rate()` |
| `src/gpubox/targets/eks/hyperpod.py`, `render.py`, `target.py` | modify | ruling 66 (head on Auto Mode), ruling 67 (`gpu-pool-excludes`) |
| `tests/unit/test_cluster_spec.py`, `test_cluster_target.py`, `test_cluster_cli.py`, `test_cluster_tunnel.py` | `git mv` from `test_hyperpod_*`, then add | unit |
| `tests/spike/m4e_probe.py` | create | the spike's read-only probes and two probe pods (Task 2) |
| `tests/hyperpod_frame.py`, `tests/integration/hyperpod/conftest.py`, `test_auto.py` (new), `test_hp_cpu.py`, `test_hp_gpu.py`, `tests/reaper/reap.py`, `Makefile` | modify | the tier calls `gpubox cluster`, the Auto Mode rungs, `auto-node` |
| `skills/gpubox-deploy/references/eks.md`, `SKILL.md`, `docs/specs/2026-10-11-gpubox-interfaces.md`, `docs/verification.md`, `docs/spikes/hp/results.md` | modify | docs |

---

## Tasks

Run the gate after every task: `make lint && make test 2>&1 | tail -20`. Commits are the main session's. Each task's last step hands the diff to the main session.

### Task 1: Auto Mode in the template ($0)

**Files:**
- Modify: `src/gpubox/targets/hyperpod/cluster.yaml` (still at its M4d path: the rename is Task 3, after the spike)
- Test: `tests/unit/test_hyperpod_spec.py`

**Interfaces:**
- Produces: the template's `Eks.Properties.ComputeConfig`, `StorageConfig` and `KubernetesNetworkConfig`. Also resource `AutoNodeRole` (`RoleName: gpubox-${Id}-auto`), output `AutoNodeRoleArn`, and `spec.names(dep)["auto_role"] = f"gpubox-{dep}-auto"`.

- [ ] **Step 1: Write the failing tests**

```python
import yaml
from gpubox.targets.hyperpod import spec

T = yaml.safe_load(spec.TEMPLATE.read_text())["Resources"]

def test_eks_is_auto_mode_with_general_purpose_only():
    p = T["Eks"]["Properties"]
    assert p["ComputeConfig"]["Enabled"] is True and p["ComputeConfig"]["NodePools"] == ["general-purpose"]
    assert p["ComputeConfig"]["NodeRoleArn"] == {"Fn::GetAtt": ["AutoNodeRole", "Arn"]}
    assert p["StorageConfig"] == {"BlockStorage": {"Enabled": True}}
    assert p["KubernetesNetworkConfig"] == {"ElasticLoadBalancing": {"Enabled": True}}
    assert p["BootstrapSelfManagedAddons"] is False and p["Version"] == "1.35"
    assert p["ResourcesVpcConfig"]["EndpointPublicAccess"] is False

def test_cluster_role_carries_auto_mode_policies():
    role = T["EksRole"]["Properties"]
    names = {a["Fn::Sub"].rsplit("/", 1)[1] for a in role["ManagedPolicyArns"]}
    assert names == {"AmazonEKSClusterPolicy", "AmazonEKSComputePolicy", "AmazonEKSBlockStoragePolicyV2",
                     "AmazonEKSLoadBalancingPolicy", "AmazonEKSNetworkingPolicy"}
    assert role["AssumeRolePolicyDocument"]["Statement"][0]["Action"] == ["sts:AssumeRole", "sts:TagSession"]

def test_auto_node_role():
    role = T["AutoNodeRole"]["Properties"]
    assert role["AssumeRolePolicyDocument"]["Statement"][0]["Principal"] == {"Service": "ec2.amazonaws.com"}
    assert {a["Fn::Sub"].rsplit("/", 1)[1] for a in role["ManagedPolicyArns"]} == {
        "AmazonEKSWorkerNodeMinimalPolicy", "AmazonEC2ContainerRegistryPullOnly"}
    assert spec.names("cluster-3f9a1c")["auto_role"] == "gpubox-cluster-3f9a1c-auto"

def test_shipped_template_is_still_private():
    assert spec.private_problems(yaml.safe_load(spec.TEMPLATE.read_text())) == []
```

- [ ] **Step 2: Run them to see them fail.** `uv run pytest tests/unit/test_hyperpod_spec.py -q 2>&1 | tail -5`. Expected: KeyError `ComputeConfig`.
- [ ] **Step 3: Implement.** In `cluster.yaml`:
  - `EksRole`: `Action: [sts:AssumeRole, sts:TagSession]`, `ManagedPolicyArns` the five `arn:${AWS::Partition}:iam::aws:policy/<name>`, and a comment citing [A9].
  - `AutoNodeRole` after `EksRole`, the M4d role shape, `RoleName: gpubox-${Id}-auto`, the two policies.
  - `Eks`: `ComputeConfig: {Enabled: true, NodePools: [general-purpose], NodeRoleArn: {Fn::GetAtt: [AutoNodeRole, Arn]}}`, `StorageConfig` and `KubernetesNetworkConfig` as tested. The comment says `system` is off, because nothing gpubox runs tolerates `CriticalAddonsOnly`.
  - Output `AutoNodeRoleArn`.
  - `spec.names` gains `"auto_role"`. Re-read the AWS::EKS::Cluster `ComputeConfig` reference [A12] through the AWS documentation tool and note the date in the comment.
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 2: The spike: HyperPod on a private Auto Mode cluster (main session, billed, after the human's approval)

The M4d product with Task 1's template is the spike's cluster maker: `gpubox hyperpod create --cpu ml.m5.xlarge:1` now builds an Auto Mode cluster and then calls `CreateCluster` on it. No new create code.

**Files:**
- Create: `tests/spike/m4e_probe.py` (read-only kubectl and AWS reads, plus two run-labelled probe pods it deletes)
- Modify: `docs/spikes/hp/results.md` (an "M4e spike" section)
- Test: `tests/unit/test_m4e_probe.py` (the pure parts: `summary`)

**Interfaces:**
- Produces: `m4e_probe.summary(nodes: list[dict], pods: list[dict], instances: list[dict]) -> dict` (pure). It returns `{"nodes": [{"kind": "auto"|"hyperpod", "type", "subnet_private": bool, "public_ip": bool}], "aws_node_on": [...kinds], "kube_proxy_on": [...], "coredns_on": [...], "chart_ds_on_auto": [names], "instance_tags": sorted keys}`. A node's kind is `auto` when its label `eks.amazonaws.com/compute-type` is `auto`. It is `hyperpod` when `sagemaker.amazonaws.com/compute-type` is present instead.

- [ ] **Step 1: Write the failing test** (shapes from M4d's recorded `tests/fixtures/hyperpod/real-*.json` plus one hand-written Auto Mode node in the documented label shape)

```python
from tests.spike import m4e_probe

AUTO = {"metadata": {"name": "i-a", "labels": {"eks.amazonaws.com/compute-type": "auto",
                                               "node.kubernetes.io/instance-type": "c6a.large"}}}
HP = {"metadata": {"name": "hyperpod-i-b", "labels": {"sagemaker.amazonaws.com/compute-type": "hyperpod",
                                                      "node.kubernetes.io/instance-type": "ml.m5.xlarge"}}}
AWS_NODE = {"metadata": {"name": "aws-node-x", "namespace": "kube-system", "labels": {"k8s-app": "aws-node"}},
            "spec": {"nodeName": "hyperpod-i-b"}}

def test_summary_names_where_the_cni_runs():
    s = m4e_probe.summary([AUTO, HP], [AWS_NODE], [])
    assert [n["kind"] for n in s["nodes"]] == ["auto", "hyperpod"] and s["aws_node_on"] == ["hyperpod"]
```

- [ ] **Step 2: Run it to see it fail. Implement `summary`. Run it to see it pass.**
- [ ] **Step 3 ($0, read-only):** `python -m tests.hyperpod_frame --inventory` (counts and quotas, as M4d).
- [ ] **Step 4 (billed: the human approves the spike's cap first):** from a test HOME as M4d's tier does, run `gpubox hyperpod create --name test-<run> --cpu ml.m5.xlarge:1` and approve it on a pty. Then run `gpubox hyperpod tunnel -d <id>` in the background. Record each step's time. **If AWS refuses `CreateCluster`**, record the error verbatim and go to Step 6: the answer is no.
- [ ] **Step 5:** `python -m tests.spike.m4e_probe --run <run> --kubeconfig <session kubeconfig>` records into `docs/spikes/hp/m4e.json` (through `conftest.record`'s scrub rules: no account, ARN, profile or resource ID):
  - **S1** `CreateCluster` accepted, `DescribeCluster` InService, and the HyperPod node Ready.
  - **S2** the KubeRay operator's pod Running on an `auto` node (create's step 10 waits for it): Auto Mode joined a node with no NAT. Each node's subnet is one of the stack's two (private) and `PublicIpAddress` is absent (`describe_instances`).
  - **S3** where `aws-node`, `kube-proxy` and CoreDNS pods run (`summary`), and the `vpc-cni` add-on's version (`describe_addon`) at least 1.18.3 [A1].
  - **S4** a probe pod on the HyperPod node (`nodeSelector` `ml.m5.xlarge`) and one on an `auto` node (`eks.amazonaws.com/compute-type: auto`), both on the pinned `ray-cpu` digest. Each pod resolves `kubernetes.default.svc` and the other's ClusterIP Service by name. Each pod also opens a TCP connection to the other's pod IP, on a port the other listens on (`python -m http.server 8080 --bind 0.0.0.0` inside the pod). That port is in-cluster only, and the pod has no public path. The probe deletes both pods after.
  - **S5** no HyperPod chart DaemonSet pod on an `auto` node (`hyperpod-patching` included), and no NodeClaim made for the HyperPod-pinned probe pod (`kubectl get nodeclaims` before and after).
  - **S6** the tags on the Auto Mode instance (keys only, values scrubbed). Then, after delete, `tag:GetResources` with `eks:eks-cluster-name=<N>` and `describe_instances` by that tag: what outlived the delete.
  - **S7** the endpoints. S2 passing means the 11 interface endpoints and the S3 gateway were enough. If a node never joins, `kubectl describe nodeclaim` names what failed.
- [ ] **Step 6:** `gpubox hyperpod delete -d <id>` (pty), then `python -m tests.reaper.reap --run <run> --apply`, then `--verify`. On any abnormal exit the reaper goes first.
- [ ] **Step 7:** write the answers into `docs/spikes/hp/results.md` ("M4e spike"), then tell the human **yes** or **no**. **Yes:** Tasks 6-9 build `--hyperpod`, and Task 11 adds its rung. **No:** the plan drops `--hyperpod`, ruling 66 and the HyperPod rung. `docs/product-decisions.md` then records that gpubox-made HyperPod clusters wait for AWS, and that existing HyperPod clusters keep M4c's path.

### Task 3: The rename: `targets/cluster`, `gpubox cluster` ($0, mechanical)

**Files:**
- Move: `src/gpubox/targets/hyperpod/` to `src/gpubox/targets/cluster/`, and `tests/unit/test_hyperpod_{spec,target,cli,tunnel}.py` to `test_cluster_*.py`
- Modify: every importer (`rg -l "targets.hyperpod|targets/hyperpod" src tests scripts Makefile`), `src/gpubox/targets/__init__.py`, `config.py` (`TARGETS`), `ledger.py`, `plan.py`, `doctor.py`, `events.py`, `cli.py`
- Test: the moved tests, plus `tests/unit/test_cluster_cli.py::test_hyperpod_command_is_gone`

**Interfaces:**
- Produces: `gpubox.targets.cluster.{spec,steps,target,tunnel,mirror}` and `ClusterTarget` (was `HyperPodTarget`). Also `cli.cluster_app` with `create`, `delete` and `tunnel`, the target id `"cluster"`, and the codes of ruling 60.

- [ ] **Step 1: Write the failing test**

```python
def test_hyperpod_command_is_gone(cli):
    assert cli(["hyperpod", "create"]).exit_code == 2  # unknown command (ruling 61)

def test_cluster_create_refuses_profile(cli):
    r = cli(["cluster", "create", "--profile", "x"])
    assert r.exit_code == 2 and "drop --profile" in r.stderr

def test_deploy_on_a_cluster_refused(cli, cluster_index):
    assert "not-for-cluster" in cli(["deploy", "-d", cluster_index]).stderr
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** `git mv` both trees. Rename `HyperPodTarget` to `ClusterTarget`, and `hyperpod_app` to `cluster_app` (`help="Create, reach or delete a private EKS Auto Mode cluster of your own."`). Rename the four codes, and every user-facing `gpubox hyperpod` string to `gpubox cluster` (`rg -n "gpubox hyperpod" src` must print nothing after). The `hyperpod_index` fixture becomes `cluster_index`. Card and help texts that say "HyperPod cluster" for the whole cluster say "cluster".
- [ ] **Step 4: Run them to see them pass, then the gate.** `test_no_account_info` stays green.
- [ ] **Step 5: Hand the diff to the main session.**

### Task 4: The flags and `cluster.json` v2 ($0)

**Files:**
- Modify: `src/gpubox/targets/cluster/spec.py`, `src/gpubox/cli.py` (`cluster_create`)
- Test: `tests/unit/test_cluster_spec.py`, `tests/unit/test_cluster_cli.py`

**Interfaces:**
- Consumes: `allowlist.load()`, `allowlist.cluster_rate` and Task 5's `allowlist.ec2_rate`. Task 4 checks only that a catalog GPU row of the family exists. Task 5 adds the rate check.
- Produces:
  - `spec.GPU_DEFAULT = {"types": ["g6", "g6e"], "max": 1}`, `spec.GPU_MAX = 64`, `spec.UNSUPPORTED_FAMILIES = frozenset({"g7"})`, `spec.SPEC_KEYS = {"v","name","region","gpu","hyperpod","task_governance"}`
  - `spec.pool(text: str) -> dict` (`{"types": [...], "max": int}`), which raises `UsageError` naming `--gpu`
  - `spec.hp_group(text: str) -> tuple[str, int]` (M4d's `group` without the CPU/GPU split), which raises `UsageError` naming `--hyperpod`
  - `spec.doc_of(name, region, gpu: dict | None, hyperpod: list[tuple[str, int]], task_governance: bool) -> dict`
  - `spec.group_name(itype: str) -> str` (`"ml.g5.xlarge"` to `"ml-g5-xlarge"`), and `spec.groups_of(doc) -> list[tuple[str, str, int]]` now `[(group_name(t), t, n) for t, n in doc["hyperpod"]]`

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from gpubox.errors import GpuboxError, UsageError
from gpubox.targets.cluster import spec

def test_pool_parses():
    assert spec.pool("g6,g6e:2") == {"types": ["g6", "g6e"], "max": 2}
    assert spec.pool("g6.xlarge:1") == {"types": ["g6.xlarge"], "max": 1}

@pytest.mark.parametrize("text", ["g7:1", "p4d", "ml.g6.xlarge:1", "c6i:1", "g6:0", "g6:65", "g6,,g6e:1", "nope:1"])
def test_bad_pools(text):
    with pytest.raises(UsageError, match="--gpu"):
        spec.pool(text)

def test_bad_hyperpod_flags():
    with pytest.raises(UsageError, match="--task-governance"):
        spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [], True)
    with pytest.raises(UsageError, match="--hyperpod"):
        spec.doc_of("c", "us-east-1", None, [("ml.g5.xlarge", 1), ("ml.g5.xlarge", 2)], False)
    with pytest.raises(UsageError, match="--hyperpod"):
        spec.hp_group("ml.g5.xlarge:17")

def test_groups_are_named_by_type():
    doc = spec.doc_of("c", "us-east-1", None, [("ml.g5.xlarge", 1)], False)
    assert spec.groups_of(doc) == [("ml-g5-xlarge", "ml.g5.xlarge", 1)]

def test_v1_spec_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    from gpubox import state
    p = state.cluster_spec_path("cluster-3f9a1c"); p.parent.mkdir(parents=True)
    p.write_text('{"v":1,"name":"hyperpod","region":"us-east-1","cpu":["ml.m5.xlarge",2],"gpu":null,"task_governance":false}')
    with pytest.raises(GpuboxError, match="gpubox cluster delete -d cluster-3f9a1c"):
        spec.load("cluster-3f9a1c")
```

  And in `test_cluster_cli.py`: `cluster create --gpu g7:1` exits 2 naming `--gpu`. `cluster create --no-gpu --gpu g6:1` exits 2 ("--gpu and --no-gpu"). With a temp HOME and `PATH=/nonexistent`, `cluster create` names `tool-missing` and not `git` (no `--hyperpod`), while `cluster create --hyperpod ml.g5.xlarge:1` names `git` too.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `pool`: split on the last `:`. A missing `:` is refused with "MAXGPUS is required". A comma item is refused if it is empty, if it starts `ml.`, or if its family (the text before the first `.`) is in `UNSUPPORTED_FAMILIES`. Add the comment: "[A5]: Auto Mode doesn't support g7 yet; shortcut: a static list, re-read when Auto Mode's AMI moves". An item is refused too if no catalog GPU row's EC2 name (`ml.` stripped) equals it (a type) or starts with `item + "."` (a family). MAX is a whole number 1-`GPU_MAX`.
  - `hp_group`: M4d's `group` body without the `gpu` argument, flag `--hyperpod`.
  - `doc_of`: the region rule (`cluster-region`). It refuses `task_governance and not hyperpod`, and it refuses duplicate types. It returns `{"v": 2, "name", "region", "gpu", "hyperpod": [list(g) for g in hyperpod], "task_governance"}`.
  - `load`: `doc.get("v") != 2` or wrong keys gives `bad-config` with the fix `gpubox cluster delete -d <id>, then gpubox cluster create again`.
  - `resumed` takes `gpu` and `hyperpod`. A resume with `--hyperpod` adds groups, and given flags replace the saved ones, as M4d.
  - `TOOLS` stays. `missing_tools(which, *, hyperpod: bool)` drops `git` when not `hyperpod`.
  - `cli.cluster_create`: `--gpu` (str, default None meaning `GPU_DEFAULT`), `--no-gpu` (bool), `--hyperpod` (`list[str]`, repeatable), `--task-governance` (bool flag, default False). Give each flag a one-sentence help text that names what bills. `--gpu` gets "the GPU NodePool, FAMILIES:MAXGPUS (default g6,g6e:1); bills only while a GPU worker runs". `--hyperpod` gets "add a HyperPod instance group, TYPE:COUNT (repeatable; bills per node-hour until delete)".
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 5: EC2 rates and the card's money ($0 code; the Pricing API read is read-only)

**Files:**
- Modify: `scripts/sagemaker_rates.py`, `src/gpubox/targets/sagemaker/instances.json` (regenerated), `src/gpubox/targets/sagemaker/allowlist.py`, `src/gpubox/targets/cluster/spec.py` (`rate_lines`, `price_of`, `pool_ceiling`, `FIXED_RATES`, `card_lines`)
- Test: `tests/unit/test_sagemaker_rates.py` (the script's pure `build`), `tests/unit/test_allowlist.py`, `tests/unit/test_cluster_spec.py`

**Interfaces:**
- Produces:
  - `instances.json`'s `rates[region]["ec2"] = {"g6.xlarge": {"usd", "as_of"}, ...}`: every catalog type's EC2 name, Linux, shared tenancy, On-Demand, no pre-installed software
  - `allowlist.ec2_rate(ec2_type: str, region: str) -> dict | None` (`{"usd", "source": "static <region> EC2 On-Demand rate", "as_of"}`)
  - `spec.AUTO_MODE_FEE = 0.12`, and `FIXED_RATES` gains `"operator-node": (0.10, as_of)`
  - `spec.pool_ceiling(doc) -> tuple[str, float] | None`: the dearest catalog type in the pool with at most `max` GPUs, and its `usd * (1 + AUTO_MODE_FEE) * nodes`, where `nodes = max // gpus_per_node`
  - `spec.rate_lines(doc) -> tuple[list[dict], float]`: the always-on lines (and HyperPod groups) and their sum. The sum leaves out the pool ceiling.

- [ ] **Step 1: Write the failing tests**

```python
def test_build_keeps_ec2_rates_of_catalog_types():
    from scripts import sagemaker_rates as r
    # one real AmazonEC2 get_products price item for g6.xlarge, saved by the implementer from a read-only call
    item = json.loads((FIXTURES / "pricing/ec2-g6-xlarge.json").read_text())
    raw = {**SMALL_RAW, "us-east-1": {**SMALL_RAW["us-east-1"], "ec2": [item]}}  # SMALL_RAW: the file's existing build fixture
    table = r.build(raw, SMALL_ENUMS, "2026-10-27", {}, ())
    assert table["rates"]["us-east-1"]["ec2"]["g6.xlarge"] == {"usd": 0.8048, "as_of": "2026-10-27"}

def test_rate_lines_default_cluster():
    doc = spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [], False)
    lines, total = spec.rate_lines(doc)
    assert [l["what"] for l in lines] == ["EKS control plane", "11 interface endpoints (1 AZ)", "SSM instance t3.nano",
                                          "a general-purpose node for the KubeRay operator (Auto Mode picks it)"]
    assert round(total, 4) == round(0.10 + 0.11 + 0.0052 + 0.10, 4)

def test_pool_ceiling_is_the_dearest_type_under_the_cap():
    t, usd = spec.pool_ceiling(spec.doc_of("c", "us-east-1", {"types": ["g6"], "max": 1}, [], False))
    rows = [k for k in allowlist.load() if k.startswith("ml.g6.") and allowlist.load()[k].gpu["count"] == 1]
    dearest = max(rows, key=lambda k: allowlist.ec2_rate(k[3:], "us-east-1")["usd"])
    assert t == dearest[3:] and usd == pytest.approx(allowlist.ec2_rate(t, "us-east-1")["usd"] * 1.12)
    assert spec.pool_ceiling(spec.doc_of("c", "us-east-1", None, [], False)) is None

def test_card_lines_say_what_bills():
    p = {"command": "deploy", "deployment": "cluster-3f9a1c", "requests": [
        {"kind": "cluster-spec", "request": spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [], False)}]}
    lines = spec.card_lines(p)
    assert lines[0].startswith("bills until gpubox cluster delete -d cluster-3f9a1c, whether or not anything runs on it: about $0.3")
    assert any(l.startswith("GPU pool gpubox-gpu (g6, g6e; at most 1 GPU): $0 until a GPU worker runs, then up to $") for l in lines)
    assert any("Auto Mode adds 12% to each node's EC2 rate" in l for l in lines)
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `sagemaker_rates.read` also pages `pricing.get_products(ServiceCode="AmazonEC2", Filters=[instanceType in catalog EC2 names, location, operatingSystem=Linux, tenancy=Shared, preInstalledSw=NA, capacitystatus=Used])`. `build` keeps the OnDemand USD of each. Run `python scripts/sagemaker_rates.py --write` once with the read-only test profile, then commit the regenerated file (the main session).
  - `AUTO_MODE_FEE`: `# [A8] example 4: the fee is 12% of the On-Demand rate for each of its four types; shortcut: one factor for every type, read the per-type fee from the Pricing API (AmazonEKS) if a bill differs`.
  - `FIXED_RATES["operator-node"]`: `# shortcut: an estimate (an amd64 C/M/R large, gen 5+, plus the fee); Karpenter picks the type. Record the real one in the run and adjust`.
  - `card_lines`: `bills until gpubox cluster delete ...: about $<total>/h`, then each line with its `$/h`, then the pool line. It also prints `Auto Mode adds 12% to each node's EC2 rate, billed per second while the node runs`. With `--hyperpod`, it prints M4d's group lines. It keeps `CARD_PRIVATE`, `CARD_SESSION` and `CARD_FETCH` (one image, quay.io, without `--hyperpod`, and M4d's text with it). `CARD_TIME` is `about 20 minutes`, or `about 25 minutes` with `--hyperpod`. Task 12 updates both times from the run.
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 6: The plan's requests, quotas and the GPU NodePool ($0)

**Files:**
- Modify: `src/gpubox/targets/cluster/spec.py` (`requests_for`, `quota_names`, `quota_checks`, `gpu_nodepool`, `POOL`, `mirror_images`), `src/gpubox/targets/cluster/target.py` (`plan`)
- Test: `tests/unit/test_cluster_spec.py`, `tests/unit/test_cluster_target.py`

**Interfaces:**
- Produces:
  - `spec.POOL = "gpubox-gpu"`
  - `spec.gpu_nodepool(dep: str, doc: dict) -> dict` (a `karpenter.sh/v1` NodePool)
  - `spec.requests_for(dep, doc, found, *, bucket)`: kinds in ruling 64's order, the HyperPod kinds only when `doc["hyperpod"]`, a `nodepool` request (`{"kind": "nodepool", "name": POOL, "request": gpu_nodepool(...)}`) when `doc["gpu"]`
  - `spec.quota_names(doc)`: `"Running On-Demand G and VT instances"` when the pool has a `g` family or type, and `"Running On-Demand P instances"` for `p`. M4d's HyperPod quota names come after, when `doc["hyperpod"]`
  - `spec.mirror_images(doc) -> tuple[str, ...]`: the KubeRay operator, plus the device plugin with `doc["hyperpod"]`.

- [ ] **Step 1: Write the failing tests**

```python
DEFAULT = spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [], False)
HP = spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [("ml.g5.xlarge", 1)], False)

def test_default_cluster_requests_no_hyperpod_parts():
    kinds = [r["kind"] for r in spec.requests_for("cluster-3f9a1c", DEFAULT, {}, bucket="b")]
    assert kinds == ["stack", "ecr-mirror", "helm-release", "nodepool", "kubeconfig-entry", "cluster-spec"]

def test_hyperpod_adds_its_parts_in_order():
    kinds = [r["kind"] for r in spec.requests_for("cluster-3f9a1c", HP, {}, bucket="b")]
    assert kinds == ["stack", "ecr-mirror", "lifecycle-script", *["eks-addon"] * 4, "helm-release", "hyperpod-cluster",
                     "helm-release", "nodepool", "kubeconfig-entry", "cluster-spec"]

def test_gpu_nodepool_shape():
    np = spec.gpu_nodepool("cluster-3f9a1c", DEFAULT)
    t = np["spec"]["template"]["spec"]
    assert np["metadata"]["name"] == "gpubox-gpu" and np["spec"]["limits"] == {"nvidia.com/gpu": 1}
    assert t["taints"] == [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}]
    assert t["nodeClassRef"] == {"group": "eks.amazonaws.com", "kind": "NodeClass", "name": "default"}
    assert {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand"]} in t["requirements"]
    assert {"key": "kubernetes.io/arch", "operator": "In", "values": ["amd64"]} in t["requirements"]
    assert {"key": "eks.amazonaws.com/instance-family", "operator": "In", "values": ["g6", "g6e"]} in t["requirements"]
    assert np["spec"]["disruption"] == {"consolidationPolicy": "WhenEmpty", "consolidateAfter": "5m"}
    assert np["metadata"]["labels"]["gpubox/deployment"] == "cluster-3f9a1c"

def test_exact_types_use_the_instance_type_key():
    doc = spec.doc_of("c", "us-east-1", {"types": ["g6.xlarge", "g6e.xlarge"], "max": 2}, [], False)
    req = spec.gpu_nodepool("cluster-3f9a1c", doc)["spec"]["template"]["spec"]["requirements"]
    assert {"key": "node.kubernetes.io/instance-type", "operator": "In", "values": ["g6.xlarge", "g6e.xlarge"]} in req
    assert not any(r["key"] == "eks.amazonaws.com/instance-family" for r in req)

def test_families_and_types_dont_mix():
    with pytest.raises(UsageError, match="families or exact types, not both"):
        spec.pool("g6,g6e.xlarge:1")

def test_quotas_follow_the_pool_and_groups():
    assert spec.quota_names(DEFAULT) == ["Running On-Demand G and VT instances"]
    assert spec.quota_names(HP)[-1] == spec.TOTAL_QUOTA
```

  The rule: a pool of families uses only `eks.amazonaws.com/instance-family`. A pool of exact types uses only `node.kubernetes.io/instance-type`. `spec.pool` refuses a mix, because Karpenter ANDs requirements, so one key can't say "these families or that type".
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `gpu_nodepool`: `apiVersion: karpenter.sh/v1`, `kind: NodePool`, `metadata: {name: POOL, labels: {"app.kubernetes.io/managed-by": "gpubox", "gpubox/deployment": dep}}`. Its `spec.template.spec` holds `nodeClassRef` default [A4] and `requirements` (capacity-type on-demand, arch amd64, the family or type key). It also holds `taints` `nvidia.com/gpu` NoSchedule (M4b ruling 34's toleration matches it), and no `expireAfter` (Auto Mode's own 21-day maximum applies). It also has `spec.limits: {"nvidia.com/gpu": max}`, and its `disruption` is as tested. Add a comment citing [A4] and ruling 59's ml-review.
  - `pool` gains the families-or-types rule: `UsageError("--gpu <text>: give families or exact types, not both")`.
  - `requests_for`: build the list as M4d does, and filter the HyperPod kinds by `doc["hyperpod"]`. The `ecr-mirror` request lists `mirror_images(doc)` and, with `--hyperpod`, the chart pins.
  - `ClusterTarget.plan` reads the new quotas through Service Quotas by name, as M4d does. `found` gains nothing, because create re-applies the NodePool every time: `kubectl apply` is idempotent.
  - The `general-purpose` pool needs no request: it is in the stack's template.
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 7: The create apply ($0 code; covered by the real tier and k3d)

**Files:**
- Modify: `src/gpubox/targets/cluster/steps.py` (`Create.run`, `_mirror`, `_nodepool`)
- Test: `tests/unit/test_cluster_target.py` (`steps_of`), `tests/integration/k3d/test_k3d_hyperpod_steps.py` (renamed `test_k3d_cluster_steps.py`, for `apply_manifest`)

**Interfaces:**
- Consumes: Task 6's `gpu_nodepool`, `mirror_images`.
- Produces: `steps.steps_of(doc) -> tuple[str, ...]` (pure: ruling 64's step names after the parallel stack/mirror phase). Also `steps.apply_manifest(kubeconfig: Path, context: str, doc: dict) -> None` (`kubectl apply -f -` of the JSON).

- [ ] **Step 1: Write the failing tests**

```python
from gpubox.targets.cluster import spec, steps

def test_steps_of_default_and_hyperpod():
    assert steps.steps_of(spec.doc_of("c", "us-east-1", spec.GPU_DEFAULT, [], False)) == (
        "ssm", "forward", "kuberay", "nodepool", "kubeconfig")
    assert steps.steps_of(spec.doc_of("c", "us-east-1", None, [("ml.g5.xlarge", 1)], True)) == (
        "lifecycle", "ssm", "forward", "addons", "namespace", "hyperpod_chart", "hyperpod", "kuberay",
        "task_governance", "kubeconfig")
```

  k3d: `steps.apply_manifest(...)` with a ConfigMap document in `gpubox-test` twice succeeds (idempotent), then the test deletes it. (The NodePool CRD is not on k3d. The real tier applies the NodePool.)
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** `run()` iterates `steps_of(self.doc)` in place of M4d's fixed tuple. `_mirror` mirrors `spec.mirror_images(self.doc)` and clones the HyperPod chart only with `doc["hyperpod"]` (its image list comes from the rendered chart, as M4d). `_nodepool` calls `apply_manifest(self.kubeconfig, self.out["EksArn"], spec.gpu_nodepool(self.dep, self.doc))` between `intent` and `created` ledger records (kind `nodepool`, name `POOL`). The `_hyperpod` step's `create_cluster_request` uses `groups_of(doc)` (Task 4), unchanged otherwise.
- [ ] **Step 4: Run them to see them pass, then the gate and `make test-k3d 2>&1 | tail`.**
- [ ] **Step 5: Hand the diff to the main session.** A fresh reviewer reads `steps.py` and `cluster.yaml` against rulings 63-64 and the Global Constraints before Task 12's real run.

### Task 8: Delete and verify: Auto Mode's instances ($0)

Write this task after the spike's S6 confirms the instance tag key. If S6 found another key, use it everywhere below.

**Files:**
- Modify: `src/gpubox/targets/cluster/spec.py` (`auto_nodes_left`), `src/gpubox/targets/cluster/steps.py` (`Delete._verify`, the skip of steps with no ledger record), `spec.CARD_DELETE`
- Test: `tests/unit/test_cluster_spec.py`, `tests/unit/test_cluster_target.py`

**Interfaces:**
- Produces: `spec.AUTO_TAG = "eks:eks-cluster-name"` and `spec.auto_nodes_left(reservations: list[dict]) -> list[str]`. The second is pure. It takes `describe_instances`' `Reservations` and names each live instance as `"ec2 instance (Auto Mode) <type>"`, with no ID.

- [ ] **Step 1: Write the failing tests**

```python
def test_auto_nodes_left_counts_only_live_instances():
    res = [{"Instances": [{"InstanceType": "g6.xlarge", "State": {"Name": "running"}},
                          {"InstanceType": "c6a.large", "State": {"Name": "terminated"}},
                          {"InstanceType": "c6a.large", "State": {"Name": "shutting-down"}}]}]
    assert spec.auto_nodes_left(res) == ["ec2 instance (Auto Mode) g6.xlarge"]

def test_delete_skips_unrecorded_hyperpod_steps():
    # a ledger with only the stack, the mirror, kuberay, the nodepool and the kubeconfig recorded
    assert steps.delete_steps({("stack", "gpubox-cluster-3f9a1c"), ("nodepool", "gpubox-gpu")}) == (
        "bucket", "stack", "ecr", "verify")
```

  And the down card test: `spec.card_lines({"command": "down", ...})` names `the stack (VPC, endpoints, the EKS Auto Mode cluster and its nodes, roles, SSM instance)`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** `steps.delete_steps(live_keys) -> tuple[str, ...]` keeps `quotas`, `cluster` and `logs` only when a `hyperpod-cluster` is recorded. `bucket` stays, because the stack always made it, and delete empties it by exact name. `Delete._verify` adds `ec2.describe_instances(Filters=[{"Name": f"tag:{AUTO_TAG}", "Values": [self.n["eks"]]}])` into the same 5 min retry, and appends `auto_nodes_left` to `left`. The NodePool needs no delete: it lives in the cluster.
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 9: EKS plans on a gpubox cluster: the head on Auto Mode, `gpu-pool-excludes` ($0)

Build the head part (ruling 66) only if the spike said yes. Build `gpu-pool-excludes` always.

**Files:**
- Modify: `src/gpubox/targets/eks/hyperpod.py` (`HyperPod.auto_head`, and the `computeConfig` read when a HyperPod cluster is found), `src/gpubox/targets/eks/render.py` (`Placement.head_auto`, the head's selector, `_gpu_problem`'s allowed head selectors), `src/gpubox/targets/eks/target.py` (the head pick and the warning), `src/gpubox/targets/cluster/spec.py` (`pool_excludes`, `cluster_of_context`)
- Test: `tests/unit/test_eks_hyperpod.py`, `tests/unit/test_eks_render.py`, `tests/unit/test_cluster_spec.py`

**Interfaces:**
- Produces:
  - `render.AUTO = {"eks.amazonaws.com/compute-type": "auto"}` and `Placement(head_type: str | None, head_auto: bool = False)`
  - `hyperpod.auto_head(compute: dict | None) -> bool` (pure: enabled and `general-purpose` in its pools)
  - `spec.pool_excludes(doc: dict, node_selector: dict, gpus: int) -> dict | None` (pure: the `gpu-pool-excludes` warning or None)
  - `spec.cluster_of_context(index: dict, context_arn: str) -> str | None` (the gpubox cluster deployment whose ledger `eks_arn` is the context).

- [ ] **Step 1: Write the failing tests**

```python
def test_head_goes_to_auto_mode_on_a_mixed_cluster():
    pod = render._pod(..., hp=HyperPod(..., auto_head=True), role="head")  # the existing test helper's call, role head
    assert pod["spec"]["nodeSelector"] == {"kubernetes.io/arch": "amd64", "eks.amazonaws.com/compute-type": "auto"}
    assert render._gpu_problem(True, pod["spec"]) is None

def test_auto_head():
    assert hyperpod.auto_head({"enabled": True, "nodePools": ["general-purpose"]})
    assert not hyperpod.auto_head({"enabled": True, "nodePools": ["system"]}) and not hyperpod.auto_head(None)

def test_gpu_pool_excludes():
    doc = spec.doc_of("c", "us-east-1", {"types": ["g6", "g6e"], "max": 1}, [], False)
    assert spec.pool_excludes(doc, {"node.kubernetes.io/instance-type": "g6.xlarge"}, 1) is None
    w = spec.pool_excludes(doc, {"node.kubernetes.io/instance-type": "g5.xlarge"}, 1)
    assert w["code"] == "gpu-pool-excludes" and "g6, g6e" in w["message"]
    assert spec.pool_excludes(doc, {"node.kubernetes.io/instance-type": "g6.12xlarge"}, 4)["code"] == "gpu-pool-excludes"
    assert "can't size" in spec.pool_excludes(doc, {}, 1)["message"]
    assert spec.pool_excludes(doc, {}, 0) is None
```

  (`test_head_goes_to_auto_mode_on_a_mixed_cluster` uses the render tests' existing builder for a HyperPod head pod. The implementer replaces `...` with that builder's arguments.)
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `hyperpod.lookup` reads `computeConfig` in both branches. That is one more read in the found branch, inside the same `reads`. `HyperPod` gains `auto_head: bool = False`.
  - The head pick in `eks/target.py`: with `hp.auto_head`, use `Placement(head_type=None, head_auto=True)` and no group check for the head. The worker's group sizing is unchanged.
  - `render`: the head's `nodeSelector |= AUTO` when `head_auto`. `_gpu_problem` accepts the head selector `{**AMD64, **AUTO}`. Widen `render._pinned_values` by that value (M4a ruling note).
  - `eks/target.plan_deploy`: when `spec.cluster_of_context(index, cluster_arn)` names a gpubox cluster, add `spec.pool_excludes(spec.load(dep), cfg.eks.node_selector, gpus)` to the warnings. The message: `the worker asks <n> GPU(s) on <type>, but this gpubox cluster's GPU pool gpubox-gpu allows only <types> and at most <max> GPU(s), so Karpenter would leave it Pending; set [eks] node_selector to one of them, or re-run gpubox cluster create -d <id> --gpu <...>`.
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 10: Status, doctor and the reaper's `auto-node` ($0)

**Files:**
- Modify: `src/gpubox/targets/cluster/target.py` (`status_doc`, `status`), `src/gpubox/events.py` (the status schema), `src/gpubox/doctor.py` (`cluster_tools_check`), `tests/reaper/reap.py` (`auto-node`)
- Test: `tests/unit/test_cluster_target.py`, `tests/unit/test_doctor.py`, `tests/unit/test_reaper.py`

**Interfaces:**
- Produces:
  - `status_doc(described_stack, described_eks, described_hp | None, nodes, port_up, doc, auto_instances: list[dict])` with `"auto": {"pools": ["general-purpose", "gpubox-gpu"], "instances": {"<type>": count}}`, and with `"hyperpod"` only when there are groups
  - `doctor.cluster_tools_check(missing, has_cluster: bool, has_hyperpod: bool)`
  - `reap.auto_nodes(ec2, frame_names: list[str]) -> list[dict]` and the kind `auto-node` in the delete order right after the frame stack.

- [ ] **Step 1: Write the failing tests**

```python
def test_status_counts_auto_instances():
    inst = [{"InstanceType": "c6a.large", "State": {"Name": "running"}}] * 2 + [
        {"InstanceType": "g6.xlarge", "State": {"Name": "pending"}}]
    d = target.status_doc({"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, None, [], True, DEFAULT, inst)
    assert d["auto"] == {"pools": ["general-purpose", "gpubox-gpu"], "instances": {"c6a.large": 2, "g6.xlarge": 1}}
    assert "hyperpod" not in d and d["state"] == "ready"

def test_cluster_tools_check_needs_git_only_for_hyperpod():
    assert doctor.cluster_tools_check(["git"], has_cluster=True, has_hyperpod=False)["status"] == "ok"
    assert doctor.cluster_tools_check(["git"], has_cluster=True, has_hyperpod=True)["status"] == "fail"

def test_auto_node_found_only_for_an_owned_frame():
    # pure part: which instances a reap takes, from describe_instances pages and the proven frame names
    pages = [{"Reservations": [{"Instances": [
        {"InstanceId": "i-1", "State": {"Name": "running"}, "Tags": [{"Key": "eks:eks-cluster-name", "Value": "gpubox-test-ab12-3f9a1c"}]},
        {"InstanceId": "i-2", "State": {"Name": "running"}, "Tags": [{"Key": "eks:eks-cluster-name", "Value": "someone-else"}]}]}]}]
    assert reap.auto_node_ids(pages, ["gpubox-test-ab12-3f9a1c"]) == ["i-1"]
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `status` reads `ec2.describe_instances` by `AUTO_TAG` (every page) with `QUICK_READ`, besides M4d's reads. It makes the HyperPod reads only with `doc["hyperpod"]`. `cli status`'s text renderer prints `Auto Mode: general-purpose, gpubox-gpu (g6, g6e; at most 1 GPU); running: 2 x c6a.large, 1 x g6.xlarge`.
  - doctor: rename `hyperpod_tools_check` to `cluster_tools_check` with the `git` rule. Update `ALLOWED_IMPORTS` and the check's name in tests and the skill.
  - reaper: `auto_node_ids` (pure) and `auto_nodes`. `auto_nodes` describes instances with the tag filter of each proven frame name only, never a prefix. It calls `terminate_instances` on them after the frame stack's delete was sent. `--verify` names each still `pending`/`running`/`stopping`/`stopped`. Add any other kind the spike's S6 found, the same way (exact frame name, after the stack).
- [ ] **Step 4: Run them to see them pass, then the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 11: The test tier: one Auto Mode cluster per run ($0 code)

**Files:**
- Modify: `tests/hyperpod_frame.py` (`create_args`, `inventory`, `stops`), `tests/integration/hyperpod/conftest.py`, `test_hp_cpu.py`, `test_hp_gpu.py` (only run with `--hyperpod`), `Makefile`, `docs/verification.md`
- Create: `tests/integration/hyperpod/test_auto.py`
- Test: `tests/unit/test_hyperpod_frame.py` (renamed with the spec tests in M4d, for the frame's own pure tests)

**Interfaces:**
- Consumes: the CLI (Tasks 3-4) through the pty approve helper. Also `kube_harness.confine` and M4b's GPU-session helpers (`pool_allows`, the driver probe).
- Produces: `Frame(work, run=..., gpu=..., hyperpod=...)` and `Frame.create_args() -> list[str]`. Also the Make targets `test-cluster` and `test-cluster-hyperpod`, which replace `test-hyperpod` and `test-hyperpod-gpu`.

- [ ] **Step 1: Write the failing tests**

```python
def test_create_args(tmp_path):
    f = Frame(tmp_path, run="ab12", gpu=True, hyperpod=False)
    assert f.create_args() == ["cluster", "create", "--name", "test-ab12", "--gpu", "g6.xlarge:1"]
    f = Frame(tmp_path, run="ab12", gpu=True, hyperpod=True)
    assert f.create_args() == ["cluster", "create", "--name", "test-ab12", "--gpu", "g6.xlarge:1",
                               "--hyperpod", "ml.g5.xlarge:1", "--task-governance"]

def test_inventory_stops_on_the_ec2_gpu_quota():
    inv = clean_inventory()  # the existing stops tests' passing inventory, as a helper in the same test file
    inv["quotas"]["Running On-Demand G and VT instances"] = 0
    assert any("G and VT" in s for s in stops(inv, gpu=True, hyperpod=False))
    inv["quotas"]["Running On-Demand G and VT instances"] = 4
    assert stops(inv, gpu=True, hyperpod=False) == []
```

  (`clean_inventory()` is the dict the existing `stops` tests already build, lifted into a helper in this step.)
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `Frame.create_args`: `gpubox cluster create --name test-<run> --gpu g6.xlarge:1`. The exact type pins the cost, because Karpenter can't pick a dearer `g6`. The HyperPod session adds `--hyperpod ml.g5.xlarge:1 --task-governance`. `gpu.lock` stays exclusive for the whole GPU session, as M4d. The room check runs only with `--hyperpod`.
  - `inventory`/`stops`: also read the EC2 quota `Running On-Demand G and VT instances` (vCPUs, and a `g6.xlarge` needs 4). Refuse below 4 (8 with `--hyperpod`'s g5 counted by HyperPod's own quota, as M4d).
  - `test_auto.py`: one module, run first in both sessions. Every gated command goes through the CLI, approved on a pty. gpubox runs as the confined runner in `gpubox-test`. Its steps:
    1. the create card (Task 5's lines, with the `$/h` under the cap), `gpubox status -d <id>` `ready`, the Auto Mode line present, and tunnel `up`.
    2. doctor: every check ok or warned, with `cluster-tools` and `tunnel` ok.
    3. the echo app (`init --blank --on eks`). plan reads only (resourceVersions unchanged), and deploy reaches `ready`. Both pods sit on nodes labelled `eks.amazonaws.com/compute-type: auto` from `general-purpose` (`karpenter.sh/nodepool`). Then invoke on loopback, then down.
    4. nothing public: M4d's reads (no internet gateway, load balancer, target group, public IP or ELB-tagged subnet). Each Auto Mode instance has no `PublicIpAddress`, and sits in one of the stack's subnets.
    5. the GPU rung on `gpubox-gpu`, with `[eks] node_selector = {karpenter.sh/nodepool = "gpubox-gpu", node.kubernetes.io/instance-type = "g6.xlarge"}` and the pool's taint as toleration, as M4b's GPU session does. The rung runs the driver probe (`nvidia-smi`, driver at least 580) and the Ray CUDA app (`cuda` true, `L4`). It then runs Qwen3-0.6B in S3 mode (`/v1/models`, one chat completion). A `down` follows each. The GPU node is NotFound within 15 min after the last down (`WhenEmpty`, 5m). Record that, don't assert it.
    6. the plan's `gpu-pool-excludes` warning for a `g5.xlarge` selector (plan only, no deploy).
  - The HyperPod session runs `test_hp_cpu.py` and `test_hp_gpu.py` after `test_auto.py`. Change their asserts only where ruling 66 changes facts: the head's node is `auto` (not `ml.m5.xlarge`), and the worker sits on group `ml-g5-xlarge`. M4d's CPU-group checks (`hyperpod-static` on 2 x `ml.m5.xlarge`, the CPU S3 model on HyperPod) move to the Auto Mode nodes. Drop a check that tested only the CPU group. The implementer lists each dropped check in the diff's summary.
  - `Makefile`: `test-cluster` (`test_auto.py`, CPU and GPU rungs) and `test-cluster-hyperpod` (all three modules with `GPUBOX_TEST_HYPERPOD_GPU=1`), both through `verified`. Add the cap comment lines from this plan's cost section.
  - `docs/verification.md`: the HyperPod tier becomes "Cluster tier" (the commands, the cluster, the checks, the caps). The Reaper section gains `auto-node`.
- [ ] **Step 4: Run them to see them pass, then the gate.** `python -m tests.hyperpod_frame --inventory --gpu` runs only in Task 12, under the main session.
- [ ] **Step 5: Hand the diff to the main session.**

### Task 12: Skill and docs, then the real run (main session, after the human's approval)

**Files:**
- Modify: `skills/gpubox-deploy/references/eks.md` (the section "Create a private cluster", one entry per option). Also `skills/gpubox-deploy/SKILL.md`: the commands list, and in Never "never run `gpubox cluster create` without the person asking for a new cluster: it bills until delete". Also `docs/specs/2026-10-11-gpubox-interfaces.md` (the `gpubox cluster` commands, ruling 60's codes, `gpu-pool-excludes`, the status variant), `docs/verification.md` and `docs/spikes/hp/results.md`
- Test: the skill lints (`tests/unit/test_skill_*`)

The skill entries (each: what it does, what it bills, an example):
- `--name`
- `--gpu` and `--no-gpu`. `--gpu` defaults to `g6,g6e:1` and costs $0 at rest. While a worker runs, it bills the node's EC2 rate plus 12%, e.g. `g6.xlarge` about $0.90/h. Examples: `--gpu g6.xlarge:2`, `--gpu p4d:8`.
- `--hyperpod TYPE:COUNT`, which bills per node-hour until delete, e.g. `ml.g5.xlarge` $1.408/h. Example: `--hyperpod ml.g5.xlarge:1`. `--task-governance` goes with `--hyperpod`, and the add-on has no fee.
- `--region` (us-east-1 only)
- the fixed part (EKS $0.10/h, 11 endpoints $0.11/h plus $0.01/GB, `t3.nano` $0.0052/h, the KubeRay operator's node about $0.10/h)
- `delete` and `tunnel` (no bill)
- after create: `gpubox cluster tunnel -d <id>` in its own terminal, then `gpubox init --on eks --context <the ARN status prints> -n <namespace>`, and for a GPU worker `[eks] node_selector = {"node.kubernetes.io/instance-type" = "<a type of the pool>"}`.

- [ ] **Step 1: Write the docs.**
- [ ] **Step 2:** `make lint && make test 2>&1 | tail -20`.
- [ ] **Step 3 ($0):** `python -m tests.hyperpod_frame --inventory --gpu` (read-only).
- [ ] **Step 4 (only after the human approves the caps below):** `make test-cluster 2>&1 | tail -40`. If the spike said yes and the human approved it, also run `make test-cluster-hyperpod 2>&1 | tail -40`. Then `python -m tests.reaper.reap --all-test --verify`. On any abnormal exit, the first action is `python -m tests.reaper.reap --run <run> --apply`, then `--verify`.
- [ ] **Step 5:** `make coverage-finish` (the 95% gate). Write the results and the measured operator node type into `docs/spikes/hp/results.md` (an "M4e" section), and into `FIXED_RATES`/`CARD_TIME` if they differ. The main session commits.

---

## Cost estimate and caps

Rates, us-east-1: EKS $0.10/h, interface endpoint $0.01/h each (11), `t3.nano` $0.0052/h (M4d's `FIXED_RATES`, 2026-10-26). `g6.xlarge` EC2 On-Demand is $0.8048/h (`docs/verification.md`, M4b), and the Auto Mode fee is 12% [A8]. HyperPod costs $0.23/h for `ml.m5.xlarge` and $1.408/h for `ml.g5.xlarge` (`instances.json` `Cluster:`). Task 5 re-reads the EC2 rates through the Pricing API.

**The always-on part of a default cluster:** $0.10 + $0.11 + $0.0052 + about $0.10 (the operator's node, an amd64 C/M/R large plus 12%) = **about $0.32/h**. M4d's cluster cost $2.08/h. A GPU node bills only while a worker runs.

### The spike (Task 2)

One private Auto Mode cluster with one `ml.m5.xlarge` HyperPod node, no GPU. About 60 min: the stack 13, HyperPod to Ready 6, the probes 15, delete 15, slack 10.
- Expected: always-on $0.32 + the HyperPod node $0.23 + the probe pod's `general-purpose` node about $0.10, for 1 h, plus data: **about $0.70**.
- Worst case: delete deadlines (30 + 45 min) after a 1.5 h stall: about 2.75 h x $0.65 = $1.80.
- **Cap: $2.00 a try, at most 2 tries ($4.00).** No GPU, so no `gpu.lock`.

### The real run (Task 12)

`make test-cluster`: the cluster, the CPU rung, the GPU rung on one `g6.xlarge`, delete. About 2 h: create 20 min, the CPU rung 30, the GPU rung 60, delete 15. The GPU rung covers the probe, Ray CUDA and the S3-cached LLM, as M4b's GPU session measured 75.
- Expected: always-on 2 h x $0.32 = $0.64. The head's and the CPU worker's nodes cost about 2 x $0.19 for 0.75 h = $0.29. The `g6.xlarge` costs 1.1 h x $0.90 = $0.99, and the head's node then 1.1 h x $0.19 = $0.21. Data costs $0.10. Total: **about $2.25 a try**.
- Worst case: the 4 h session limit plus 1.25 h of delete deadlines. The GPU node runs at most `HP_GPU_S` (2 h) plus 30 min ($2.25). CPU nodes cost 4 h x $0.40 ($1.60), always-on 5.25 h ($1.68) and data $0.20. Total: $5.73. **Cap: $6.00 a try, at most 3 tries ($18.00).**

`make test-cluster-hyperpod` runs when the spike said yes (revised 2026-10-27 for the add-on ladder). The cluster keeps 2 x `ml.m5.xlarge` from create to delete (always-on $0.32 + $0.46 = $0.78/h). The run does the ladder (5 steps, 10 min each at most), then the CPU rung. UpdateCluster then adds the `ml.g5.xlarge` group, only for the GPU module (`Frame.add_gpu`, and `HP_GPU_S` and the GPU watchdog start at that call). Then come the GPU rung and delete. About 3.2 h: $0.78 x 3.2 = $2.50. The g5 costs about 1.3 h x $1.408 = $1.83. The head's and operator's Auto Mode nodes cost about $0.40, and data $0.20. Total: **about $4.90 a try**. Worst case: the 4 h session plus 1.25 h of delete deadlines ($4.10). The g5 runs at most `HP_GPU_S` plus 15 min ($3.17). Auto Mode nodes cost 4 h x $0.40 ($1.60), and data $0.20. Total: $9.07. **Cap: $9.50 a try, at most 2 tries ($19.00).** It holds `gpu.lock` exclusive from the create, because the g5 counts toward the shared GPU cap once added.

## Human approvals needed

1. **The spike** (Task 2): one private Auto Mode cluster with one `ml.m5.xlarge` HyperPod node. It runs in the SageMaker test account, us-east-1. **Cap: $2.00 a try, at most 2 tries**.
2. **The real Auto Mode run** (Task 12): `make test-cluster`, one `g6.xlarge`, **cap $6.00 a try, at most 3 tries**.
3. **The real HyperPod-on-Auto-Mode run** (Task 12, only if the spike says yes): `make test-cluster-hyperpod`, a `g6.xlarge` plus an `ml.g5.xlarge`, **cap $9.50 a try, at most 2 tries**.
4. **The EC2 G quota.** Nobody has read the test account's `Running On-Demand G and VT instances` vCPU quota yet (the inventory reads it, Task 11). If it is below 4, the run waits for your raise or your OK to use another GPU type.

## Open questions for the human (with recommendations)

1. **`gpubox hyperpod create`: alias or removal?** *Recommend:* removal (ruling 61). We have no users. An alias keeps a second name for one thing in the skill, the docs and the tests.
2. **The default GPU pool.** *Recommend:* `g6,g6e:1` (L4 and L40S, on-demand, at most 1 GPU, $0 at rest). The first alternative: no pool unless `--gpu` names one, so a GPU deploy would fail until a re-create. The second: a cap of 4, which leaves room for a 4-GPU `g6e.12xlarge`, up to about $11.75/h if a selector names it.
3. **The head on Auto Mode when `--hyperpod` is used** (ruling 66). *Recommend:* yes. There is then no HyperPod CPU group by default, which saves M4d's $0.46/h `ml.m5.xlarge:2` for the price of one `general-purpose` node. Alternative: keep M4c's head-on-a-group rule, and `--hyperpod ml.m5.xlarge:2` beside the GPU group.
4. **Where the run goes.** *Recommend:* the SageMaker test account (one cluster per run, as M4d), not the shared EKS test account. Its HyperPod quotas are known, and M4b's tier already covers the shared cluster's Auto Mode.
5. **The target's name.** *Recommend:* `cluster` (ruling 60), with the package moved to `targets/cluster/`. Keeping `hyperpod` as the internal name would label a cluster with no HyperPod in every index entry and ledger.
6. **Load balancing on.** Auto Mode's load balancing capability is enabled with compute and storage, as AWS's guide does. gpubox renders no LoadBalancer Service, no subnet is tagged for one and there is no internet gateway. So nothing public can be made. Another tool in the cluster could still ask for an internal NLB. *Recommend:* accept. If the spike shows `CreateCluster` takes compute without load balancing, turn it off in Task 1's follow-up.

## Execution

Recommended: subagent-driven. Use a fresh implementer and reviewer per task. The main session runs the spike (Task 2) right after Task 1. Then comes a whole-branch review, and only then Task 12's real run.
- Tasks 4, 5, 6 and 9 hand each other exact names (`doc_of`'s v2 keys, `groups_of`, `POOL`, `pool_excludes`). A shipped mistake bills by the hour or leaves an instance running, so a per-task reviewer pays for itself.
- If the spike says no: drop `--hyperpod` from Task 4, and the HyperPod kinds from Tasks 6-7 (keep M4d's code paths deleted, not dormant). Drop ruling 66 from Task 9, and the HyperPod session from Task 11.

## Self-review against the brief

| Brief item | Where |
|---|---|
| A spike first, docs checked and cited, sized down | "What the AWS docs say", Task 2, the spike's cap |
| Auto Mode with no NAT, which endpoints, private subnets, CNI vs HyperPod | the docs table, and Task 2 S2-S4, S7 |
| `cluster create` flags: `--hyperpod`, `--gpu`, region | ruling 59, Task 4 |
| `computeConfig`: general-purpose plus a GPU NodePool | ruling 63, Tasks 1 and 6 |
| The card's costs: Auto Mode fee, EKS, endpoints | ruling 68, Task 5, the cost section |
| Create and delete order, resume, ownership | rulings 64-65, Tasks 7-8, with M4d's ownership unchanged |
| Status and doctor | ruling 69, Task 10 |
| Kubeconfig and tunnel reused | Architecture, and unchanged M4d code |
| Migration of `hyperpod create` | ruling 61, Task 3, open question 1 |
| Plain EKS deploys: head on general-purpose, worker on the gpubox pool | ruling 67, Task 9, Task 11's rungs |
| Tests: one private cluster, CPU and GPU rungs, optional HyperPod rung, delete, reap, verify | Task 11, Task 12 |
| The reaper's new kinds | ruling 70, Task 10 |
| Human approvals with the spike's and run's costs | "Human approvals needed" |
| Open questions with recommendations | above |

Not checked (plan-only):

- whether `CreateCluster` accepts an Auto Mode orchestrator (the spike)
- the Auto Mode instances' tag key, and anything else that outlives a delete (spike S6, before Task 8)
- whether Auto Mode takes compute without load balancing (open question 6)
- the per-type Auto Mode fee beyond [A8]'s four types (Task 5 shortcut)
- the operator node's real type and rate (Task 12 records it)
- the test account's EC2 G vCPU quota (the inventory)

## Worker's rulings on the open questions (2026-10-27)

1 remove `gpubox hyperpod` (no users yet). 2 default GPU pool `g6,g6e`, at most 1 GPU. 3 with `--hyperpod`, the head on Auto Mode and no CPU group. 4 tests in the SageMaker test account. 5 the target is named `cluster`. 6 Auto Mode's load-balancing capability stays on, because it creates nothing until a Service of type LoadBalancer or an Ingress exists. gpubox's linter already refuses both, and the "nothing public" checks (no load balancer, no target group, no ELB-tagged subnet) run in every real session. **For the human:** the three cost caps below.
- 2026-10-27 human: approved all three M4e runs at the caps (spike $2.00 x2, test-cluster $6.00 x3, test-cluster-hyperpod $9.50 x2).

## Ruling: no networking add-ons on a plain Auto Mode cluster (human, 2026-10-27)

The human: "when you use eks auto mode, i don't think we need coreDNS, kube-proxy or VPC CNI. You can check how i set it up with the maintainer's production setup". Their CDK stack installs none of vpc-cni, kube-proxy, coredns or eks-pod-identity-agent. Auto Mode runs pod networking, service routing, DNS and Pod Identity on its own nodes. So the default `gpubox cluster create` (no `--hyperpod`) creates **no** EKS add-ons. With `--hyperpod`, the HyperPod nodes aren't Auto Mode nodes. They then need what AWS lists for HyperPod: vpc-cni at least 1.18.3, kube-proxy and the Pod Identity agent. They also need CoreDNS, so that pods on HyperPod nodes resolve names. Spike try 2 (running, with all four) records where each lands. Task 7 makes the list depend on `--hyperpod`, and the real runs check that DNS and Pod Identity work with none installed.

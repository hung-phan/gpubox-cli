# Spike: stop EKS from replacing an EFA node 30 minutes into a job

## Result so far (2026-11-18, measured)

**1. The override is a valid shape.** EKS accepted, and echoed back on the node group:
`{"nodeMonitoringCondition":"NetworkingReady","nodeUnhealthyReason":"InterfaceNotUp","minRepairWaitTimeMins":10,"repairAction":"NoAction"}`.
The `NetworkNotReady` spelling the eksctl docs use is not needed.

**3. The cause is the OS, not the attachment type — and a managed node group on AL2023 has no false condition at
all.** Both layouts were run on c6in.32xlarge with the same agent (v1.7.7) and the same cluster:

| Extra card | Netdev on the node | Agent checks | `NetworkingReady` |
|---|---|---|---|
| `efa-only` | none at all | `lo`, `ens5` | True |
| `efa` (ENA+EFA) | `ens6`, **with an IP** (10.0.x.x) | `lo`, `ens5`, `ens6` | True |

AL2023 *configures* the EFA interface, so the netdev is up and the agent is happy. Auto Mode's Bottlerocket attaches
`eth1` and never gives it an address, and that unconfigured netdev is what the agent reports as `InterfaceNotUp`.
So the condition is not inherent to EFA, to p4d, or to the attachment type: **it is what Bottlerocket under Auto Mode
leaves behind.** Moving the GPU pool to an AL2023 managed node group removes it outright, which also removes the
30-minute timer and the reliance on the accidental 20%-unhealthy brake.

**What this spike did NOT prove:** that the `NoAction` override stops a replacement. The condition never appeared on
AL2023, so there was nothing to repair and the override was never exercised. It is accepted by the API and sits in
the node group as insurance; its effect is still untested. That is the honest state, and it no longer blocks the
decision, because the first line of defence is now the AMI rather than the override.

**Superseded hypothesis, kept because it was wrong in an instructive way:** the first `efa-only` node looked like
proof that the attachment type was the cause. One more run with `efa` falsified it — the netdev appeared *and was
up*. One observation of an absence was not enough; the second layout is what separated "no netdev" from "netdev
that works".

**2. The attachment type looked like the cause, and is not (see 3).** A node
launched with its extra card as `InterfaceType: efa-only` reported `NetworkingReady: True`, and the node monitoring
agent's own log lists the interfaces it checks:

```
"Checking interface","interface":"lo"
"Checking interface","interface":"ens5"
```

Only those two, while EC2 shows the `efa-only` ENI attached on network card 1 with no private IP. **An `efa-only`
ENI creates no network device at all**, so there is nothing for the agent to look at and no condition to report.
Auto Mode's p4d nodes report `eth1` with a MAC, which means Auto Mode attaches EFA as `efa` (ENA+EFA) — that one
*does* create a netdev, the CNI never gives it an IP, and the agent calls it down. Same instance family, same
agent, opposite outcome, decided by one launch-template field.

So a managed node group can avoid the condition outright: **card 0 as `efa` (ENA plus one EFA device), the remaining
cards as `efa-only`** — full fabric, one netdev, nothing to misreport. The `NoAction` override then becomes
belt-and-braces rather than the mechanism, which is a much better place to stand.

Still to prove, cheapest first:
- the condition DOES appear with the extra card as `efa`, and the `NoAction` override stops the replacement
  (c6in.32xlarge, ~$11, launch template v2 — running);
- on p4d: no condition with the mixed `efa` + `efa-only` layout, `vpc.amazonaws.com/efa` still advertises 4, and a
  2-node job's NCCL still selects the efa provider (~$33 for half an hour of a pair).

Note for the write-up: the agent add-on version here is v1.7.7, the same version whose source carries
`excludedInterfaceNameRegexps`. It needed none of that — the interface simply did not exist.

**Question.** Every EFA node reports `NetworkingReady: False` with reason `InterfaceNotUp`, because an EFA-only
interface takes no IP address. EKS replaces a node in that state after 30 minutes, deleting its pods with a minimal
grace period and bypassing PodDisruptionBudgets. Can a managed node group's `nodeRepairConfigOverrides` turn that
into `NoAction`, so a long video job survives?

Status: **designed and half-built, not yet answered.** The experiment below is ready to run.

## What is settled (AWS docs, 2026-11-18)

- `NetworkingReady: False` → repair action **Replace**, after **30 minutes**
  ([node-repair](https://docs.aws.amazon.com/eks/latest/userguide/node-repair.html)).
- **EKS Auto Mode cannot configure node repair at all** — "always enabled there, with the default settings". So the
  nodes that must survive cannot be Auto Mode nodes. This is the whole reason the GPU pool would move to a managed
  node group.
- On Auto Mode the **reason is ignored**: repair acts on the condition status alone, so `InterfaceNotUp` counts.
- `karpenter.sh/do-not-disrupt` (which gpubox sets on every pod) **does not** exclude a node from repair.
  `karpenter.sh/do-not-repair` exists only on self-managed Karpenter v1.15+.
- Managed node groups take `nodeRepairConfig`, whose `nodeRepairConfigOverrides` entries need all four fields:
  `nodeMonitoringCondition`, `nodeUnhealthyReason`, `minRepairWaitTimeMins` (10-120, multiple of 10) and
  `repairAction` ∈ {`Replace`, `Reboot`, **`NoAction`**}.
- Repair also stops while **more than 20% of a node pool's nodes are unhealthy**. A GPU pool whose nodes all carry
  EFA is 100% unhealthy, which is why no run has been killed yet (`NodeRepairBlocked` events, read on the cluster).
  That protection is accidental: it ends as soon as the pool also runs GPU nodes without EFA.
- The node monitoring agent (v1.7.7) also carries `excludedInterfaceNameRegexps`, which skips the
  `InterfaceNotUp` / `InterfaceNotRunning` checks per interface name, and its defaults already exclude IPoIB
  (`ib*`, `ibp*`) as false positives on accelerated instance families. It is **not** a fix here: an EFA ENI is named
  `eth1`, which is indistinguishable by name from a genuine secondary ENI, and a real `eth1` failure must still be
  reported. Worth asking AWS for identity-based exclusion (the agent already enumerates EFA PCI devices), but that
  is a feature request, not something gpubox can ship.

## The experiment

Two managed node groups in one cluster, one node each, same instance type, same private subnet, both with node
repair enabled and **the 20% brake disabled** (`maxUnhealthyNodeThresholdPercentage: 100`), so the override is the
only thing that can prevent a replacement:

| Node group | `nodeRepairConfigOverrides` | Expected after ~35 min |
|---|---|---|
| control | none | node replaced |
| treated | `NetworkingReady`/`InterfaceNotUp` → `NoAction`, and `InterfaceNotRunning` → `NoAction` | node still there |

Without the control the result means nothing: a node that survives might only prove the timer never fired.

**Instance type: an EFA-capable CPU type (c6in.32xlarge), not p4d.** The question is about a node condition and a
repair timer, with no GPU work in it, and the condition comes from the EFA-only interface, which any EFA type has.
That is ~$7/h instead of ~$33/h, uses the Standard vCPU quota instead of the scarce P quota, and leaves the p4d
capacity reservation alone. The GPU node group (p4d, device plugins, real job) is the step after this one.

**Launch template.** A normal primary ENI (`InterfaceType: interface`, no public IP) plus one
`InterfaceType: efa-only` interface on network card 1. That second interface is what takes no IP and produces the
report. Security group allows all traffic to itself only, as EFA requires, and nothing from outside.

## Already built (on a gpubox-made test cluster)

- EFA security group, self-traffic only.
- Node role with `AmazonEKSWorkerNodePolicy`, `AmazonEC2ContainerRegistryReadOnly`, `AmazonEKS_CNI_Policy`, and its
  cluster access entry (`EC2_LINUX`).
- Launch template with the `efa-only` interface above.
- Add-ons `kube-proxy` and `eks-node-monitoring-agent` (both ACTIVE, 0 desired: they refuse to schedule on Auto Mode
  nodes, which is also the proof that adding them does not disturb Auto Mode).

## The blocker, and the fix

The `vpc-cni` add-on fails with `ConfigurationConflict` on
`ConfigMap amazon-vpc-cni - .data.enable-network-policy-controller`: gpubox's own cluster code creates that
ConfigMap (`targets/cluster/spec.py`, `NETWORK_POLICY_CONFIGMAP`), and the add-on will not adopt a key it does not
own. A managed node group node needs a CNI or it stays `NotReady`, and `Ready: False` is itself a repair condition —
which would replace the node for the wrong reason and void the experiment.

Fix: delete the `CREATE_FAILED` add-on, then create it with `--resolve-conflicts OVERWRITE`, then put
`enable-network-policy-controller: "true"` back. The cluster has no NetworkPolicy objects (gpubox's manifest linter
forbids creating them), so the window carries no behaviour change, and `gpubox cluster create` writes the key again
anyway.

## The run, ready to paste

Once the CNI add-on is ACTIVE, the whole experiment is these two node groups (`<cluster>`, `<subnet>`, `<role>` and
`<lt>` from the pieces above). Both disable the brake with `maxUnhealthyNodeThresholdPercentage: 100`, so a
replacement that does not happen is the override's doing and nothing else.

```sh
# control: node repair on, no overrides -- expect this node to be replaced ~30 min after it reports the condition
aws eks create-nodegroup --cluster-name <cluster> --nodegroup-name gpubox-spike-control \
  --node-role <role> --subnets <subnet> --launch-template name=gpubox-spike-efa \
  --instance-types c6in.32xlarge --ami-type AL2023_x86_64_STANDARD \
  --scaling-config minSize=1,maxSize=1,desiredSize=1 \
  --labels gpubox-spike=control \
  --node-repair-config '{"enabled":true,"maxUnhealthyNodeThresholdPercentage":100,
    "maxParallelNodesRepairedCount":1}'

# treated: the same, plus NoAction for the two EFA-only interface reasons -- expect this node to survive
aws eks create-nodegroup --cluster-name <cluster> --nodegroup-name gpubox-spike-treated \
  --node-role <role> --subnets <subnet> --launch-template name=gpubox-spike-efa \
  --instance-types c6in.32xlarge --ami-type AL2023_x86_64_STANDARD \
  --scaling-config minSize=1,maxSize=1,desiredSize=1 \
  --labels gpubox-spike=treated \
  --node-repair-config '{"enabled":true,"maxUnhealthyNodeThresholdPercentage":100,
    "maxParallelNodesRepairedCount":1,"nodeRepairConfigOverrides":[
      {"nodeMonitoringCondition":"NetworkingReady","nodeUnhealthyReason":"InterfaceNotUp",
       "minRepairWaitTimeMins":10,"repairAction":"NoAction"},
      {"nodeMonitoringCondition":"NetworkingReady","nodeUnhealthyReason":"InterfaceNotRunning",
       "minRepairWaitTimeMins":10,"repairAction":"NoAction"}]}'
```

What to watch, every few minutes for ~40 minutes after both nodes report the condition:

```sh
kubectl get nodes -L gpubox-spike -o custom-columns=\
NAME:.metadata.name,AGE:.metadata.creationTimestamp,SPIKE:.metadata.labels.gpubox-spike,\
NET:'.status.conditions[?(@.type=="NetworkingReady")].status'
kubectl get events -A --field-selector reason=NodeRepairBlocked --sort-by=.lastTimestamp | tail
```

The result is the **instance id** of each node before and after: a control node that changes id and a treated node
that does not is the answer. Two conditions must hold for the run to mean anything, and both are worth checking
before the wait starts: each node reports `NetworkingReady: False` with reason `InterfaceNotUp` (otherwise the
`efa-only` interface did not behave as expected and there is nothing to repair), and no `NodeRepairBlocked` event
appears (otherwise the brake, not the override, is what spared the node).

`nodeMonitoringCondition` is `NetworkingReady`, which is what the live nodes report and what the node-repair
reference lists. The eksctl documentation shows `NetworkNotReady` for the same thing; if the API rejects
`NetworkingReady`, try that spelling before concluding anything about the override.

## The decision, now that the cause is known

The condition is what **Bottlerocket under Auto Mode** leaves behind, so every fix is a choice about who provisions
GPU nodes. Auto Mode gives no AMI choice and no repair configuration, so the four options are:

| Option | False condition | Per-pod provisioning | What it costs us |
|---|---|---|---|
| **A. Auto Mode (today)** | yes, 30-min timer | yes, free | nothing new; a job over 30 min can be killed once the GPU pool also holds non-EFA nodes |
| **B. Self-managed Karpenter, AL2023 AMI family** | **no** | yes | we install and operate Karpenter: controller, NodePools, EC2NodeClass, AMI lifecycle. Also gains `karpenter.sh/do-not-repair` (v1.15+) |
| **C. Managed node group** | **no** | **no** | gpubox must own GPU node lifecycle: scale the group up before a deploy and down after, or run the Cluster Autoscaler. Plus CNI, kube-proxy, monitoring agent, EFA and NVIDIA device plugins, and a second scheduling label |
| **D. Stay on Auto Mode, ask AWS** | not yet | yes | file the ask: Bottlerocket should configure the EFA netdev, or the agent should skip a netdev that belongs to an EFA device (it already enumerates them) |

**Recommendation: A plus D, and revisit only when a real job needs more than 30 minutes.** The reasoning is the
measurement, not taste: the 2-node job is **8.7 minutes**, the 30-minute timer needs *both* a job over 30 minutes
*and* a GPU pool that also runs non-EFA nodes (otherwise the 20%-unhealthy brake holds), and the card now warns
about exactly that. Against which C asks gpubox to take back the node lifecycle Auto Mode removed — the single
biggest thing that makes a deploy one command — and B asks it to operate Karpenter, for a failure mode no measured
job has hit.

**The trigger to revisit is concrete**, so this is not a decision to re-argue every time: a user wants a job over
30 minutes (4 nodes, higher resolution, or fine-tuning on the same pool), or a GPU pool that mixes EFA and non-EFA
node types. Then option B, not C: it keeps per-pod provisioning, which is the product's model.

## Reference: what C would have needed

Then the GPU pool becomes a managed node group on gpubox-made clusters, and that is a real piece of work, because
Auto Mode currently supplies for free everything the node group must then carry:

1. `infra/lib/cluster.ts`: the node group, its launch template (EFA interfaces per the instance type's network
   cards), `nodeRepairConfig` with the two overrides, one AZ (EFA is same-AZ), the capacity reservation when given,
   labels and the GPU taint.
2. Add-ons that Auto Mode covered: `vpc-cni`, `kube-proxy`, `eks-node-monitoring-agent`, plus the EFA device plugin
   (`vpc.amazonaws.com/efa`) and the NVIDIA device plugin (`nvidia.com/gpu`) — on Auto Mode both are built in.
3. `targets/eks/render.py`: GPU workloads select the node group's own label instead of `karpenter.sh/nodepool`,
   which is Karpenter's and does not exist on managed node group nodes.
4. The CPU pools stay Auto Mode. That is two mechanisms in one cluster, which argues against it on the
   one-best-setup rule — so the decision to adopt it belongs to the maintainer, after this spike answers whether the
   override works at all.

## Teardown (done, 2026-11-18)

Deleted and verified: both node groups, the launch template, the EFA security group, the cluster access entry, and
the three EKS policies detached from the node role. No instance left, no ENI left, and
`enable-network-policy-controller` is back to `true`.

Two things deliberately left in place:

- **The three add-ons** (`vpc-cni`, `kube-proxy`, `eks-node-monitoring-agent`). They sit at 0 desired until a
  non-Auto-Mode node exists — which is also the evidence that adding them does not disturb Auto Mode — and deleting
  `vpc-cni` would take gpubox's own `amazon-vpc-cni` ConfigMap with it.
The node role took one extra step: an account automation attaches `InfoSecHostMonitoringPolicy-DO-NOT-DELETE` to
every new role, and a role cannot be deleted while a policy is attached. Detached from that role only (never the
policy itself) and the role is gone. A sweep by tag afterwards found no instance, security group, launch template or
node group left.

Total spend: about $10 of c6in time.

## p4d viability: green (2026-11-18)

The shape works. One `p4d.24xlarge` node group, `AL2023_x86_64_NVIDIA`, card 0 `efa` and cards 1-3 `efa-only`, in
one private subnet, targeting the capacity reservation, with the two device plugins applied (authored locally,
pinned, confined by `nodeSelector`):

```
ip-10-0-250-177  Ready=True  gpu=8  efa=4  bad=-
```

`nvidia.com/gpu` 8, `vpc.amazonaws.com/efa` 4, and **no false condition at all** — the node group that the decision
above rejected on cost is now the one the maintainer asked for, scoped to the EFA case, and it does what it needs to.
Scaled to 0 immediately after the read.

Two costs confirmed rather than assumed: there is **no managed add-on** for either device plugin, so gpubox vendors
both (NVIDIA `v0.17.3`, `aws-efa-k8s-device-plugin` `v0.5.20`), and device-plugin upgrades have a known interaction
with static CPU-manager policies, so that is a standing maintenance surface.

## Production code, real cluster (2026-11-18)

The node group gpubox makes itself, not a hand-built spike one. `[eks] nodes = 2` on a gpubox-made cluster, apply
phase 2 min 41 s including the wait for the group:

```
NAME                          READY  NET   REASON              GPU  EFA  ZONE
ip-10-0-198-192.ec2.internal  True   True  NetworkingIsReady   8    4    us-east-1b
ip-10-0-245-226.ec2.internal  True   True  NetworkingIsReady   8    4    us-east-1b
```

`NetworkingReady: True`, reason `NetworkingIsReady`, on nodes carrying four EFA devices each — the condition that
drove this whole redesign does not exist on AL2023. Both nodes in one AZ by construction (one subnet), the capacity
reservation found on the cluster's own NodeClass and named in the launch template, and the pods bound one per node
the moment they were created, because the apply waits for the group rather than leaving pods Pending.

The `NoAction` override is still in the node group and still unexercised. That is now permanent: with no condition to
repair, nothing will ever exercise it, and it stays as insurance against a future AMI that behaves like Bottlerocket.

## The disk, and what it also fixed (2026-11-18, second run)

With the root volume and `localStorage: RAID0` in the launch template, the same two-node deploy:

```
NAME                          GPU  EFA  EPHEMERAL        NET   ACCEL
ip-10-0-213-241.ec2.internal  8    4    6764026333043    True  True
ip-10-0-226-214.ec2.internal  8    4    6764026333043    True  True
```

**6.76 TB of ephemeral storage** instead of 20 GiB, `DiskPressure: False`, and — unplanned —
**`AcceleratedHardwareReady: True`**. The `DCGMError` of the first run was downstream of the full disk, not a
property of the AMI: DCGM could not work on a node whose disk was full. So the condition is genuinely healthy, the
repair override I nearly wrote for it would have been dead code twice over, and the only thing the first run was
missing was somewhere to put the bytes.

> **Caveat added 2026-11-19, and it matters more than the reading above.** This `True` is good data about *November's*
> node monitoring agent and misleading data about today's. On a cluster created 2026-11-19 the add-on resolved to
> `v1.7.7-eksbuild.1`, whose chart runs `nv-hostengine` in a separate `dcgm-server` DaemonSet tolerating
> `nvidia.com/gpu` and nothing else — which cannot schedule on a gpubox GPU node, because ours also carries
> `gpubox/pool=gpu`. That cluster reports `DCGMError`, and the fix is `spec.NODE_MONITORING`. The reading here was
> taken against an agent with no such DaemonSet, so there was no pod for the taint to block and nothing to see. The
> entry stands as written; it is simply not evidence about any cluster built since the split.

## EFA is not matched by CIDR rules (2026-11-18, third run)

The node group was healthy, the weights were on disk, and SGLang still failed to start. NCCL raised
`RuntimeError: NCCL error: remote process exited or there was a network error` on its first allreduce, and the cause
was in libfabric's completion queue:

```
NCCL WARN NET/OFI Request ... completed with error: err: 103, prov_errno: 4126,
strerror: Unresponsive receiver (reachable by EFA device but handshake failed)
```

"Reachable by EFA device but handshake failed" is the shape of a security group problem, and the security groups
looked right — both had the self-referencing all-traffic **ingress** rule EFA is documented to need:

| group | on which cards | ingress from itself | egress to itself |
|---|---|---|---|
| `eks-cluster-sg-<cluster>` (ClusterSg) | card 0 | yes | **yes** |
| `gpubox-<id>` (FrameSg) | every card | yes | **no**, only `0.0.0.0/0` |

EKS's own rule carries the explanation in its description: *"Allows EFA traffic, which is not matched by CIDR
rules."* EFA's RDMA traffic has no IP header, so an allow-all rule to `0.0.0.0/0` does not match it. A group whose
egress is only that rule blocks EFA outright.

That is why card 0 worked and nothing else did. Card 0 is in both groups, so the cluster group's self-egress rule
carried it — hence the one honest `0[0] -> 8[0] via NET/Libfabric/0/GDRDMA` line in the first attempt. The `efa-only`
cards were in FrameSg alone.

Two fixes, because they cover different clusters:

- **The launch template** puts every card in both groups, the same pair as card 0. This needs no stack update, so it
  works on a cluster built before this change and on a cluster gpubox did not make, where gpubox cannot edit a
  security group at all.
- **The cluster stack** gives FrameSg the self-referencing egress rule, so gpubox's own group is sufficient by itself.

A CDK trap sits in the second one. `addEgressRule` **silently drops** a rule it judges redundant against the group's
own `allowAllOutbound` — which is precisely the assumption the rule exists to correct — and setting
`allowAllOutbound: false` makes CDK refuse an all-traffic `anyIpv4` egress rule outright
(`CannotAddTrafficEgressRule`). The rule is therefore the L1 `CfnSecurityGroupEgress`.

Measured after the rule was added to the live group and the pods restarted:

```
prov_errno 4126 occurrences: 0
12 channels via NET/Libfabric/0/GDRDMA
12 channels via NET/Libfabric/1/GDRDMA
12 channels via NET/Libfabric/2/GDRDMA
12 channels via NET/Libfabric/3/GDRDMA
```

All four cards, cross-node, with GPUDirect RDMA. The EFA node group now delivers the thing it exists for.

## CoreDNS was a single node's job (2026-11-18)

Found while answering a peer session's question, and worth recording because the cause was not the one either of us
assumed. On a gpubox cluster both CoreDNS replicas sat on the one Auto Mode system node. The reason is not Karpenter
consolidation, so a `kubernetes.io/hostname` spread constraint alone would not have moved them: the add-on's pod
tolerates only `CriticalAddonsOnly` and the control-plane taint, and **every** other node on a gpubox cluster carries
the `gpubox/pool` taint. There was nowhere else DNS could go, and its own anti-affinity is `preferred`, which cannot
win against zero eligible nodes.

So the fix is tolerations first, then spread, through the add-on's `configurationValues` (which survives an add-on
upgrade): the two defaults restated, since the field replaces the list, plus `gpubox/pool=cpu`, plus a hostname
spread at `ScheduleAnyway` so a one-node cluster still gets DNS rather than a `Pending` replica. Not the GPU pool: a
`stop` scales a deployment's node group to 0 and would evict DNS with it. The add-on's own PodDisruptionBudget
(`maxUnavailable: 1`) is left alone, and it is what stops a consolidation from taking both replicas at once.

One gap stays open knowingly. `gpubox-cpu` consolidates `WhenEmptyOrUnderutilized` after 5m, so on an idle cluster
it empties and DNS is back on the system node alone; nothing re-spreads running pods when a CPU node reappears. The
cheap close is `kubectl -n kube-system rollout restart deploy/coredns`, and gpubox will not do it: CoreDNS is a
cluster-wide component the user owns, often shared, and restarting it as a side effect of deploying one model is a
larger action than the problem. When gpubox creates the add-on itself, the pods are new at that moment and land
correctly anyway.

# EKS add-ons for Auto Mode, with and without HyperPod

Date: 2026-10-27. Scope: `gpubox cluster create`, which makes a fully private EKS Auto Mode cluster (no NAT, no IGW, interface endpoints, private API) and optionally attaches SageMaker HyperPod instance groups (`--hyperpod`). Sources are AWS docs (read through the aws-knowledge MCP) and AWS's own GitHub charts. Facts from the earlier spike are marked "spike".

## Short answer

| | Plain Auto Mode | Auto Mode + HyperPod |
|---|---|---|
| vpc-cni | no | **yes** (1.18.3 or later, and the spike ran 1.22.4) |
| kube-proxy | no | **yes** |
| coredns | no | **yes** (HyperPod pods need a `kube-dns` Service) |
| eks-pod-identity-agent | no | **yes** if any pod on HyperPod uses Pod Identity (the HyperPod operators do) |
| HyperPod Helm chart | no | **yes** (required) |
| aws-guardduty-agent | not ours. GuardDuty adds it | not ours |

No configuration values are needed to pin vpc-cni, kube-proxy or eks-pod-identity-agent. Their default affinity already keeps them off Auto Mode nodes. CoreDNS is the exception. It has no such rule, so it will run on Auto Mode nodes. That is fine (see section 1).

## 1. Add-ons in a mixed cluster

- Auto Mode has built-in pod networking, service networking, cluster DNS, block storage, load balancing and the Pod Identity agent. That makes VPC CNI, kube-proxy, CoreDNS, the EBS CSI driver and the Pod Identity agent redundant **on Auto Mode compute**. "However, if your cluster combines Auto mode with other compute options like self-managed EC2 instances, Managed Node Groups, or AWS Fargate, these add-ons remain necessary." AWS added anti-affinity rules so add-on pods schedule only on supported compute types, and `DescribeAddonVersions` reports each version's `computeTypes`. https://docs.aws.amazon.com/eks/latest/userguide/eks-add-ons.html , https://docs.aws.amazon.com/eks/latest/userguide/addon-compat.html
- The EKS FAQ says the same: you still need these add-ons for workloads not on Auto Mode. https://aws.amazon.com/eks/faqs/
- HyperPod nodes are "other compute" here. HyperPod requires the VPC CNI (see section 2), and in the spike aws-node and kube-proxy ran on the HyperPod nodes.

**How they are kept off Auto Mode nodes.** AWS's own Helm charts carry a required node affinity:

```yaml
- key: "eks.amazonaws.com/compute-type"
  operator: NotIn
  values: [fargate, hybrid, auto]
```

- VPC CNI chart `values.yaml`: https://raw.githubusercontent.com/aws/amazon-vpc-cni-k8s/master/charts/aws-vpc-cni/values.yaml
- Pod Identity agent chart `values.yaml` (same rule on the main DaemonSet, and the separate hybrid DaemonSets are off by default): https://raw.githubusercontent.com/aws/eks-pod-identity-agent/main/charts/eks-pod-identity-agent/values.yaml
- HyperPod nodes do not carry `compute-type=auto` (spike: aws-node scheduled on them), so the rule lets these DaemonSets run there. No `configurationValues` are needed.
- kube-proxy: no public chart. The spike showed it on HyperPod nodes only, which matches the add-on anti-affinity described in the add-ons page above. Only a real run proves the exact rule (`kubectl get ds kube-proxy -n kube-system -o yaml`).
- CoreDNS: the add-on's documented default affinity checks only `kubernetes.io/os` and `kubernetes.io/arch` (https://aws.amazon.com/blogs/containers/recent-changes-to-the-coredns-add-on/), and in the spike CoreDNS ran on the Auto Mode nodes. That is harmless. AWS fixed a bug where a CoreDNS pod on an Auto Mode node could intercept DNS queries from other pods on that node. Auto Mode pods now always use the node-local DNS. https://aws.amazon.com/blogs/containers/faster-nodes-smarter-scaling-whats-new-inside-amazon-elastic-kubernetes-service-amazon-eks-auto-mode/

**DNS for pods on HyperPod nodes: they need CoreDNS.** Auto Mode's DNS is node-local: "every node runs its own CoreDNS instance ... as a systemd process rather than a pod", and Auto Mode nodes resolve correctly "even when no `kube-dns` Service is installed". https://aws.amazon.com/blogs/containers/faster-nodes-smarter-scaling-whats-new-inside-amazon-elastic-kubernetes-service-amazon-eks-auto-mode/ That resolver exists only on Auto Mode nodes. A HyperPod node's kubelet points pods at the `kube-dns` Service, so the coredns add-on (which creates that Service and its pods) is required. With CoreDNS on Auto Mode nodes, HyperPod-node DNS goes HyperPod pod, then kube-proxy, then a CoreDNS pod on an Auto Mode node. That depends on the security group rules in section 3. A pinning value is optional. To keep a replica close to HyperPod, set the add-on's `affinity` to prefer nodes without `eks.amazonaws.com/compute-type=auto`. On GPU-only HyperPod groups this would put CoreDNS on GPU nodes, so the default is better. (The hybrid-nodes doc gives the same "one replica on each side" advice for mixed clusters: https://docs.aws.amazon.com/eks/latest/userguide/hybrid-nodes-add-ons.html)

## 2. What HyperPod requires on EKS

From the prerequisites page, https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-prerequisites.html :

- Kubernetes 1.30 to 1.35.
- Authentication mode `API` or `API_AND_CONFIG_MAP`. Auto Mode already needs access entries, so `API` works.
- **VPC CNI 1.18.3 or later. "AWS VPC CNI plugin for Kubernetes is the only CNI supported by SageMaker HyperPod."** Subnets must be private.
- Distinct IAM roles: the HyperPod execution role for HyperPod nodes and the EKS node role for EKS nodes.
- Add-ons you "can continue using": kube-proxy, CoreDNS, VPC CNI, Pod Identity, the GuardDuty agent, FSx CSI, Mountpoint for S3 CSI, ADOT, CloudWatch Observability. Do not install a CSI driver that manages local NVMe. The HyperPod AMI owns it as LVM `vg.01`.
- Each HyperPod instance has one ENI, so the pod limit is low (ml.m5.xlarge: 14, ml.p4d.24xlarge: 49).
- Only `hostNetwork` pods reach IMDS. "Use the Amazon EKS Pod identity or the IAM roles for service accounts (IRSA)" for pod credentials.
- IPv6 pods only on a cluster created as IPv6.
- The health monitoring agent is needed for node auto-recovery. Deep health checks and the agent support GPU and Trainium only. CPU instances get no auto-replacement. During a deep health check nodes get the taint `sagemaker.amazonaws.com/node-health-status=Unschedulable:NoSchedule`.
- The page says nothing about Auto Mode either way. The spike showed CreateCluster accepts an Auto Mode orchestrator.

Helm chart, https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-install-packages-using-helm-chart.html :
- "This Helm installation step is required" when you create the cluster through the APIs. Without it HyperPod "might not function correctly or the creation process fail[s] entirely". The namespace is `aws-hyperpod`, and you can't change it. The chart is `helm_chart/HyperPodHelmChart` in `github.com/aws/sagemaker-hyperpod-cli`, installed into `kube-system`.
- Required components: the health-monitoring agent, deep health check RBAC and job-auto-restart RBAC. The device plugins `nvidia-device-plugin` (GPU), `neuron-device-plugin` (Neuron) and `aws-efa-k8s-device-plugin` (EFA) are needed for those instance types. It also installs Kueue, the Kubeflow training and MPI operators, and others.

HyperPod security groups: pick groups "attached to the Amazon EKS cluster or whose inbound traffic is permitted by the security group associated with the Amazon EKS cluster". https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-eks-operate-console-ui-create-cluster.html

## 3. How Auto Mode treats a node it does not manage

- **CNI.** On Auto Mode nodes, AWS runs the networking off the node: it manages ENIs, uses prefix delegation by default, and enforces network policies with eBPF. Custom VPC CNI settings and other CNIs are not supported there. https://docs.aws.amazon.com/eks/latest/userguide/auto-networking.html , https://docs.aws.amazon.com/whitepapers/latest/security-overview-amazon-eks-auto-mode/eks-auto-mode-data-plane.html On HyperPod nodes the CNI is the VPC CNI add-on (the aws-node DaemonSet). Auto Mode does nothing on them.
- **kube-proxy mode.** For Auto Mode nodes AWS documents only "service networking" as built in, not the mode. On HyperPod nodes it is the kube-proxy add-on, whose default is iptables. nftables and ipvs are opt-in. https://docs.aws.amazon.com/eks/latest/best-practices/nftables.html , https://repost.aws/knowledge-center/eks-configure-ipvs-kube-proxy Both kinds of node program the same ClusterIP Services from the API, so the mode does not need to match. aws-node needs a running kube-proxy before it becomes Ready. https://repost.aws/knowledge-center/eks-cni-plugin-troubleshooting
- **IP family.** It is set per cluster at creation and can't be changed (`ipFamily`, default `ipv4`). https://docs.aws.amazon.com/eks/latest/APIReference/API_KubernetesNetworkConfigRequest.html Every node uses it. HyperPod pods get IPv6 only on an IPv6 cluster. https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites.html gpubox stays on IPv4.
- **Security groups.** The EKS-created cluster security group allows inbound All/All from itself and all outbound. https://docs.aws.amazon.com/eks/latest/userguide/sec-group-reqs.html Auto Mode nodes and their pods use the groups chosen by the NodeClass `securityGroupSelectorTerms`. Pods share the node's groups unless `podSecurityGroupSelectorTerms` is set. https://docs.aws.amazon.com/whitepapers/latest/security-overview-amazon-eks-auto-mode/eks-auto-mode-data-plane.html HyperPod nodes and their pods use the groups in the HyperPod `VpcConfig.SecurityGroupIds`. **Pod-to-pod traffic between the two kinds of node is open by default only if both sides are in the cluster security group.** gpubox should pass the cluster security group in the HyperPod `VpcConfig`. It should also confirm the built-in `default` NodeClass selects that group, because the docs do not state which group it picks. If not, add a rule allowing all traffic between the two groups (DNS on 53 and NCCL/EFA need it).
- No NetworkPolicy (the human's decision), so no policy enforcement interferes.

## 4. Pod Identity on HyperPod nodes

- Pod Identity works on "worker nodes in the cluster that are Linux Amazon EC2 instances". It doesn't work on Fargate, Windows, Outposts or EKS Anywhere. https://docs.aws.amazon.com/eks/latest/userguide/pod-identities.html HyperPod is not listed as unsupported.
- HyperPod docs use it directly. The HyperPod training operator lists the `eks-pod-identity-agent` add-on as a prerequisite, plus `sagemaker.api` and `eks-auth` VPC endpoints in a private VPC (https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-eks-operator-install.html). The prerequisites page offers Pod Identity or IRSA (section 2). The observability add-on uses Pod Identity on standard HyperPod nodes and the execution role only on restricted instance groups (https://docs.aws.amazon.com/sagemaker/latest/dg/hyperpod-observability-addon-troubleshooting.html).
- So: **install `eks-pod-identity-agent`** for `--hyperpod`. Auto Mode's built-in agent covers only Auto Mode nodes, and the add-on's own affinity keeps it off them. Pods there get credentials from EKS Auth, which needs the `eks-auth` endpoint in a private cluster. https://docs.aws.amazon.com/eks/latest/userguide/private-clusters.html
- IRSA is a fallback, not a need. It would require an OIDC provider, the `sts` endpoint and the `oidc-eks` endpoint (same private-clusters page). The HyperPod inference-operator guide uses IRSA (https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html). That only matters if gpubox installs that operator, which it doesn't today.

## 5. The GuardDuty agent

- It comes from the account: GuardDuty Runtime Monitoring with automated agent configuration for EKS. GuardDuty deploys the EKS add-on `aws-guardduty-agent` to every EKS cluster in the account, including new ones. Opting a cluster out takes the tag `GuardDutyManaged=false`, and the tag doesn't uninstall an agent that is already there. Runtime Monitoring supports EC2-backed EKS and Auto Mode, but not Hybrid Nodes or Fargate. https://docs.aws.amazon.com/guardduty/latest/ug/how-runtime-monitoring-works-eks.html
- Network: with automated configuration "GuardDuty establishes connectivity automatically. For new Runtime Monitoring enablements, the agent connects to GuardDuty over a link-local address" (`guardduty-data-v2.<region>.amazonaws.com`, no private DNS). Older enablements use a `guardduty-data` VPC endpoint that GuardDuty creates itself (tagged `GuardDutyManaged=true`). Only a manually managed agent needs an endpoint you create. https://docs.aws.amazon.com/guardduty/latest/ug/runtime-monitoring-agent-connectivity.html , https://docs.aws.amazon.com/guardduty/latest/ug/runtime-monitoring-shared-vpc.html
- So gpubox needs nothing for it: no endpoint, no tolerations, and the agent isn't in gpubox's add-on list. Two cautions apply. (a) gpubox's teardown must not fail on a GuardDuty-made `guardduty-data` endpoint or its security group in the VPC. (b) gpubox must not delete the `aws-guardduty-agent` add-on, because it belongs to the account owner. It "fails harmlessly" because no path to GuardDuty only stops Runtime Monitoring for that resource ("Runtime Monitoring stops for that resource", same connectivity page). Nothing in the docs says it blocks pods.
- The add-on's configurable fields are resources, `priorityClassName` and `dnsPolicy`. https://docs.aws.amazon.com/guardduty/latest/ug/guardduty-configure-security-agent-eks-addon.html The docs don't say whether the agent tolerates HyperPod's deep-health-check taint.

## 6. Minimal sets

**(a) Plain Auto Mode: no EKS add-ons.** Create the cluster with bootstrap add-ons off (`bootstrapSelfManagedAddons=false`, or eksctl `addonsConfig.disableDefaultAddons: true`, as in https://aws.amazon.com/blogs/containers/simplify-hybrid-kubernetes-networking-with-amazon-eks-hybrid-nodes-gateway/). Auto Mode supplies CNI, service networking, DNS, Pod Identity, EBS and load balancing.

**(b) Auto Mode + HyperPod:**

| Add-on | Version | Configuration values | Lands on |
|---|---|---|---|
| `vpc-cni` | 1.18.3 or later (use default for the k8s version) | none, with the built-in `compute-type NotIn [auto]` | HyperPod nodes |
| `kube-proxy` | default for the k8s version | none | HyperPod nodes |
| `coredns` | default | none (optional preferred affinity away from `compute-type=auto`) | any node, spike: Auto Mode |
| `eks-pod-identity-agent` | default | none, with the built-in `NotIn [auto]` | HyperPod nodes |
| HyperPod Helm chart | from `aws/sagemaker-hyperpod-cli` | defaults, namespace `aws-hyperpod` | HyperPod nodes |

Plus: authentication mode `API`, the cluster security group in the HyperPod `VpcConfig`, and the `eks-auth` and `sagemaker.api` interface endpoints if they're not already among the 11.

Install order: EKS cluster, then the add-ons, then the Helm chart, then HyperPod CreateCluster. Both the prerequisites page and the Helm page say the chart goes in before CreateCluster.

## Facts only a real run can prove

1. A pod on a HyperPod node resolves `kubernetes.default` and an external AWS name through CoreDNS on an Auto Mode node.
2. Pod-to-pod TCP works both ways between Auto Mode and HyperPod pods. Read the built-in `default` NodeClass's security groups (`kubectl get nodeclass default -o yaml`).
3. A HyperPod pod gets Pod Identity credentials with only the `eks-auth` endpoint.
4. The exact affinity on the kube-proxy and coredns add-ons (`kubectl get ds/deploy -o yaml`), and which labels HyperPod nodes carry (`eks.amazonaws.com/compute-type` absent?).
5. Whether the HyperPod Helm chart's DaemonSets stay off Auto Mode nodes (the chart's affinity isn't documented).
6. Whether the GuardDuty agent uses link-local or a GuardDuty-made VPC endpoint in this account, and whether teardown sees that endpoint.
7. Whether Auto Mode's built-in DNS cache conflicts in any way with a CoreDNS Service in the cluster (the docs say they coexist).

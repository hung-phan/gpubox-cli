# SageMaker GPU partitioning (MIG): what it is and how gpubox would use it

Human, 2026-11-09: "research this for me
https://aws.amazon.com/blogs/machine-learning/sagemaker-inference-now-supports-multi-instance-gpu-to-maximize-gpu-utilization-for-model-endpoints/.
And see how whether we already support it".

## What AWS shipped

- NVIDIA MIG on SageMaker real-time endpoints that use inference components (ICs). Not single-model endpoints, not
  serverless, not async, not heterogeneous pools.
- Two new optional fields, no new API or IAM action:
  - `ProductionVariants[].AcceleratorPartitionLayouts = [{"AcceleratorPartitionTypes": ["mig-4g.20gb", ...]}]` on
    CreateEndpointConfig. Every GPU of every instance is cut the same way. The layout is fixed at endpoint creation:
    a new layout is a new endpoint.
  - `ComputeResourceRequirements.AcceleratorPartitionType = "mig-3g.40gb"` on CreateInferenceComponent, with
    `NumberOfAcceleratorDevicesRequired = 1` (one partition). Each copy takes one partition of that type. No
    fallback to a whole GPU: a type the layout lacks is refused.
- Families: P4d (A100 40 GB: 1g.5gb, 1g.10gb, 2g.10gb, 3g.20gb, 4g.20gb, 7g.40gb) and P5 (H100 80 GB: 1g.10gb,
  1g.20gb, 2g.20gb, 3g.40gb, 4g.40gb, 7g.80gb). Also G7 (2 slices) and G7e (4 slices). Up to 7 partitions per GPU.
  Compute in sevenths, memory in eighths on A100/H100. The sum per GPU must fit, and CreateEndpointConfig checks it.
- P4d's 1g.10gb needs the 580 driver: `InferenceAmiVersion = al2023-ami-sagemaker-inference-gpu-4-1`.
- Regions: us-east-1, us-east-2, us-west-2, ap-southeast-1, ap-northeast-1, eu-central-1, eu-west-1.
- Billing: the whole instance, as today. About 17 s more to provision.
- AWS's measurement: one H100 `mig-3g.40gb` against one whole A100 40 GB, with Llama 3.1 8B. The partition gave
  53-89% more tokens/s, and lower TTFT and ITL. It was 18-34% cheaper per million output tokens above a concurrency
  crossover (64 for short prompts, 4 for 8k prompts). Below that crossover the whole A100 is cheaper.

## Does gpubox support it today

No.
- No code reads or writes `AcceleratorPartitionLayouts` or `AcceleratorPartitionType`.
- The pinned botocore (1.43.111) has neither field: a bump is the first step.
- gpubox already deploys on ICs: one model, `[models]` several models on one endpoint, and fill-the-node k copies
  on a multi-GPU type. So MIG fits its existing shape, because a partition is one more resource an IC asks for.

## How gpubox would add it (proposal, not built)

- `[models]` and single-model IC deploys on a MIG family: a per-model `partition = "mig-3g.40gb"` (or
  `gpubox recommend` picks one). gpubox derives the endpoint's layout from the models' partitions (one layout per
  GPU, the same on every GPU). It checks the slice sums before any AWS call. It refuses a model whose weights + KV +
  overhead don't fit the partition's memory. That is the plan's existing KV check, with the partition's memory as
  the GPU.
- vLLM in a partition: `--gpu-memory-utilization` is of the partition's memory. TP stays 1, because no partition
  spans GPUs.
- Fill-the-node: k copies per GPU becomes k copies per partition type. The card shows partitions free.
- Price per model: the instance rate / partitions, an estimate (AWS bills the instance).
- A layout change is a new endpoint (blue/green), as `[models]`' endpoint changes are today
  (`models-endpoint-change`).
- Real test: one p4d endpoint with the layout `[3g.20gb, 2g.10gb, 2g.10gb]` (7 of 7 compute, 8 of 8 memory). It
  puts an embedder and a small LLM on partitions, and invokes both. Then `nvidia-smi -L` in the logs, down, reap.

## EKS

MIG on EKS is the NVIDIA GPU Operator (static MIG) or the NVIDIA DRA driver (dynamic MIG, alpha, H100+, Kubernetes
1.36+). EKS Auto Mode manages the GPU device plugin itself, so gpubox's Auto Mode clusters would need a spike first.
Not proposed now.

## Sources

- The AWS blog post above (2026-11).
- AWS EKS guide: "Use multi-instance GPUs (MIG) with NVIDIA GPUs on Amazon EKS"
  (docs.aws.amazon.com/eks/latest/userguide/device-management-nvidia-mig.html).

## EKS spike, desk part (2026-11-09, human: "Spike MIG on a gpubox-made EKS cluster next")

- **EKS Auto Mode can't do MIG.** AWS's EKS guide ("Use multi-instance GPUs (MIG) with NVIDIA GPUs on Amazon EKS",
  NVIDIA device plugin considerations): "No support on EKS Auto Mode. EKS Auto Mode manages the NVIDIA device plugin
  and does not expose its configuration... You cannot enable MIG on EKS Auto Mode nodes." The NVIDIA DRA driver
  isn't supported on Auto Mode either. gpubox's own clusters are Auto Mode, so no cluster setting turns it on there.
- **Where MIG does work on EKS:**
  - HyperPod EKS: the GPU Operator (HyperPod's Helm chart) and a label per instance group,
    `KubernetesConfig.Labels["nvidia.com/mig.config"] = "all-3g.20gb"` (or a mixed profile), on CreateCluster or
    UpdateCluster (nodes drained first). Pods ask for `nvidia.com/mig-3g.20gb: 1`. Not with flexible instance groups.
  - A managed node group or self-managed Karpenter nodes (not Auto Mode) have two options. One is Bottlerocket's
    built-in device plugin, the single strategy only (one profile for every GPU of a node, pods ask
    `nvidia.com/gpu`). The other is AL2023 with the GPU Operator (single or mixed).
- **What gpubox could do, smallest first:**
  1. `[eks] partition = "mig-3g.20gb"` asks the worker for `nvidia.com/mig-3g.20gb: 1` instead of whole GPUs, and the
     plan refuses unless some schedulable node advertises it. The cluster's MIG setup stays the admin's (HyperPod's
     label, or their own GPU Operator). Generic, small, works on HyperPod and on clusters people run themselves.
  2. `gpubox hyperpod create --mig <profile>` sets the instance group's label and installs the GPU Operator.
  3. A MIG node group beside Auto Mode on gpubox's own clusters: a second kind of node to maintain. Not proposed.
- **What a real test needs:** a node with MIG on. HyperPod p4d capacity isn't there (human, 2026-11-07). The EKS
  capacity reservation runs Auto Mode, which can't. So 1 can be checked for real only on a HyperPod or non-Auto-Mode
  p4d node.

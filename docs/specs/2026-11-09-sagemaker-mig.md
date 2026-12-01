# SageMaker GPU partitioning (MIG)

Human, 2026-11-09: "Build MIG for SageMaker as the research note proposes, with one real p4d run". Then: "remember to
make this configurable, so user can decide". Research: `docs/research/2026-11-09-sagemaker-mig.md`.

## Rule: the person decides

MIG is off unless the person sets `partition`. gpubox never picks or changes a partition on its own. An unset
`partition` keeps today's whole-GPU deploy byte for byte (the same requests, the same plan hash).

## Config

- `partition = "mig-3g.40gb"` beside `instance_type` (one model on an inference-component endpoint), or in each
  `[models.<name>]` table (several models on one endpoint).
- With `[models]`: every model sets one, or none does. A mix is `partition-mixed` (SageMaker cuts every GPU of the
  endpoint the same way, so a whole-GPU model has no GPU left).
- The value must be a profile of the instance type's GPU (`partition-unknown`, naming the valid ones). Profiles by
  GPU, from the AWS post (compute units / memory units per device):
  - A100 40 GB (p4d): the device is 7/8. Profiles: mig-1g.5gb (1,1), mig-1g.10gb (1,2), mig-2g.10gb (2,2),
    mig-3g.20gb (3,4), mig-4g.20gb (4,4), mig-7g.40gb (7,8).
  - H100 80 GB (p5): the device is 7/8. Profiles: mig-1g.10gb (1,1), mig-1g.20gb (1,2), mig-2g.20gb (2,2),
    mig-3g.40gb (3,4), mig-4g.40gb (4,4), mig-7g.80gb (7,8).
  - RTX PRO 4500 32 GB (g7): the device is 2/2. Profiles: mig-1g.16gb (1,1), mig-2g.32gb (2,2).
  - RTX PRO 6000 96 GB (g7e): the device is 4/4. Profiles: mig-1g.24gb (1,1), mig-2g.48gb (2,2), mig-4g.96gb (4,4).
  Keep this table in one place (the allowlist's GPU facts), not in the targets.
- Another family is `partition-not-supported`. A region outside us-east-1, us-east-2, us-west-2, ap-southeast-1,
  ap-northeast-1, eu-central-1, eu-west-1 is `partition-region`. On `eks`, `bedrock` and training targets,
  `partition` is `bad-config`.

## The layout

- gpubox derives the endpoint's `AcceleratorPartitionLayouts` from the models' partitions and `[scale] max` copies.
  For each type, each GPU gets ceil(max copies of the models on it / GPUs per instance) partitions of that type.
  Every GPU gets the same layout. The units on each GPU must add up to a sum that fits the device. gpubox makes this
  check at plan, before any AWS call, and refuses `partition-layout-too-big`, naming the sums and what fits.
- The plan shows the layout per GPU and how many partitions of each type the endpoint has.
- A layout change is an endpoint change. A new partition type, or more copies than the layout holds, changes the
  layout. A single-model deploy replaces the endpoint as today. With `[models]`, gpubox refuses the deploy
  `models-endpoint-change` as today.

## Each inference component

- `ComputeResourceRequirements` gets `AcceleratorPartitionType` and `NumberOfAcceleratorDevicesRequired = 1` (one
  partition). gpubox sizes host CPU and memory as today, but divides by the partitions on the instance, not by the
  GPUs.
- The memory check (weights + KV + overhead, the plan's existing vLLM/TEI fit) uses the partition's memory as the
  GPU's. gpubox refuses a model that does not fit `partition-too-small`, naming the profile's memory and the need.
- vLLM: tensor parallel 1 only (`partition-tp`). `--gpu-memory-utilization` keeps today's value, which now applies
  to the partition's memory.
- p4d with `mig-1g.10gb` needs the 580-driver AMI. gpubox sets `InferenceAmiVersion =
  al2023-ami-sagemaker-inference-gpu-4-1`, or refuses if the engine's image needs another AMI.

## The card and the price

- A line: `partition: mig-3g.40gb (3 of 7 compute, 20 of 40 GB) on each of N GPUs; layout per GPU [...]`.
- The instance bills whole, as today. Each model's share is an estimate: the instance rate x its partitions'
  compute units / the instance's compute units, labelled "estimate".

## Skill

`skills/gpubox-deploy/` (several-models.md and deploy-details.md or engines.md) tells the reader what `partition`
does, that it is the person's choice, the profiles by family, and the fit rule. It also says that a layout change is
a new endpoint, and it holds the price note and one example. Simplified Technical English style.

## Tests

- Unit: the profile table, the layout derivation and its refusals, the memory check, the AMI rule, the card lines.
  Also the render: layout on the variant, partition on each IC, unchanged requests when unset.
- Real (one p4d run, `tests/integration/aws/test_t2_mig.py`): `[models]` on 1 x ml.p4d.24xlarge with a small LLM on
  vLLM at `mig-3g.20gb` and an embedder on TEI at `mig-1g.5gb`. Both answer. DescribeEndpointConfig has the layout.
  Each DescribeInferenceComponent has its partition type. The container logs show the MIG device. Then down and reap.

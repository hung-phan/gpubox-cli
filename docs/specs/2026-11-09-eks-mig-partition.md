# `[eks] partition`: a MIG slice on clusters that offer one

Human, 2026-11-09: "Build (a), the [eks] partition request; test it for real when HyperPod p4d capacity exists".
Research: `docs/research/2026-11-09-sagemaker-mig.md` ("EKS spike, desk part").

## Rule

The person sets it. gpubox never picks a slice. If the person does not set it, every manifest and the plan hash stay
as today. gpubox never turns MIG on in a cluster. The admin turns MIG on, with HyperPod's `nvidia.com/mig.config`
label and the GPU Operator, or with their own GPU Operator. EKS Auto Mode can't do MIG.

## Change

- `[eks] partition = "mig-3g.20gb"` takes a profile name. The `mig-` prefix is the same as SageMaker's. The worker
  container asks for `nvidia.com/mig-3g.20gb: 1` (requests and limits) instead of `nvidia.com/gpu`. Each worker gets
  one slice. gpubox refuses a `gpus` value other than 1, and refuses tensor or pipeline parallel (`partition-tp`).
  gpubox refuses an engine other than vLLM, TEI or a Ray app (`partition-engine`).
- Plan reads the nodes read-only, as the HyperPod EFA check does. At least one schedulable node must have
  `nvidia.com/mig-<profile>` > 0 in its allocatable. If no node does, Plan refuses with `partition-not-offered`.
  The refusal names what the nodes offer instead, and the fix. The fix is that the admin turns MIG on, with
  HyperPod's instance-group label or the GPU Operator. On a gpubox-made Auto Mode cluster, the fix says Auto Mode
  can't run MIG.
- The memory fit (vLLM sizing, TEI weights x 1.5) uses the profile's memory. It reuses the SageMaker MIG code and the
  profile table in `allowlist` (A100 40 GB and 80 GB, H100, H200, B200, G7, G7e). Add the EKS guide's missing rows.
- Placement: the worker's node selector keeps `[eks] node_selector`. On HyperPod, the worker group pick prefers a
  group whose nodes advertise the slice. Cost stays as today. gpubox uses the node's rate and shows a slice's share
  as an estimate.
- `eks-training` with `partition`: `bad-config` (MIG has no NCCL across slices).
- Card: `partition: mig-3g.20gb (3 of 7 compute, 20 GB): <n> free on the cluster's nodes`.
- Skill (eks.md): what the option does, that the admin turns MIG on, that Auto Mode can't, and an example.

## Tests

- Unit: the render (resource name, unset unchanged byte for byte), the refusals, the node read on fixture node JSON
  (pure), the card line.
- k3d: the test patches a node with a fake extended resource `nvidia.com/mig-1g.5gb`. It writes the status capacity
  through the API, as a device plugin would. That node then schedules a CPU worker that asks for the resource. The
  plan's node read passes, and the plan refuses a profile the nodes do not offer. The test needs no GPU.
- Real (deferred, human: when HyperPod p4d capacity exists): `tests/integration/hyperpod/test_mig.py` deploys a
  small vLLM model at mig-3g.20gb. It runs on a HyperPod p4d group with the MIG label. Write it now, and skip it
  until the run.

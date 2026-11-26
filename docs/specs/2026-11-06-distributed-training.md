# Distributed training on SageMaker and EKS

Human, 2026-11-06: "we have ray train that we can run in eks, it should be the optimal way to train stuff
distributedly. i want you to support for both". This came after the EFA question ("what use case can benefit from
EFA?"): training across nodes is the main case where EFA pays.

Today `gpubox train` runs one SageMaker training job on one instance (M1c). This spec adds:
- **A.** training on more than one instance on SageMaker, with EFA.
- **B.** training on EKS with Ray Train on a KubeRay RayJob, on one or more GPU nodes, with EFA.

Both keep the M1c contract: one `train/train.py` with `load_base`, `fit` and `score`, the held-out test file, the
`eval.json` gate, and `gpubox deploy --from-run`. A script written for one instance runs on many without edits, and
a script written for SageMaker runs on EKS without edits.

## The shared contract

- `[train] nodes = N` in `gpubox.toml`. The default is 1, which keeps today's job byte for byte.
- On every node, each GPU runs one process (rank). gpubox sets up `torch.distributed` before `fit()` is called:
  `GPUBOX_RANK`, `GPUBOX_WORLD_SIZE`, `GPUBOX_LOCAL_RANK` and `GPUBOX_NODES` are in the environment, and the NCCL
  process group is ready. On one GPU nothing changes.
- `fit()` runs on every rank. `load_base()` runs on every rank (each rank needs the model). `score()` runs on rank 0
  only, before and after `fit()`. Only rank 0 writes `GPUBOX_OUT` and `eval.json`, so the gate reads one file.
- The template's `main()` holds this logic, so a person edits only `load_base`, `fit` and `score`. The template shows
  a distributed `fit()` with the Hugging Face Trainer, which reads the process group from the environment. It also
  shows a plain PyTorch FSDP example in a comment.
- SIGTERM (stop, max runtime) reaches every rank. Rank 0 writes the incomplete `eval.json` as today.
- `gpubox train run` stays consent-gated. The card shows N nodes x the instance rate, the max runtime, and the
  cost cap, which now covers all N nodes.

## A. SageMaker: a training job on N instances

- `ResourceConfig.InstanceCount = N`. N > 1 only on types with EFA (`allowlist.efa > 0`: p4d, p4de, p5, ...).
  Another type stops `train-nodes-need-efa`, because multi-node over TCP is slower than one node for most jobs.
- The entrypoint for N > 1 is gpubox's small launcher in the code channel (`gpubox_launch.py`, standard library only).
  It reads SageMaker's `/opt/ml/input/config/resourceconfig.json` (`current_host`, `hosts`), sets the rank variables
  and runs `torchrun --nnodes N --nproc-per-node <GPUs> --node-rank <i> --master-addr <hosts[0]>` on `train.py`.
  N = 1 keeps `python train.py`.
- EFA: SageMaker attaches EFA to training instances of these types, and the DLC images carry libfabric and
  aws-ofi-nccl. gpubox sets only the variables a real run shows it needs (aws-ofi-nccl's `efa-env-var.md`). The spike
  finds which ones. The launcher prints NCCL's network choice (`NCCL_DEBUG=INFO` for the first collective). gpubox
  reads it from the job's logs. `gpubox status` says `efa used` or warns `train-efa-not-used`.
- Output: SageMaker uploads `/opt/ml/model` from every host to the same prefix. Only rank 0 writes there, so the
  prefix holds rank 0's files. The spike must confirm this. If other hosts' empty folders change anything, gpubox
  writes to a host-named folder and keeps rank 0's.
- The training-instance quota check counts N. Spot works as today (an interruption restarts every node).
- `EnableNetworkIsolation` stays true: nodes reach each other, nothing else (to confirm in the spike).

## B. EKS: Ray Train on a KubeRay RayJob

- `gpubox train init --on eks` writes the same `train/` plus `[eks]`. The plan renders one RayJob in the namespace:
  a head pod (CPU) and one GPU worker group of N pods, one per node. Each pod asks for its node's GPUs and, on types
  with EFA, its EFA devices (`vpc.amazonaws.com/efa`, as `[eks] efa`). `shutdownAfterJobFinishes: true`,
  `activeDeadlineSeconds` = max runtime, `backoffLimit: 0`. The worker group follows the pools, never changes them.
- The entrypoint is gpubox's driver (`gpubox_train.py`): it builds a `TorchTrainer` with
  `ScalingConfig(num_workers = N x GPUs, use_gpu = True, resources_per_worker = {"GPU": 1})` whose
  `train_loop_per_worker` runs the template's `main()` on each worker. Ray Train sets up the NCCL process group and
  the rank variables. gpubox maps them to the `GPUBOX_*` names.
- Data, weights and output use S3 mode (EKS Pod Identity, the deployment's own prefix in the gpubox bucket):
  ConfigMap mode can't carry data. An init step on each worker copies the run's data and weights to a local
  volume. Rank 0 uploads `GPUBOX_OUT` to `runs/<deployment>/<job>/output/model/`, the same layout as SageMaker, so
  the gate and `deploy --from-run` read it the same way. No S3 mode: plan stops `eks-train-needs-s3`.
- Lifecycle: `gpubox status` reads the RayJob's `jobStatus` and `jobDeploymentStatus`. `gpubox stop` deletes the
  RayJob, and its RayCluster goes with it. `gpubox logs` reads the head's driver log and each worker's log.
  `gpubox down` removes everything the run made. The worker pods carry `karpenter.sh/do-not-disrupt`.
- Cost: the nodes are the cluster's (Karpenter's pools). The card names the instance type. It counts N nodes x
  its on-demand rate as the most it can bill until max runtime, as an estimate.
- `deploy --from-run` on EKS serves a run's output from S3 (S3 mode). A run serves on the target it ran on.
  Cross-target serving is later.
- HyperPod: later (its chart has the EFA plugin, off in gpubox's values). The plan stops `train-not-on-hyperpod`.

## Real tests (cost pre-approved; all on p4d.24xlarge; tear down and reap after each)

1. **SageMaker, 2 nodes:** an NCCL all-reduce sweep (8 KB to 1 GB) over EFA, then forced to TCP. The logs must show
   `NET/OFI` with EFA. Then a small full fine-tune with FSDP on 1 node and on 2 nodes. Step time per sample must drop
   on 2 nodes, or the option ships with a warning instead.
2. **EKS, 2 nodes** on a gpubox-made private cluster: the same two measurements as a RayJob.
3. A run from each target served with `deploy --from-run`, and its `eval.json` gate read.

## Not in scope

Prefill and decode split across nodes, expert parallel across nodes, and HyperPod training (see the EFA answer,
2026-11-06). Elastic training (nodes joining mid-run) and checkpoint resume after spot are later.

# Plan: distributed training on EKS with Ray Train (spec 2026-11-06, part B)

Spec: `docs/specs/2026-11-06-distributed-training.md`, part B. Part A (SageMaker, `[train] nodes`) is done
(a0343e46). Rules: the smallest complete change, no mocks, no model-specific code. File and line references are
from main at a0343e46.

## Decisions

- **A new target, `eks-training`** (config `EKS_TRAINING`), with `[train]` and `[eks]`, not `target = "eks"` plus
  `[train]`. Every dispatch keys on the target name (the registry, `config_for`, `status`, `HEADER_TARGET_FIELDS`,
  the target-changed guard, `run_source`'s header check), and cli.py's 16 `== "eks"` branches mean "a serving
  RayService". `sagemaker-training` set this pattern. Add `TRAININGS = (TRAINING, EKS_TRAINING)` and
  `EKS_TARGETS = ("eks", EKS_TRAINING)`. Replace `== TRAINING` that means "a run" with `in TRAININGS`. Replace
  `== "eks"` that means "lives in a cluster" (`_eks`, `log_reader`, `same_place`) with `in EKS_TARGETS`.
- **One RayJob** (`ray.io/v1`). Its fields: `submissionMode: SidecarMode`, `shutdownAfterJobFinishes: true`,
  `ttlSecondsAfterFinished: 0`, `activeDeadlineSeconds` = max runtime, and `backoffLimit: 0`. KubeRay 1.7.0 injects
  the submitter into the head, so there is no extra Job to label, lint or delete, and no operator HTTP call. The
  fallback is K8sJobMode with a labelled `submitterPodTemplate`. The job has a CPU head (`num-gpus 0`, `num-cpus 0`)
  and one GPU worker group with replicas = min = max = N. Each pod asks for all its node's GPUs and, with
  `[eks] efa`, its EFA devices. The name is hashed from the spec (`ids.model_name`), so the same run has the same
  name (`run-exists`).
- **S3 mode only** (`eks-train-needs-s3`). The dataset goes under the deployment's own prefix
  (`bundles/eks/<dep>/<digest>/`), so the Pod Identity role needs one new right only: `s3:PutObject` on
  `runs/<dep>/*` (`bootstrap print --eks` for a training app). Output at `runs/<dep>/<job>/output/model/`, as
  SageMaker's, so the gate and `deploy --from-run` reuse `output_prefix`, `run_output` and `gate.verdict`.
- **On demand only** (`eks-train-no-spot`): `backoffLimit 0` makes an interruption end the run. Checkpoint resume
  comes later. HyperPod: `train-not-on-hyperpod`.
- **A stop or the deadline keeps no output on EKS** (the pods go before rank 0 uploads): a known limit, unlike
  SageMaker's. Upgrade later with a SIGTERM upload inside the pods' grace period.
- **Cost**: N x the EC2 on-demand rate (`allowlist.ec2_rate`) x (max runtime + stop window), an estimate (the
  cluster's nodes), capped by `max_cost_usd`.

## Steps

1. **Config** (`config.py`). Add the constants. Put `EKS_TRAINING` in `TARGETS`, `NO_ENDPOINT` and `MILESTONE`.
   `_eks` allows `EKS_TARGETS`. Training validation uses `in TRAININGS`. Refuse spot on eks-training.
   `ledger.HEADER_TARGET_FIELDS` gets the eks tuple. `BUILTIN` registers
   `gpubox.targets.eks.train.EksTrainingTarget`.
2. **CLI**. `train init --on eks --context <ctx> -n <ns> [--instance-type p4d.24xlarge]` writes `EKS_TRAINING` and
   `[eks]` with `ship = "s3"`. It writes the instance type as `[eks] node_selector`. `make_plan`, `log_reader` and
   `--purge` use the tuples. Add result lines for train, stop and down. `_bootstrap_eks` passes `train=True`.
3. **IAM** (`sagemaker/bootstrap.py` `eks_print(train=True)`): the PutObject statement on `runs/<dep>/*`.
4. **Driver** (new `src/gpubox/train_driver.py`, shipped in the code ConfigMap as `gpubox_train.py`, as
   `launch_extra` ships the SageMaker launcher): `TorchTrainer(loop, ScalingConfig(num_workers=N*G, use_gpu=G>0,
   resources_per_worker={"GPU": 1}), TorchConfig(backend="nccl" or "gloo"), RunConfig(failure_config=
   FailureConfig(max_failures=0)))`. `loop` runs these steps in order. It sets RANK, LOCAL_RANK, WORLD_SIZE (and
   GPUBOX_NODES) from `ray.train.get_context()`. Rank 0 PUTs `runs/<dep>/<job>/gpubox-started` first, so a missing
   right fails in seconds. It makes `signal.signal` a no-op off the main thread, because Ray runs the loop in a
   thread. It does `import train` after the env is set, then `train.main()`. Rank 0 uploads `GPUBOX_OUT` when
   `train.main()` returns 0. Pure helpers for unit tests: `scaling`, `rank_env`, `output_keys`.
5. **Dataset prefix** (`ship/dataset.py`, `names_lint.py`). Add `Dataset.root` (default `datasets/`). An EKS run
   uses `bundles/eks/<dep>/`. names_lint accepts it for the linted dep.
6. **Render** (render.py + new `targets/eks/train.py`). Put `RayJob` in `KINDS`, `API_VERSIONS` and `SHAPES`. Add a
   `gpubox-data` init container that copies the run's dataset. `_s3_copy_ok` and `_s3_problem` accept it for the
   dep's own prefix only. `lint` takes the top kind. `rayjob(...)` builds the head and the worker group from
   `_template`, `worker_resources` and `worker_efa`. `job_env` sets the env with EKS paths (`GPUBOX_OUT` in ray-tmp,
   `GPUBOX_RUN_OUTPUT`, `GPUBOX_BUCKET`, `AWS_REGION`, `HF_HUB_OFFLINE=1`, `[env]`). `preflight.need` reads
   `rayClusterSpec` too.
7. **Plan, run, stop, status** (`targets/eks/train.py`). `plan_train` follows `plan_deploy`'s reads: context,
   cluster, HyperPod refusal, ship mode, and the type from `node_selector`. N > 1 needs EFA. It also reads the rate
   and the budget (split `check_caps`'s cost part into a pure `budget`). Then come the shared prepare pieces and the
   requests (S3 blobs, dataset, ConfigMap, ServiceAccount, RayJob, flow `eks-train`), `refuse_running`, lint and
   quota. plan.py `_training` reads a
   `rayjob`. events.py `FLOWS["eks-train"]` with the same phase names. `run` stages, applies the SA and ConfigMap,
   uploads the dataset, records `run:<job>`, creates the RayJob. `job_state` maps jobStatus/jobDeploymentStatus
   (DeadlineExceeded: "max runtime reached"). `status` records `job:<name>` at the end and reads `eval.json`.
   stop deletes the RayJob. down reuses eks `plan_down` with `rayjob` first in teardown `ORDER` and `BILLABLE`.
8. **Logs** (`eks/logs.py`): also read the SidecarMode submitter container (driver output and the workers' prints).
9. **From-run on EKS** (can ship after 1-8). `run_source` accepts `TRAININGS`. `from_run` is allowed on `eks` for
   an eks-training run (`from-run-other-target` otherwise). The model-dir gets `Run`/`RunFiles`. A run fetcher sets
   `GPUBOX_RUN`.

## Open questions, answered by the k3d test or the real run

- Q1: `import ray.train` may need pyarrow, which the image freeze lacks: vendor a pinned pyarrow for every run if so.
- Q2: whether the Ray CUDA DLC has libfabric and aws-ofi-nccl: the SageMaker 2-node run uses the same image and
  answers it.
- Q3: SidecarMode on KubeRay 1.7.0 and the submitter container's name.
- Q4: the signal shim (above). Q5: whether Ray Train needs a shared storage path when nothing reports checkpoints.

## Tests (no mocks)

- **Unit** (`tests/unit/test_eks_train.py` and edits). The RayJob render: N replicas, all GPUs, EFA only with
  `[eks] efa` on an EFA type, a GPU-free head, the spec fields and labels. Then the lint's refusals, the driver
  helpers, and `job_state` for every pair. Then the plan refusals that need no cluster, `eks_print(train=True)`,
  `_training` on a rayjob, and names_lint.
- **k3d** (`tests/integration/k3d/test_k3d_train.py`, $0): KubeRay 1.7.0 and `ray-cpu`, nodes = 2, gloo, and the data
  in the bundle. There is no bucket, so the driver skips the upload. The test runs through the product's apply,
  status, logs and down. It answers Q1, Q3, Q4 and Q5.
- **Real EKS** (`tests/integration/hyperpod/test_train_eks.py`, the hold frame, 2 x p4d.24xlarge, `[eks] efa`). It
  runs the NCCL all-reduce sweep with `NET/OFI` in the logs, then forced to Socket. It compares a 1-node step time
  with a 2-node step time. It runs `deploy --from-run` on eks with the gate. Then down, `drop_association`, reap
  `--verify`.

## Docs

`skills/gpubox-deploy/references/fine-tuning.md` gets a "Train on EKS" section in Simplified Technical English style. `eks.md` gets
the keys and refusals. `docs/product-decisions.md` records the target, SidecarMode, the dataset prefix, the
PutObject right, no output after a stop on EKS, and cost as an estimate. Also update `docs/progress.md`.

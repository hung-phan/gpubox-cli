# Fine-tuning: the data, the gate and the job

gpubox checks two things: that no training file repeats the test file, whole or line by line (`train-test-overlap`),
and the deploy gate. The rest is yours, as this page says.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## Fine-tune: gpubox train
Only when the person asks to fine-tune a model on their own data, or to train their own model from scratch (no
model ID). A training run is a deployment of its own: a network-isolated SageMaker training job in their
account. It runs your `train/train.py` on the Ray serving image, with a held-out test file `fit()` never gets. Then
`deploy --from-run` serves its output behind an eval gate. Read this page before you write the data or the script.
1. Measure the base on the test file (a deployed app with `gpubox invoke`, or locally). If the base already
   does what the person needs, say so, and do not train. The job scores the base again on that file: it is the bar.
   From scratch, skip this step: the base is your untrained model (a fixed seed), scored before `fit()`. The bar is
   chance.
2. Run `gpubox train init <org/name> --json` (no model: `--dir <dir>`, a GPU: `--instance-type ml.g6.xlarge`). It
   writes `<dir>`:
   - `gpubox.toml`: target `sagemaker-training` and `[train]` (`data`, `test`, `spot`, `max_runtime`, `max_cost_usd`).
   - `train/train.py`: write `load_base`, `fit` and `score` (marked EDIT), and keep the rest.
   - `requirements.txt`, vendored as an app's.

   `max_runtime = "120m"` and `max_cost_usd = 25.0` are ceilings: lower them to the job's size before the first plan
   (Before the job, below). The cap must cover `nodes` x the hourly rate x `max_runtime`, else `train-over-budget`.

   Make `<dir>/data/` (init does not) and put the data in it, in a row format `train.py` reads. Put the test file in
   `data/test.jsonl`, unless `[train] test` names another. If the person asks you to
   make the data, write the test file in a style different from the training data. Then ask the person to check it
   before you train.
3. Run `gpubox train plan --dir <dir> --json` (read-only). Relay `instance_type`, `price_per_hour`, `train-max-cost`
   (the most the run bills), `quota_checks` and every warning verbatim (`spot-restarts`). In `requirements.txt`, list
   only what `train.py` imports that the image lacks, pinned, as for an app ([Write the app](write-the-app.md)). The
   image has transformers, so do not list it. Its version is in the `requirements.txt` comment. The `deps:` line
   names what ships. `deps-conflict` names the image's own version of a package: remove your pin of it,
   or pin a version of your other package that accepts the image's version.
   A short quota stops the plan (`quota`). Spot and on-demand training have separate quotas. Relay it. The person
   asks AWS for more, or sets `spot = false`.
   `train-test-overlap` means a test line repeats in the training data: fix the split (Split first, below), never the
   check.
4. `gpubox train run --dir <dir> --json` only files a plan (exit 3, `needs-approval`). Ask for the approval as Consent
   says, with `--command train`. The card shows the most the run can cost. The follow ends at phase
   `create-training-job`, when the job exists. It then runs up to `max_runtime`.
5. Poll `gpubox status -d <id> --json` every 2 minutes while `max_runtime` is 30 minutes or less, else every 10
   minutes (a run can take hours). It reads the run's job and gate.
   - `training` lasts until the job ends `trained`, `stopped` or `failed`.
   - Then read `gpubox logs -d <id> --since 12h --json` (your `step=<n> loss=<x>` lines). It reads the last hour
     unless `--since` covers the whole run.
   - Report `job` (`billable_s`, `usd`) and the gate: `gate.verdict` and `gate.why` verbatim (or plain status's
     `eval gate:` line).
   - A `failed` run has a `fix`: relay it, fix `train.py` or the data, and plan again.
6. To end a run early, run `gpubox stop -d <id> --json`, gated as Consent says (The run, below).
7. To serve the run, use a Ray app as Serve the result (below) says.
   - Make it with `gpubox init <the same model> --custom --json`: a task's own app loads the base (`head-mismatch`
     for a base with no head for the task). Do not only set `task = "custom"` in the `gpubox.toml` of a task app: its
     `app/deployment.py` stays the task's. Write `load()` and `predict()`, and keep the rest.
   - With no model, or if `load()` reads only the run's files, use `gpubox init --blank --dir <app> --json` (custom
     already). It has no `model`, so gpubox stages no base weights (a model's app copies them: `layout-copy`). Then
     `fit()` must save the tokenizer too.
   - A classifier saved by `fit()` needs its `id2label` set, or it answers `LABEL_0`.
   - `gpubox deploy --dir <app> --from-run <id> --json` plans it behind the gate (relay a `train-serve-skew` warning).
     It writes `from_run = "<id>"`, a top-level key (above the first `[table]`). To show the plan first, set that key
     yourself, and run `gpubox plan --dir <app> --no-color`.
   - A passing gate goes as any deploy. The card shows a failing one first, and `yes` leaves it waiting: only the
     person types `deploy anyway`, in `gpubox approve` (`gpubox ui` refuses it).
   - Relay the gate as in step 5. Never ask them to type the override, and never suggest it.
8. Tear down the serving app first (its own `gpubox down`), then the run.
   - A plain `down` (`gpubox down -d <id> --json`) removes the jobs, their log streams and leases (the log group is
     the account's, gpubox never sets its retention). It keeps the outputs (`runs/<id>/`, billed as storage), so
     `--from-run` still works. Tell the person so.
   - `gpubox down -d <id> --purge --json` deletes the outputs too. Use it when the person is done with the tuned
     model, or asks to take everything down or leave nothing. gpubox cannot serve it again after.

For now, fine-tuning an LLM (chat, completions) stays a route: SageMaker serverless model customization or Amazon
Bedrock fine-tuning, until gpubox serves tuned LLMs. Say so, and let the person choose.

## Split first
- Dedup before you split: exact duplicates (a hash of each row's normalized text), then near-duplicates (MinHash or
  shingle overlap). A near-duplicate across train and test still leaks, and gpubox
  cannot see it.
- Split into train, validation and test by group: every row of one document, user, template or session goes to one
  side. Split time-ordered data by time, with the test after the training data.
- Prefer a test file the person supplies. With synthetic or agent-written training data, the test file must be
  real or human-checked. Never split it from the same generator.
- `fit()` never gets the test file. Only `score()` reads it.
- Pick checkpoints, early stopping, thresholds and every setting on the validation split, never on the test file.
  `score()` runs on the test file once before `fit()` and once after.

## The gate
- `score()` returns one `{"id", "score"}` per independent unit of the test file: a document, a user, a template.
  Never use two rows of one unit (correlated units make the interval too narrow).
- The gate decides on the mean of these scores, so the metric must be a per-unit score: per-document F1,
  per-example accuracy, or a loss (`HIGHER_IS_BETTER = False`).
- The gate reads at most 10,000 units and an `eval.json` of at most 4 MiB. A bigger one is `invalid` only after the
  paid run. Keep ids short, and sample a bigger test file down to 10,000 units before the job.
- The gate pairs base and tuned on the same unit ids. It passes when:
  - the eval is complete and scored the planned test file,
  - it has at least 50 units,
  - a paired bootstrap puts the 95% lower bound of the mean gain above 0.
- Fewer units is `insufficient-evidence`. You need about 100 units to see a 10-point gain.
- The bar is the base at its best setup (its best prompt, labels or threshold, chosen on validation), not its first.
- A unit that base and tuned did not both score makes the eval `incomplete` (the skeleton's `write_eval`). It is
  never a verdict on the rest.

## Before the job
- Run `train.py` locally on a small copy of the data. In a scratch folder `<s>`, put the first 32 rows of each
  training file in `<s>/data/`, and the first 32 rows of the test file in `<s>/data/test.jsonl`. Then, in `<dir>`:
  ```bash
  GPUBOX_DATA=<s>/data GPUBOX_TEST=<s>/data/test.jsonl GPUBOX_OUT=<s>/out GPUBOX_WEIGHTS=<model> \
    uv run --no-project --with torch==<v> --with-requirements requirements.txt python train/train.py
  ```
  - `<model>`: the model ID or a folder with its files (no model: leave it out). `<v>`: the image's torch, from the
    comment in `requirements.txt`. Add a `--with` for each other image package `train.py` imports.
  - Make sure it writes `<s>/out/eval.json`, and time a step. Then delete `<s>`.
- Set `[train] max_runtime` to about 1.5x the measured run (steps times the step time, plus the load and both
  scorings). Set `max_cost_usd` to what the person accepts.
- Time the step on hardware like the job's. If you cannot, read the step time from the first job's `step=` lines and
  plan again (`max_cost_usd` caps the cost either way).
- Print plain `step=<n> loss=<x>` lines, with progress bars off. Set `HF_HUB_DISABLE_PROGRESS_BARS=1` in `[env]`, and
  `disable_tqdm=True` for the Hugging Face Trainer. Step 5 reads them. Fix the seeds.
- Out of memory: use a smaller per-device batch with more gradient accumulation (the same effective batch), then
  gradient checkpointing, then a bigger instance type (a new plan).
- Never change the method to make it fit (full or adapter training, the max length, the base model, the eval). That
  is another experiment: the person's call.

## The run
- Spot (the default) bills less, and an interruption restarts from the start: `train.py` runs again, and no
  checkpoint resumes. A run that must finish in one go can set `spot = false`.
- `gpubox stop` and `max_runtime` send SIGTERM, and the job has 120 s. The skeleton writes `eval.json` with
  `complete: false` and keeps what `fit()` saved in `GPUBOX_OUT`. Its gate is `incomplete`.
- gpubox never submits the same exact run again (`run-exists`). Change `train/`, the files in `data/`, `[env]`, or
  `[train]` `test`, `spot` or `max_runtime`, or run `gpubox down --purge`.

## More than one GPU or node
- On a type with more than one GPU, each GPU runs one process. `[train] nodes = 2` (up to 8) runs the job on that
  many instances. It needs a type with EFA, such as `ml.p4d.24xlarge` (else `train-nodes-need-efa`). The card bills
  `nodes` times the rate.
- Read the comment at the top of `train/train.py`. `RANK`, `LOCAL_RANK` and `WORLD_SIZE` are set, and `main()`
  starts the process group before `load_base`.
- Every process runs `load_base` and `fit`. Only `RANK` 0 runs `score` and writes `GPUBOX_OUT` and `eval.json`.
- In `fit()`, use a method that reads the process group: the Hugging Face Trainer (add `accelerate` to
  `requirements.txt`), or the model in PyTorch `DistributedDataParallel` with a `DistributedSampler`. Without one,
  each process trains its own copy.
- `RANK` 0 scores the base before `fit()`, and the other processes wait. Keep that scoring under 10 minutes (sample
  the test file down), or the wait can time out.
- Save on `RANK` 0 only. Return a model that `score()` can use on `RANK` 0 alone.

## Train on EKS
Use this only when the person asks to train on their EKS cluster. Ray Train runs `train.py` on a RayJob there.
1. Run `gpubox train init <org/name> --on eks --context <ctx> -n <ns> --instance-type p4d.24xlarge --json`.
   - It writes target `eks-training` and `[eks]` with the node type. A run uses S3 mode (the default).
   - `requirements.txt` pins `pyarrow` for a CPU type. Keep that line: Ray Train needs it (else
     `eks-train-needs-pyarrow`). A GPU type's image has it.
   - Its `gpubox.toml` (parts), with the two lines you add for 2 nodes (`efa`, `nodes`). Keep `spot = false`:
     ```toml
     target = "eks-training"
     [eks]
     context = "<ctx>"
     namespace = "<ns>"
     efa = true     # you add this
     [eks.node_selector]
     "node.kubernetes.io/instance-type" = "p4d.24xlarge"
     [train]
     nodes = 2      # you add this
     spot = false
     ```
2. The run needs a Pod Identity role that reads its prefix and writes `runs/<id>/`.
   - On a cluster that gpubox made, the run makes it with the person's AWS session, as a deploy does (eks.md, S3
     mode). The plan shows it (`pod-identity-role`). The run's `gpubox down` deletes it and keeps the outputs.
   - On another cluster, an admin applies `gpubox bootstrap print --eks -d <id>`.
3. Plan and run as on SageMaker (steps 3 to 6). Relay `train-max-cost` and `eks-train-estimate`.
   - The rate is the node type's EC2 On-Demand rate times `[train] nodes`. It is an estimate.
   - Each node runs one process for each GPU. Rank 0 writes `GPUBOX_OUT`.
   - Refusals: `eks-train-needs-s3` (`ship = "configmap"`), `eks-train-no-spot` (set spot in `[eks]`, not `[train]`),
     `eks-train-needs-type`, `eks-train-rate-unknown`.
   - More than one node needs a GPU type with EFA and `[eks] efa = true` (else `train-nodes-need-efa`).
   - `[eks] spot = true` puts the workers on the spot pool (`eks-train-spot`). A reclaim ends the run.
   - HyperPod: gpubox picks the groups as for a deploy. Relay its money lines.
   - HyperPod with `[eks] efa`: the nodes must advertise EFA (else `hyperpod-train-no-efa`).
4. `gpubox logs` shows the driver's lines, with each rank's prints.
5. Rank 0 copies `GPUBOX_OUT` to S3 every 2 minutes, and at the end.
   - `gpubox stop`, the max runtime or a reclaim keeps the last copy. Status `kept` names it.
   - With no complete `eval.json`, `deploy --from-run` refuses the run.
6. Serve the run from an eks Ray app in S3 mode (`deploy --from-run <id>`), as step 7 says.
   - A run serves only on the target it ran on (else `from-run-other-target`). ConfigMap mode: `from-run-needs-s3`.

## Serve the result
- Save into `GPUBOX_OUT` only what the serving app loads (the trained weights or adapter, and the tokenizer or
  preprocessor files it needs), as few, large files.
- Serve it from a Ray app of the same base model and revision, with the same pins in its `requirements.txt` as in the
  run's. Its `load()` reads the tuned files from `GPUBOX_RUN`.
- To serve base and tuned side by side, load both at start. Never swap weights per request.
- After the deploy, replay the test file's inputs with `gpubox invoke`, and score the replies as `score()` does.
  gpubox shows no score per unit: compare the mean with `gate.tuned` from `gpubox status -d <run id> --json`.
  - On the accelerator class the job scored on, they must match to float rounding.
  - Another class can flip units near a threshold. Any other gap is a train-serve skew.

## Sources
- wiki: ml-training/evaluation, ml-training/training-workflow, ml-training/llm-evaluation, ml-training/hf-jobs-workflow,
  data-prep/dataset-curation.
- SageMaker: StopTrainingJob, managed spot training.

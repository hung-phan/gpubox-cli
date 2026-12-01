# Deploy details

## What each command prints
Read-only commands print one JSON document. `logs` and `events` print one object per line. Gated commands print one
event per line, then a `result` line. One that fails before it can name its deployment prints `{v, command, error}`.
A usage error (exit 2) prints only on stderr.

A gated command run with `--json` prints four lines:
1. `plan` `started`.
2. `plan` `succeeded`, whose `detail` has `command`, `plan_hash` and `resources` (a count).
3. `consent` `needs-approval`, whose `detail` has `plan_hash`, `expires_at` and `approve_at`.
4. The `result` line, status `needs-approval`, with the same `plan_hash` and `expires_at`.

## Will others call this?
Deploy step 2's first question. Others are a teammate, a shared link or a service.
- **No, or not sure:** keep the default, `wake = "start"`, with init's `warm_window = "4h"` (`warm` in a v1 or v2
  file, `"15m"` to `"24h"`). A call at 0 copies gets 400 and wakes nothing. Only an approved `gpubox start` brings a
  copy back, and the window's end scales it to 0 copies.
- **Yes:** `wake = "traffic"` and `warm_window = "none"` (`warm` in a v1 or v2 file). At 0 copies, any call (a
  direct one from anyone who can invoke it, `gpubox invoke`, `gpubox ui`, `/r/`)
  wakes one billed instance and its copies. No call wakes it after a `gpubox stop` or a warm window's end. Each wake bills until it is idle long enough to scale back to zero.

Ask once per deployment. To change it later, when the person asks, edit those keys and plan again. The card the
person approves shows the wake you set and its cost: for `start`, about this approval's cost; for `traffic`, the
most: per wake, and per month if it's called all the time. Do not give a figure of your own.

## What init writes
`gpubox init <org/name> --json` writes `./<org>--<name>/`, which is `<dir>` below:
- `app/`: for a Ray task, the task's complete app on gpubox's contract runtime. For `custom`: the generic app you
  write. For vLLM and TEI: none. Keep the runtime in `app/gpubox_serve/` as it is ([Write the app](write-the-app.md)).
- `gpubox.toml`: `model`. `task`, the task kind that picks the API (edit it to change the contract, and plan warns
  `contract-change` when the routes change after a deploy). `warm_window` (`"4h"`, `warm` in a v1 or v2 file), and
  `wake` once set. `[engine_args]` when `init` proposes any. `[invoke]`: content type, accept, CustomAttributes and
  the example request.
- `examples/`: an example request per route. `[invoke] example` names the one the deploy sends as its smoke
  request (`examples/request.json` for `custom`).

Its JSON has `deployment`, `app_dir`, `revision` (the commit sha it pinned), `task`, `engine` (`vllm`, `tei` or
`ray`), `routes` and `warnings`. It also has:
- `accelerator` (`cpu` or `gpu`): what `plan` picks for this model.
- `engine_args`: what it proposed from the engine's own list for this model type.
- `edit`: the files you write next (`[]` for vLLM, TEI and a complete Ray task app).
- `files`: the model files gpubox stages at that revision (what `load` reads).

## Their own model files
A model not on the Hub needs the Hub layout (`config.json`, `*.safetensors` or `*.bin`, the tokenizer files), as
`save_pretrained` writes it.
1. Run `gpubox init ./<folder> --json` or `gpubox init s3://<bucket>/<prefix> --json`.
2. `source` in `gpubox.toml` names the files. `revision = ""` is correct: each plan computes their digest and pins
   it, so a changed file makes a new plan.
3. Plan's `weights:` line names the source, its size, the count of its files that are not staged (if any), its digest
   and its bill. A folder uploads from this machine, a prefix copies inside S3, and the copy's storage bills until
   `gpubox down`. A bucket in another region adds S3's inter-region transfer. A bucket encrypted with a KMS key: the
   line names the key the apply may decrypt with.
4. Relay the fix of `source-unreadable` (a bucket policy, or a KMS key policy statement) or `not-a-model`. Bedrock
   refuses it.

## The instance type
1. Let `plan` pick, or name any `ml.*` type: set `instance_type` at the top of `gpubox.toml`, above the first
   `[table]`. If you pass `--instance-type` to plan, pass it to deploy too.
   Plan picks the cheapest type that holds the model and that the stack and your quotas allow. It picks an older
   GPU (`ml.g4dn.*`) only when you name it.
   For a small chat model with no GPU quota, name a Graviton type (ml.c8g.*) or set goal = "cost". It is slower and
   not run by gpubox. Its quota starts at 0 too. If plan refuses it for quota, the fix also names a GPU type.
2. Tell the person what plan says of the type: its fit, rate and quota, and any "not run by gpubox" line. A
   multi-GPU type is billed whole, and gpubox fills it with copies.
3. Approve one type at a time.
4. On `instance-not-allowed`, the stack leaves the type out. An admin adds it to the stack's AllowedInstanceTypes.
5. On a quota refusal, give the person the quota code and the URL from the fix. Do not file the request yourself.

`gpubox init --instance-type ml.g6.xlarge` writes the type (add `--blank --dir <dir>` for code with no model). Your
code then runs on Ray CUDA, its `requirements.txt` vendored against the image's CUDA torch.

## Instance pools
On a GPU type, plan adds up to 2 fallback types with the same GPU and at least the same vCPUs and memory. The
cheapest is first, each with its own quota (SageMaker InstancePools). If the first type has no capacity
(InsufficientInstanceCapacity), SageMaker launches the next. A named `instance_type` stays first. Plan leaves out a
type whose quota has no room and says so (warning `instance-pool-no-quota`). A CPU type has no fallbacks.
- What it bills: the type that runs, at its own rate. The plan, the card's `cost:` line and the receipt price every
  instance at the most expensive pool's rate, an upper bound. `gpubox status` names the type and rate that run.
- Example: `cost: ml.g6.xlarge at $1.654/h (... of ml.g6.4xlarge, the most expensive of 3 instance pools ...)` and
  `pools: instance pools by priority, the next when one has no capacity: ml.g6.xlarge $1.1267/h, ml.g6.2xlarge
  $1.222/h, ml.g6.4xlarge $1.654/h`.

## Plan's JSON
`gpubox plan --dir <dir> --json` is read-only. It holds:
- `account`, `region`, `instance_type` and `price_per_hour`.
- `idle_tail`: the seconds with no calls after the deploy until 0 copies, and until 0 instances (billing stops).
- Every entry of `resources` and of `warnings`, verbatim (`warning <code>: <message>`).
- `smoke`: a summary of the deploy's request (content type, CustomAttributes, size and sha256), not its body.
- The engine lines: `task` and its reason (`selection`), `engine` with its version, accelerator and network, and
  `routes` (`contract`). Also vLLM's `max_model_len` and KV estimate, `[engine_args]`, and `quality_risk` (the output
  changes the person accepted, if any).
- The `scale`, `time` and `update` lines (`engine.availability`): the copies, the cold start, `deploy_min` (an
  estimate), and `update`: `rolling` (`update_extra_min`, `update_extra_usd`) or `recreate` (`update_down_min`,
  `update_reason`).

Relay these warnings verbatim: `reasoning-max-len`, `vllm-cpu-cores`, `instance-billed-whole`, `tei-normalizes`,
`tei-input-too-slow`, `contract-change`, `instance-not-enabled`, `tools-off`, `update-rolling` and `update-downtime`.

`task-note` is a note, not a warning. gpubox says what it found in the model's own files, for example "chat template
found: a base model with a template may answer poorly". It cannot tell an instruct model from a base one, so relay the
note and say what the model card says. Do not hold up the deploy for it.

The plan's `time:` line is an estimate, and it says so. Two things make it approximate, so always say "about" when you
quote it. A cold start can be "carried over from <another instance type>", measured on that type and not this one. The
staging minutes are an upload from the machine you run on, so the person's own connection decides them. On trial
24 a p4d deploy estimated at 29 minutes took 20.3.

The `run cost:` line is an upper bound for the same reason, and because it adds the whole idle tail. It is the deploy
plus the minutes the copy keeps billing with no calls. Say so when you quote it, with the line's own
"`gpubox down` right after use stops it sooner". Trial 24's plan said about $22.89 and the receipt was $7.66. The
deploy ran short, and the person took it down a minute after the last call.

Show `recommendation` when there is one (the best feasible type). Say so if it is the plan's. Relay each number with
its label (`price_evidence`, `fit_evidence`, `start_evidence` with `start_basis`, and
`first_200_s` is `null` on the warm row) and `quota` (`ok`, `fail` or `unknown`). No `recommendation` key at all
means there is none: say so, and do not hunt for a reason the document does not carry. Plan's `instance_type` is
what deploys.

`gpubox recommend --dir <dir> --json` (read-only, no AWS call) ranks a few types of the accelerator class the app
asks for, `quota` unknown. Relay its labels as they are. It makes no AWS call. It reads neither the quotas nor the stack's
`AllowedInstanceTypes`, so a top row can be a type `plan` refuses (`instance-not-allowed`, whose fix names the
allowed types). Never set `instance_type` from a row: `plan` picks the cheapest allowed type that fits. It ranks a vLLM model on GPU types too, and nothing for your own image (see
[Engines](engines.md#pick-a-model-that-fits)). A deployed deployment's document also has a `benchmark` block:
see [Benchmark](benchmark.md). A plan that stops has an `error`: relay its `fix`.

## Logs and metrics (sagemaker only; elsewhere `bad-config`)
- `[logs] retention_days = 7` (default 30, a CloudWatch value: 1, 3, 7, 14, 30, 90, 365, ...): the days CloudWatch
  keeps the endpoint's logs (per GB stored).
- `[metrics] detailed = false` (default true: per-instance, per-GPU and engine metrics, and CloudWatch bills each
  metric): standard metrics only. A new endpoint config.
- `logs-retention-needs-stack`: the stack is before 0.16.0-draft, so logs never expire. An admin updates it.

## While you follow, and after
- Without `--since`, the follow first replays all the history, old failures included.
- `gpubox status --dir <dir> --json` only says if the command runs (`deploying`, `updating`). Never report a deploy as
  done from status.
- `serving` with `scaling_armed: false`: the deploy did not finish (no scale to zero). Tell the person. If they
  agree, run `gpubox deploy` or `gpubox down` again (`--dir <dir> --json`), with the approval as in Consent.
- If the apply's process died with no message, the follow writes one `failed` event, code `interrupted`, and ends.
  Report it as any other failure.
- A `smoke` that failed with `load-failed` or with `ModelError` (the app's own answer, such as
  `predict-failed` or `bad-json` in its cause) is about your code. Report it with
  `gpubox logs --dir <dir> --since 30m --json`. Fix `app/` or the example, and start again from `plan` (a new plan
  needs a new approval).

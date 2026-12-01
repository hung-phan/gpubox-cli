# Part D plan: several engine models on one SageMaker endpoint

Spec: `docs/specs/2026-11-04-custom-and-several-models.md` part D. This plan was drafted read-only on 2026-11-04. Parts A, B and C land first.

## The deciding measurement: session policy size

`session_policy.build` was measured with the longest legal deployment ID (31 characters) and the longest instance type:

| Region | Policy today | With a from-run deploy |
|---|---|---|
| us-east-1 | 1810 | 2009 |
| us-west-2 | 1820 | 2019 |
| ap-southeast-4 | 1880 | refused already |

**Exact per-model names don't fit.** Each extra IC would add 4 ARNs: the IC, an alarm pattern, the log group and its `:*`. That is about 472 characters for each extra, so no extra fits under the 2048 cap for the longest ID.

**Decision: slot names, and a separate policy variant when the deployment has `[models]`.**

- **Names.** The endpoint and the main IC are `gpubox-<dep>-m0`. The extra ICs are `-m1`, `-m2` and `-m3`.
- **Policy.** `deploy_first(..., models=True)` swaps 5 entries in place:
  - `endpoint/gpubox-{dep}-m0`
  - `inference-component/gpubox-{dep}-m?`
  - `alarm:gpubox-{dep}-m?-????-alarm`
  - `log-group:/aws/sagemaker/*/gpubox-{dep}-m?`, plus its `:*`
- **Size.** The variant costs +15 characters whatever the count, giving 1825, 1835 and 1895. A from-run deploy in us-west-2 comes to 2034.
- **No collisions.** `<dep>-m?` can never be another deployment's ID, because an ID's last segment is 6 hex characters.
- **What stays as it is.** Models stay `gpubox-<dep>-<hash8>`. Single-model deployments keep today's names and policy, byte for byte.
- **The cap stays at 3 tables.** The GPU count and the size of a first version set it, not the policy.
- **Cost of this choice.** A deployment can't switch between single and multi mode in place. That plan would need both sets of names, which goes over 2048. Plan refuses it with `models-mode-change` and the fix "gpubox down, then deploy".

## Steps

### 1. Config (`config.py`)

- Add `ModelSpec(name, model, revision, task, engine, engine_args, gpus, model_files)` and `AppConfig.models: tuple[ModelSpec, ...] = ()`.
- Add `"models"` to `V3_KEYS`, with no version bump.
- `_models()` reuses `_engine_args`, `_model_files` and `_gpus`. It refuses:
  - any target other than sagemaker.
  - more than 3 tables.
  - a name that breaks part C's rule.
  - a missing `model`, `revision` or `task`.
  - an engine outside vllm, tei and sglang.
  - unknown keys.
  - the same repo twice.
  - a missing `instance_type`.
- Add `models` to `NOT_FOR_TRAINING` and `NOT_FOR_BEDROCK`.
- `dump_app` writes `[models.<name>]` in the order they were declared.
- Share C's name constant.
- **Tests:** parsing, every refusal, a dump round trip, and a v2 file with `models` refused.

### 2. Init (`cli.py init`)

- `--add-model NAME=REPO`, repeatable. `--model` is already taken by `--image`.
- It needs `--instance-type`.
- Each repo gets `detect(repo, "main", init=True)`, and its revision is pinned to `found.meta.sha`.
- Task and engine come from `init_choice`. A choice outside `ENGINE_PRESETS` is a `UsageError` that points to `[weights]` (the pipeline app).
- **Tests:** a unit test for the table writer and one hub-tier init test.

### 3. Names (`render.py`, `ids.py`, `names_lint.py`)

- `names(dep, slot=None)`: `None` returns today's names. A slot's base is `gpubox-{dep}-m{slot}`, and the endpoint is `gpubox-{dep}-m0`.
- `render.live_slots(dep, kinds_names)` returns `[None]` unless the ledger holds `gpubox-{dep}-m\d` ICs.
- These take a `slot=None` keyword:
  - `window_requests`, `tail_hold`, `release_at`, `legacy_wake`.
  - `chosen`, `unrendered`, `lifecycle_requests`.
  - `apply.scaling_armed`.
- `names_lint.exact(dep)` is the union of `names(dep)` and `names(dep, s)` for s in 0..3.
- **Tests:**
  - a slot name stays at most 41 characters.
  - a multi-model down passes the names lint.
  - `gpubox-<dep>-m1x` is refused.
  - the single-model tests stay green.

### 4. Session policy (`session_policy.py`, `aws.operator_assume`)

- `build(..., models=False)`. `operator_assume` sets it through `render.is_multi(plan["requests"], dep)`, a regex over request names and ResourceIds.
- **Tests:**
  - the longest ID fits in every region.
  - the `-m?` patterns don't match sibling IDs.
  - the single-model variant is unchanged.

### 5. Render (`render.py`)

- Add `Inputs.extras: tuple[Inputs, ...]`. Each extra is `dataclasses.replace` of the main `Inputs`, with its own model, revision, engine, env, IC, startup time, target, weights and `model_files`.
- With extras, `per_instance` returns 1.
- Move the IC block into `_ic_block(inp, n, model_name, k, tags)`: the IC, target, target tracking, guard, wake, idle, window and tail. The main IC's output must stay byte-identical.
- With extras:
  - one Model per IC.
  - one endpoint config and one endpoint.
  - the order is every Model, then the config, then the endpoint, then the IC blocks in slot order.
  - no `PACKED`.
  - `CopyCount = max(1, min)`.
- **Ceiling:** `max_copies + surge`, one instance per set of copies. This departs from the spec's sum formula, which can leave copies with nowhere to go. It is only a ceiling, so it bills nothing.
- **Blobs:** each extra gets its own code-free weights request, with its own lease. A prefix that is already listed is dropped. These lines go after C's.
- **Tests:**
  - a 3-model render has 1 config, 1 endpoint, 3 Models and 3 IC blocks.
  - the ceiling is correct.
  - the requests validate against botocore.

### 6. Plan (`targets/__init__.make_plan`, `target.plan_deploy`)

- **Detection:** `PlanContext.extras` gets one `detect()` per model, sharing a loop with C. Hub access is checked per repo.
- **Per model:** `prepare(replace(ctx, app=sub_cfg, detection=d))`, then `engine_render` on the main model's instance. A model that selects Ray is refused.
- **Combined checks:**
  - the sum of `reserved_gpus` is at most `allowlist.gpu_count`, else `models-dont-fit`, with a fix to set `gpus`. This also refuses SGLang, whose IC takes every GPU.
  - a GPU type is required, else `models-need-gpu`.
  - every model uses the same AMI and network isolation as the main, else `models-ami-mismatch` or `models-isolation-mismatch`.
  - a live endpoint in the other mode is refused with `models-mode-change`.
- **Slots:** they come from `deployed_facts(dep)["models"]`, so a model keeps its slot. A new model takes the lowest free one.
- **Endpoint name:** `names(dep, 0 if cfg.models else None)`.
- **Plan doc:** `TargetPlan.models` holds `[{name, slot, model, revision, engine, gpus, ic, smoke, contract}]`. It goes in only when it is non-empty, so single-model hashes don't change.
- **Tests:** pure unit tests for the fit, AMI, mode and slot helpers.

### 7. Reconcile (`render.reconcile`, `preflight.live_state`)

- Build one `Live` per slot and run `_reconcile` on each.
- An endpoint-level replace is refused with `models-endpoint-change`.
- With models, there is no rolling update: a changed IC is recreated while the others keep serving.
- `unrendered` deletes the block of a slot that is no longer declared.
- **Tests:** a change to one IC recreates only that IC, and a removed model's block is deleted.

### 8. Apply (`apply.py`)

- `wait_ic` takes its log group from `ic_req["name"]`.
- Smoke, arming, `scaling_armed` and `raise_floor` run per slot, each with its model's own smoke body.
- One hold and one idle state cover the whole deployment.

### 9. Lifecycle, idle, status and logs

Files: `target.plan_lifecycle`, `lifecycle.py`, `idle.py`, `status.py`, `logs.py`.

- Each loops over `live_slots`.
- Bounds stay single.
- Start smokes every IC.
- Status shows a row per model, and the overall state is the worst of them.
- Logs shows one source per model.
- **Tests:** `lifecycle_requests` per slot, and the idle CLI.

### 10. Invoke

Files: `cli.py`, `invoke/sagemaker.py`, `ui/proxy.py`, `ui/snippets.py`.

- `invoke --model NAME` maps the name to its slot through the deployed facts.
  - An unknown name is an error that lists the names.
  - `--model` on a single-model deployment is refused.
- With no `--model`, multi mode uses slot 0.
- Route checks use the chosen model's contract.
- `invoke_deployment` and `stream_deployment` take `slot=None`.
- The UI proxy takes `?model=`, and the snippets show one `--model` line per model.
- `bench` stays on the main IC.
- **Tests:** the local tier `test_invoke_output`.

### 11. Down (`teardown.py`)

- Log groups come from the endpoint plus every IC in the ledger.
- The order is already ICs, then the endpoint.
- **Tests:** the down text in `test_cli_sagemaker`.

### 12. Consent and receipt (`plan.py`, `consent.py`)

- One line per model: name, engine, and its GPUs out of the total.
- One price line: "instance billed whole $X/h", with each model's share (price × gpus / G) plus the unused share.
- `per_of` treats a multi-model deployment as 1.
- The receipt doesn't change: it matches the endpoint by kind.
- **Tests:** `test_consent_display`.

### 13. Docs

- `product-decisions.md`: the slot names, the ceiling, the mode refusal and the cap.
- `progress.md`.
- The skill: `engines.md` ("one model per endpoint" and its pin) and `several-models.md`.
- The design spec's single-model lines.

## Must stay green unchanged

- `test_fill_node` and `test_multi_gpu`.
- `test_sagemaker_render`'s names, botocore and reconcile tests.
- `test_ids`.
- All of `test_session_policy`.
- `test_down_names_lint`.
- The blob-keeping tests in `test_sagemaker_teardown` and `test_leases`.
- `test_config::test_unknown_key_rejected`.
- The local `test_cli_sagemaker` down output.

## Deferred

- Scaling each model on its own (v1 has uniform copies and k = 1).
- Rolling updates in multi mode.
- Changing the endpoint in place, or switching between modes in place.
- Packing by the sum formula.
- SGLang extras (refused by the fit check).
- An auto-picked instance type.
- Per-model `[env]`.
- Bench on the extra models.
- A per-model receipt.
- EKS.

## Risks

- **Not proven on real hardware.** The real D run on p4d must show all three:
  - SageMaker places different Models' ICs on one instance.
  - IDLE_RELEASE waits until every IC is at 0.
  - the wake alarm works for each IC.
- **CPU and memory headroom.** It is checked only through `gpu_ic`'s shares.
- **Downtime.** Adding `[models]` to a live single-model deployment needs a down first.
- **Landing together.** The slot names change every AWS name in multi mode, so the policy variant and the mode-change refusal must land in the same change.

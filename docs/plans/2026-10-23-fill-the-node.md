# Fill the node: k copies on every multi-GPU instance (plan, 2026-10-23)

**Revision 1 (2026-10-23, after `.scratch/sdd/fill-the-node/plan-review.md` and the main session's rulings):**
- C1: a deploy's waking hold waits for the hold's MinCapacity (`apply.hold_wait`), not 1.
- I1: the hold after arming (`apply.end_hold_at_tail`) keeps one instance's copies (`apply.tail_floor`), not 1.
- I2: one rule. A floor gpubox derives from k never exceeds the Max it is sent under (deploy, reconcile, start,
  the tail hold, idle, the wake).
- I3: `apply.roll_call` decides from the live copies: blue/green up to k, then both batch sizes `min(k, desired // 2)`.
  k = 1 is today's rule exactly. `ROLLING_MIN_COPIES * k` is gone.
- I4: the IC's Specification carries `SchedulingConfig.PlacementStrategy = "BINPACK"` when k > 1.
- `gpus-changed` fires when k changes (old k from the live IC's reservation), not when the GPU count does.
- M5: k is recorded in the ledger beside the bounds (`arm_scaling`, read by `target.deployed_per`). The `DEPLOYED`
  change is dropped. The plan doc still carries `per_instance` for the card.
- M8: `render.instances_for` and `render.fixed` are the one copy of the ceil-division and fixed-count rules.
  `instance-billed-whole` shows only when GPUs sit idle.
- M1, M2, M3, M6, M7, M9 and M10 are in this plan. They cover the callers of `armed_note`, missed texts, the
  target-tracking premise, `_cost`'s k, a deleted no-op step, T2 realism and ML wording.
- Every fix above has a named unit test that fails on today's code. Task 5's type comes from `.env`, default
  ml.p4d.24xlarge (k = 4 or 8). Task 5 asserts MinCapacity == k during the hold.

**Revision 2 (2026-10-23, the re-review's R1-R6):**
- R1: the Units sentence names the one k = 1 change: `instance-billed-whole` goes when no GPU idles.
- R2: `hold_line` reads the HOLD step's own `MinCapacity` from the plan's requests. The upgrade's capped hold of 1
  then says "one copy". `status.held_fix` prints the live MinCapacity it read.
- R3: an AST pin (like `_wakes_passed`) that `hold_until_done` settles with `hold_wait`'s count and
  `end_hold_at_tail` builds its hold from `tail_floor`.
- R4: the `gpus-changed` why text names the units, true whether k grows or falls.
- R5: `SchedulingConfig` joins `render.SPEC_READ` (read and carried, not compared), so the rollback keeps BINPACK.
- R6: Task 5's copy identity tries `uuids` (one entry), then `CUDA_VISIBLE_DEVICES`, then `NVIDIA_VISIBLE_DEVICES`.
  `gpus == 1` stays the hard check. Fewer than k identities after 3 rounds is a FINDING with what each copy returned.

**Ask (human):** "ideally, we should be able to fully utilize the whole node. like A100, not just 1 GPU on the node."
Today a copy that needs one GPU of ml.p4d.24xlarge (8 x A100) leaves 7 GPUs idle and billed
(`target.billed_whole_warning`). The reason: gpubox runs one copy per instance (`render.MIN_COPIES, MAX_COPIES = 0, 1`)
and assumes copies == instances in many places.

**Base:** `main` at 7622e07 (the `gpus` key is merged: `allowlist.max_gpus(instance, family, gpus)`,
`target.check_gpus`, `image_render`/`engine_render` reserving `render.gpu_ic(instance, n)`). Line numbers below are
main's at 7622e07.

**Rulings (made, not reopened):**
1. A node fills by one copy that holds every GPU (`gpus = "all"`, with vLLM TP when the model needs it). It can also
   fill by k = gpu_count // GPUs-per-copy copies. CPU types keep k = 1.
2. vLLM keeps the fewest GPUs per copy and fills the node with data-parallel copies.
3. The node bills whole, so gpubox's own moves go in whole instances of k copies. Those moves are the preset bounds,
   the warm hold, the wake from zero and start. `MaxInstanceCount` stays instances. Every cost number prices
   instances.
4. The same rule holds for every app kind, own images too (`gpus = "all"` for one copy holding the node).
5. smallest change: one helper for k, no new config key.

**ML check (ml-review):** replicas are the right fill for a dense model that fits fewer GPUs than the node. Use TP only
"when model doesn't fit 1 GPU" (wiki: ml-libraries/vllm §"Critical Parameters"). DP is to "replicate model, shard requests"
(wiki: ml-libraries/vllm §"Tensor/Pipeline/Data/Expert Parallelism"). The playbook says "Replicate for capacity... the easiest scale-out"
(wiki: ml-training/inference-optimization §"10. Performance-Tuning Playbook" step 10). TP needs NVLink, "PCIe is not"
fine, and TP over PCIe is an anti-pattern (wiki: ml-training/inference-optimization §7.3, §12). So on PCIe nodes
(g5/g6 12xlarge) one-GPU copies are also the faster layout. A model that needs TP 2 there already runs TP over PCIe
today. This plan adds nothing to that. Each IC copy is its own container, so /dev/shm is per copy at any k
(consensus). TP-1 copies use no NCCL. Per-copy target tracking (`ConcurrentRequestsPerCopyHighResolution`,
`InvocationsPerCopy`) stays valid: the metric is per copy, and packing changes only where copies land (opinion). AWS
confirms several copies of one IC on one instance, each with its own accelerators. The blog shows four 1-GPU copies on
one ml.g5.12xlarge:
[IC rolling updates blog](https://aws.amazon.com/blogs/machine-learning/enhance-deployment-guardrails-with-inference-component-rolling-updates-for-amazon-sagemaker-ai-inference/),
Scenarios 3-4. AWS also documents a placement setting that packs them: `SchedulingConfig.PlacementStrategy` `BINPACK` "packs copies
onto fewer instances" ([API: InferenceComponentSchedulingConfig](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentSchedulingConfig.html)).
The block is in the repo's botocore `InferenceComponentSpecification`, so `render.validate` takes it. The default spreads copies
evenly across instances. `IDLE_RELEASE` frees only instances with no copies.

## Units, once

- **instances** = `config.bounds(cfg)` (unchanged values: `[scale] min`/`max`, presets), the quota checks' `needed`,
  `MaxInstanceCount`, the ledger's `instance_ceiling`, the receipt's `instances`, and every price.
- **copies** = instances x k: the scalable target's `MinCapacity`/`MaxCapacity`, `CopyCount`, the hold's floor, the
  ledger's `min_copies`/`max_copies` (`target.deployed_bounds`), and status's `copies`.
- **k** = `render.per_instance(instance_type, ic)`. The ledger records it beside the bounds (`setting per_instance`,
  written by `arm_scaling` with them, read by `target.deployed_per(st)`, 1 when absent). The plan doc carries it as
  `per_instance` for the card (hashed, written only when above 1, so every k = 1 plan hashes as today).
- **The cap rule:** a floor or copy count gpubox derives from k never exceeds the Max it is sent under. Application
  Auto Scaling refuses Min over Max, and a runtime-config update is not capped at all.
- At k = 1 every request, number and text stays byte-identical. k = 1 covers every CPU type, every one-GPU type,
  every `gpus` that leaves room for one copy only, and a deployment from before. The one exception is
  `instance-billed-whole`, which goes when no GPU idles (`gpus = "all"` on p4d, `test_multi_gpu.py:398-410`). The
  existing tests are the regression net and must pass unchanged.

## Map: every place that assumes copies == instances, or prices per copy

### `src/gpubox/targets/sagemaker/render.py`
| Where | Today | Change |
|---|---|---|
| beside `default_ic` :88 | (none) | NEW `per_instance(instance_type, ic) -> int`, `instances_for(copies, per_instance) -> int`, `fixed(bounds, per_instance) -> bool` (Task 1) |
| :65 `gpu_ic` | CPU/memory in proportion | unchanged. k copies use at most every GPU, 1/4 of the vCPUs and 1/32 of the memory, so they fit (new catalog-wide test) |
| :146 `MIN_COPIES, MAX_COPIES = 0, 1`, comment :144 | "at most one copy" | stay the k = 1 defaults. Comment: one instance, x `per_instance` |
| :148 `GUARD_PER_MIN`, :124 `TARGET_BY_ENGINE` | per-copy targets | unchanged (per-copy metrics) |
| :165 `Inputs`, :201-202 comments | `max_copies` "one copy per instance, so MaxInstanceCount" | bounds stay copies (lo x k, hi x k from plan). Comment fixed. NEW property `per_instance` |
| :493-496 `ceiling` | `max_copies + surge`, `max_copies <= instance_ceiling` | in instances: `instances_for(max_copies, k)` against `instance_ceiling`, else that `+ surge` |
| :521-535 IC `Specification` | no `SchedulingConfig` | `"SchedulingConfig": {"PlacementStrategy": "BINPACK"}` when k > 1 |
| :538 `RuntimeConfig.CopyCount` | `max(1, min_copies)` | `min(max_copies, max(k, min_copies))` |
| :555 wake step policy `ScalingAdjustment` | `1` | `k` (a step, not a floor: the scalable target caps it) |
| :618 guard condition | `max_copies > 1 and min != max` | unchanged (copies): a demo on a k > 1 type (0..k copies) now gets the guard, which is what it guards |
| :621 `tail_hold(dep, inp.min_copies)` | hold min copies 1 | `tail_hold(dep, inp.min_copies, min(k, inp.max_copies))` |
| :760 `SURGE = 1` | "one copy an instance" | stays 1 instance (it holds one instance's k copies). The comment changes too |
| :764 `ROLLING_MIN_COPIES = 2` | `_rolled` renders a policy at 2+ max copies | unchanged. Who sends it moves to `apply.roll_call`'s live-copies rule |
| :772 `SPEC_READ` | ModelName, the SPEC_BLOCKS, DataCacheConfig | add `"SchedulingConfig"` (read and carried into `back`, the rollback's Specification. It is not in `SPEC_BLOCKS`, so `spec_differs` is unchanged) |
| :790-804 `roll_policy(ic_req, copies)` | batch 1 copy, timeout copies x per-copy | NEW kw `per_instance=1`: batch k copies (both sizes). Timeout at k = 1 is today's. At k > 1 it is `(instances_for(copies, k) + 1)` x per-batch (an odd count between k and 2k takes 3 batches) |
| :879-890 `tail_hold(dep, floor)` | `min_copies=1` | NEW kw `held=1`: the hold's `min_copies=held` (callers pass a capped k) |
| :893-947 `lifecycle_requests` | `max(1, min_copies)` x2 | NEW kw `per_instance=1`: `min(max_copies, max(per_instance, min_copies))` for the copies and start's hold. Then `tail_hold(..., held=min(per_instance, max_copies))` |
| :1135-1139 `_reconcile` unchanged-spec hold | hold Min as rendered | cap the HOLD's `MinCapacity` at `live.target_max` when that is 1 or more (as `_rolled` does): an upgrade's live Max 1 |
| :1167-1213 `_rolled` | `held = min(max(1, kept), ...)` | k from the reqs' endpoint-config `InstanceType` and IC `ComputeResourceRequirements`. Then `held = min(max(k, kept), live.target_max or max(k, kept))` and `roll_policy(entry, copies, per_instance=k)`. The `copies < ROLLING_MIN_COPIES` gate stays |

### `src/gpubox/targets/sagemaker/apply.py`
| Where | Today | Change |
|---|---|---|
| :643-650 `roll_call` | policy at `desired >= ROLLING_MIN_COPIES` | NEW `batch_of(req)` (the policy's `MaximumBatchSize.Value`, else 1). Blue/green while `desired <= batch_of(req)`, else the policy with both batch sizes `min(k, desired // 2)` |
| :754 `update_bound_s` | `roll_call(r, ROLLING_MIN_COPIES)` | `roll_call(r, batch_of(r) + 1)` (the policy whenever the plan carries one, 2 at k = 1) |
| `batch_refused` docstring | "below 2" | "below two batches" |
| :862-866 `arm_scaling` | records copies and `instance_ceiling` | also `setting per_instance` = `plan.get("per_instance", 1)` (through `Arming`) |
| :1644 `armed_note(...)` | `bounds=arming.bounds` | `per_instance=plan.get("per_instance", 1)` too (M1) |
| :1694-1715 `hold_until_done` | waking hold settles `copies=1` | NEW pure `hold_wait(hold) -> tuple[int, int]` (seconds, copies): `(DEADLINE_S["start"], hold["request"]["MinCapacity"])` for a `wakes` hold, else `(0, 0)`. Settle waits for that count |
| :1740 `end_hold_at_tail` | hold rebuilt with `MinCapacity: 1` | NEW pure `tail_floor(plan) -> int`: `min(plan.get("per_instance", 1), copies_of(plan["requests"])[1])`. Then `MinCapacity: tail_floor(plan)` |
| :2009-2021 deploy result | `min_copies`, `max_copies` | add `per_instance` when above 1 (cli's warm note) |

### `src/gpubox/targets/sagemaker/target.py`
| Where | Today | Change |
|---|---|---|
| :230 `UPDATE_REASONS` | 6 reasons | add `gpus-changed` after `no-scaling` |
| :602-614 `surge_checks(live_max=)` | `live_max` in copies against instance quotas | caller passes `instances_for(target_max, k)` |
| :617-650 `update_mode` | `need = max(max_copies, target_max) + SURGE` vs `MaxInstanceCount` | NEW kw `per_instance=1`, `live_per=None`. Then `need = instances_for(max(...), per_instance) + SURGE`. `gpus-changed` when `live_per` is set and differs |
| :652-668 `update_facts` | | adds `per_instance` |
| :671-690 `rolling_warning` | batches at `max_copies >= ROLLING_MIN_COPIES`, "at one copy" | batches at `max_copies > per`. k > 1 says "at one instance", "one instance's copies at a time" |
| :729-760 `availability` | `copies: hi, instances: hi` | NEW kw `per_instance=1`: `copies: hi * k, instances: hi` |
| `engine_doc` (:1272ff) | `bounds=` | passes `per_instance` to `availability` |
| :1109-1121 `billed_whole_warning` | always on a multi-GPU type | only when GPUs sit idle (`count - k * n > 0`). k = 1 words unchanged (Task 2) |
| :1804 `lo, hi = config.bounds(cfg)`. :1808, :1858 `needed=hi` | instances | unchanged |
| :1866 `surge_checks(base)` | | unchanged |
| :1930-1931 `Inputs(min_copies=lo, max_copies=hi)` | copies == instances | `lo * k`, `hi * k`, k = `render.per_instance(instance, eng.ic)` after the render |
| :1957-1963 `surge_checks`, `update_mode`, `update_facts` | | instances, `per_instance=k`, and `live_per = render.per_instance(instance, live.ic_spec's ComputeResourceRequirements)` when the live spec was read |
| `finish` :2133-2215 | | `TargetPlan(per_instance=k)`, `engine_doc(..., per_instance=k)` |
| beside `deployed_bounds` :2291 | | NEW `deployed_per(st) -> int`: `int(st.settings.get("per_instance", 1))` |
| :2475-2540 `plan_lifecycle` | `lifecycle_requests(min, max)` | `per = deployed_per(st)`, `lifecycle_requests(..., per_instance=per)`, `TargetPlan(per_instance=per)` |
| :1883 `cores_warning` | per copy vs the type's cores | unchanged |

### Plan doc, schema, config, ledger
| Where | Change |
|---|---|
| `src/gpubox/targets/base.py:33` `TargetPlan` | `per_instance: int = 1  # copies one instance runs (render.per_instance); hashed, the card prices instances` |
| `src/gpubox/plan.py:34-59` `HASHED` | add `"per_instance"` |
| `src/gpubox/plan.py:160-205` doc | `**({"per_instance": tp.per_instance} if tp.per_instance > 1 else {})` |
| `src/gpubox/events.py:399` `PLAN_DOC_SCHEMA` | `"per_instance": {"type": "integer", "minimum": 2}` |
| ledger `setting per_instance` | written by `arm_scaling` beside `min_copies`/`max_copies`. `idle.run` does not write it (idle never changes k) |
| `src/gpubox/config.py:93,185` comments | warm keeps "one instance (MinCapacity: its copies)" |
| `src/gpubox/config.py:380,410,412` texts | "(1 to {SCALE_MAX} instances)", "keeps `scale.max` instances" |
| `src/gpubox/config.py:431-433` `bounds`, :442-444 `min_copies` docstrings | "(min, max) instances the preset asks for (the scalable target's bounds are these x render.per_instance)". `min_copies(cfg)` keeps its name (tests call it), docstring "in instances" |
| `src/gpubox/config.py` `AppConfig` :186-187 comments | `[scale] min`/`max` in instances |

### Money and words
| Where | Today | Change |
|---|---|---|
| `src/gpubox/plan.py:372-405` `_cost` | `usd * hi` (copies) in four dollar figures, and `floor = max(1, lo)` | `per` (an int of 2+ from the doc, else 1: untrusted). Then `nlo, nhi = instances_for(lo, per), instances_for(hi, per)`. Price `nhi` and `max(1, nlo)`. Returns `"instances": [nlo, nhi]` and `"per_instance": per` |
| `src/gpubox/plan.py:684-689` card copies line | " a copy, lo..hi copies ($x/h at min, $y/h at max)" | per 1 unchanged. Per above 1: " an instance, {per} copies each, {nlo}..{nhi} instances (...)" or " an instance, its {per} copies" at one instance (reads `c["per_instance"]`) |
| `src/gpubox/plan.py:710-716` always-on line | "{floor} always on ... at {hi}" | per above 1: instances |
| `src/gpubox/bench.py:129-136` `usd_up_to(usd, max_copies, ...)` | each extra copy priced | `max_instances`, and each extra instance priced |
| `src/gpubox/bench.py:166-176` `cost_of` | `copies = max(1, deployed_bounds[1])` | `nodes = max(1, instances_for(deployed_bounds(st)[1], deployed_per(st)))`. k > 1 basis says instances |
| `src/gpubox/bench.py:262-273` `plan_benchmark` | | `TargetPlan(per_instance=deployed_per(st))` |
| `src/gpubox/bench.py:244` `as_deployed["copies"]` | copies | unchanged (shown, compared) |
| `src/gpubox/targets/sagemaker/receipt.py:15-21` `BASIS` | "max copies plus a zero-downtime update's second instance" | "max instances plus ..." (`instances_of` :56 already reads instances) |
| `src/gpubox/targets/sagemaker/idle.py:52-67` `idle_requests` | `min_copies=1`, `max(1, hi)`, `max(1, lo)` | NEW kw `per_instance=1`: warm hold `min_copies=per` (under its own Max `max(per, hi)`), `max(per, hi)`, `max(per, lo)` |
| `src/gpubox/targets/sagemaker/idle.py:70-75` `check_bounds` | fixed when `lo == hi >= 2` | NEW kw `per_instance=1`: `render.fixed(bounds, per)` (a warm k..k is one instance, not fixed) |
| `src/gpubox/targets/sagemaker/idle.py:99-121` `plan_idle` | | `per = deployed_per(st)` into both, and `TargetPlan(per_instance=per)` |
| `src/gpubox/targets/sagemaker/phases.py:142-157` `warm_note`, `armed_note` | fixed when `lo == hi >= 2` | NEW kw `per_instance=1` on both: `render.fixed(bounds, per)`. `armed_note` forwards it |
| `src/gpubox/targets/sagemaker/lifecycle.py:169` `armed_note(...)` | | `per_instance=plan.get("per_instance", 1)` (M1) |
| `src/gpubox/consent.py:945-997` `HOLD_LINES`, `WARM_HOLD_LINE`, `TAIL_HOLD_LINES` | "one copy", "min copies 1", "the copy" | placeholders `{one}`, `{n}`, `{the}` filled by `hold_line` |
| `src/gpubox/consent.py:999-1017` `hold_line` | | formats with the HOLD step's own `MinCapacity` from `doc["requests"]` (hashed), else `doc.get("per_instance", 1)`: a hold of 1 (k = 1, or the upgrade's capped hold) gives today's words |
| `src/gpubox/consent.py:1172-1178` scale line | "up to N copies, one per instance", not HA when `copies == 1` | copies == instances: today's words. Else "up to N copies on one instance" / "up to N copies, k per instance". Not HA when `instances == 1` |
| `src/gpubox/consent.py:1183-1190` `UPDATE_WHY` | | `"gpus-changed": "the copies an instance holds change"` |
| `src/gpubox/targets/sagemaker/status.py:87-97` `held_fix` | "min copies is 1" | "min copies is {n}", n the live MinCapacity status read to decide `held` (1: today's words) |
| `src/gpubox/targets/sagemaker/teardown.py:150-166` down's billing notes | "keeps its copy (min copies 1)", "keeps a copy up" | k > 1 (`deployed_per(st)`): "keeps its copies (min copies {k})". The floor note already prints `min_copies` |
| `src/gpubox/cli.py:1479` | `warm_note((lo, max))` | `warm_note(..., per_instance=result.get("per_instance", 1))` |
| `src/gpubox/cli.py:1514` idle off | "One copy stays up around the clock" | `min_copies` above 1: "{lo} copies stay up ... and bill" |
| `src/gpubox/targets/sagemaker/lifecycle.py:408-416` `copies_of` docstring | "max(1, min copies)" | "one instance's copies at least, never over the max" (code unchanged) |
| `src/gpubox/targets/sagemaker/allowlist.py:1-5` header, :162 `max_gpus` docstring | "the instance is billed whole" | "and gpubox fills it with copies (render.per_instance)" |

### The wake
| Where | Today | Change |
|---|---|---|
| `src/gpubox/invoke/sagemaker.py:109-117` `Endpoint` | `wake: str` | add `wake_copies: int = 1` |
| :220-226 `wants_wake` docstring | "Always one copy" | "one instance's copies (Endpoint.wake_copies)", code unchanged |
| :229-246 `wake_of(dep) -> str` | | `-> tuple[str, int]`: the wake, and `deployed_per(st)` on the traffic path (it replays the ledger already) |
| :276-280 `wake(sm, ic)` | `CopyCount: 1` | `wake(sm, ic, copies)` |
| :333-356 `at_zero` | | `wake(clients.waker, ep.ic, min(ep.wake_copies, cap))` |
| :960-1030 `invoke_deployment`, `stream_deployment` | `wake=` | add `wake_copies: int = 1` into `Endpoint` |
| `src/gpubox/cli.py:1806,1825` | `wake=wake_of(dep)` | `wake, copies = wake_of(dep)` once before the branch, then pass both |
| `src/gpubox/ui/server.py:1190,1217` | `wake = await run_in_threadpool(wake_of, dep)` | unpack it, then `proxy.call_endpoint(dep, engine, wake, copies)` |
| `src/gpubox/ui/proxy.py:892-898,990` `call_endpoint(dep, engine, wake)` | | add `copies: int = 1` |
| texts: `invoke/sagemaker.py:116`, `cli.py:1738`, `ui/server.py:1134`, `ui/proxy.py:7`, `snippets.py:85`, `ui/static/playground.html:63` | "starts one billed copy" | "wakes one billed instance and its copies" |

### Unchanged on purpose
- `status.py:139-143` (copies and instances read apart).
- `status.tail_warnings` :272-288 ("the copy should have scaled in": a soft note about one copy above the floor, true
  at any k).
- `render.idle_error` texts ("warm one copy up": no k in `Live`. The start's own card says the k).
- `preflight` quota math (instances).
- `recommend.py` rows (priced per instance, no per-copy throughput).
- `frontend/src/lib.ts:36` (prices `instances.current x usd` already).
- `teardown.py` deletes.
- EKS (M4 is CPU only).
- training.
- the init hint's "while a copy runs" (`cli.py:970,977`: the rate runs while any copy does).

### Tests that pin the old numbers
- `tests/unit/test_multi_gpu.py:311-318` ("other 7"), `:398-410` ("it uses every one", "other 6"), `:447-460` (card):
  the billed-whole warning is now None there (no idle GPU) or names copies.
- `tests/unit/test_plan_engine_lines.py` (scale line "one per instance", `availability`, `update_mode`),
  `tests/unit/test_regions.py` (billed-whole message).
- `tests/unit/test_explicit_wake.py:374-381` (`_wakes_passed` AST pin on `wake_of`'s answer) and `:151-245`
  (`wake_of` returns a str today).
- `tests/unit/test_bench.py` (`usd_up_to`'s parameter).
- k = 1 regression net, must pass unchanged: `test_rolling_render.py`, `test_rolling_apply.py`, `test_scale_out.py`,
  `test_presets.py`, `test_idle_tail_hold.py`, `test_sagemaker_lifecycle.py`, `test_warm_window.py`,
  `test_smoke_arming.py`, `test_sagemaker_apply.py`, `test_consent.py`, `tests/stand_in.py`.
- T2s on `GPUBOX_AWS_LLM_INSTANCE` (ml.p4d.24xlarge in the test account) change shape. In
  `tests/integration/aws/test_t2_vllm_tp.py:316-317`, TP 2 now runs 4 copies and no GPU idles, so there is no
  billed-whole warning, and its cost docstring changes. `test_t2_vllm.py` and the GPU half of `test_t2_tei.py` run
  8 copies. Update their assertions. Do not run them (e2e at the end).

## Task 1: k, the requests that use it, and the apply's holds

**Files:** `src/gpubox/targets/sagemaker/render.py`, `src/gpubox/targets/sagemaker/apply.py` (`roll_call`,
`update_bound_s`, `batch_of`, `hold_wait`, `tail_floor`, `hold_until_done`, `end_hold_at_tail`), new
`tests/unit/test_fill_node.py` (reuse `tests/unit/test_multi_gpu.py`'s `P4D`, `G6`, `cfg`, `files` fixtures).

**Interfaces.** Consumes: `allowlist.gpu_count`, `render.default_ic`, `plan.copies_of`. Produces:
- `render.per_instance(instance_type: str, ic: dict | None) -> int`
- `render.instances_for(copies: int, per_instance: int) -> int` (ceil division, the one copy of it)
- `render.fixed(bounds: tuple[int, int], per_instance: int) -> bool` (`lo == hi >= 2 * per_instance`)
- `render.Inputs.per_instance` (property: `per_instance(self.instance_type, self.ic)`)
- `render.tail_hold(dep, floor, held: int = 1)`, `render.lifecycle_requests(..., per_instance: int = 1)`,
  `render.roll_policy(ic_req, copies, per_instance: int = 1)`
- `apply.batch_of(req) -> int`, `apply.hold_wait(hold) -> tuple[int, int]`, `apply.tail_floor(plan) -> int`

**Steps.**
1. Add beside `default_ic`:
   ```python
   def per_instance(instance_type: str, ic: dict | None) -> int:
       """The copies one instance runs (fill the node, 2026-10-23): its GPUs over the GPUs a copy reserves (`ic`, or
       default_ic's one), 1 on a CPU type or for a copy that reserves none. The instance bills whole, so gpubox fills
       it."""
       count = allowlist.gpu_count(instance_type)
       n = int((ic or default_ic(instance_type)).get("NumberOfAcceleratorDevicesRequired") or 0)  # Describe: 1.0
       return count // n if count and n else 1


   def instances_for(copies: int, per_instance: int) -> int:
       """The instances `copies` copies take, k a node (pure)."""
       return -(-copies // per_instance)


   def fixed(bounds: tuple[int, int], per_instance: int) -> bool:
       """A fixed count of 2 or more instances: no idle setting to change (idle.check_bounds, phases.warm_note)."""
       return bounds[0] == bounds[1] >= 2 * per_instance
   ```
   Values: ml.g6.xlarge 1. ml.c6i.xlarge 1. Graviton with `cpu_ic` 1. P4D with `gpu_ic(P4D, 1)` 8, `(P4D, 2)` 4,
   `(P4D, 3)` 2 (2 GPUs idle), `(P4D, 5)` 1 (3 idle), `(P4D, 8)` 1. ml.g6.12xlarge default 4.
2. `Inputs.per_instance` property. Fix the `max_copies` comment (:202).
3. `deploy_requests`: `k = inp.per_instance` and `nodes = instances_for(inp.max_copies, k)`. Then `ceiling =
   inp.instance_ceiling if inp.instance_ceiling is not None and nodes <= inp.instance_ceiling else nodes + inp.surge`.
   Fix the comment above (:490-492). IC `Specification` gets `"SchedulingConfig": {"PlacementStrategy": "BINPACK"}`
   when `k > 1` (k = 1: no key, byte-identical). Then `CopyCount: min(inp.max_copies, max(k, inp.min_copies))`, wake
   policy `ScalingAdjustment: k`, and `tail_hold(dep, inp.min_copies, held=min(k, inp.max_copies))`. Guard condition
   unchanged.
4. `tail_hold(dep, floor, held=1)`: the HOLD's `min_copies=held`. `lifecycle_requests(..., per_instance=1)`: `copies =
   0 if stop else min(max_copies, max(per_instance, min_copies))`. Start's fallback hold takes the same value. Then
   `tail_hold(dep, min_copies, held=min(per_instance, max_copies))`. Docstrings say "one instance's copies, never over
   the max".
5. `_reconcile`'s unchanged-spec branch (:1135-1139): after the `wakes` mark, `if hold is not None and (live.target_max
   or 0) >= 1: hold["request"]["MinCapacity"] = min(hold["request"]["MinCapacity"], live.target_max)` (the hold goes
   before arming's bounds update, and an upgrade's live Max is 1).
6. `roll_policy(ic_req, copies, per_instance=1)`: both batch sizes `per_instance`. Then `per_batch = ic_deadline(ic_req) +
   ROLL_BAKE_S + launch_s(ic_req)`; timeout `min(ROLL_TIMEOUT_MAX_S, copies * per_batch)` at k = 1 (today's), else
   `min(ROLL_TIMEOUT_MAX_S, (instances_for(copies, per_instance) + 1) * per_batch)`.
7. `_rolled`: `k = per_instance(<endpoint-config entry>["request"]["ProductionVariants"][0]["InstanceType"],
   ic["request"]["Specification"].get("ComputeResourceRequirements"))`; the `copies < ROLLING_MIN_COPIES` gate stays.
   Then `roll_policy(entry, copies, per_instance=k)` and `held = min(max(k, kept), live.target_max or max(k, kept))`.
8. `apply.batch_of(req)`: `int(((req.get("rolling_policy") or {}).get("RollingUpdatePolicy") or
   {}).get("MaximumBatchSize", {}).get("Value", 1))`. `roll_call(req, desired)`: with no policy, or `desired <=
   batch_of(req)`, send the request as it is. Blue/green means the surge instance holds up to one instance's copies,
   and the old one empties for IDLE_RELEASE. Else send the policy with both `MaximumBatchSize` and `RollbackMaximumBatchSize`
   set to `{"Type": "COPY_COUNT", "Value": min(batch_of(req), desired // 2)}` (never above the approved batch, and within
   5%-50%). At k = 1: desired 1 blue/green, 2+ batch 1, today's request byte for byte. `update_bound_s`:
   `roll_call(r, batch_of(r) + 1)`. Docstrings and `batch_refused`'s say "two batches".
9. `apply.hold_wait(hold)`: `(DEADLINE_S["start"], int(hold["request"]["MinCapacity"])) if hold.get("wakes") else
   (0, 0)`; `hold_until_done` takes `wait, copies = hold_wait(hold)` and settles `copies=copies`.
10. `apply.tail_floor(plan)`: `min(int(plan.get("per_instance", 1)), copies_of(plan["requests"])[1])` (after arming
    the Max is the plan's). `end_hold_at_tail` rebuilds the hold with `MinCapacity: tail_floor(plan)`. Its comment:
    "an update in place's HOLD keeps the old floor, the tail's is one instance's copies".
11. Comments: `SURGE` (:760) "one instance over max instances: it holds one instance's copies", and `MIN_COPIES` (:144).
12. `SPEC_READ` (:772) gains `"SchedulingConfig"` after `"DataCacheConfig"`: `live_state` reads it into
    `Live.ic_spec`, so `back` (the rollback's Specification) carries BINPACK when the live IC has it. `SPEC_BLOCKS`
    stays as it is.

**Tests (pure, `tests/unit/test_fill_node.py`, and each named one fails on today's code).**
- `test_per_instance_divides_the_gpus_by_a_copys_reservation`: the step 1 table. 1 for every one-GPU and CPU row. A
  float `1.0` (Describe's) on P4D gives 8. A CPU reservation on a GPU type gives 1.
- `test_k_copies_fit_every_gpu_type_of_the_catalog`: for every GPU row t and n in 1..count, k = `per_instance(t,
  gpu_ic(t, n))` copies use at most `count` GPUs, `row.cores` CPU cores (the stricter reading of
  `NumberOfCpuCoresRequired`) and `memory_gib * 1024` MB.
- `test_a_packed_deploy_asks_for_one_instances_copies`: `deploy_requests` with `ic=gpu_ic(P4D, 1)`, min 0, max 8,
  surge 1, wake traffic: target Min 0 / Max 8, `MaxInstanceCount` 2, `CopyCount` 8, wake `ScalingAdjustment` 8, HOLD
  Min 8. `instance_ceiling=2` with max 16 keeps 2, with 24 gives 4. On `G6` and ml.c6i.xlarge today's requests.
- `test_a_packed_ic_binpacks_and_a_single_copy_ic_is_unchanged` (I4): the P4D render's Specification has
  `SchedulingConfig {"PlacementStrategy": "BINPACK"}` and `render.validate` passes. `gpu_ic(P4D, 8)` (k 1) and `G6`
  have no `SchedulingConfig`.
- `test_a_start_never_holds_or_asks_over_its_max` (I2): `lifecycle_requests("start", per_instance=8, min_copies=0,
  max_copies=1)` gives `CopyCount` 1, HOLD Min 1, cap Max 1; with max 8: `CopyCount` 8, HOLD 8, RELEASE 0. Warm (8, 8):
  `CopyCount` 8 and no tail hold. `stop`: `CopyCount` 0.
- `test_a_redeploy_hold_is_capped_at_the_live_max` (I2): `reconcile` of a P4D render (bounds 0..8) over a
  `Live` whose IC is unchanged, `target_max=1`, `ic_copies=(0, 0)` and a wake-path change: HOLD Min 1, `wakes` true.
  With `target_max=8`: Min 8.
- `test_an_update_goes_blue_green_up_to_one_instance_then_in_batches_of_half` (I3): with a rendered policy of batch 8,
  `roll_call(req, 8)` has no `DeploymentConfig`, `14` batch 7 (both sizes), `9` batch 4, `16` batch 8. With batch 1,
  `roll_call(req, 1)` none and `roll_call(req, 2)` equals today's request. `update_bound_s` uses the policy's wait.
- `test_a_rolled_packed_update_holds_one_instance_and_times_an_extra_batch`: `_rolled` on a P4D render at live
  `target_max` 16 renders batch 8 and timeout `3 * per_batch`. The hold is `min(max(8, kept), 16)`.
- `test_a_deploys_waking_hold_waits_for_the_holds_min_copies` (C1): `hold_wait({"wakes": True, "request":
  {"MinCapacity": 8}})` is `(DEADLINE_S["start"], 8)`; no `wakes`: `(0, 0)`.
- `test_the_tail_hold_after_arming_keeps_one_instances_copies` (I1): `tail_floor` of a plan with `per_instance` 8 and
  bounds (0, 8) is 8, with bounds (0, 1) is 1, with no `per_instance` is 1.
- `test_the_holds_wait_and_floor_come_from_their_helpers` (R3, an AST pin like `_wakes_passed` in
  `tests/unit/test_explicit_wake.py:342-381`): in `apply.hold_until_done` the `settle` call's `copies` is the name
  `hold_wait(hold)` unpacked into, never a constant. In `apply.end_hold_at_tail` the hold's `"MinCapacity"` value is a
  call of `tail_floor(plan)`. Fails on today's code (`copies=1`, `"MinCapacity": 1`).
- `test_a_rollback_keeps_the_live_ics_placement` (R5): `"SchedulingConfig" in render.SPEC_READ` and not in
  `SPEC_BLOCKS`. `spec_differs` of two specs that differ only in `SchedulingConfig` is false. `_rolled`'s ROLLBACK
  entry, built over a `Live.ic_spec` with BINPACK, sends it.
- `fixed((8, 8), 8)` false, `((16, 16), 8)` true, `((2, 2), 1)` true (today's rule at k = 1).

**Acceptance.** `make lint` clean. `make test-unit` green with every k = 1 test unchanged. `render.py` and `apply.py`
line and function coverage at or above 95%.

## Task 2: the plan bounds, carries and records k

**Files:** `src/gpubox/targets/sagemaker/target.py`, `src/gpubox/targets/base.py`, `src/gpubox/plan.py` (doc and
`HASHED` only), `src/gpubox/events.py`, `src/gpubox/config.py` (texts), `src/gpubox/targets/sagemaker/idle.py`,
`src/gpubox/targets/sagemaker/apply.py` (`Arming`, `arm_scaling`), `src/gpubox/bench.py` (`plan_benchmark` only),
`src/gpubox/consent.py` (`UPDATE_WHY` only), tests in `tests/unit/test_fill_node.py`, `tests/unit/test_multi_gpu.py`,
`tests/unit/test_regions.py`, `tests/unit/test_plan_engine_lines.py`, `tests/integration/aws/test_t2_vllm_tp.py`
(assertion only).

**Interfaces.** Consumes Task 1. Produces: `TargetPlan.per_instance`, plan doc `per_instance` (hashed, only above 1),
ledger `setting per_instance`, `target.deployed_per(st) -> int`, `update_mode(..., per_instance=1, live_per=None)`,
`update_facts(..., per_instance=1)`, `availability(..., per_instance=1)`, `engine_doc(..., per_instance=1)`,
`idle.check_bounds(bounds, per_instance=1)`, `idle.idle_requests(..., per_instance=1)`, and reason `gpus-changed`.

**Steps.**
1. `TargetPlan.per_instance: int = 1` and `plan.HASHED += ("per_instance",)`. The doc writes it only when above 1.
   `PLAN_DOC_SCHEMA` gets `"per_instance": {"type": "integer", "minimum": 2}`.
2. Ledger: `Arming` carries `per_instance` (`plan.get("per_instance", 1)`). `arm_scaling` appends `setting
   per_instance` with `min_copies`/`max_copies`. `target.deployed_per(st)` beside `deployed_bounds`.
3. `plan_deploy` after the engine render: `k = render.per_instance(instance, eng.ic)`. `Inputs(min_copies=lo * k,
   max_copies=hi * k, ...)`; `surge_now = surge_checks(base, live_max=render.instances_for(live.target_max or 0, k))`.
   `live_per = render.per_instance(instance, live.ic_spec.get("ComputeResourceRequirements")) if live.ic_spec else
   None`; `update_mode(..., per_instance=k, live_per=live_per)`; `update_facts(..., per_instance=k)`. `lo, hi` stay
   instances for every quota check.
4. `update_mode`: `need = render.instances_for(max(max_copies, live.target_max or 0), per_instance) + render.SURGE`.
   After `no-scaling`: when `live.ic_model is not None and live_per is not None and live_per != per_instance`, return
   `_recreate("gpus-changed", f"the copies an instance holds change from {live_per} to {per_instance}, so the live
   copy count and its bounds are in the old size's units")` (true whether k grows or falls).
   `UPDATE_REASONS` gets `"gpus-changed"` after `"no-scaling"`. Then `consent.UPDATE_WHY["gpus-changed"] = "the copies an
   instance holds change"`. A change of GPUs per copy that keeps k (P4D `gpus` 3 to 4: k 2 to 2; `gpus` 5 to "all":
   k 1 to 1) still updates in place.
5. `update_facts` adds `"per_instance": per_instance`. `availability(..., per_instance=1)`: `"copies": hi *
   per_instance, "instances": hi`; `engine_doc` and `finish` pass k; `finish` sets `TargetPlan(per_instance=k)`.
6. `billed_whole_warning`: `k = count // n`, `idle = count - k * n`. None when `idle == 0` (the scale line says the
   copies). k = 1 with idle GPUs: today's words exactly. k > 1 with idle GPUs: `f"{instance} is billed whole, at
   ${usd}/h while it runs: gpubox runs {k} copies on it, {n} GPUs each, and the other {idle} sit idle and are billed
   too"`. Docstring: drop "one copy per instance".
7. `plan_lifecycle`: `per = deployed_per(st)`, `lifecycle_requests(..., per_instance=per)`,
   `TargetPlan(per_instance=per)`. `idle.plan_idle`: same `per`, `check_bounds(bounds, per)` (`render.fixed`),
   `idle_requests(..., per_instance=per)` (warm hold `min_copies=per` under the Max it sends, `max(per, hi)`, off
   `max(per, lo)`/`max(per, hi)`), `TargetPlan(per_instance=per)`. `bench.plan_benchmark`:
   `TargetPlan(per_instance=deployed_per(st))`.
8. `config.py` texts and docstrings of the map.
9. Update the pinned billed-whole assertions (`test_multi_gpu.py`, `test_regions.py`, `test_t2_vllm_tp.py:316-317`:
   TP 2 on P4D has no warning, so assert the scale line's "up to 4 copies on one instance" instead).

**Tests (pure, over real local ledger and plan.json files where they are read, as the lifecycle tests do).**
- `test_update_mode_counts_instances_at_k`: k 8: live max 8 with `MaxInstanceCount` 2 is `rolling` (need 2), 16 with
  2 is `no-spare-instance`. `surge_checks(base, live_max=instances_for(8, 8))` needs 2.
- `test_a_change_of_copies_per_instance_recreates` (open question 5): P4D, `live_per` 8 and k 4 is `gpus-changed`,
  and so is `live_per` 4 and k 8 (k grows). Both whys name "from {live_per} to {k}" and "the old size's units".
  `live_per` 2 and k 2 (`gpus` 3 to 4) is `rolling`. `live_per` None (a first deploy) is unaffected.
- `availability(..., bounds=(0, 1), per_instance=8)` is copies 8, instances 1.
- `test_billed_whole_warns_only_when_gpus_sit_idle`: P4D 1-GPU copies: None. `gpus = "all"`: None. `gpus = 3`: "2
  copies on it, 3 GPUs each, and the other 2 sit idle". `gpus = 5`: today's words with "other 3".
- `plan.build`: `per_instance=8` is written and hashes apart from the same plan at 1. At 1 the doc has no
  `per_instance` and its hash equals a pinned pre-change hash (a golden doc the hash tests already use).
- `test_lifecycle_and_idle_plans_read_k_from_the_ledger`: a ledger with bounds (0, 8) and `per_instance` 8 gives a
  start with `CopyCount` 8 and HOLD 8 and a plan doc with `per_instance` 8. A ledger without it (a deployment from
  before) gives today's start. `idle.check_bounds((8, 8), per_instance=8)` passes, `((16, 16), 8)` refuses
  `fixed-count`. `idle_requests` off at per 8: Min 8, Max 8.
- `validate_doc("plan", doc)` passes with `per_instance` 8 and refuses 1.

**Acceptance.** Lint clean. Unit tests green. k = 1 plans hash as before. Each changed file stays at 95%+.

## Task 3: every cost number and card line prices instances

**Files:** `src/gpubox/plan.py` (`_cost`, card lines), `src/gpubox/bench.py` (`usd_up_to`, `cost_of`),
`src/gpubox/targets/sagemaker/receipt.py`, `src/gpubox/consent.py`, `src/gpubox/targets/sagemaker/phases.py`,
`src/gpubox/targets/sagemaker/lifecycle.py` (:169), `src/gpubox/targets/sagemaker/status.py` (`held_fix`),
`src/gpubox/targets/sagemaker/teardown.py` (:150-166), `src/gpubox/targets/sagemaker/apply.py` (:1644, the deploy
result), `src/gpubox/targets/sagemaker/target.py` (`rolling_warning`), `src/gpubox/cli.py` (:1479, :1514), tests in
`tests/unit/test_fill_node.py`, `tests/unit/test_bench.py`.

**Interfaces.** Consumes the plan doc's `per_instance` (Task 2) and `target.deployed_per`. Produces: `_cost()` with
`"instances": [nlo, nhi]` and `"per_instance": per`, `bench.usd_up_to(usd, max_instances, tail_s, start_s)`,
`phases.warm_note(bounds, per_instance=1)`, `phases.armed_note(tail, *, bounds, per_instance=1)`, and deploy result
`per_instance` (only above 1).

**Steps.**
1. `plan._cost`: `per = int(n) if isinstance(n := _number(p.get("per_instance")), (int, float)) and n >= 2 else 1`.
   `nlo, nhi = render.instances_for(lo, per), render.instances_for(hi, per)`. Replace `hi` by `nhi` and `floor` by
   `max(1, nlo)` in the four dollar figures. Return `"instances": [nlo, nhi]` and `"per_instance": per`. At per 1
   every figure is today's.
2. Card copies line (:684-689), reading `c["per_instance"]`: per 1 unchanged. Per above 1 and `nhi > 1`: `f" an
   instance, {per} copies each, {nlo}..{nhi} instances (${usd * nlo:.3f}/h at min, ${usd * nhi:.3f}/h at max)"`.
   `nhi == 1`: `f" an instance, its {per} copies"`. Always-on line (:710-716) counts instances when per is above 1.
3. `bench.usd_up_to(usd, max_instances, tail_s, start_s)` (a rename, same formula). Then `cost_of`: `nodes = max(1,
   render.instances_for(deployed_bounds(st)[1], deployed_per(st)))`; its `more` text says "instance(s)" when per is
   above 1, today's words at 1.
4. `receipt.BASIS`: "max instances plus a zero-downtime update's second instance".
5. `consent`: put `{one}`/`{n}`/`{the}` in `HOLD_LINES`, `WARM_HOLD_LINE`, `TAIL_HOLD_LINES` wherever they say "one
   copy", "min copies 1", "min copies at least 1", "the copy". `hold_line` formats every line with `n`, the HOLD
   step's own `MinCapacity` in `doc["requests"]` (an int of 1 or more: the doc is untrusted), else
   `doc.get("per_instance", 1)` for a doc without requests: `one = "one copy" if n == 1 else f"one instance's {n}
   copies" if n == per else f"{n} copies"` (`per = doc.get("per_instance", 1)`), `the = "the copy" if n == 1 else "the
   copies"`. The upgrade's capped hold (Min 1) then says "one copy", as it holds. Scale line (:1172-1178): `one = a.get("instances", a["copies"]) == 1`.
   `what` is today's when `copies == instances`, else `f"up to {copies} copies on one instance"` (one instance) or
   `f"up to {copies} copies, {copies // instances} per instance"`.
6. `target.rolling_warning`: `per = u.get("per_instance", 1)`. It batches when `u["max_copies"] > per`. Per above 1 says
   "at one instance SageMaker starts the new version's copies on a second {instance} while the current ones serve,
   then moves every call to them in one step... at 2 or more instances it replaces up to one instance's copies at a
   time". Per 1 stays byte-identical.
7. `phases.warm_note(bounds, per_instance=1)`: `until` is "`gpubox stop`" when `render.fixed(bounds, per_instance)`.
   `armed_note(tail, *, bounds, per_instance=1)` passes it to `warm_note`. The callers `apply.py:1644` and
   `lifecycle.py:169` pass `plan.get("per_instance", 1)`. Deploy result adds `**({"per_instance": k} if k > 1 else
   {})` from `plan.get("per_instance", 1)`; `cli.py:1479` passes it. `cli.py:1514`: "One copy stays up" when `lo ==
   1`, else f"{lo} copies stay up around the clock and bill until ...".
8. `status.held_fix`: "min copies is {n}", n the live MinCapacity status read to decide `held`. `teardown`'s two
   hold notes: "min copies {k}" and "its copies" from `deployed_per(st)` when above 1. The ledger records k at arming,
   after which every hold is `tail_floor` or start's, both k under a Max of at least k. Today's words at 1.

**Tests (pure, over real local files for `cost_of`).**
- `test_the_card_prices_instances_not_copies`: `_cost` on a deploy doc with `per_instance` 8, copies (0, 8), wake
  traffic, a GPU type: `per_wake_usd == round(usd * 1 * (first_200 + to_zero) / 3600, 2)`, `instances == [0, 1]`,
  `per_instance == 8`. An auto doc (0, 16) per 8 prices 2 instances. `per_instance` "8", 0 or 1 price as per 1.
- Card lines for the two shapes. `test_hold_lines_name_one_instances_copies`: start and deploy docs at per 8 whose
  HOLD request is Min 8 say "one instance's 8 copies" and "min copies 8". The same doc with its HOLD capped at Min 1
  (the upgrade) says today's "one copy" and "min copies 1". At per 1 the text equals today's.
- `held_fix` with a live MinCapacity of 8 says "min copies is 8", of 1 today's words.
- Scale line: (8 copies, 1 instance) "up to 8 copies on one instance, ...: not highly available". (16, 2) says "8 per
  instance", HA.
- `bench.usd_up_to(25.2513, 1, ...)` equals today's `usd_up_to(25.2513, 1, ...)`. `cost_of` over real ledger and
  plan.json files with bounds (0, 8) and `per_instance` 8 prices one instance.
- `test_a_warm_packed_deployment_can_go_idle_on`: `warm_note((8, 8), per_instance=8)` and `armed_note(None,
  bounds=(8, 8), per_instance=8)` name `gpubox idle on`; `((16, 16), 8)` names only `gpubox stop`.

**Acceptance.** Lint clean. Unit and local tests green. k = 1 card, cost, receipt, status, teardown and CLI texts
unchanged. 95%+ per changed file.

## Task 4: the wake asks for one instance's copies; the docs

**Files:** `src/gpubox/invoke/sagemaker.py`, `src/gpubox/cli.py`, `src/gpubox/ui/server.py`, `src/gpubox/ui/proxy.py`,
`src/gpubox/snippets.py`, `src/gpubox/ui/static/playground.html`, `tests/unit/test_explicit_wake.py`, and the docs
listed below.

**Interfaces.** Consumes `target.deployed_per(st)`. Produces `wake_of(dep) -> tuple[str, int]`,
`Endpoint.wake_copies`, `wake(sm, ic, copies)`, `invoke_deployment(..., wake_copies=1)`,
`stream_deployment(..., wake_copies=1)`, `proxy.call_endpoint(dep, engine, wake, copies=1)`.

**Steps.**
1. `wake_of`: every `return "start"` becomes `return "start", 1`. The traffic return is `"traffic", deployed_per(st)`
   (the ledger it already replays, with a lazy import from `target`, as it imports `apply`).
2. `Endpoint.wake_copies: int = 1` with a one-line comment. `wake(sm, ic, copies)` sends `CopyCount: copies`.
   `at_zero` calls `wake(clients.waker, ep.ic, min(ep.wake_copies, cap))` (the API doesn't honour the cap: never ask
   above it).
3. `invoke_deployment` and `stream_deployment` take `wake_copies: int = 1` into `Endpoint`. Then `proxy.call_endpoint(dep,
   engine, wake, copies=1)`. Call sites: `cli.py:1806,1825` (`wake, copies = wake_of(cfg.deployment)` before the
   `if family` branch), `ui/server.py:1190,1217` (unpack the threadpool result), `ui/proxy.py:990`
   (`call_endpoint(dep, contract.engine, *await run_in_threadpool(wake_of, dep))`).
4. Texts "starts one billed copy" become "wakes one billed instance and its copies" in the six places of the map.
   Update the tests that pin them (`test_no_agent_or_person_facing_text_says_...`, `test_the_specs_and_comments_...`).
5. Update the AST pin (`_wakes_passed`, :374-381) to the unpacked names, and the `wake_of` tests (:151-245) to the
   tuple.
6. Docs (below).

**Tests.**
- `test_wake_of_answers_one_instances_copies`: over real local files (`gpubox_home`, `tests.helpers.deployed`), a
  traffic deployment whose ledger records `per_instance` 8 is `("traffic", 8)`. Without it, `("traffic", 1)`. Start and
  down-begun ones give `("start", 1)`.
- `at_zero` on a start-wake `Endpoint(wake_copies=8)` touches no client (the existing None-clients test, extended).
- The proxy and server pass `wake_of`'s two values into `call_endpoint` (the AST pin).
- What goes on the wire (`CopyCount` k) is proved by Task 5's wake.

**Docs.**
- `docs/specs/2026-10-11-gpubox-interfaces.md`: "Multi-GPU copies" (:364): replace "The rate is the whole instance's
  (one copy per instance)..." with a **Fill the node** paragraph (k = `render.per_instance`, bounds in instances, copies
  = instances x k. Hold, start and wake ask for k, never over the Max. `MaxInstanceCount`, quotas and receipt in
  instances. `BINPACK` placement at k > 1. An update goes blue/green up to k live copies and in batches of `min(k,
  copies // 2)` above; `gpus-changed` when k changes; `instance-billed-whole` only with idle GPUs); the `gpus` key
  (:280): "gpubox runs gpu_count // gpus copies on the instance. `gpus = "all"` keeps one copy holding the node". Plan
  doc fields (:161) add `per_instance`. The ledger settings (:336) add `per_instance`. The hold (:160) says "min copies 1,
  or one instance's copies on a multi-GPU type". Stop/start result `copies` (:191) is "0, or what start asks for".
  Receipt (:192) says "max instances plus". `availability` (:584) copies = instances x k. `instance-billed-whole` (:661).
  The update timeouts table (:392). The wake texts (:500, :608).
- `docs/product-decisions.md`: a "Fill the node (human, 2026-10-23)" section with rulings 1-5, the units, the
  target-tracking limit (risk 1), BINPACK, and the T2's result once run.
- `skills/gpubox-deploy/references/engines.md:29-32`: presets in instances, and "on a multi-GPU type gpubox runs a copy per
  GPU (or per TP group) on each instance. The card prices instances".
- `skills/gpubox-deploy/references/own-images.md:36-47`: `gpus` text adds "unset, gpubox runs one copy per GPU on the
  instance". The long-jobs step 4 says "with more than one copy a status call may reach another copy: set `gpus =
  "all"` (one copy holds the node) and keep `max` at 1, or keep job state in S3".
- `skills/gpubox-deploy/references/deploy-details.md:19-22,54-55,72`: the wake ("wakes one billed instance and its
  copies"), "a multi-GPU type is billed whole, and gpubox fills it with copies", the availability fields.
- `skills/gpubox-deploy/references/calling.md:6,30,58` and `lifecycle.md:12-23`: the wake and hold words.

**Acceptance.** Lint clean. Unit and local tests green (the UI and proxy local tests included). Docs say no account
information.

## Task 5: one real GPU T2 proves packing (e2e at the end, after Tasks 1-4 merge)

**Files:** new `tests/integration/aws/test_t2_fill_node.py` (`aws` + `aws_gpu`: one GPU test at a time under
`gpu.lock`), on the harness (`tests/integration/aws/t2.py`), wiring like `test_t2_ray_cuda.py` and
`test_t2_explicit_wake.py`. Also `tests/integration/aws/conftest.py` (`LONG`), `docs/verification.md` (the `.env` variable and
the cost table), and `.env.example` (the variable, a placeholder-free default).

**Type.** `.env`'s `GPUBOX_AWS_FILL_INSTANCE`, default ml.p4d.24xlarge (k = 8, $25.2513/h, allowed by the test stack,
endpoint quota 61 read today). The human may pick ml.g6.12xlarge (k = 4, $5.752/h, endpoint quota 2 read today). That
needs the shared test stack's cap widened by one type, and then `tests/testenv.py` `TEST_TYPES` with
`tests/spike/test_stack_lock.py:83`, `tests/unit/test_graviton_vllm.py:59` (`NARROW`) and
`tests/unit/test_template.py:656`. A walk that lets plan choose a big model's type may also pick it over p4d. The test
asserts the type is in `TEST_TYPES` and computes `k = render.per_instance(type, render.gpu_ic(type, 1))`. Every step
uses k.

**Read-only pre-checks (before any write):** Service Quotas `sagemaker` `L-09F79647` (ml.p4d.24xlarge for endpoint
usage) or `L-0A29AACF` (ml.g6.12xlarge). Also the account-wide `L-7A3DF611` (instances across active endpoints) and
`L-ED8DEE9B` (instances per endpoint). 1 free is enough (the test updates nothing in place, and with 2 free the plan
also renders the surge instance). The standing check finds no endpoint of ours up.

**App.** `gpubox init --blank --instance-type <type>` (own Ray code: model-free, so the guard test has nothing to
flag), `wake = "traffic"`, `warm_window = "none"`, demo preset. Its predict:
```python
    import os
    import subprocess
    import time

    import torch

    time.sleep(1)  # hold the copy, so concurrent calls spread over the copies
    smi = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True)
    return {"gpus": torch.cuda.device_count(), "uuids": smi.stdout.split(),
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "nvidia_visible": os.environ.get("NVIDIA_VISIBLE_DEVICES", "")}
```
A copy's identity, in order: its `uuids` when that is one entry, else `cuda_visible`, else `nvidia_visible` (SageMaker
may isolate through `CUDA_VISIBLE_DEVICES` and leave `NVIDIA_VISIBLE_DEVICES=all`, when `nvidia-smi` lists every GPU).
`gpus == 1` on every 200 is the hard check. Fewer than k distinct identities after 3 rounds is a FINDING, recorded
with what each copy returned, not a failure. TEI would prove placement and price. Only an app that reports its
device proves each copy sees only its own GPU. That check has not run on SageMaker yet (interfaces :364 "Not yet run").

**Steps and checks** (what gpubox controls fails at once. SageMaker's timings are FINDINGs asserted after cleanup,
`harness.finding`).
1. Plan (read-only reads): `per_instance == k`, target Min 0 / Max k, `MaxInstanceCount` 1 (+1 with the surge), IC
   `CopyCount` k, `ComputeResourceRequirements == render.gpu_ic(type, 1)` and `SchedulingConfig {"PlacementStrategy":
   "BINPACK"}`; HOLD Min k; wake policy `ScalingAdjustment` k; `price_per_hour == allowlist.price(type, region)`. The
   card's `per_wake_usd` prices one instance. `engine.availability` copies k, instances 1. The scale line says "up to k
   copies on one instance". There is no `instance-billed-whole` warning.
2. Deploy (approved through the harness) to serving. CreateInferenceComponent took BINPACK. Right after it returns,
   inside the idle tail's hold: DescribeScalableTargets `MinCapacity == k` (I1). DescribeEndpoint
   `CurrentInstanceCount == 1` and IC `CurrentCopyCount == k`. Then up to 3 rounds of 4k concurrent `/invocations`
   (the harness's operator client), counting only 200s (a copy's back-pressure 503s are expected). Stop when k
   distinct identities are seen. Fewer after 3 rounds is a FINDING with every copy's reply. Every 200 has
   `gpus == 1` (hard). Record the 200s' p50 and p95 (a p50 over 2 s for a 1 s predict is a
   FINDING: host CPU shared by k copies).
3. Scale to zero: wait the hold's end and the scale-in until `CurrentCopyCount == 0` (bound 45 min, and record the
   seconds: the idle tail with k copies). One `gpubox invoke` answers `waking`. The IC's `DesiredCopyCount == k` (the
   explicit wake asked for k). Retry until it serves (bound 30 min). Then `CurrentCopyCount == k`,
   `CurrentInstanceCount == 1`, and the identities again (as step 2: `gpus == 1` hard, fewer than k a FINDING).
4. `gpubox stop` (approved): 0 copies. Wait for `CurrentInstanceCount == 0` (bound 25 min). `gpubox start` (approved),
   with a thread polling the IC every 15 s from the start's call: result `copies == k`, `CurrentInstanceCount == 1`
   (one instance launched for k copies). Record when `CurrentCopyCount` first read 1 and when it read k (k parallel
   loads on one host). `gpubox status --json` says `copies {k, k}`, `instances {1, 1}`.
5. C1's path: wait the tail again until `CurrentCopyCount == 0`. Then deploy again with only `wake = "start"` and
   `warm_window = "1h"` changed (a start wake needs a window). Its hold wakes the copies, the deploy serves,
   `CurrentCopyCount == k` and `MinCapacity == k` during the hold.
6. `gpubox down`: receipt `instances` == the recorded `instance_ceiling`, `usd_upper_bound` = instances x endpoint
   hours x rate rounded up. The standing check and the reaper find nothing (endpoint, config, IC, Model, scaling,
   alarms, log groups). Evidence goes to `.integration/evidence/` (or `docs/spikes/te/fill-node.json` with
   `GPUBOX_SPIKE_RECORD=1`): type, k, the idle tail, the wake and start times, the copy-load spread, and the
   latencies. No account information.

**Cost.** ml.p4d.24xlarge up for about 130-150 min: about $55-65, up to about $85 with slow GPU starts. That covers the
deploy, two idle tails, the wake, stop to 0 instances, start from 0, the redeploy and down. Step 5 is about $15 of
it and the main session may drop it. On ml.g6.12xlarge the same run is about $13-15, up to about $20. Wall time about
2.5 h. In
`LONG` and in docs/verification.md's cost table.

**Acceptance.** It passes once on the chosen type. The standing check and the reaper verify the teardown. The
evidence and the product-decisions entry record k, the idle tail with k copies, the wake and start times and the
copy-load spread.

## Risks and open questions (each with a recommended answer)

1. **No multiples of k between gpubox's own moves.** Target tracking adds capacity in proportion to the metric and
   scales in conservatively
   ([AWS: target tracking](https://docs.aws.amazon.com/autoscaling/application/userguide/target-tracking-scaling-policy-overview.html)),
   but never in steps of k. So a light load can leave an up instance with fewer than k copies, and `auto` between its
   bounds can run a partly filled instance. BINPACK keeps the copies on as few instances as it can (I4). Cost is
   unchanged while an instance is up. Copies return as container starts. **Recommend:** accept and document, with no
   step-scaling rewrite.
2. **`[scale] min`/`max` are now instances.** Same numbers for every type gpubox ran before. **Recommend:** yes, say
   "instances" in the config texts and docs. Add no new key.
3. **Blue/green at up to k live copies** (one instance's worth on the surge instance) was measured by spike K at one
   copy only. **Recommend:** accept, with the request shapes unit-tested. Do an in-place update in Task 5 only if the
   main session wants it. That is one more instance for about 16 min: about $7 on p4d, $1.50 on ml.g6.12xlarge.
4. **After a rolling update across 2+ instances** copies may still end spread so no instance empties. BINPACK makes
   removals favour the emptier instance. `ScaleInPolicy: CONSOLIDATION` would move serving copies to empty one. This
   plan leaves it out (untested, it moves copies under traffic). **Recommend:** accept, with no T2 (it needs 3 GPU
   instances).
5. **BINPACK reaches only new ICs and updated ones.** `spec_differs` doesn't compare `SchedulingConfig`, so a live
   IC from before gets BINPACK at its next Specification change. **Recommend:** accept. If it joins `SPEC_BLOCKS`,
   it would update every such IC once, and whether Describe returns the block is unread. `SPEC_READ` carries it (R5), so
   gpubox's rollback after a failed smoke keeps BINPACK when Describe returns it. If Describe doesn't, the rollback
   sends none, and whether that resets placement to the default is unread.
6. **Per-copy isolation and host sharing.** Task 5's identities settle each copy's own GPU for Ray. TEI and TP-1
   vLLM are one process per GPU (no NCCL). Host CPU and RAM are shared with no limit (`MinMemoryRequiredInMb` is a
   minimum). Thread pools sized to the host (TEI's tokenizer workers, torch intra-op threads) can oversubscribe k
   copies. A Ray head's memory monitor may read host-wide use (heuristics, unverified). **Recommend:** Task 5
   records latencies as a FINDING, not a failure. Act only on a measured gap.
7. **The idle tail and start with k copies.** The tail may be longer (scale-in in proportion). Start and the wake
   wait for all k copies, whose loads share one host's disk and network. `DEADLINE_S["start"]` (3600 s) was
   sized on one copy. **Recommend:** keep `IDLE_TAIL_*` and the deadline. Task 5 records both. Move them only if
   they are clearly longer.
8. **T2s on `GPUBOX_AWS_LLM_INSTANCE` (p4d) now run 8 copies** (4 for the TP-2 test): same instances and quota, 8
   parallel weight loads. **Recommend:** accept. Update their assertions in Task 2, and run them at the end.
9. **Live deployments from before** on a multi-GPU type have no `per_instance` in the ledger (1): start and the wake
   ask for 1. Their next deploy renders 0..k. Its hold is capped at the live Max 1 (Task 1 step 5). Its card's
   hold line reads that capped Min 1 and says "one copy" (R2). The bounds go to 0..k in arming, and the tail hold
   after it is k. So the next start and wake ask for k. **Recommend:** no migration code.
10. **Benchmark load steps** (`bench.STEPS`) were sized for one copy. **Recommend:** out of scope. Note it in the
    benchmark docs if Task 5 shows it.
11. **The T2's type** is the human's call (ml.g6.12xlarge needs the test cap widened by one type). Task 5 defaults to
    ml.p4d.24xlarge.
12. **Review minors not taken whole:** M2's `status.tail_warnings` text stays (it is about one copy above the floor,
    true at any k). M5's `idle.change` does not record `per_instance` (an idle verb never changes k, and `arm_scaling`
    has recorded it beside the bounds already).

Skipped: a per-copy throughput number in the recommender, a copies-per-node knob, EKS, `ScaleInPolicy: CONSOLIDATION`,
and the init hint's "while a copy runs" wording.

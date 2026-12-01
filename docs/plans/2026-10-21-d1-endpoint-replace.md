# d1: an endpoint change in one deploy plan

**Goal.** Today a re-deploy whose endpoint config changes stops with `endpoint-change` (`render.py:1091`). Such a change is a new instance type, `network`, a max copies above the live ceiling, or detailed metrics. The person then approves `down`, then `deploy`, and has the outage anyway. After d1, one `gpubox deploy` plan with one approval does the whole job. It deletes the live scaling, the IC and the endpoint, in that order. Then it creates the new endpoint config, the endpoint, the IC and its scaling. The card's `update-downtime` warning shows the outage, and the card's existing price line shows the new type's rate.

**Spec.** `docs/specs/2026-10-11-gpubox-design.md:171`: "an instance-type or other endpoint-config change recreates the endpoint in teardown order, with the outage shown in the plan". The IC-recreate path and its outage line are at lines 160-169.

**Why not UpdateEndpoint.** The AWS docs don't support it for this case, so we recreate.
- The UpdateEndpoint reference (https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_UpdateEndpoint.html) describes a blue/green move to a new fleet "with no availability loss". It never mentions inference components, and it says nothing about what happens to an IC sized and placed for the old instance type.
- The deployment guardrails pages (https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails-exclusions.html) don't mention ICs either.
- The IC update docs (rolling updates: https://aws.amazon.com/blogs/machine-learning/enhance-deployment-guardrails-with-inference-component-rolling-updates-for-amazon-sagemaker-ai-inference/) cover UpdateInferenceComponent on the endpoint's existing instance type only.
- The one documented way to put more than one instance type behind an IC endpoint is `InstancePools`, set in the endpoint config (https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-heterogeneous.html). It is not an in-place move.
- So no doc says this is supported, and we recreate, as the spec says. `tests/integration/aws/t2.py:67` already says "gpubox never updates an endpoint to a new config".

**Global constraints**
- Real tests only. No `unittest.mock`, moto or Stubber. Build `Live` by hand the way `tests/unit/test_sagemaker_render.py:303` does, or use `tests.helpers.live_of` and `test_rolling_render.serving`.
- Never put account IDs, ARNs, profiles or cluster names in git. T2 config comes from the git-ignored `.env`, as the harness already does.
- Every file, and the total, keeps line and function coverage >= 95% (`make covgate`, combined T0+T1+T2). The new `apply.deploy` lines are covered by the T2 only, the same as `roll()` today.
- `make lint` stays clean (ruff and pyrefly), and `make test` passes before each commit.
- The T2 runs serially at the end, after review. Nothing in Tasks 1-2 calls AWS.
- No new framework. Reuse `render.delete_request`, `DELETE_ORDER`, `apply.delete`, `apply.create_fresh` and the `update-downtime` warning.

---

## Task 1: plan side. Reconcile replaces the endpoint, and the card states the outage

**`src/gpubox/targets/sagemaker/render.py`, `_reconcile`** (around lines 1053-1150)
- Remove the `endpoint-change` raise. Put `replace = live.endpoint_config not in {None, ep["request"]["EndpointConfigName"]}` in its place, after the busy and failed checks, which still refuse first.
- In the `none`-marking loop, the endpoint clause becomes `(k == "endpoint" and live.endpoint_config is not None and not replace)`. On a replace, blobs, Models and configs that already exist are still reused.
- Move the existing recreate deletes into a small helper, `_ic_deletes(reqs, live, ic_name, *, ic=True) -> list[dict]`. Those deletes are at the end of the function: the live scaling sorted by `DELETE_ORDER`, then the IC. Use the helper in both places.
- Right after the marking loop, before `if live.ic_model is None: return reqs`, add:
  ```python
  if replace:  # d1: a new endpoint config; the new endpoint takes the old one's name, so the old goes first
      deletes = _ic_deletes(reqs, live, ic["name"], ic=live.ic_status is not None)
      deletes.append(delete_request("endpoint", ep["name"]))
      pos = reqs.index(ep)
      return reqs[:pos] + deletes + reqs[pos:]
  ```
  This branch comes before the `can_roll` branch, so a replace never rolls. With no live IC (a replace killed after its IC delete), the only delete is the endpoint. With no live endpoint (killed after the endpoint delete), the re-plan is a first deploy. Both cases come from the code as written, with no extra resume code.
- The order is the redeploy's own (scaling, then the IC), then the endpoint, as `down` orders it too (`teardown.py:85-90`: SageMaker refuses DeleteEndpoint while an IC is associated).
- The old endpoint config and old Models stay until `down`, which deletes every config the ledger records. A redeploy keeps old Models the same way (Task 3), and they don't bill.
- Update the docstrings and comments that say "stops the plan", so none says `endpoint-change` any more. They are `_reconcile`, `reconcile` (line ~1003), the comments at lines 151 and 484, and `preflight.choose`. The `preflight.py:223-224` text reads "a switch changes the endpoint config, which the plan replaces: an outage and a cold start".

**`src/gpubox/targets/sagemaker/target.py`, `update_warning`** (line 416)
- Add a first check, before `rolled`, so it beats both `update-rolling` and the zero-copies words:
  ```python
  if any(r["kind"] == "endpoint" and r["action"] == "delete" for r in reqs):  # d1: render._reconcile's replace
      return {"code": "update-downtime", "message": "this update replaces the endpoint (the instance type or endpoint "
              "settings changed): gpubox deletes the inference component, its scaling and the endpoint, then makes "
              f"them again, so the deployment is down for about {COLD_START_MIN[accelerator]} min plus the time the "
              "old endpoint takes to go, and if the new one fails to start nothing serves until you fix it and deploy "
              "again (no rollback)"}
  ```
- `COLD_START_MIN` is the measured start of a new instance plus one copy (M0 (b) CPU 7 min, M0 (j) GPU 15 min). The old endpoint's delete time isn't measured, so the warning gives it in words only. The T2 measures it.
- Leave `update_mode`, `UPDATE_REASONS` and `consent.UPDATE_WHY` unchanged. The scale line goes on describing later updates on the new endpoint, whose config `update_mode` already reads (`max_instances`).

**Tests to change or add** (offline)
- `tests/unit/test_sagemaker_render.py::test_reconcile_refuses_endpoint_changes_and_busy_deployments` (line 369): rename it `..._replaces_endpoint_changes_and_refuses_busy_deployments`. Its first block becomes a serving traffic deploy (the `same` Live of line 303, with `endpoint_config=f"gpubox-{DEP}-ffffffff"`). Assert:
  - The delete kinds are the live scaling, then `inference-component`, then `endpoint`, and every one sits right before `("endpoint", "create")`.
  - `inference-component` and every scaling kind after that point are `create`.
  - `model` and `weights` stay `none`.
  - `validate(out)` and `lint(out)` pass.
  - With `can_roll=True` the output is the same, with no `UpdateInferenceComponent` entry.
  - Keep the busy assertions as they are.
- Same file, a new test: the live endpoint is on the old config, with `ic_status=None` and no scaling. The only delete is `("endpoint", "delete")`, and it comes before `("endpoint", "create")`.
- `tests/unit/test_rolling_render.py:96-106`: `grown` over `serving(plain)` now replaces. Assert that `("endpoint", "delete")` is in its kinds, that no entry has `api == render.ROLL_API`, and that the new config's `MaxInstanceCount` is 3. Update the docstring.
- `tests/unit/test_scale_out.py:94-97`: `more` over `live_of(three, bounds=(0, 3))` now replaces. Assert that the endpoint delete comes before the endpoint create.
- `tests/unit/test_plan_engine_lines.py`, next to line 423, call `update_warning` on `[{"kind": "inference-component", "action": "delete"}, {"kind": "endpoint", "action": "delete"}]`. Assert:
  - the code is `update-downtime`.
  - the message has `replaces the endpoint` and `about 7 min` on `"cpu"`, and `about 15 min` on `"gpu"`.
  - the message has `no rollback`.
  - the same message comes back with `update={"mode": "recreate", "reason": "zero-copies"}` and with a rolling `update` (`facts(...)` from test_rolling_render).

**Acceptance**
- `make lint` is clean.
- `uv run pytest tests/unit/test_sagemaker_render.py tests/unit/test_rolling_render.py tests/unit/test_scale_out.py tests/unit/test_plan_engine_lines.py -q 2>&1 | tail -5` passes.
- `rg -n "endpoint-change" src` prints nothing.

---

## Task 2: apply side. The deletes run before the endpoint is created

**`src/gpubox/targets/sagemaker/apply.py`, `deploy`** (around lines 1937-1971). Move `legacy = legacy_of(plan)` and `deletes = ic_deletes(reqs, legacy)` above the `create-endpoint` phase, then:
```python
replaced = any(r["kind"] == "endpoint" for r in deletes)  # d1: render._reconcile's replace
with phases.run("create-endpoint") as out:
    if replaced:  # the old scaling, IC and endpoint, in the plan's order, each waited out to "not found"
        for r in deletes:
            delete(aws, ledger, r)
        deletes = []
        out["recreated"] = True  # an existing PHASE_DETAIL key (events.py:202): no schema change
    for r in of("endpoint"):
        if r["action"] == "create":
            (create_fresh if replaced else create)(aws, ledger, r)
    ...  # unchanged: adopt_reused, deploy_billing, wait_endpoint
```
- In `create-ic`, use `recreated = replaced or any(r["kind"] == "inference-component" for r in deletes)`, so the new IC goes through `create_fresh`.
- The zero-copies `check_idle` guard and the `for r in deletes` loop stay as they are. After a replace `deletes` is empty, so neither runs again. The card already told the human there is an outage, so a copy woken since the plan may go.
- `create_fresh` already retries "already exists" until the name is free (apply.py:347), so it works for the endpoint as it is.

**Docs (the same commit)**
- `docs/specs/2026-10-11-gpubox-design.md:171`: replace "Until M2, such a change stops the plan with `endpoint-change` (`down`, then `deploy`)." with one sentence: "d1 (2026-10-21): one deploy plan deletes the live scaling, the IC and the endpoint, then creates the new endpoint config, endpoint and IC; its `update-downtime` warning gives the outage (a cold start plus the old endpoint's delete), and it doesn't roll back."
- `docs/specs/2026-10-11-gpubox-interfaces.md:107`: drop `endpoint-change` from the `preflight` codes. It is never raised now.

**Tests.** None offline. `deploy()` sends AWS calls, which the T2 covers (Task 3), the same as `roll()`.

**Acceptance**
- `make lint` and `make test 2>&1 | tail -15` pass.
- `apply.py` stays >= 95% once the T2's data is in (`make covgate` at the end).

---

## Task 3: the T2 (written now, run once at the end)

**New file `tests/integration/aws/test_t2_endpoint_replace.py`.** Copy the style of `test_t2_redeploy.py`: its `_serves` helper, `harness.plan`, `harness.deploy`, `sm.teardown`, `t2.standing` and `t2.reap` in `finally`. Its docstring gives the cost: one ml.c6i.xlarge, then one ml.c7i.xlarge, about 25 min in all, about $0.10. It is one `@pytest.mark.aws` test holding one instance slot, since the old endpoint is deleted before the new one is made.
1. `t2.init_hero("replace")`. Set `instance_type = "ml.c6i.xlarge"` (`load_app`, then `harness.rewrite_app`). Deploy, then `_serves(dep)`.
2. Set `instance_type = "ml.c7i.xlarge"` and plan. Assert:
   - Among the non-step requests, the deletes end `["inference-component", "endpoint"]`, and `("endpoint", "delete")` comes before `("endpoint", "create")`.
   - `doc["instance_type"] == "ml.c7i.xlarge"`, and `price_per_hour` is c7i's allowlist rate (the card's cost line).
   - The `update-downtime` warning has `replaces the endpoint` and `about 7 min`.
3. Apply it. Assert:
   - `result["instance_type"] == "ml.c7i.xlarge"`.
   - The new events' `create-endpoint` and `create-ic` succeeded with `recreated: True`.
   - The ledger shows the endpoint `deleted`, then `created` again.
   - `_serves(dep)` works.
   - Record `harness.measured("endpoint-replace", delete_s=..., outage_s=...)`. `delete_s` runs from create-endpoint's start to the endpoint's `deleted` ledger line. `outage_s` runs from create-endpoint's start to `ic-in-service` succeeded. Don't assert either one: they are the first measurement of the warning's words.
4. `down`. Assert `rec["leftovers"] == []`, that two `endpoint-config` deletes are in `rec["deleted"]`, and `t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []`. In `finally`, assert `t2.reap(dep) == []`.

If the plan in step 2 stops with `quota` (no ml.c7i.xlarge quota in the test account), the plan created nothing for the new type. Switch the test to `ml.c5.xlarge`, which is also allowlisted, and note that in the docstring.

**`tests/integration/aws/test_t2_isolation.py:58-62`.** `network = "open"` now plans a replace. Swap the `pytest.raises(... "endpoint-change")` for the same check as step 2 above (the endpoint delete, and the `update-downtime` warning). Keep its `down`, then deploy, so the test still checks isolation from a fresh deploy. It doesn't need to run for d1. It would only fail if it ran before this edit.

**Run at the end, alone, after Tasks 1-2 are reviewed and merged:** `make coverage-rerun T=tests/integration/aws/test_t2_endpoint_replace.py 2>&1 | tail -30`.
- It appends to the aws coverage data, then always runs the verify sweep.
- Afterwards, check that the sweep reports nothing left, then run `make covgate`.
- Copy the MEASURED line into `docs/verification.md` and `docs/progress.md` (main session).

---

**Skipped on purpose:**
- An overlap (zero-downtime) endpoint swap.
- Deleting the old endpoint config before `down`.
- Giving a replaced endpoint a fresh surge ceiling: it keeps the render's ceiling rule.
- Skill-pack wording: the skill already relays `update-downtime`.
- Adding the new T2 to conftest's `LONG` order (a conftest edit selects every T2).

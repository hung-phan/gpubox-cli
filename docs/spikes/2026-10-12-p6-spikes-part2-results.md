# P6 spikes, part 2: S4, S4 Updating, S5 and S8: results (2026-10-12)

These are rows S4, S5 and S8 of [`research/2026-10-12-p6-consent-design.md`](../research/2026-10-12-p6-consent-design.md) section 11.1, run as Task 0 of the P6 plan before any P6 code. They ran in the SageMaker test account (`<test-account>`, us-east-1) against today's `0.7-draft` operator role, as plain boto3 in `tests/spike/p6/test_s4_s5_s8.py`. S1 (Linux), S6 and S7 are in [part 1](2026-10-12-p6-spikes-part1-results.md). Tasks 20 and 21 add S9, S2 and S3 here.

**Evidence** is in `docs/spikes/p6/`:
- `s4s5s8.json` is the record Tasks 6, 16, 23 and 24 read for their branches. Its keys `s4`, `s4_updating`, `s5` and `s8` each hold `passed`, and `s4_updating` also holds `exercised`. Each part names the run it came from.
- `s4s5s8-attempt1.json` is the first run, as written.

Both files are redacted as they're written (`iam.write_json`): account IDs read `<account-id>` and session names `<session>`.

**The runs.** One ml.c6i.xlarge GLiNER2 inference component (the M0 (a) Ray app) served each run.
- **Attempt 1, `p6-s458-e8dc5a` (22:49 to 23:46 UTC).** It ran S8's probes, the deploy, S5 and S4. Then it stopped at the start of the Updating case: the brief's second `RegisterScalableTarget` sent `Tags`, and AWS refuses that on an existing target ("The scalable target that you tried to tag already exists. To update tags on an existing scalable target, use the TagResource API"). Teardown left nothing.
- **The rerun, `p6-s458-08ba5b` (23:51 to 00:04 UTC).** It ran only what attempt 1 didn't reach, on a fresh deployment: S8's probes and register again, the Updating case, and S8's deletes. This is `test_s4_updating_and_s8_after_attempt1`, run with `GPUBOX_P6_RERUN=1`. The re-register now sends no `Tags`, as gpubox's own `start` and `stop` do (`render.py:305-313`).

A full second run would have cost about $0.33 more and gone over the $0.40 cap; the rerun cost about $0.04.

**Result: S4, S5 and S8 passed. S4 Updating is `exercised: false` by the brief's definition, but the IC was Updating when the first action fired, and the window still scaled it to 0 (below).**

| Spike | `passed` | Key numbers |
|---|---|---|
| S5 | true | idle to 0 copies in 883.1 s; at 0 copies, MaxCapacity 1 and no wake alarm, an invoke got **400** "no capacity"; copies stayed **0** in all 14 samples over 396 s |
| S4 | true | the first action applied about 32 s after its time; copies reached **0 at 650.7 s** after the put, with an invoke every 30 s; MaxCapacity 0; the activity names the action; the instance was released **760 s** after 0 copies; an invoke afterwards got **400** |
| S4 Updating | null (`exercised: false`) | the IC was `Updating` in every sample from 91 to 201 s; the first action applied about 11 s late and **succeeded**; AAS's change to 0 copies was fulfilled 66 s later, during the update; copies reached 0 about 201 s after the put; the second action wasn't needed |
| S8 | true | the policy is 1,349 characters here (1,468 for a 31-character ID); under it, the own probes were authorized and the sibling and foreign ones denied; the control allowed every probe; every operator call in the lifecycle, the caller-checked register included, was allowed |

## Branches taken (the owning tasks apply them)

| Result | Change |
|---|---|
| S5 `passed: true` | `render.WAKE_START_HOLDS_AT_ZERO = True` (Task 16). Task 23 keeps the "from zero" clause of 8.2 |
| S4 `passed: true` | `config.WAKE_DEFAULT = "start"` (Task 6) and `render.WINDOW_ENABLED = True` (Task 16) |
| S4 Updating `exercised: false` | keep the window and Task 16's `stuck-past-window` warning (fix: `gpubox stop`). For 8.1 item 6 (Task 23), "not exercised" would undersell it. The accurate line: the IC was Updating when the first action fired and the action still scaled it to 0; a scheduled action that fails was never produced (opinion) |
| S8 `passed: true` | `session_policy.ENABLED = True` (Task 9), in the explicit variant. The spec's JSON (design 3.4, the wildcard form) is corrected in Task 23 |

## (S8) The session policy ($0, first in each run): passed

**The policy.** It's `tests/spike/p6/session_policy.py`, the explicit variant: design 3.4's text with one correction.
- **The hole.** `*/gpubox-<A>-????????` also names a sibling `<A>-x-d4e5f6`, because its suffix is exactly `-` plus 8 characters and a slug may hold `-` (`ids.py:13`).
- **The correction.** `endpoint/` and `inference-component/` are named exactly. Only `model/` and `endpoint-config/` keep the 8-character wildcard, because their suffix is the hash8 (`ids.py:61-66`).
- **The size.** It's 1,349 packed characters for these 14-character run IDs, and 1,468 for the longest ID gpubox allows (31 characters), under the 2,048 limit. The T0 test (`test_session_policy_text.py`) checks the limit. The text holds no model ID, so a long one can't grow it.

**The probes.** These were authorization-only calls on names that don't exist, made before anything was created. A read-only check first confirmed that no probed endpoint or log group existed.

| Probe | Under the policy | Control (the role alone) |
|---|---|---|
| CreateInferenceComponent, own name | ValidationException (authorized) | ValidationException |
| CreateInferenceComponent, sibling `<A>-x-d4e5f6` | **AccessDeniedException** | ValidationException |
| CreateInferenceComponent, foreign `gpubox-other-abc123` | **AccessDeniedException** | ValidationException |
| DeleteLogGroup, own | ResourceNotFoundException (authorized) | ResourceNotFoundException |
| DeleteLogGroup, sibling | **AccessDeniedException** | ResourceNotFoundException |
| DeleteLogGroup, foreign | **AccessDeniedException** | ResourceNotFoundException |

Both runs gave the same table. Under the design's wildcard text, the sibling's CreateInferenceComponent was authorized (`wildcard_sibling_ic: ValidationException`). That's the recorded hole, and it's why gpubox ships only the explicit variant.

**The lifecycle under the policy.** Every operator call ran under it and was allowed:
- CreateModel (with PassRole of the runtime role), CreateEndpointConfig, CreateEndpoint and CreateInferenceComponent, all with tags;
- the describes;
- RegisterScalableTarget with Tags, so its caller check passed under the policy (both runs), and again without Tags as `start` does;
- PutScalingPolicy (target tracking, scale-in on, then off);
- UpdateInferenceComponentRuntimeConfig (the wake);
- PutScheduledAction (six puts across the two runs);
- DescribeScalingActivities and DescribeScheduledActions;
- the deletes: both DeleteScheduledAction calls, DeregisterScalableTarget and DeleteInferenceComponent.

**Not covered here.** These ran as admin in teardown, or not at all:
- DeleteEndpoint, DeleteEndpointConfig and DeleteModel;
- deleting a real log group;
- S3 writes: the bundle went to `spike/<run>/` as admin, outside the policy's prefixes;
- alarm writes: `wake = "start"` makes no wake alarm;
- InvokeEndpoint, which ran as admin.

Task 10's `test_t2_p6_session_policy.py` is the place for them, on the 0.8 role.

**Wildcards.** No grant in the explicit policy needs a `*` to match across `/`. The log-group `*` matched `Endpoints`, a single path segment.

## (S5) No wake from zero: passed

**Setup.** The S5 setup was: no wake alarm, a scalable target with MaxCapacity 1, and target tracking at 5.0 on high-resolution concurrency with scale-in on. No traffic was sent after the first 200.

**Results.**
- **Idle to zero:** target tracking's low alarm scaled the IC to 0 copies after **883.1 s** (M0 (b): 883 s).
- **Right before the call:** MaxCapacity was 1, and `gpubox-<run>-wake-alarm` didn't exist.
- **The invoke** got **400**: "Inference Component has no capacity to process this request. ApplicationAutoScaling may be in-progress (if configured) or try to increase the capacity by invoking UpdateInferenceComponentRuntimeConfig".
- **Afterwards:** copies were 0 in every sample, every 30 s for 7 min (0 to 396 s). M0 (b)'s first 200 after an alarm wake came at 364 s.

So target tracking alone doesn't scale out from zero copies; the design marked that as inferred, and now it's verified.

## (S4) The warm window under traffic: passed

**Setup.**
1. Target tracking's scale-in was turned off before the wake.
2. The wake was an explicit `UpdateInferenceComponentRuntimeConfig` (as `start` does), and the first 200 came after **243.1 s** (PS1 (b): 233.5 s).
3. `gpubox-<run>-warm-until` (Min = Max = 0) was put 600 s out, and `-2` 1,200 s out.
4. One invoke went out every 30 s until copies reached 0.

**Results:**
- **The first action** ran at 23:32:01.9, about 32 s after its scheduled 23:31:29. That's later than PS9's 1 to 20 s, so Task 16 should give the window's deadlines at least a minute of slack (opinion). The activity's cause was "scheduled action name gpubox-p6-s458-e8dc5a-warm-until was triggered" ("Successfully set min capacity to 0 and max capacity to 0").
- **The scale-in** started 0.4 s later (cause "maximum capacity was set to 0", desired copy count 0).
- **Copies** were 0 at **650.7 s** after the put, despite the traffic: seen 19 s after that change, polling every 30 s. MaxCapacity read 0.
- **The instance** was released **760.0 s** after 0 copies (M0 (b): 761 s). Then an invoke got **400**.

Every pass criterion held: 0 copies by the window + 5 min, MaxCapacity 0, the window named in an activity, the release within 20 min, and the 400 afterwards.

## (S4 Updating) The first action during an IC update: not exercised as defined; the window held anyway

**Setup** (rerun, on a fresh 1-copy IC, scale-in off).
- **The window:** the untagged re-register (Min 0, Max 1), then the window put 120 s out (the second action at 720 s).
- **The update:** 90 s after the put, an admin `UpdateInferenceComponent` changed only `ModelDataDownloadTimeoutInSeconds`. That's a blue/green update, and its new copy can't fit beside the old one on the single ml.c6i.xlarge (`MaxInstanceCount` 1).

**Results:**
- **The IC's state:** it was `Updating` in every sample from 91 s to 201 s after the put, so it was Updating when the first action fired.
- **The first action** ran at 23:59:38.9, about 11 s late, and **succeeded** (min and max set to 0). Application Auto Scaling's copy change ("maximum capacity was set to 0") started 0.4 s later and was "fulfilled by sagemaker" 66 s later, during the update.
- **Copies** were 0 about **201 s after the put**. The JSON's `copies_zero_after_put_s` is 110.5 because, as in the brief's code, it counts from the update call 91 s after the put. The IC was InService again 139 s after that, and the second action wasn't needed.
- **The verdict.** The brief's `exercised` asks for the IC to be Updating **and** the first action to have `Failed`. The second part didn't happen, so the record reads `exercised: false`, `passed: null`. The info fields `updating_when_first_fired: true` and `first_action` (status `Successful`) record what did.
- **The premise.** Design 3.6 item 2 assumes a scheduled action fails on an Updating IC (the AAS doc's "not in a scalable state"). That didn't hold for this update: the action only sets the target's min and max, which always succeeds, and SageMaker took the copy change mid-update.
- **Still open.** An update SageMaker refuses to interrupt (one that is placing new copies, say) wasn't produced, so the second action and `stuck-past-window` stay as the mitigation.

**Also seen:**
- **Run actions stay listed, at least for a while.** A one-time action that had run was still in `DescribeScheduledActions` about 3.5 min later (the first action). How long it stays wasn't measured, so `stop` and `down` should still take "not found" as done (opinion).
- **Re-registers can't send Tags.** A `RegisterScalableTarget` that sends `Tags` is refused on an existing target (attempt 1). Today's `start` and `stop` re-register without Tags (`render.py:305-313`). Any new re-register (Task 16's window, `start` lifting the cap) must do the same.

## Changes from the Task 0 brief, each with its reason

1. **`test_session_policy_text.py`, the sibling loop.** As written, it checked `model/gpubox-<B>` and `endpoint-config/gpubox-<B>`, which A's hash8 wildcard does match. So the brief's own test failed against the brief's own policy. gpubox never gives a Model or a config that bare name, so each kind is now checked against the names gpubox gives it: B's endpoint and IC as `gpubox-<B>` and `gpubox-<B>-<hash8>`, B's Model and config as `gpubox-<B>-<hash8>`. The bare-name match is pinned as the known residual.
2. **The operator session refreshes itself** (same name and policy). AssumeRole from the admin's role session is role chaining, which AWS caps at 1 h, and the spike takes about 95 min. The brief's one-shot session would have expired before S4. The refresh was checked in a $0 preflight: a forced re-assume, with the policy still in force.
3. **The first 200 after InService is polled for**, up to 900 s. The app loads its model in a thread once the copy is up (424 "loading" until then). It came after 0.9 s and 0.8 s.
4. **Scale-in is turned off before the S4 wake**, not after its first 200. Target tracking could otherwise take the woken copy back while it starts (PS1 (e): a scale-in 431 s after a wake).
5. **The Updating case:**
   - it waits until S4's second action has run, so that action can't fire into the case's wake (the wait was 0 s here);
   - its re-register sends no Tags (attempt 1's failure);
   - it wakes only if the IC isn't at 1 copy (the rerun's fresh IC was).
6. **Before S8's deletes:**
   - the IC settles (139.4 s here);
   - the still-listed actions are recorded;
   - both actions are put again a day out, so every delete probe meets a real object.
7. **The probes first check, read-only, that nothing they name exists.** The control session holds the role's full rights.
8. **Teardown and evidence:**
   - teardown reaps again after a stuck IC settles (an IC can outlive DeleteEndpoint; not needed here);
   - the evidence is written even if teardown raises.
9. **Information-only fields:**
   - activity start and end times, `put_at`, `wake_alarm_present`, `updating_when_first_fired`, `first_action`, `before_deletes`, `reregister_untagged`, `waited_for_second_action_s`;
   - the phase timings;
   - in `s4s5s8.json`, `attempt1` with that run's error.

   No verdict reads them.
10. **Two runs, and the code in phases.** The test is split into phase functions shared by the full test (fixed as above) and the rerun. `s8.passed` in `s4s5s8.json` requires both runs' probes and registers, plus the rerun's deletes.

## Cost and cleanup

**Cost.** The plan's figure was about $0.33 (cap $0.40). The instance time, at $0.204/h, was at most:
- **Attempt 1:** 55.4 min, from the endpoint's create to the instance's release, at most $0.19.
- **The rerun:** 12.6 min, from create to teardown, at most $0.04.
- **Total:** at most **$0.23**.

The two $0 preflights (`_assume` and the probes under throwaway IDs) created nothing.

**Cleanup:**
- **Teardown:** each run tore down in `finally` and left `[]`.
- **The reaper:** `python -m tests.reaper.reap --run <id>` (read-only) found nothing for `p6-s458-e8dc5a`, `p6-s458-08ba5b` and the preflight's `p6-s458-61fdd6`. `--all-test` (read-only) found nothing.
- **A read-only sweep** found no endpoints, ICs, scalable targets or `gpubox-p6*` configs, models, alarms (target tracking's included), log groups or `spike/p6-s458*` keys.
- **The shared stack:** the `gpubox` stack was only read (UPDATE_COMPLETE, `0.7-draft`, last updated before these runs) and is kept.

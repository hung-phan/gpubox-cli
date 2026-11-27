# Quality audit of gpubox (2026-10-19, main at e3427e1, after the M1b merge)

Six auditors each covered one area. Three adversarial verifiers then tried to refute every finding. They confirmed 44 findings and refuted 7. The raw data is in `.scratch/archive/quality audit-2026-10-19.json`, which is git-ignored.

**What this repo does:** gpubox is a command-line tool. It lets a coding agent deploy ML models and the user's own code into the user's own AWS account, on SageMaker. It plans each change, waits for a human to approve it, applies it, and tears it down again. A small local web page, `gpubox ui`, does the approving and the calling. **Assumed load:** one person or one coding agent on a laptop, with a few deployments and one `gpubox ui`. The real-AWS test suite runs as several processes at once. File locks keep those processes apart.

## Should fix

1. **Plan picks an instance type the stack forbids** (`targets/sagemaker/target.py:1339`)
   - **What this is:** Plan picks the instance type from gpubox's built-in list.
   - **Problem:** The admin can narrow the stack's `AllowedInstanceTypes`, and IAM enforces it, but plan never reads it. With the stack narrowed to ml.c6i.xlarge and that quota short, plan silently picks ml.c7i.xlarge. The apply then stages the weights and fails with AccessDenied, and its fix ("deploy again") fails the same way.
   - **Fix:** In `plan_deploy`, drop candidates that are not in `aws.stack.parameters["AllowedInstanceTypes"]`, and refuse an explicit type outside it using the admin fix text.
   - **If we skip it:** Any narrowed stack fails late, after the weights are staged, with a fix that loops.

2. **`down` gives up on an updating component too early** (`targets/sagemaker/apply.py:56`, `teardown.py:94,630`)
   - **What this is:** Before deleting an endpoint, `down` waits for its inference component (one model's copies on the endpoint) to stop updating.
   - **Problem:** That wait is 2100 s. A GPU update in place can stay Updating for about 6300 s: two startup timeouts plus a surge launch. A user who Ctrl-Cs a GPU update and runs `down` gets `delete-timeout` while two instances keep billing.
   - **Fix:** Bound the wait the way `roll_wait_s` does (`render.launch_s` + `render.ic_deadline`), and update the test that pins 2100.
   - **If we skip it:** The user has to rerun `down` while the instances bill.

3. **A killed apply blocks the same plan forever** (`consent.py:307`)
   - **What this is:** An approved plan is marked `applying` while it runs.
   - **Problem:** The process can stop mid-apply (SIGKILL, out of memory, power loss). A rerun then produces the same plan hash and gets the old `applying` record back. Only a running `events --follow` clears that record. Without one, approve, the ui and refuse all say the plan is still applying, for ever.
   - **Fix:** In `_gated`, call `consent.end_dead_apply(deployment)` before taking the apply lock. One line.
   - **If we skip it:** The deployment can't be changed until someone deletes the record by hand.

4. **`gpubox plan` during an apply makes a good apply look interrupted** (`cli.py:1043-1056`)
   - **What this is:** `gpubox plan` is meant to be read-only.
   - **Problem:** It writes a `plan started deploy` event while a stop, start, idle or down is applying. The follower then waits for the wrong command, hangs, and later records `stop failed interrupted` for a stop that worked.
   - **Fix:** Give `_plan` an emitter with no path, so it writes no events (its help already says "No writes"). Add one `unfinished()` test with that event order.
   - **If we skip it:** An agent that plans while waiting on an apply sees false failures.

5. **A container error that mentions "Could not find" reads as "not deployed"** (`invoke/sagemaker.py:421-427`)
   - **What this is:** gpubox turns SageMaker's errors into clear causes and fixes.
   - **Problem:** It checks for the text "Could not find" before it looks at the error code. An app that fails with "OSError: Could not find model.safetensors" is reported as not-deployed ("run gpubox deploy"), and the real load error is hidden.
   - **Fix:** Apply that text rule only when the code isn't `ModelError`, and add one test.
   - **If we skip it:** Load failures send the agent to redeploy instead of fixing its app.

6. **The cleanup tool's `--prefix` can delete shared data, or the whole bucket** (`tests/reaper/reap.py:902,454-460`)
   - **What this is:** The reaper deletes test resources, and `--prefix` points it at S3 keys.
   - **Problem:** Only the test harness filters out shared prefixes. The command line takes any prefix, with no lock. `--prefix weights/...` deletes weights that parallel test runs hold leases on, and `--prefix ""` empties the bucket. `docs/verification.md:167` tells people to pass `--prefix` by hand.
   - **Fix:** Move the harness's `reapable` rule into `parse()`, refusing an empty prefix or one that overlaps `weights/`, `bundles/` or `leases/`. Fix the docs line.
   - **If we skip it:** One mistyped cleanup command breaks every running test, or wipes the stack's bucket.

7. **A failed redeploy can orphan the old model files** (`targets/sagemaker/apply.py:170-197`)
   - **What this is:** A new deploy moves the old ledger (the record of what gpubox created) aside, once nothing in it is live.
   - **Problem:** Only the redeploy's release step carries the old ledger's S3 model files into the new ledger. The redeploy can also fail before it serves. The next `down` then reads only the new ledger, and the old copy of the weights stays in S3 for ever.
   - **Fix:** When the ledger is rotated in the same account and region, copy the old generation's `blob` lines into the new ledger. `down`'s holder rule still keeps any file still in use. Add one test.
   - **If we skip it:** Several GB of S3 per orphan, billed monthly, and the receipt says it was torn down.

8. **Old pending plans pile up and are read twice a second** (`consent.py:255-263,577-606`)
   - **What this is:** Each plan waiting for approval is a file holding the whole plan, which can be up to 8 MiB.
   - **Problem:** Superseded and expired files are never deleted. An agent that replans often leaves hundreds, and every `events --follow` poll (2 per second), every gated command and every ui list parses all of them.
   - **Fix:** In `expire_due`, which already holds the lock, delete a superseded or expired record once its expiry has passed. About 3 lines.
   - **If we skip it:** Disk use and CPU per poll keep growing.

9. **A failed `init` leaves a gpubox.toml no command accepts** (`cli.py:662-676,741-743`)
   - **What this is:** `init` writes gpubox.toml, then adds the deployment to the index.
   - **Problem:** The index write can fail (full disk, a sandbox that can't write `~/.gpubox`, Ctrl-C). Then plan says "run init", init says "use -d <id>", and `-d` says unknown deployment.
   - **Fix:** If `put_deployment` fails, delete the new gpubox.toml and raise again.
   - **If we skip it:** The user is stuck in a loop of fixes until they delete the file by hand.

10. **A requirements file with only platform-specific lines fails as a "gpubox bug"** (`ship/vendor.py:306-313`)
    - **What this is:** gpubox resolves the app's requirements into a lock it can check.
    - **Problem:** A file whose only line is `pywin32==306; sys_platform == "win32"` resolves to nothing on Linux. The empty lock is then refused with "uv wrote a lock line gpubox can't check; report it".
    - **Fix:** Return no packages for an empty lock (`if not lock_text.strip(): return (), ()`), and add one test.
    - **If we skip it:** Cross-platform requirements files can't be deployed.

11. **A long label on the zero-shot image routes gives a 500** (`serve_runtime/stub_pipeline.py:209-230`)
    - **What this is:** The zero-shot image classification and object detection routes take candidate labels from the caller.
    - **Problem:** The library doesn't cut them: CLIP reads at most 77 tokens and OWL-ViT 16. A 15-word label crashes the model, and the caller gets 500 "predict-failed" instead of a 400.
    - **Fix:** For those two tasks, count each label's tokens against the model's length and answer 400 `input-too-long` past it. Add one test.
    - **If we skip it:** Callers get a server error for their own input.

12. **Stereo text-to-audio models fail every call** (`serve_runtime/stub_speech.py:154-167`)
    - **What this is:** The text-to-speech route writes the model's audio to a WAV file.
    - **Problem:** Stereo audio comes back as (channels, samples), but the WAV writer expects (samples, channels). Every call to facebook/musicgen-stereo-small answers 500.
    - **Fix:** Transpose a 2-D array before writing it. One line.
    - **If we skip it:** Every stereo model is unusable.

## Nice to have

13. **The skill gives the agent two wrong facts** (`skills/gpubox-deploy/SKILL.md:167,511,357`)
    - **What this is:** The skill is the agent's manual.
    - **Problem:** It says gpubox.toml has `warm`, but every v3 file uses `warm_window`, and config refuses `warm`. It also lists 3 of the 7 secret shapes the bundle scan stops on. Line 357 says "gpubox invoke" twice.
    - **Fix:** Say `warm_window` (`warm` only in v1/v2 files), list all the shapes, and remove the repeated words.
    - **If we skip it:** The agent hits a config error, and trusts a secret scan it doesn't understand.

14. **Two `gpubox ui` on one machine log each other out** (`ui/server.py:59,700-701`)
    - **What this is:** The ui keeps a login cookie and an anti-forgery cookie.
    - **Problem:** The cookie names are fixed, and browsers don't separate cookies by port. When port 8000 is busy and the user starts a second ui on another port (`--port 0`, which the CLI suggests), each one logs the other out.
    - **Fix:** Put the port in the cookie names, and read the new name in the two pages.
    - **If we skip it:** The user can only have one ui at a time.

15. **Refusing a plan freezes the ui while another command holds a lock** (`ui/server.py:905-909`)
    - **What this is:** The ui's refuse button.
    - **Problem:** It waits on a file lock inside the server's only event loop. While `gpubox approve` holds that lock, every page and stream in the ui pauses.
    - **Fix:** Run `consent.refuse` in the thread pool, as approve already does.
    - **If we skip it:** The ui stalls for a moment now and then.

16. **One deeply nested pending file breaks approve, the ui list and follow** (`consent.py:149,248,350`)
    - **What this is:** gpubox reads pending-plan files, which the agent can write.
    - **Problem:** A file nested 200,000 levels deep raises RecursionError, which the reader doesn't catch. approve, the ui list, every gated command and `events --follow` then exit with an internal error, where the design says a damaged file is skipped.
    - **Fix:** Catch RecursionError in `_load` and raise it as ValueError, as `invoke.restore` already does. Add one test.
    - **If we skip it:** One bad file stops every approval for that user.

17. **`1e400` or NaN in `generate_parameters` gives a 500** (`serve_runtime/stubs.py:296-305`)
    - **What this is:** Whole-number generation settings are checked before use.
    - **Problem:** JSON's `1e400` reads as infinity, and turning it into an integer crashes, so summarization answers 500 instead of 400.
    - **Fix:** Add `math.isfinite(value)` to the check in `bounded`. One line, and it fixes every caller.
    - **If we skip it:** A caller's bad number looks like a server failure.

18. **fill-mask with empty `targets` gives a 500** (`serve_runtime/stub_pipeline.py:209-235`)
    - **What this is:** fill-mask can be limited to target words.
    - **Problem:** `"targets": []` or `[""]` makes the library raise, so the caller gets 500 where the runtime's rule says a bad input is a 400.
    - **Fix:** Check the targets first, and answer 400 `invalid-request` naming `/parameters/targets`.
    - **If we skip it:** Wrong status code only.

19. **The cleanup check misses test CloudFormation stacks** (`tests/reaper/reap.py:268-280`)
    - **What this is:** The verify sweep finds leftovers by their test tag.
    - **Problem:** It ignores CloudFormation stacks. After someone kills the benchmark spike, the sweep deletes its stack's two roles directly. It then reports "no test-* resources left" while the stack is still there.
    - **Fix:** Map `stack/gpubox-test-*` ARNs to the kind `stack`. Delete and gone-checks already handle stacks.
    - **If we skip it:** A broken empty stack is left behind (no cost).

20. **Dead and duplicated code in 19 places** (many files, and the full list is in the JSON)
    - **What this is:** Leftovers from M1a and M1b.
    - **Problem:** The biggest:
      - `ids.eks_names` and `ids.k8s_labels`, which nothing calls (25 lines).
      - `HubMeta.weights_bytes`, a second size rule nobody reads (25).
      - `invoke()`, a copy of `invoke_with()` that misses the no-capacity recount (15).
      - `T2.reap`'s `prefixes` argument, which is always dropped (15).
      - `stubs.jsonable`, which repeats `_encode` (12).
      - the reaper's copies of `testenv.get` (12).

      Each copy can drift from the one that is used.
    - **Fix:** Delete each one, or call the one kept, as listed per item.
    - **If we skip it:** About 180 lines to read and keep in step for nothing.

Left out: 6 smaller findings:
- a resumed or empty `down` showing another run's receipt detail.
- quota usage counting a Deleting endpoint.
- the scalable target being described three times per render.
- the deps cache never pruned.
- every test worker walking `~/.gpubox`.

**Verdict:** healthy for the assumed load. Nothing is a must-fix. Fix 1-6 first, because they can bill, delete shared data, or wedge a deployment.

**Lean:** -179 lines possible, -0 dependencies.

**Not checked:**
- **Not read in full:** `ui/static/*.html` (grepped for DOM sinks only), `skills/gpubox-deploy/references/*.md`, `scripts/probe_engines.py` and `bump_schemas.py`. Also parts of `contracts/select.py` and `sizing.py`, parts of `cli.py` (init helpers, the print, logs and ui commands), and `consent.py`'s display code.
- **Not run:** nothing ran against AWS. Each finding was verified by reading the code, plus one offline reproduction where noted.

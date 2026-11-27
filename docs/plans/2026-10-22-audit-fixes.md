# Audit fixes: the 16 findings of the 2026-10-22 quality audit

**Goal.** Fix every confirmed finding in `docs/research/2026-10-22-quality audit.md` on one branch, `audit-fixes`. Finding numbers below are the report's. The report holds each finding's case, proposed fix and verifier note: read the finding before its task.

**Spec.** The behaviour each fix restores is in the specs the code already follows. `docs/specs/2026-10-11-gpubox-design.md` says receipts are an upper bound, status gives a fix that works, and one deployment has one target. `docs/specs/2026-10-11-gpubox-interfaces.md` holds the error codes, fix texts and files. Where a fix needs a new error code or fix text, reuse an existing code if one fits.

**Constraints.**
- Real tests only: no `unittest.mock`, moto, Stubber or monkeypatched AWS. Unit tests on pure functions and on real ledger/state files in a tmp HOME are fine (the repo's existing unit tests show the patterns).
- No AWS, Hugging Face or docker calls while implementing. A T2 runs only at the end if the main session decides one is needed.
- `make lint` and `make test` pass before each task is handed back. Every file stays at 95% line and function coverage or more.
- No account IDs, ARNs, profiles or tokens in git.
- Make the smallest complete change. Prefer deleting code. Reuse the helpers each finding names.
- Only the main session commits. Implementers leave their changes uncommitted.

---

## Task 1: a receipt prices each endpoint window at its own type's rate (finding 1, must)

Files: `src/gpubox/targets/sagemaker/apply.py` (`record_plan`), the receipt module `receipt.compute` lives in, `src/gpubox/targets/sagemaker/teardown.py:746`, `src/gpubox/ui/server.py:746`, their unit tests.
- Record the plan's `price_per_hour` on a deploy's header and plan records.
- Price each billing window at the rate of the newest deploy record before the window opened. For ledgers written before this change, use the passed rate. The result must stay a true upper bound (`usd_upper_bound`).
- The dashboard's cost so far (server.py) uses the same computation.
- **Tests.** A pure receipt test with one ledger and two windows: 10 h on a $1.1267/h type, then 1 h on a $0.204/h type. The result is 10 x 1.1267 + 1 x 0.204. A ledger from before this change (no recorded price) prices as today.
- **Acceptance.** `make lint` and `make test` pass. The case in finding 1 gives at least $11.47.

## Task 2: `train` gets the target-changed check (finding 2)

Files: `src/gpubox/targets/__init__.py:125` (`make_plan`), its tests.
- Run the `made != cfg.target` refusal for `deploy` and `train`. Keep `deploy_choices` for deploy only.
- This also stops `plan_train` from rendering releases over a serving deployment's ledger (the verifier's note on finding 2).
- **Test.** `train` on a deployment indexed as `sagemaker` is refused with `target-changed`, and writes nothing.

## Task 3: training and benchmark small fixes (findings 3, 7, 8, 9, 10)

Files: `src/gpubox/ship/dataset.py`, `src/gpubox/targets/sagemaker/train.py:316`, `src/gpubox/cli.py:806` and `:2768`, their tests.
- **3.** `is_text` checks UTF-8 in 1 MiB slices with `codecs.getincrementaldecoder("utf-8")()` and `final=True`. Same result. Test: valid text with a character above U+FFFF, and an invalid byte at a slice boundary.
- **7.** `upload` PUTs through `model_dir.run_copies`. The manifest still goes last, after every file PUT finishes. Its first error maps to `ship_error` as before.
- **8.** The run-exists fix text names only what changes the job. That is train/, the files in data/, the `[train]` keys that go into the CreateTrainingJob body, or `gpubox down --purge`. Read the body builder for the exact list of keys.
- **9.** `gpubox recommend` on a training run (`cfg.target` is the training target) refuses with `not-for-training` and the training verbs, before the generic check, without importing botocore.
- **10.** Delete `TRAIN_DEFAULT_TYPE`. Use `allowlist.DEFAULT_TRAINING` in `_train_init` and the `--instance-type` help.

## Task 4: Bedrock fixes (findings 4, 5, 11, 12)

Files: `src/gpubox/targets/bedrock/target.py`, `src/gpubox/cli.py:740` and `_existing_app`, `src/gpubox/plan.py:379`, their tests.
- **4.** status's no-profile branch, when the state is failed, says to deploy again (nothing is left to take down). Keep the down text only where a profile record exists. Update `test_a_failed_bedrock_status_says_what_to_do`.
- **5.** One helper names a Bedrock app folder from the whole model ID (`model_id.replace(":", "-")`). A Bedrock ID is only `[a-z0-9._:-]`. Both `_init_bedrock` and `_existing_app` use that helper. `ids.slugify` stays for the app name and the deployment ID. Test: the two Sonnet IDs in finding 5 get different folders.
- **11.** The down receipt sums tokens over every distinct profile ARN in the ledger (one pair of MetricDataQueries per ARN). Unit test with two ARNs on the pure query builder and summer.
- **12.** Delete the dead `bedrock-route` kind and its text. Keep the test's `warm_s` check.

## Task 5: dashboard and package fixes (findings 6, 14, 16)

Files: `frontend/src/Home.tsx`, `frontend/src/lib.ts:83`, `tests/unit/test_package.py:26`, the frontend tests, then `make test-frontend` rebuilds the committed bundle under `src/gpubox/ui/static/app/`.
- **6.** A live read remembers the row's index state at the time of the read. It is dropped only when the index moves away from that state. Test: a live `updating` read stays while the polled row still says `serving`.
- **14.** The Overview shows every waiting plan (join the commands as `stateText` does) and loses the wrong comment.
- **16.** The wheel test also asserts `gpubox/ui/static/app/index.html` and each file of the source tree's `assets/`.
- **Acceptance.** Frontend coverage stays at its gate. The rebuilt bundle matches the sources (`make test-frontend`).

## Task 6: `deploy --from-run` keeps comments, and the replace order is tested (findings 13, 15)

Files: `src/gpubox/cli.py:1566`, `src/gpubox/targets/sagemaker/render.py` or `apply.py` tests.
- **13.** With no `from_run` key yet, insert the line `from_run = "<id>"` above the first table of the existing text. Keep the `load_app_bytes` check before `replace_file`. Rewrite only to replace an existing `from_run`. Test: a commented gpubox.toml keeps its comments.
- **15.** Add a unit test on the replace plan's requests, or on the apply's step order, whichever is pure. It checks that the new endpoint config is created before the old endpoint is deleted.

---

## Left out
- T2 runs while implementing. At the end the main session runs `tests.t2_select` and decides.
- The 5 refuted findings (listed in the report).

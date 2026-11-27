# M2b: gated and private Hugging Face repos, staged with the person's own login (plan, 2026-10-20)

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax. Every
> implementer brief says: **make the smallest complete change.**

**Goal:** `gpubox init`, `plan`, `deploy`, `recommend` and `train` work on a gated or private Hugging Face repo when
the person's own Hugging Face login on their machine can read it. Without access, each one stops with a fix that sends
the person to the repo's page in their browser and then to `hf auth login`. The plan and the consent card say
"gated (auto or manual), licence <name>". gpubox never stores, passes or logs a token.

**Architecture:**
- gpubox passes no token to huggingface_hub, so the library already sends the person's login on every call
  (`HF_TOKEN`, then the `hf auth login` file). M2b keeps that and adds one check.
- `detect.hub.fetch` is the one Hub read behind init, train init, plan, recommend and both renders of the approving
  process. For a gated repo it now also calls `HfApi.auth_check(repo)`, inside its retry loop. A refusal is
  `gated-repo`, and a private repo the login can't read is `model-not-found`, each with a login fix.
- With access, detect reads the repo's files as for any public repo. So the task, the engine, the sizing and the
  staging all run unchanged: the weights are staged from the person's machine by the same `hf_hub_download` calls.
- The refusals that M1 added (in `make_plan`, `recommend`, the three init paths and `init_choice`) go.
- The plan records `hub_access` (`{gated, private, licence}`) for a gated or private repo, and hashes it.
  `gpubox plan`, `gpubox approve` and the consent page show it in one `access:` line.
- No new AWS call, request, resource, role or stack change. No new dependency.

**Tasks and size:** 6 tasks.
- **Offline and T1 (the real Hub, free):** Tasks 1-5. Each merges on `make lint`, `make test` and the Hub suite, plus
  review.
- **End of branch, main session, $0:** Task 6. It runs the token tests and the coverage check. **M2b needs no T2**
  (W8).

**Line budget:**
- Product code: at most 90 lines added net, docstrings included. The refusals it deletes come off that.
- Tests: at most 450 lines. Skill and docs: at most 80 lines.

**Tech stack:** Python 3.12 (floor 3.10), huggingface_hub 2.2 (`HfApi.model_info`, `HfApi.auth_check`,
`hf_hub_download`), Typer, pytest with xdist, python-dotenv, uv.

**Spec / inputs (read before a task that touches them, big files by line range):**
- `docs/research/2026-10-20-m2-next-slice.md`: the scoping doc, its section 4 (Q1-Q10).
- `docs/product-decisions.md`, "M2b": the human's three decisions (below).
- The code:
  - `src/gpubox/detect/hub.py` (`fetch`, `HubMeta`, `hub_failure`), `detect/__init__.py` (`detect`),
    `detect/configs.py` (`_download`), `detect/rules.py` (`check`'s docstring).
  - `src/gpubox/targets/__init__.py` (`make_plan`).
  - `src/gpubox/cli.py`: `init_choice` (:450), `_init` (:563), `_init_image` (:748), `_train_init` (:802),
    `_plan_lines` (:1239), `recommend_cmd` (:2720, its gated refusal at :2758).
  - `src/gpubox/plan.py` (`HASHED`, `build_plan`, `consent_view`, `card`).
  - `src/gpubox/ship/weights.py` (`fetch_each`, `download_error`, `ship_error`).
  - `src/gpubox/events.py` (`PLAN_DOC_SCHEMA`).
  - `src/gpubox/targets/sagemaker/train.py:228` (make_plan's detection for a train plan).
- The tests: `tests/integration/hub/` (marked `network`), `tests/testenv.py`, `tests/conftest.py` (`offline_tier`,
  `gpubox_home`), `tests/stand_in.py` (`RecordsTarget`, `LocalCloud`), `tests/integration/local/records_child.py`,
  `tests/integration/local/test_approve.py` (`_approve_on_pty`, `YES`).
- `docs/working-rules.md` and `docs/verification.md`. Their testing and safety rules are mandatory.

## The human's decisions (2026-10-20, `docs/product-decisions.md` "M2b")

- **D1. Who stages:** the person's own machine, with their own Hugging Face login (`HF_TOKEN` or `hf auth login`), as
  ungated repos are staged today. gpubox never stores, passes or logs a token. It uses no Secrets Manager, no flag,
  no config key and no env pass-through to AWS. It writes nothing into the ledger, events, plan, bundle or
  endpoints.
- **D2. Licences:** the plan and the consent card show "gated (auto or manual), licence <name>". Nothing is refused
  because of its licence. Every plan re-checks the planner's own access (`HfApi.auth_check`), even when the weights are
  already staged in the account's bucket.
- **D3. Tests** use the human's HF account: they accept pyannote/segmentation-3.0's terms (automatic approval), create
  one tiny private repo, and put a read token in the git-ignored `.env`. The repo's name and the HF username are
  personal data, so they live in `.env` only.

## Rulings

**From the scoping doc (Q2, Q5, Q7, Q8, Q9, Q10): adopted, with what the code corrects.**
- **Q2, no token in gpubox:** adopted. gpubox calls `model_info`, `auth_check` and `hf_hub_download` with no token
  argument. The guards that already stop a token reaching AWS stay as they are:
  - `[env]` refuses a key that names a token, and any value shaped like one (`config.py`, `render.SECRET_ENV` and
    `SECRET_VALUE`).
  - The render lint refuses `HF_TOKEN` in a container's environment (`engine_env.FORBIDDEN_ENV`).
  - The bundle's secret scan refuses `hf_...` in `app/`.
  - `errors.redact` blanks `hf_...` in every cause and fix.
  - Correction: the library's order is `HF_OIDC_RESOURCE` (CI only), then `HF_TOKEN`, then the token file
    (`utils/_auth.get_token`), not "the locally saved token" alone.
- **Q5, the fix:** adopted, with the wait named per repo (auto or manual). Correction: with the check in `fetch`,
  `init` refuses too, not only `plan` (W2).
- **Q7, private repos:** adopted. The code confirms that a private repo already reads when the person is logged in
  (`fetch` never checks `private`). M2b records `private` and words the not-found fix.
- **Q8, train on a gated base:** adopted. `make_plan` is shared, and the train plan stages the base through the same
  `stage_weights` (`train.py:394`). The only extra lines are `train init`'s gated warning, which goes (W2), and the
  comment at `train.py:228`.
- **Q9, pipelines that span several repos:** adopted (out of M2b, a known limit). Correction: endpoints have no
  egress only by default (`network = "open"` gives egress). But they never get a token. So a second gated repo
  can't load at run time either way.
- **Q10, large repos:** adopted (no change). Correction: its premise, "plan already prints the size", is wrong. The
  card shows sizes only for a `model_files` selection (`plan.weights_lines`). The default selection's line is a file
  count, and `plan --json` holds no requests. See W12.
- Also missed by the scoping doc: `gpubox recommend` has its own gated refusal (`cli.py:2758`). It goes too.

**The worker's rulings.** Format: **Ruling**. Why. Cost if wrong.
- **W1. The access check lives in `hub.fetch`, inside its retry loop:** `model_info`, then `HfApi.auth_check(repo)`
  when `info.gated` is set.
  - Why: `detect` is `fetch`'s only caller, so every Hub read gets the check. The readers are init, train init,
    plan, deploy, recommend, the approval's card render (`targets.rerender`) and the apply's pre-write render
    (`SageMakerTarget._approved`). Transport errors and 5xx retry as `model_info`'s do.
  - Cost if wrong: one more GET per gated read.
- **W2. No access refuses at init too** (`init`, `init --image --model`, `train init`), with nothing written. Today's
  warnings go.
  - Why: init reads `config.json` and the tokenizer to choose the task and the engine. Without them, today's init of a
    gated chat model writes `task = "completion"` (the old `test_init_of_a_gated_repo_warns_in_plain_text`), and with
    M2b plan would deploy that. The change deletes code (three warnings, `init_choice`'s gated branch).
  - Cost if wrong: an agent waiting days for a manual approval can't scaffold the app first. It runs init again once
    access comes.
- **W3. "Every plan re-checks" means every plan that reads the Hub:** deploy and train (with both renders of the
  approving process) and recommend. `start`, `stop`, `idle`, `down` and the benchmark approval's render plan what is
  deployed, and they read no Hub (`targets.FROM_DEPLOYED`). So they don't check. `recommend --benchmark` checks when
  it is filed, through recommend's own detect (R2).
  - Why: a Hub call in `down` would block deleting billed resources when the Hub or the login fails. A start resumes a
    deployment this machine already deployed with access.
  - Cost if wrong: a person whose access was revoked can still `start` a stopped deployment they made. A check in
    start is one condition in `make_plan`.
- **W4. `HubMeta` keeps `gated: bool` and gains `approval` (`"auto"`, `"manual"` or `""`), `private` and `licence`,
  all with defaults.**
  - Why: pyrefly checks the tests too, and about 20 tests build `HubMeta(..., gated=False)`. The init document's
    `gated` stays a boolean (`events.py`'s init schema).
  - Cost if wrong: none.
- **W5. The plan's `hub_access` is present only for a gated or private repo, and it is hashed.** A public, ungated
  repo's plan and hash don't change.
  - Why: the plan hash covers what the card shows (`plan.py`'s module docstring). Every existing plan, golden test and
    T2 expectation stays as it is.
  - Cost if wrong: an ungated model's licence isn't shown (non-commercial ungated models exist). Showing it for every
    model is one condition, and it changes every plan's hash once.
- **W6. The licence is the model card's `license`, or its `license_name` when that is `other`. A list is joined with
  ", ". The card says "not stated" when there is none.** Only the card reads it.
  - Why: that is where the Hub keeps a custom licence's name (a non-commercial one, for example).
  - Cost if wrong: one more field to read.
- **W7. A Hub refusal while staging is ship `gated-repo` (a GatedRepoError) or ship `model-not-found` (any other
  RepositoryNotFoundError), whose fix says to plan again.** Today it is `hub-download` with "retry; the Hub may be
  rate limiting".
  - Why: a login can lapse between the approval's render and a long stage, and a retry won't change it. The next plan's
    check names the exact fix.
  - Cost if wrong: none.
- **W8. No T2, and no real-AWS staging step.**
  - Why: AWS behaviour doesn't change. There is no new AWS call, request, resource, IAM action or stack change. The
    plan of a public, ungated repo is byte for byte as before (W5).
  - Staging is the same code for every repo. `fetch_each` downloads a file with the login and checks its oid, and
    `stage` uploads a local file. Task 3's T1 proves the gated download and oid check. The upload and the manifest are
    proven by the existing T2s (`test_t2_ship_paths.py` and every deploy T2).
  - No tiny gated model serves on gpubox's default images. pyannote/segmentation-3.0 is a `custom` task, because its
    Hub tag `voice-activity-detection` has no gpubox contract. It also needs the person's own code and the pyannote
    library. So a serving T2 would test someone's app, not M2b.
  - `make t2-related BASE=main` would select most T2s, because `hub.fetch` and `plan.build_plan` run in every deploy
    T2. That is the selector being fail safe on line contexts, not a sign that AWS behaviour changed.
  - The per-file 95% gate is checked in full at the next `make coverage`. Task 6 checks that every line M2b adds runs
    in a unit, local or Hub test.
  - Cost if wrong: a gated-only failure in the upload. That can't happen, since the upload sees only a local path.
- **W9. The test identity lives in `.env` only:** `GPUBOX_TEST_HF_TOKEN` (the human's read token) and
  `GPUBOX_TEST_HF_PRIVATE_REPO` (`<user>/<name>`). The tests read them through `tests/testenv.py` (`tests/conftest.py`
  loads `.env` with python-dotenv).
  - Every Hub read that depends on a login runs in a child process. The child gets exactly the login the test gives
    it: the token as `HF_TOKEN`, or none. It also gets an `HF_HOME` of its own
    (`tests/integration/hub/login.py` `hub_env`). So neither the shell's `HF_TOKEN`, nor this machine's
    `hf auth login` file, nor a shared Hub cache changes an answer.
  - The offline suites never see the token: `offline_tier` drops every `GPUBOX_*` variable it doesn't keep.
  - `tests/unit/test_no_account_info.py` already reads every `GPUBOX_TEST_*` value, and its first 6 characters. So
    neither the token nor the private repo's ID can reach a tracked file. The ID's first 6 characters are the
    username's.
  - Why: deterministic answers, and no personal data in git.
  - Cost if wrong: none.
- **W10. One fix covers no login, an expired login and no access.**
  - Measured on 2026-10-20 with curl: the Hub answers a gated repo's auth-check with an unknown token exactly as
    with none (401, `X-Error-Code: GatedRepo`). It answers a public repo's metadata with 200 either way.
  - The fix names `hf auth login`, and `uvx --from huggingface_hub hf auth login` for a person without the `hf` command
    (`uv tool install` of gpubox doesn't put it on the PATH). The login file reaches every gpubox process, `gpubox
    approve` and `gpubox ui` included. `HF_TOKEN` would have to be set in each of their shells too, so the fix doesn't
    name it, and the skill explains it.
  - Cost if wrong: the agent relays a longer fix.
- **W11. No ui code changes.** The consent page draws `plan.card`'s sections as they come
  (`ui/static/consent.html:209`, `ui/server.py:766`), so the new row reaches it.
- **W12. Q10's gap (no staged size on the card for the default selection) stays out of M2b.** It is recorded in
  product-decisions as a follow-up.
  - Why: M2b doesn't change who stages an ungated repo, and the gap predates it.
  - Cost if wrong: a person staging a large gated repo from a laptop learns its size from the Hub page.

## Scope

**Cut (named):**
- The Processing-job stager with Secrets Manager (scoping row 2).
- Pipelines whose code loads a second repo at run time (Q9).
- A `gpubox doctor` check of the Hugging Face login.
- The licence of public, ungated repos (W5), and the staged size on the card (W12).
- Requesting access or accepting terms for the person: the Hub allows that only in a browser.
- EKS: its gated rule is M4's. The target isn't built, so it is unreachable today (design :151, :154).
- A T1 of its own for `init --image --model` (the same `detect` call as `init`).

## Before the token tests run (the human, once, D3)

The tests that need these skip until they are set. Every task still merges on its other tests, and Task 6 runs them.
1. Open https://huggingface.co/pyannote/segmentation-3.0 while logged in, and accept its terms. Approval is automatic.
   (This shares your username and email with the repo's authors.)
2. Make a private model repo of your own, `<you>/<name>`, holding a copy of six small files of
   `hf-internal-testing/tiny-random-bert` at `f171d7baecaf37b5da5a3616d8833b9969753535` (about 0.5 MB):
   `config.json`, `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` and
   `vocab.txt`.
   - On the website: New model, Private, then Files, Add file, Upload files.
   - Or from a shell, with a login of yours that can write:

```bash
hf download hf-internal-testing/tiny-random-bert config.json model.safetensors special_tokens_map.json \
  tokenizer.json tokenizer_config.json vocab.txt --revision f171d7baecaf37b5da5a3616d8833b9969753535 \
  --local-dir .scratch/hf-private
hf repos create <you>/<name> --private
hf upload <you>/<name> .scratch/hf-private .
rm -rf .scratch/hf-private
```

3. Make a read token (Settings, Access Tokens). Either use a classic Read token. Or use a fine-grained one with
   "Read access to contents of all public gated repos you can access" and read access to the private repo.
4. In the git-ignored `.env` of the main checkout: `GPUBOX_TEST_HF_TOKEN=<the token>` and
   `GPUBOX_TEST_HF_PRIVATE_REPO=<you>/<name>`. gpubox itself never reads either variable.

## Global Constraints

- **Smallest complete change** (human, 2026-10-18):
  - Make the smallest complete change.
  - Grep first, and reuse the helpers each task names.
  - Add no option, abstraction or config a task doesn't name.
  - End each task with one line naming what it skipped.
- **No token, ever (D1):**
  - gpubox passes no token argument, reads no token variable, and prints, logs and saves none.
  - In tests, never make the token an operand of an `assert`, since pytest prints both sides of a failed one. Collect
    the places it was found and assert that list is empty. Failure messages pass outputs through
    `gpubox.errors.redact`.
  - Never run the token tests with `--showlocals` (`-l`): a failure would print the token.
  - Never print, `cat` or grep `.env`.
- **No model-specific code** (human, 2026-10-13/15): pyannote, Llama and tiny-random-bert appear only under `tests/`
  and `docs/`. Nothing under `src/gpubox/`, `skills/` or `README.md` names a model, a model family or a licence of one
  (`tests/unit/test_no_model_specific_code.py`).
- **No account info or personal data in git:** the token, the private repo's ID and the HF username live in `.env`
  only. Docs and plans write `<you>/<name>`. `tests/unit/test_no_account_info.py` must pass.
- **Real tests, no mocks** (2026-10-11): no `unittest.mock`, Stubber or moto.
  - A Hub error built in a unit test with an `httpx2.Response` is a value, not a stub (as `tests/unit/test_ship_errors.py`
    builds `HfHubHTTPError` today).
  - The Hub tests call the real Hugging Face Hub.
  - For AWS, the local tests use the repo's own stand-in target (`tests/stand_in.py` `RecordsTarget`), which calls no
    AWS.
- **No AWS:** M2b has no `aws` test. An implementer sets no `GPUBOX_T2` or `GPUBOX_SPIKE` and runs no reaper.
  `make test-network` is free (the Hub only). Implementers may run it.
- **Gate per task:**
  - `make lint`
  - `make test`
  - the task's Hub tests, then `make test-network 2>&1 | tail -5`.
  - No `make covgate` per task: there is no fresh aws data (W8). Task 6 checks coverage.
- **Coverage:** every line M2b adds runs in a unit, local or Hub test. No `# pragma: no cover`.
- **Commits:** only the main session commits. Implementers don't commit, branch or make worktrees, and they edit only
  their task's files.
- **Reading and scratch:**
  - Filter output with `rg`, `tail` or `head`, and read big files in slices (`sed -n`, `rg -n`).
  - Scratch goes in `<repo>/.scratch/<agent-name>/`, never `/tmp`, and is deleted when done.
- **Errors:** `GpuboxError(class, code, cause, fix)`. Exits follow the interfaces doc: preflight 10, ship 17.
- **Lint:** test imports go at the top of the file (ruff E402). Narrow an Optional before you use it, since pyrefly
  checks the tests too. Run `uv run --group dev ruff format` on what you touch.
- **Branch:** from `main` after M2a's merge (f4768f4). M2b touches no Bedrock code: `targets/bedrock/` and
  `invoke/bedrock.py` stay as they are, and so does `make_plan`'s `cfg.target != BEDROCK` condition.

## Review Focus

Each line is an input the spec implies and no happy-path test meets. The named test pins it in its task.
1. **A gated repo the login can't read, at every entry** (init, train init, plan, recommend). Each stops with
   `gated-repo` and the browser-then-login fix, and init writes nothing. Task 1:
   `test_init_and_train_init_without_access_refuse_and_write_nothing`,
   `test_with_the_login_every_entry_reads_a_gated_repo_and_without_it_each_refuses`.
2. **The person's approving terminal has no login.** `gpubox approve` re-renders, refuses `gated-repo`, and nothing is
   applied. Task 4: `test_an_approval_without_the_login_refuses_before_any_write`.
3. **Access lost after the approval, while staging.** It is ship `gated-repo` with "plan again", never `hub-download`'s
   "retry". Task 3: `test_a_login_the_hub_refuses_while_staging_is_named_and_says_plan_again`,
   `test_staging_without_the_login_is_a_named_refusal_not_a_retry`.
4. **A private repo without the login.** It is `model-not-found` with the login fix, never `hub-unavailable` or a
   traceback. Task 1: `test_a_private_repo_reads_with_the_login_and_is_not_found_without_it`.
5. **A token the Hub doesn't know (an expired login).** It gets the same `gated-repo` fix, and the token appears in no
   output. Task 1: `test_a_token_the_hub_does_not_know_reads_as_no_login_and_is_never_printed`.
6. **The Hub cache after a read with the login.** A read without the login still refuses. Task 1:
   `test_every_read_checks_the_login_again`.
7. **A hostile licence string** (escape codes, a bidi override, 5000 characters). It reaches the card and `gpubox plan`
   escaped and capped. Task 2: `test_a_licence_the_hub_writes_is_escaped_and_capped_on_the_card_and_in_gpubox_plan`.
8. **A public, ungated repo.** Its plan has no `hub_access` key and hashes as before. Task 2:
   `test_hub_access_is_hashed_and_a_plan_without_it_hashes_as_before`.
9. **The token in any file or output of a gated deploy.** Task 4:
   `test_no_token_value_reaches_any_file_or_output_of_a_gated_deploy`.

## File structure

| File | Change | Task |
|---|---|---|
| `src/gpubox/detect/hub.py` | modify: the access check in `fetch`, `HubMeta.approval/private/licence`, `LOGIN`, `PRIVATE_FIX`, `access_fix`, `licence_of` (1). `access_of` (2) | 1, 2 |
| `src/gpubox/detect/__init__.py`, `detect/configs.py`, `detect/rules.py`, `targets/sagemaker/train.py` | modify: read a gated repo's files. The two fixes. Docstrings and a comment | 1 |
| `src/gpubox/targets/__init__.py` | modify: the gated refusal goes (1). The plan records `hub_access` (2) | 1, 2 |
| `src/gpubox/cli.py` | modify: init's three warnings, `init_choice`'s gated branch and recommend's refusal go (1). `gpubox plan`'s access line (2) | 1, 2 |
| `src/gpubox/plan.py`, `src/gpubox/events.py` | modify: `HASHED`, `build_plan(access=)`, `access_text`, the card's row. The plan schema | 2 |
| `src/gpubox/ship/weights.py` | modify: `download_error`'s login branch, `RELOGIN_FIX` | 3 |
| `.env.example` | modify: the two Hugging Face keys | 1 |
| `tests/integration/hub/login.py` | create: the login, `hub_env`, the child runners (1). `stage_as` (3) | 1, 3 |
| `tests/integration/hub/test_gated_hub.py` | create (1). The staging tests (3) | 1, 3 |
| `tests/integration/hub/test_gated_deploy_hub.py` | create (2). The leak and approval tests (4) | 2, 4 |
| `tests/integration/hub/test_detect_hub.py`, `test_detect_configs_hub.py`, `test_cli_core.py`, `test_cli_hub_paths.py`, `test_recommend_hub.py` | modify: the old gated tests go | 1 |
| `tests/integration/local/records_child.py` | modify: its docstring (it reads the Hub when the app names a model) | 2 |
| `tests/unit/test_detect_hub.py`, `tests/unit/test_init_choice.py` | modify | 1, 2 |
| `tests/unit/test_plan_binding.py`, `tests/unit/test_consent_view.py` | modify | 2 |
| `tests/unit/test_ship_errors.py` | modify | 3 |
| `skills/gpubox-deploy/SKILL.md`, `README.md`, `docs/specs/2026-10-11-gpubox-interfaces.md`, `docs/specs/2026-10-11-gpubox-design.md`, `docs/product-decisions.md`, `docs/verification.md` | modify | 5 |

---

### Task 1: Read gated and private repos with the person's own login, at every Hub read

**Brief:** make the smallest complete change. `hub.fetch` checks the reader's own access to a gated repo on
every read (W1). `detect` then reads its files like any repo's, and every M1 refusal of gated repos goes (W2). The fixes
send the person to their browser and to `hf auth login` (Q5, W10).

**Files:**
- Modify: `src/gpubox/detect/hub.py`, `src/gpubox/detect/__init__.py`, `src/gpubox/detect/configs.py`,
  `src/gpubox/detect/rules.py` (docstring), `src/gpubox/targets/__init__.py`, `src/gpubox/cli.py`,
  `src/gpubox/targets/sagemaker/train.py` (comment), `.env.example`
- Create: `tests/integration/hub/login.py`, `tests/integration/hub/test_gated_hub.py`
- Modify (tests): `tests/unit/test_detect_hub.py`, `tests/unit/test_init_choice.py`,
  `tests/integration/hub/test_detect_hub.py`, `test_detect_configs_hub.py`, `test_cli_core.py`,
  `test_cli_hub_paths.py`, `test_recommend_hub.py`

**Interfaces:**
- Consumes: `tests/testenv.py` `get` and `missing`, `tests/helpers.py` `NO_AWS`, and the `gpubox_home` fixture.
- Produces:
  - `hub.LOGIN`, `hub.PRIVATE_FIX`, `hub.access_fix(repo: str, approval: str) -> str`,
    `hub.licence_of(card: dict) -> str`.
  - `HubMeta.approval: str = ""`, `HubMeta.private: bool = False`, `HubMeta.licence: str = ""`.
  - `hub.fetch` raises preflight `gated-repo` when the login can't read a gated repo, and `model-not-found` (with
    `PRIVATE_FIX`) for a repo that isn't there or that the login can't see.
  - `tests/integration/hub/login.py`: `REPO`, `RECORDS_CHILD`, `HF_LOGIN`, `GATED`, `MANUAL`, `TOKEN`, `PRIVATE`,
    `needs_token`, `needs_private`, `hub_env(tmp, token="")`, `cli(home, tmp, *args, token="", cloud=None)` and
    `detect_as(tmp, repo, revision, token="")`.

- [ ] **Step 1: The test login.** `.env.example`'s first line ends with a sentence. Change that sentence to:
  "Unit and integration/local need none of it; integration/hub needs only the two optional Hugging Face values at the
  end." Then add these lines to the end of the file:

```
# Optional (M2b): a read token of your own Hugging Face account, for the gated and private repo tests (integration/hub). The account has accepted pyannote/segmentation-3.0's terms (automatic approval). A classic Read token, or a fine-grained one with read access to public gated repos you can access and to the private repo below. gpubox never reads this variable: the tests hand it to the Hub client as HF_TOKEN in a child process. Those tests skip without it.
GPUBOX_TEST_HF_TOKEN=
# Optional (M2b): <your HF username>/<name>, a tiny private model repo of that account holding six small files of hf-internal-testing/tiny-random-bert (docs/verification.md says how). The private repo tests skip without it.
GPUBOX_TEST_HF_PRIVATE_REPO=
```

  Create `tests/integration/hub/login.py`:

```python
"""The Hugging Face login of the gated and private repo tests (M2b, decision 3): the human's own read token from the
git-ignored .env (GPUBOX_TEST_HF_TOKEN; that account accepted pyannote/segmentation-3.0's terms) and their tiny
private repo (GPUBOX_TEST_HF_PRIVATE_REPO, `<user>/<name>`). Neither is ever in git (tests/unit/test_no_account_info.py
reads both). Every Hub read here runs in a child with exactly the login a test gives it (hub_env), so neither the
shell's HF_TOKEN, nor this machine's `hf auth login` file, nor a shared Hub cache can change an answer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import testenv
from tests.helpers import NO_AWS

REPO = Path(__file__).resolve().parents[3]
RECORDS_CHILD = "tests.integration.local.records_child"
# Every way huggingface_hub finds a login before its token file (utils/_auth.get_token), the token file's own path,
# and offline mode
HF_LOGIN = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_OIDC_RESOURCE", "HF_HUB_OFFLINE")
GATED = ("pyannote/segmentation-3.0", "e66f3d3b9eb0873085418a7b813d3b369bf160bb")  # auto approval, licence mit
MANUAL = ("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08")  # manual approval
TOKEN = testenv.get("GPUBOX_TEST_HF_TOKEN")
PRIVATE = testenv.get("GPUBOX_TEST_HF_PRIVATE_REPO")
needs_token = pytest.mark.skipif(not TOKEN, reason=testenv.missing(("GPUBOX_TEST_HF_TOKEN",)) or "")
needs_private = pytest.mark.skipif(
    not (TOKEN and PRIVATE), reason=testenv.missing(("GPUBOX_TEST_HF_TOKEN", "GPUBOX_TEST_HF_PRIVATE_REPO")) or ""
)


def hub_env(tmp: Path, token: str = "") -> dict[str, str]:
    """A child's environment with exactly one Hugging Face login: `token` as HF_TOKEN, or none, and an HF_HOME of its
    own under `tmp` (no `hf auth login` file, its own Hub cache). No AWS credentials, and the AWS files at nothing."""
    env = {k: v for k, v in os.environ.items() if k not in HF_LOGIN and k not in NO_AWS}
    nothing = str(tmp / "no-aws")
    env |= {"HF_HOME": str(tmp / "hf-home"), "AWS_CONFIG_FILE": nothing, "AWS_SHARED_CREDENTIALS_FILE": nothing,
            "AWS_EC2_METADATA_DISABLED": "true"}  # fmt: skip
    return env | ({"HF_TOKEN": token} if token else {})


def cli(
    home: Path, tmp: Path, *args: str, token: str = "", cloud: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """gpubox in a child, HOME at `home`, with hub_env's login: `python -m gpubox`, or, given `cloud`, gpubox with the
    RecordsTarget stand-in over that folder (tests/integration/local/records_child.py), whose plan and apply call no
    AWS."""
    argv = ["-m", RECORDS_CHILD, str(cloud)] if cloud is not None else ["-m", "gpubox"]
    return subprocess.run([sys.executable, *argv, *args], cwd=REPO, env=hub_env(tmp, token) | {"HOME": str(home)},
                          capture_output=True, text=True, timeout=300, check=False)  # fmt: skip


DETECT = """\
import json, sys
from gpubox.detect import detect
from gpubox.errors import GpuboxError
try:
    m = detect(sys.argv[1], sys.argv[2]).meta
    print(json.dumps({"sha": m.sha, "gated": m.gated, "approval": m.approval, "private": m.private,
                      "licence": m.licence}))
except GpuboxError as e:
    print(json.dumps(e.to_dict()))
"""


def detect_as(tmp: Path, repo: str, revision: str, token: str = "") -> dict:
    """detect() in a child with exactly `token` as its login: the meta's access fields, or the refusal's error."""
    r = subprocess.run([sys.executable, "-c", DETECT, repo, revision], cwd=REPO, env=hub_env(tmp, token),
                       capture_output=True, text=True, timeout=120, check=True)  # fmt: skip
    return json.loads(r.stdout)
```

- [ ] **Step 2: Write the failing tests.** In `tests/unit/test_detect_hub.py` (pure, offline), import
  `from gpubox.detect.hub import LOGIN, PRIVATE_FIX, access_fix, fetch, licence_of` and add:

```python
@pytest.mark.parametrize(
    "card,want",
    [
        ({}, ""),
        ({"license": "mit"}, "mit"),
        ({"license": "other", "license_name": "some-non-commercial-license"}, "some-non-commercial-license"),
        ({"license": "other"}, "other"),
        ({"license": ["mit", "apache-2.0"]}, "mit, apache-2.0"),
    ],
)
def test_the_licence_is_the_model_cards_own_name(card, want):
    """W6: the card's `license`, or its `license_name` when that is "other" (a licence of the repo's own), a list
    joined; "" when it names none, which the card shows as "not stated"."""
    assert licence_of(card) == want


def test_the_access_fix_sends_the_person_to_their_browser_then_to_their_own_login():
    """Q5 and W10: access is granted in a browser only, to one user, and the person logs in themselves. The wait is
    the owner's: automatic approval, or by hand (also when the Hub didn't say)."""
    assert access_fix("o/n", "auto") == (
        "request access on https://huggingface.co/o/n in your browser (access comes as soon as you accept its terms), "
        f"then {LOGIN}"
    )
    for approval in ("manual", ""):
        assert "(its owner approves each request by hand, which can take days)" in access_fix("o/n", approval)
    for fix in (LOGIN, PRIVATE_FIX):
        assert "`hf auth login`" in fix and "`uvx --from huggingface_hub hf auth login`" in fix
        assert "HF_TOKEN" not in fix  # one login every gpubox process reads: gpubox approve and gpubox ui too
```

  In `tests/unit/test_init_choice.py`, replace `test_other_targets_and_gated_repos_get_no_selection` with:

```python
def test_other_targets_get_no_selection_and_a_gated_repo_the_same_as_any_other():
    """M2b: a gated repo's files are read with the person's own login (without access, init stops at gated-repo), so
    it gets the selection any repo gets. Before, it got the task's first engine and no proposals."""
    eks = init_choice(meta("text-generation"), files(LLM), "eks", "gpu")
    assert (eks.task, eks.engine) == ("completion", "ray") and init_routes(eks.task, eks.engine, DEP) == []
    chat = files(LLM, **{"tokenizer_config.json": {"chat_template": THINKING}})
    gated = init_choice(meta("text-generation", gated=True), chat, "sagemaker", "gpu")
    assert gated == init_choice(meta("text-generation"), chat, "sagemaker", "gpu") and gated.proposed
```

  Create `tests/integration/hub/test_gated_hub.py`:

```python
"""M2b on the real Hugging Face Hub: a gated or private repo reads with the person's own login, as huggingface_hub
finds it, and every entry that reads the Hub (detect: init, train init, plan and recommend) refuses one the login
can't read, before it writes anything, with the fix that sends the person to their browser and to `hf auth login`
(W1, W2). Every read runs in a child with exactly the login the test gives it (tests/integration/hub/login.py)."""

import json

import pytest

from gpubox import state
from gpubox.detect.hub import PRIVATE_FIX
from gpubox.errors import redact
from tests.integration.hub.login import GATED, MANUAL, PRIVATE, TOKEN, cli, detect_as, needs_private, needs_token

pytestmark = pytest.mark.network


def flat(text: str) -> str:
    return " ".join(text.split())


def test_a_gated_repo_without_a_login_is_refused_with_the_browser_and_login_fix(tmp_path):
    err = detect_as(tmp_path, *GATED)
    assert (err["class"], err["code"]) == ("preflight", "gated-repo"), err
    assert err["cause"] == f"{GATED[0]} is gated, and your Hugging Face login on this machine can't read it"
    assert err["fix"].startswith(
        f"request access on https://huggingface.co/{GATED[0]} in your browser (access comes as soon as you accept "
        "its terms), then log in on this machine as that user with `hf auth login`"
    ), err["fix"]


def test_a_manually_approved_repo_says_its_owner_decides(tmp_path):
    err = detect_as(tmp_path, *MANUAL)
    assert err["code"] == "gated-repo" and "(its owner approves each request by hand, which can take days)" in err["fix"]


@needs_token
def test_a_gated_repo_reads_with_the_login(tmp_path):
    got = detect_as(tmp_path, *GATED, token=TOKEN)
    assert got == {"sha": GATED[1], "gated": True, "approval": "auto", "private": False, "licence": "mit"}, got


@needs_token
def test_every_read_checks_the_login_again(tmp_path):
    """D2: one HF_HOME, read with the login and then without it. The second read refuses, whatever the Hub cache
    kept from the first."""
    assert detect_as(tmp_path, *GATED, token=TOKEN)["gated"] is True
    assert detect_as(tmp_path, *GATED)["code"] == "gated-repo"


@needs_private
def test_a_private_repo_reads_with_the_login_and_is_not_found_without_it(tmp_path):
    got = detect_as(tmp_path, PRIVATE, "main", token=TOKEN)
    assert (got["private"], got["gated"], got["approval"]) == (True, False, ""), got
    err = detect_as(tmp_path, PRIVATE, "main")
    assert err["code"] == "model-not-found" and err["fix"] == f"check the model ID; {PRIVATE_FIX}", err


def test_a_token_the_hub_does_not_know_reads_as_no_login_and_is_never_printed(gpubox_home, tmp_path):
    """W10: the Hub answers a gated auth-check with an unknown token as it answers none (401 GatedRepo, measured
    2026-10-20), so an expired login gets the same fix. The token is in no output."""
    fake = "hf_" + "Zq9" * 12  # no one's token
    r = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(tmp_path / "app"), token=fake)
    assert r.returncode == 10 and "preflight/gated-repo:" in r.stderr, redact(r.stderr)
    assert fake not in r.stdout + r.stderr


def test_init_and_train_init_without_access_refuse_and_write_nothing(gpubox_home, tmp_path):
    """W2: init reads the Hub as plan does, so a gated repo the login can't read stops it before anything is written
    (it warned before M2b, then wrote a gated chat model's task as completion)."""
    d = tmp_path / "app"
    for args in (("init", MANUAL[0]), ("train", "init", MANUAL[0])):
        r = cli(gpubox_home, tmp_path, *args, "--dir", str(d), "--json")
        assert r.returncode == 10, (args, r.stdout)
        assert json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "gated-repo", (args, r.stdout)
    assert not d.exists() and state.load_index()["deployments"] == {}
    text = flat(cli(gpubox_home, tmp_path, "init", MANUAL[0], "--dir", str(d)).stderr)
    assert text.startswith(
        f"preflight/gated-repo: {MANUAL[0]} is gated, and your Hugging Face login on this machine can't read it fix: "
        f"request access on https://huggingface.co/{MANUAL[0]} in your browser (its owner approves each request by hand"
    ), text


@needs_token
def test_with_the_login_every_entry_reads_a_gated_repo_and_without_it_each_refuses(gpubox_home, tmp_path):
    """W1, W3 and Q8: init writes the app with no gated-repo warning; plan goes on to its next check, the unwritten
    skeleton (app-not-written, before any AWS call), so the old refusal is gone; recommend reads it; train init pins
    the base. Without the login, plan and recommend of the same app each refuse: every Hub read checks."""
    d = tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(d), "--json", token=TOKEN)
    assert init.returncode == 0, redact(init.stderr)
    doc = json.loads(init.stdout)
    assert doc["gated"] is True and "gated-repo" not in [w["code"] for w in doc["warnings"]], doc["warnings"]
    plan = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN)
    assert json.loads(plan.stdout)["error"]["code"] == "app-not-written", redact(plan.stdout)
    for args in (("plan",), ("recommend",)):
        ok = cli(gpubox_home, tmp_path, *args, "--dir", str(d), "--json", token=TOKEN)
        assert "gated-repo" not in ok.stdout, redact(ok.stdout)
        refused = cli(gpubox_home, tmp_path, *args, "--dir", str(d), "--json")
        assert json.loads(refused.stdout)["error"]["code"] == "gated-repo", redact(refused.stdout)
    run = cli(gpubox_home, tmp_path, "train", "init", GATED[0], "--dir", str(tmp_path / "run"), "--json", token=TOKEN)
    assert run.returncode == 0 and json.loads(run.stdout.splitlines()[-1])["gated"] is True, redact(run.stderr)
```

- [ ] **Step 3: Run them and expect failures.**
  - `uv run --group dev pytest tests/unit/test_detect_hub.py tests/unit/test_init_choice.py -q 2>&1 | tail -5`:
    an ImportError (`LOGIN`, `access_fix`, `licence_of`), and the gated `init_choice` differs.
  - `uv run --group dev --group models pytest -m network tests/integration/hub/test_gated_hub.py -q -rs 2>&1 | tail -15`:
    the children fail (`HubMeta` has no `approval`: CalledProcessError), and init of a gated repo exits 0. Without the
    token in `.env`, the token tests skip with `set GPUBOX_TEST_HF_TOKEN in .env (see .env.example)`.

- [ ] **Step 4: Implement `hub.py`.** After `AUTH_FIX`:

```python
# M2b: what a person who can't read a repo does. The Hub grants access to one user, in a browser only, and gpubox never
# asks for, passes or stores a token: the person logs in, and huggingface_hub reads that login on every call.
LOGIN = (
    "log in on this machine as that user with `hf auth login` (without installing it: `uvx --from huggingface_hub "
    "hf auth login`); a fine-grained read token for this repo is enough"
)
PRIVATE_FIX = (
    "for a private repo, log in on this machine as a user who can read it with `hf auth login` (without installing "
    "it: `uvx --from huggingface_hub hf auth login`)"
)


def access_fix(repo: str, approval: str) -> str:
    """gated-repo's fix: request access in the browser, where the owner's `approval` ("auto" or "manual") says how long
    it takes, then log in."""
    wait = (
        "access comes as soon as you accept its terms"
        if approval == "auto"
        else "its owner approves each request by hand, which can take days"
    )
    return f"request access on https://huggingface.co/{repo} in your browser ({wait}), then {LOGIN}"


def licence_of(card: dict) -> str:
    """The licence a model card names (W6): its `license`, or its `license_name` when that is "other" (a licence of the
    repo's own), a list joined; "" when it names none. The Hub's text: the card escapes it."""
    named = card.get("license") == "other" and card.get("license_name")
    lic = card.get("license_name") if named else card.get("license")
    return ", ".join(str(x) for x in lic) if isinstance(lic, list) else str(lic or "")
```

  `HubMeta` gains, after `oids`:

```python
    # M2b: how a gated repo's owner grants access ("auto" or "manual"; "" when it isn't gated), whether it is private
    # (read with a login that can), and the licence its model card names (licence_of)
    approval: str = ""
    private: bool = False
    licence: str = ""
```

  In `fetch`: add a docstring ("read with the login huggingface_hub finds: HF_TOKEN, then `hf auth login`'s file;
  gpubox passes no token. A gated repo is checked against that login on every read (W1): its listing is public, its
  files aren't."). Set `approval = ""` before the loop. The try becomes:

```python
        try:
            info = api.model_info(repo, revision=revision, files_metadata=True)
            approval = info.gated if isinstance(info.gated, str) else ""
            if info.gated:  # the reader's own access, on every read (M2b)
                api.auth_check(repo)
            break
        except GatedRepoError as e:
            raise GpuboxError(
                "preflight",
                "gated-repo",
                f"{repo} is gated, and your Hugging Face login on this machine can't read it",
                access_fix(repo, approval),
            ) from e
```

  The `RepositoryNotFoundError` branch's cause becomes
  `f"{repo} isn't on the Hugging Face Hub, or it is private and your Hugging Face login on this machine can't read it"`
  and its fix `f"check the model ID; {PRIVATE_FIX}"`. The `HubMeta(...)` it returns gains
  `approval=approval, private=bool(info.private), licence=licence_of(info.card_data.to_dict() if info.card_data else {})`.

- [ ] **Step 5: Implement the callers.**
  - `detect/__init__.py`: `files = with_weights_dtype(read(meta), dict(meta.dtypes))`, with the comment
    `# a gated or private repo the reader's login can't read stopped in fetch (M2b)`. In the docstring, replace the
    sentence about a gated repo's files. The new sentence is "A gated or private repo is read with the person's own
    Hugging Face login, which hub.fetch checks on every read (M2b)."
  - `detect/configs.py` `_download`: import `PRIVATE_FIX` and `access_fix` beside `HUB_ERRORS`. The `gated-repo` fix
    becomes `access_fix(meta.repo, meta.approval)`, and the `model-not-found` fix becomes
    `f"check the model ID and revision; {PRIVATE_FIX}"`.
  - `detect/rules.py` `check`'s docstring: "A gated repo is refused at plan (targets.make_plan); a private one never
    reads." becomes "A gated or private repo the reader's login can't read never gets here (hub.fetch, M2b)."
  - `targets/__init__.py` `make_plan`: delete the `if found.meta.gated: raise GpuboxError(... "gated-repo" ...)`
    block. The comment after `detect(...)` becomes `# the task kind, the refusals and the reader's own access (M2b); no
    code`.
  - `cli.py`:
    - `init_choice`: delete `if meta.gated: return InitChoice(choice.task, first, accelerator, {}, notes)`. In its
      docstring, "Other targets and a gated repo (its files aren't read) get no selection: EKS and Bedrock keep today's
      Ray skeleton; a gated repo the task's first engine." becomes "Other targets get no selection: EKS and Bedrock keep
      today's Ray skeleton."
    - `_init`, `_init_image` and `_train_init`: delete each `if gated: warnings.append({"code": "gated-repo", ...})`
      block. `gated = found.meta.gated` stays: the init document's `gated` now means "gated, and your login can read
      it".
    - `recommend_cmd`: delete `if found is not None and found.meta.gated: raise GpuboxError(... "gated-repo" ...)`.
  - `targets/sagemaker/train.py:228`: the comment `(and refuses gated)` becomes `(with the planner's own login, M2b)`.

- [ ] **Step 6: The old gated tests go** (each one's behaviour is now in `test_gated_hub.py`):
  - `tests/integration/hub/test_detect_hub.py`: delete `test_gated_repo_is_flagged`.
  - `tests/integration/hub/test_detect_configs_hub.py`: delete `test_a_gated_repo_detects_with_no_files_and_no_error`,
    and drop `RepoFiles` from its import if ruff says it's unused. Keep
    `test_a_gated_repo_without_a_token_is_refused_once_as_gated`: its child builds `HubMeta` itself, so it still tests
    `_download`'s own refusal.
  - `tests/integration/hub/test_cli_core.py`: delete `test_plan_stops_on_a_gated_repo`. Its module docstring loses
    "and stops `plan` on a gated repo".
  - `tests/integration/hub/test_cli_hub_paths.py`: delete `test_init_of_a_gated_repo_warns_in_plain_text`. `HERO,
    GATED = ...` becomes `HERO = ...`; its docstring loses "`init` of a gated repo warns in plain text, and".
  - `tests/integration/hub/test_recommend_hub.py`: delete `test_recommend_of_a_gated_repo_is_refused_as_plan_is`, and
    import only `no_aws` from `test_cli_hub_paths`.

- [ ] **Step 7: Run them and expect PASS.**
  - The unit command of Step 3: all pass.
  - The Hub command of Step 3: all pass. Without the token, its tests skip with the reason above.
  - Then `make lint 2>&1 | tail -3`, `make test 2>&1 | tail -5` and `make test-network 2>&1 | tail -5`: all pass.
- [ ] **Step 8:** the main session commits `feat(hub): gated and private repos read with the person's own HF login; no
  access refuses at every Hub read (M2b Task 1)`.

Skipped: a T1 for `init --image --model` (the same `detect` call). Also skipped: `AUTH_FIX`'s wording. W10 measured
that an unknown token reads as no access, so the 401 path it serves doesn't change.

---

### Task 2: The plan and the card show a gated or private repo's access and licence

**Brief:** make the smallest complete change. `make_plan` records `hub_access` for a gated or private repo
(W5), `plan.HASHED` covers it, and one `access:` line shows it in `gpubox plan`, `gpubox approve` and the consent page
(D2). The page needs no code (W11). `build_plan`'s `gate` and `token_price` are the pattern.

**Files:**
- Modify: `src/gpubox/detect/hub.py` (`access_of`), `src/gpubox/targets/__init__.py`, `src/gpubox/plan.py`,
  `src/gpubox/cli.py` (`_plan_lines`), `src/gpubox/events.py`, `tests/integration/local/records_child.py` (docstring)
- Create: `tests/integration/hub/test_gated_deploy_hub.py`
- Modify (tests): `tests/unit/test_detect_hub.py`, `tests/unit/test_plan_binding.py`, `tests/unit/test_consent_view.py`

**Interfaces:**
- Consumes: Task 1's `HubMeta.approval`, `.private` and `.licence`. Also `login.py`'s `cli`, `GATED`, `TOKEN`,
  `PRIVATE`, `needs_token` and `needs_private`.
- Produces:
  - `hub.access_of(m: HubMeta) -> dict | None`: `{"gated": "auto" | "manual" | None, "private": bool, "licence":
    str}`, or None for a public, ungated repo.
  - `plan.build_plan(..., access: dict | None = None)`, whose plan carries `hub_access`. `"hub_access"` in
    `plan.HASHED`.
  - `plan.access_text(a) -> str | None`: the line's text, escaped.
  - `events.PLAN_DOC_SCHEMA["properties"]["hub_access"]`.

- [ ] **Step 1: Write the failing tests.** In `tests/unit/test_detect_hub.py`, import `dataclasses.replace`, `HubMeta`
  and `access_of`:

```python
def test_only_a_gated_or_private_repo_has_hub_access():
    """W5: a public, ungated repo's plan carries nothing new."""
    m = HubMeta(repo="o/n", sha="0" * 40, library_name=None, pipeline_tag=None, architectures=(), tags=(), gated=False)
    assert access_of(m) is None
    gated = replace(m, gated=True, approval="manual", licence="some-licence")
    assert access_of(gated) == {"gated": "manual", "private": False, "licence": "some-licence"}
    assert access_of(replace(m, private=True)) == {"gated": None, "private": True, "licence": ""}
```

  In `tests/unit/test_plan_binding.py`, beside `test_the_eval_gate_is_hashed_and_a_plan_without_one_hashes_as_before`:

```python
AUTO = {"gated": "auto", "private": False, "licence": "mit"}


def test_hub_access_is_hashed_and_a_plan_without_it_hashes_as_before():
    """W5: a gated or private repo's access is on the card, so the hash binds it; a public, ungated repo's plan has
    no `hub_access` key and hashes as it did. plan --json's schema takes it."""
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())
    auto = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access=AUTO)
    manual = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access={**AUTO, "gated": "manual"})
    assert "hub_access" in HASHED and "hub_access" not in base and auto["hub_access"] == AUTO
    assert len({base["plan_hash"], auto["plan_hash"], manual["plan_hash"]}) == 3
    none = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), access=None)
    assert none["plan_hash"] == base["plan_hash"]
    validate_doc("plan", public_view(auto))
    with pytest.raises(SchemaError):
        validate_doc("plan", {**public_view(auto), "hub_access": {"gated": "auto"}})
```

  In `tests/unit/test_consent_view.py`, import `public_view` from `gpubox.plan`:

```python
ACCESS = {"gated": "manual", "private": False, "licence": "some-licence"}
LINE = (
    "gated (manual approval), licence some-licence; your Hugging Face login can read it, and its weights go to this "
    "account's bucket"
)


def test_a_gated_or_private_repo_shows_its_access_and_licence_on_the_card_and_in_gpubox_plan():
    """D2: the card says gated (auto or manual) and the licence, and gpubox refuses nothing by it; gpubox plan prints
    the same line. A public, ungated repo's card has no access row."""
    from gpubox.cli import _plan_lines

    doc = {**sample_doc(), "hub_access": ACCESS}
    assert f"  access:    {LINE}" in summary_lines(_view(doc))
    assert f"  access:   {LINE}" in _plan_lines(public_view(doc))
    private = summary_lines(_view({**doc, "hub_access": {"gated": None, "private": True, "licence": ""}}))
    assert any(x.startswith("  access:    private, licence not stated; ") for x in private), private
    assert not any(x.startswith("  access:") for x in summary_lines(_view(sample_doc())))


def test_a_licence_the_hub_writes_is_escaped_and_capped_on_the_card_and_in_gpubox_plan():
    from gpubox.cli import _plan_lines

    doc = {**sample_doc(), "hub_access": {**ACCESS, "licence": "".join(PLANTS.values()) + "x" * 5000}}
    card = next(x for x in summary_lines(_view(doc)) if x.startswith("  access:"))
    text = next(x for x in _plan_lines(public_view(doc)) if x.startswith("  access:"))
    for line in (card, text):  # escape.capped shows a value with no space up to NAME_SHOWN, escapes included
        assert all(" " <= c <= "~" for c in line) and len(line) < 500, line
```

  Create `tests/integration/hub/test_gated_deploy_hub.py`:

```python
"""M2b's deploy path for a gated or private repo on the real Hub, with the RecordsTarget stand-in for AWS
(tests/stand_in.py: its plan names the real bundle, and its apply writes gpubox's records over a folder of local
files). The plan records the repo's access and licence and shows them (D2), and no token value reaches any file or
output (D1). Each gpubox runs in a child with exactly the login the test gives it (tests/integration/hub/login.py)."""

import json

import pytest

from gpubox.errors import redact
from gpubox.events import validate_doc
from tests.integration.hub.login import GATED, PRIVATE, TOKEN, cli, needs_private, needs_token

pytestmark = pytest.mark.network

ACCESS = {"gated": "auto", "private": False, "licence": "mit"}
LINE = (
    "gated (auto approval), licence mit; your Hugging Face login can read it, and its weights go to this account's "
    "bucket"
)


def flat(text: str) -> str:
    return " ".join(text.split())


@needs_token
def test_a_gated_plan_records_and_shows_its_access(gpubox_home, tmp_path):
    """W5: plan --json carries hub_access, and gpubox plan prints the access line. Without the login the same plan is
    gated-repo (W3)."""
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    assert init.returncode == 0, redact(init.stderr)
    js = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    assert js.returncode == 0, redact(js.stdout[-2000:])
    doc = json.loads(js.stdout)
    validate_doc("plan", doc)
    assert doc["hub_access"] == ACCESS
    text = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), token=TOKEN, cloud=cloud)
    assert f"access: {LINE}" in flat(text.stdout), redact(text.stdout)
    refused = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", cloud=cloud)
    assert json.loads(refused.stdout)["error"]["code"] == "gated-repo", redact(refused.stdout)


@needs_private
def test_a_private_plan_records_that_it_is_private(gpubox_home, tmp_path):
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", PRIVATE, "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    assert init.returncode == 0, redact(init.stderr)
    js = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    access = json.loads(js.stdout)["hub_access"]
    assert (access["gated"], access["private"]) == (None, True), redact(js.stdout[-2000:])
```

- [ ] **Step 2: Run them and expect failures.**
  `uv run --group dev pytest tests/unit/test_detect_hub.py tests/unit/test_plan_binding.py tests/unit/test_consent_view.py -q 2>&1 | tail -5`:
  an ImportError (`access_of`), `build_plan` takes no `access`, and there is no access row. The Hub file fails on
  `hub_access` (KeyError), or skips without the token.

- [ ] **Step 3: Implement.**
  - `hub.py`, after `licence_of`:

```python
def access_of(m: HubMeta) -> dict | None:
    """What a plan records of a gated or private repo (M2b: hashed, and the card shows it); None for a public, ungated
    one, whose plan stays as it was (W5)."""
    return {"gated": m.approval or None, "private": m.private, "licence": m.licence} if m.gated or m.private else None
```

  - `targets/__init__.py` `make_plan`: import `access_of` with the other lazy imports, and end with
    `return build_plan(command=command, app=cfg, revision_sha=sha, tp=tp, app_dir=hashed_dir, access=access_of(found.meta) if found else None)`
    (wrapped by `ruff format`).
  - `plan.py`:
    - `HASHED` gains, after `"token_price"`: `"hub_access",  # a gated or private repo's gating, privacy and licence,
      which the card shows (M2b)`.
    - `build_plan` gains `access: dict | None = None`, and its docstring the sentence "`access`: a gated or private
      repo's (detect.hub.access_of), hashed; None leaves the plan as it was." Its doc gains, after the `token_price`
      line, `**({"hub_access": dict(access)} if access else {}),`.
    - After `weights_lines`:

```python
def access_text(a) -> str | None:
    """A gated or private repo's access (M2b), as gpubox plan and the card say it: how its owner grants access, and the
    licence its model card names, escaped and capped (the Hub's text). None for every other plan."""
    if not isinstance(a, dict):
        return None
    kinds = [f"gated ({_s(a['gated'])} approval)" if a.get("gated") else "", "private" if a.get("private") is True else ""]
    return (f"{', '.join(k for k in kinds if k)}, licence {_t(a.get('licence')) or 'not stated'}; your Hugging Face "
            "login can read it, and its weights go to this account's bucket")  # fmt: skip
```

    - `consent_view`'s `"runs"` gains `"access": access_text(p.get("hub_access")),`.
    - `card`, right after the `hub:` row:

```python
    if r["access"]:
        out.append(_section(_row("  access:    ", r["access"])))
```

  - `cli.py`: import `access_text` beside `public_view`. In `_plan_lines`, set
    `access = access_text(doc.get("hub_access"))  # a gated or private repo's (M2b)` beside `idle`, `hold` and `smoke`,
    and add `*([f"  access:   {access}"] if access else []),` after the eval gate line.
  - `events.py` `PLAN_DOC_SCHEMA["properties"]`, after `token_price`:
    `"hub_access": {"type": "object", "required": ["gated", "private", "licence"]},  # M2b: hashed, the card shows it`.
  - `tests/integration/local/records_child.py`'s docstring: "No AWS call, no Hub call." becomes "No AWS call; a Hub
    call only when gpubox.toml names a model (make_plan's detect)."
- [ ] **Step 4: Run them and expect PASS**, then `make lint`, `make test` (the card's other tests must stay green:
  nothing changes without `hub_access`) and `make test-network`.
- [ ] **Step 5:** the main session commits `feat(plan): a gated or private repo's access and licence, hashed and on the
  card (M2b Task 2)`.

Skipped: the licence of public, ungated repos (W5). Also skipped: a `gpubox ui` test of its own (the page draws the
card's sections, W11).

---

### Task 3: Staging with the login: a refused login is named, not retried

**Brief:** make the smallest complete change. `fetch_each` already downloads with the person's login. One
branch in `download_error` turns a Hub refusal into ship `gated-repo` or `model-not-found`, with "plan again" (W7). A T1
proves that a gated repo's files download with the login and pass their oid check, as `stage` runs them, minus the
upload (no AWS).

**Files:**
- Modify: `src/gpubox/ship/weights.py`, `tests/unit/test_ship_errors.py`, `tests/integration/hub/login.py`,
  `tests/integration/hub/test_gated_hub.py`

**Interfaces:**
- Consumes: `weights.fetch_each`, `weights.staging_run`, `weights.select`, `hub.oids_of`. Also `login.py`'s
  `hub_env`.
- Produces: `weights.RELOGIN_FIX`. `download_error` returns ship `gated-repo` for a `GatedRepoError`, and ship
  `model-not-found` for any other `RepositoryNotFoundError`. Also `login.STAGED` and
  `login.stage_as(home, tmp, repo, sha, token="") -> list[dict]`.

- [ ] **Step 1: Write the failing tests.** In `tests/unit/test_ship_errors.py`, import `GatedRepoError` and
  `RepositoryNotFoundError` from `huggingface_hub.errors`, and `RELOGIN_FIX` and `download_error` from
  `gpubox.ship.weights`:

```python
def test_a_login_the_hub_refuses_while_staging_is_named_and_says_plan_again(tmp_path):
    """W7: both are Hub HTTP errors, which download_error made hub-download ("retry"). A refused login won't change on
    a retry, so each is ship's gated-repo or model-not-found, whose fix sends the person back to plan, which names the
    fix."""
    resp = httpx2.Response(403, request=httpx2.Request("GET", "https://huggingface.co/o/n/resolve/main/x"))
    for e, code in ((GatedRepoError("403", response=resp), "gated-repo"),
                    (RepositoryNotFoundError("401", response=resp), "model-not-found")):  # fmt: skip
        err = download_error(e, tmp_path, "x", 1, repo="o/n", sha="a" * 40)
        assert (err.cls, err.exit_code, err.code, err.fix) == ("ship", 17, code, RELOGIN_FIX)
        assert err.cause == f"download o/n@{'a' * 12}: the Hugging Face Hub refused your login ({type(e).__name__})"
```

  Add to `tests/integration/hub/login.py`:

```python
STAGE = """\
import json, sys
from huggingface_hub import HfApi
from gpubox.detect.hub import oids_of
from gpubox.errors import GpuboxError
from gpubox.ship import weights
repo, sha = sys.argv[1:3]
info = HfApi().model_info(repo, revision=sha, files_metadata=True)  # a gated repo's listing is public
files = [(s.rfilename, s.size or 0) for s in info.siblings or []]
try:
    with weights.staging_run() as where:
        for name, path in weights.fetch_each(repo, sha, [n for n, _ in weights.select(files)],
                                             dict(oids_of(info.siblings or [])), dict(files), where):
            print(json.dumps({"name": name, "bytes": path.stat().st_size}))
except GpuboxError as e:
    print(json.dumps(e.to_dict()))
"""
# GATED's default selection at its pinned sha (read 2026-10-20)
STAGED = [{"name": "LICENSE", "bytes": 1061}, {"name": "config.yaml", "bytes": 399},
          {"name": "pytorch_model.bin", "bytes": 5905440}]  # fmt: skip


def stage_as(home: Path, tmp: Path, repo: str, sha: str, token: str = "") -> list[dict]:
    """The repo's default selection staged as weights.stage stages it, minus the upload (no AWS): one file at a time
    in a staging run under HOME's ~/.gpubox/staging, each checked against its pinned oid, with exactly `token` as the
    login. One line per file handed over, or the refusal's error."""
    r = subprocess.run([sys.executable, "-c", STAGE, repo, sha], cwd=REPO, env=hub_env(tmp, token) | {"HOME": str(home)},
                       capture_output=True, text=True, timeout=300, check=True)  # fmt: skip
    return [json.loads(x) for x in r.stdout.splitlines()]
```

  In `tests/integration/hub/test_gated_hub.py`, import `RELOGIN_FIX`, `STAGED` and `stage_as`:

```python
def test_staging_without_the_login_is_a_named_refusal_not_a_retry(gpubox_home, tmp_path):
    [refused] = stage_as(gpubox_home, tmp_path, *GATED)
    assert (refused["class"], refused["code"], refused["fix"]) == ("ship", "gated-repo", RELOGIN_FIX), refused
    assert not list((gpubox_home / ".gpubox" / "staging").glob("run-*"))  # the run went with the refusal


@needs_token
def test_staging_downloads_a_gated_repo_with_the_login_and_checks_each_oid(gpubox_home, tmp_path):
    assert stage_as(gpubox_home, tmp_path, *GATED, token=TOKEN) == STAGED
    assert not list((gpubox_home / ".gpubox" / "staging").glob("run-*"))
```

- [ ] **Step 2: Run them and expect failures.** `uv run --group dev pytest tests/unit/test_ship_errors.py -q 2>&1 | tail -5`:
  an ImportError (`RELOGIN_FIX`). The Hub file: the refusal is `hub-download` with "retry; the Hub may be rate
  limiting".
- [ ] **Step 3: Implement** in `ship/weights.py`. Import `GatedRepoError` and `RepositoryNotFoundError` with the other
  `huggingface_hub.errors`. Beside `DISK_FIX`:

```python
# M2b: the Hub refused the person's login while staging (access revoked, or logged out, since the approval's render)
RELOGIN_FIX = "plan again: gpubox plan checks your Hugging Face login's access first, and its refusal says what to do"
```

  In `download_error`, first, after `what = ...`:

```python
    if isinstance(e, RepositoryNotFoundError):  # GatedRepoError too: a retry won't change a refused login (W7)
        code = "gated-repo" if isinstance(e, GatedRepoError) else "model-not-found"
        return GpuboxError("ship", code, f"{what}: the Hugging Face Hub refused your login ({type(e).__name__})",
                           RELOGIN_FIX)  # fmt: skip
```

  Its docstring gains "a login the Hub refuses is ship's gated-repo or model-not-found (M2b);".
- [ ] **Step 4: Run them and expect PASS**, then `make lint`, `make test` and `make test-network`.
- [ ] **Step 5:** the main session commits `fix(ship): a Hub refusal while staging is gated-repo or model-not-found,
  not "retry" (M2b Task 3)`.

Skipped: the upload half (unchanged code, the existing T2s', W8).

---

### Task 4: The proof that no token is stored, passed or logged

**Brief:** make the smallest complete change. Two T1 tests, no product code expected. The first runs a gated
repo's whole deploy with the human's token as `HF_TOKEN`. That deploy is init, plan, deploy (filed) and
`gpubox approve` on a pty. The pty run does the approval's own Hub read, then the apply over a cloud of local files.
Its weights stage as Task 3 stages them. Then the test reads every file and output, and finds the token in none of
them (D1). The second test shows that an approval in a terminal without the login refuses before any write. **If the
scan finds the token, fix the code that wrote it, at its source. Never narrow the scan. Name the fix in the
commit.**

**Files:**
- Modify: `tests/integration/hub/test_gated_deploy_hub.py`

**Interfaces:**
- Consumes: Tasks 1-3. It also uses `tests/integration/local/test_approve.py` `_approve_on_pty` and `YES`, plus
  `tests/stand_in.py` `LocalCloud`. It also uses `gpubox.consent`, `gpubox.state` and
  `gpubox.ship.bundle.build`, plus `login.py`'s `HF_LOGIN`, `RECORDS_CHILD`, `hub_env` and `stage_as`.
- Produces: tests only.

- [ ] **Step 1: Write the tests** (they pass once Tasks 1-3 are in, and a failure is a leak or a broken path). Add these
  imports at the top of `tests/integration/hub/test_gated_deploy_hub.py` (`io`, `tarfile`, `from pathlib import Path`,
  `from gpubox import state`, `from gpubox.ship.bundle import build`, `from tests.helpers import NO_AWS`,
  `from tests.integration.local.test_approve import YES, _approve_on_pty`, `from tests.stand_in import LocalCloud`,
  and `HF_LOGIN`, `RECORDS_CHILD`, `STAGED`, `hub_env` and `stage_as` from `login`), then:

```python
def read_all(root: Path) -> dict[str, bytes]:
    """Every regular file under `root`, by its resolved path. Each is a test's small record; a big one fails the test
    unread."""
    paths = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]
    big = [str(p) for p in paths if p.stat().st_size > 16 << 20]
    assert not big, big
    return {str(p.resolve()): p.read_bytes() for p in paths}


def unpacked(data: bytes) -> dict[str, bytes]:
    """The code bundle's files, by name: the bundle the plan's request names and the apply uploads."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            f = tar.extractfile(m) if m.isfile() else None
            if f is not None:
                out[f"bundle:{m.name}"] = f.read()
    return out


def approver_env(tmp: Path, token: str = "") -> dict[str, str]:
    """What _approve_on_pty adds to this process's environment: hub_env's login and AWS files only."""
    return {k: v for k, v in hub_env(tmp, token).items() if k.startswith(("HF_", "AWS_"))}


def filed(home: Path, tmp: Path, cloud: Path, d: Path, outputs: list[str]) -> str:
    """init, plan and a filed deploy of GATED with the token, as an agent runs them; each output kept. The deployment."""
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    dep = ""
    for args, rc in ((("init", GATED[0]), 0), (("plan",), 0), (("deploy",), 3)):  # deploy files it: exit 3
        r = cli(home, tmp, *args, "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
        outputs.append(r.stdout + r.stderr)
        assert r.returncode == rc, (args, r.returncode, redact(r.stdout[-2000:]), redact(r.stderr[-2000:]))
        if args[0] == "init":
            dep = json.loads(r.stdout)["deployment"]
        if args[0] == "plan":
            assert json.loads(r.stdout)["hub_access"] == ACCESS  # the token was in use: no plan reads GATED without it
    return dep


@needs_token
def test_no_token_value_reaches_any_file_or_output_of_a_gated_deploy(gpubox_home, tmp_path, monkeypatch):
    """D1: gpubox never stores, passes or logs a token. After a gated repo's whole deploy, every file under HOME (all
    of ~/.gpubox: the pending plan, the events, plan.json, the ledger, the index, staging), the app dir, the cloud, the
    bundle's files and every output of every step are read, and none holds the token."""
    for k in (*HF_LOGIN, *NO_AWS):  # the approve child adds this process's environment to approver_env's
        monkeypatch.delenv(k, raising=False)
    cloud, d, outputs = tmp_path / "cloud", tmp_path / "app", []
    dep = filed(gpubox_home, tmp_path, cloud, d, outputs)
    [pending] = sorted(state.pending_dir(dep).glob("*.json"))
    seen = read_all(gpubox_home)  # the pending plan: approve uses it up
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud), "approve", "--json", module=RECORDS_CHILD,
                              env=approver_env(tmp_path, TOKEN))  # fmt: skip
    outputs.append(out)
    assert rc == 0, redact(out[-2000:])
    assert f"access: {LINE}" in flat(out)  # the card the person approved
    assert stage_as(gpubox_home, tmp_path, *GATED, token=TOKEN) == STAGED
    seen |= read_all(gpubox_home) | read_all(d) | read_all(cloud) | unpacked(build(d / "app").data)
    for path in (pending, state.events_path(dep), state.ledger_path(dep), state.plan_path(dep)):
        assert str(Path(path).resolve()) in seen, path  # the scan read the records it must
    seen |= {f"output of step {i}": o.encode() for i, o in enumerate(outputs)}
    needles = (TOKEN.encode(), TOKEN[-12:].encode())  # the whole token, and its end (a value cut short)
    leaks = sorted(where for where, data in seen.items() if any(n in data for n in needles))
    assert leaks == [], f"a token value is in: {leaks}"


@needs_token
def test_an_approval_without_the_login_refuses_before_any_write(gpubox_home, tmp_path, monkeypatch):
    """W1 and Review Focus 2: the person approves in a terminal with no Hugging Face login. gpubox approve renders the
    plan again, which reads the Hub with that terminal's login, so it refuses gated-repo and nothing is applied."""
    for k in (*HF_LOGIN, *NO_AWS):
        monkeypatch.delenv(k, raising=False)
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    filed(gpubox_home, tmp_path, cloud, d, [])
    rc, out = _approve_on_pty(gpubox_home, [YES], str(cloud), "approve", "--json", module=RECORDS_CHILD,
                              env=approver_env(tmp_path / "terminal"))  # fmt: skip
    assert rc != 0 and "gated-repo" in out, redact(out[-2000:])
    assert LocalCloud(cloud).live() == set()  # no resource made
```

  If `gpubox deploy` through `records_child` stops before its plan, file the plan in-process instead (no test ran
  `deploy` there before). Do it as `test_approve.py`'s `_records_deploy` does
  (`consent.write_pending(targets.make_plan(...))` with `HF_TOKEN` set by `monkeypatch.setenv`), and keep the rest.
  Say so in the report.
- [ ] **Step 2: Run them.**
  `uv run --group dev --group models pytest -m network tests/integration/hub/test_gated_deploy_hub.py -q -rs 2>&1 | tail -15`:
  4 passed with the token in `.env`. Without it, all 4 skip with `set GPUBOX_TEST_HF_TOKEN in .env (see
  .env.example)`. Then `make lint`, `make test` and `make test-network`.
- [ ] **Step 3:** the main session commits `test(hub): no token value in any file or output of a gated deploy (M2b Task
  4)`.

Skipped: the same scan through `gpubox ui` (one apply path with `gpubox approve`, `consent.run_claimed`).

---

### Task 5: The skill and the docs

**Brief:** make the smallest complete change. Say what M2b changed where the agent and the person read it,
in plain English. No model name in `skills/` or `README.md`.

**Files:**
- Modify: `skills/gpubox-deploy/SKILL.md`, `README.md`, `docs/specs/2026-10-11-gpubox-interfaces.md`,
  `docs/specs/2026-10-11-gpubox-design.md`, `docs/product-decisions.md`, `docs/verification.md`

**Interfaces:**
- Consumes: Tasks 1-4's codes, fixes and the `access:` line.
- Produces: docs only.

- [ ] **Step 1: The skill.**
  - Replace the bullet "A gated repo inits with a `gated-repo` warning, and `plan` refuses it. Stop there." with:
    "- A gated or private Hub repo works when the person's own Hugging Face login on their machine can read it. `hf
    auth login` writes a login that every gpubox process reads, `gpubox approve` and `gpubox ui` included; `HF_TOKEN`
    works only if it is set where those run too. Without access, `init` and `plan` refuse `gated-repo` (a private
    repo: `model-not-found`). Relay the `fix` and stop: the person requests access in their browser (a manual approval
    can take days) and logs in themselves. Never ask for a token, never run `hf auth login`, never set `HF_TOKEN`, and
    never write a token into any file. The card's `access:` line names the repo's gating and licence; gpubox refuses
    nothing by licence, so relay the line and let the person decide. A deployment stages one repo, and endpoints never
    get a token, so an app whose code loads a second repo at run time can't."
  - In init's JSON paragraph, "`warnings` (stop on `gated-repo`)" becomes "`warnings`".
  - `uv run --group dev pytest tests/unit/test_skill.py tests/unit/test_no_model_specific_code.py -q 2>&1 | tail -3`:
    passes.
- [ ] **Step 2: The README.** Line 20 says "any public, ungated Hugging Face model". It becomes "any Hugging Face
  model your own Hugging Face login can read (public, gated once you have access, or private)". The sandbox
  paragraph's last
  sentence becomes "The Hub client reads your Hugging Face login (`HF_TOKEN`, or `~/.cache/huggingface/token`), which
  gated and private repos need; gpubox never stores, passes or prints it."
- [ ] **Step 3: The interfaces doc.**
  - Section 2's `ship` row gains `gated-repo` and `model-not-found` ("the Hub refused the login while staging (M2b):
    plan again").
  - After the class table, a bullet: "**Gated and private Hub repos (M2b):** read with the login huggingface_hub finds
    on the machine that runs gpubox (`HF_TOKEN`, then `hf auth login`'s file); gpubox passes, stores and logs no token.
    `gated-repo`: a gated repo that login can't read, checked with `HfApi.auth_check` on every Hub read (init, train
    init, plan, recommend, and both renders of the approving process); its fix names the repo's page and `hf auth
    login`. `model-not-found`: not on the Hub, or private and that login can't read it."
  - Section 3's `plan --json` fields gain: "`hub_access`: a gated or private repo's `{gated: "auto" | "manual" | null,
    private, licence}` (M2b), hashed; the plan text and the card print it as `access: gated (manual approval), licence
    <name>; ...`. A public, ungated repo's plan has no such key."
  - `init --json`'s `gated`: "true for a gated repo your login can read (without access, init refuses `gated-repo`)".
- [ ] **Step 4: The design doc.**
  - :97: "A gated repo stops here with the fix "gated repos need the stager (M2)"." becomes "A gated repo the person's
    Hugging Face login can't read stops here with `gated-repo`, and a private one with `model-not-found` (M2b)."
  - :105: "In M1a, ungated repos are staged from the CLI host through huggingface_hub." becomes "Repos are staged from
    the CLI host through huggingface_hub, gated and private ones with the person's own Hugging Face login (M2b)."
  - :107 becomes "Who stages gated weights is decided (M2b, human 2026-10-20): the person's machine, with their own
    login; gpubox stores no token. A stager for repos too large for the person's machine waits for a user who needs
    one. Endpoints run as `gpubox-runtime`, which has no secrets and no S3 write, and never get a token."
  - :338 becomes "No HF token is stored (M2b, human 2026-10-20): gated and private weights are staged from the
    person's machine with their own login, so there is no secret, no `bootstrap print` command for one, and no token
    in endpoint containers."
  - :359: "The repo is gated and the stager isn't available" becomes "The repo is gated or private and the person's
    login can't read it".
  - :475's "the Processing-job stager with Secrets Manager (M2 decides who stages gated weights)" becomes "gated and
    private repos from the person's own login (M2b; a Processing-job stager waits for a user who needs it)".
  - :151 and :154 (EKS) stay: M4 decides its own gated rule.
- [ ] **Step 5: product-decisions**, in the M2b section, add:
  - "**Built as (worker's rulings, the plan's W1-W12):** the access check is in `hub.fetch` (every Hub read); no
    access refuses at init too (W2); `start`, `stop`, `idle`, `down` and the benchmark approval's render plan what is
    deployed and read no Hub, so they don't check; `recommend --benchmark` checks when it is filed, through recommend's
    own detect (W3, R2); `hub_access` only for gated or private repos, hashed (W5); no T2 (W8)."
  - "**Known limits:** a pipeline that loads a second repo at run time can't (one repo is staged, and endpoints never
    get a token); the card shows no staged size for the default selection (the scoping doc's Q10 assumed it did; a
    follow-up); EKS's gated rule is M4's; `HF_TOKEN` must be set where `gpubox approve` or `gpubox ui` runs too, which
    `hf auth login` avoids."
- [ ] **Step 6: verification.md.**
  - Under Variables: "`GPUBOX_TEST_HF_TOKEN` and `GPUBOX_TEST_HF_PRIVATE_REPO` (optional, M2b): the human's own
    Hugging Face read token, and their tiny private repo (`<user>/<name>`), for the gated and private repo tests in
    integration/hub. Personal data: `.env` only, which the guard checks. Without them those tests skip."
  - Under Integration/hub: "The gated and private repo tests (`test_gated_hub.py`, `test_gated_deploy_hub.py`) run
    each Hub read in a child with exactly the login the test gives it (`tests/integration/hub/login.py` `hub_env`): the
    token as `HF_TOKEN`, or none, and an `HF_HOME` of its own. Never run them with `--showlocals`: a failure would
    print the token."
  - The one-time setup, as this plan's "Before the token tests run" gives it.
- [ ] **Step 7:** `make lint 2>&1 | tail -3` (the account-info guard reads the docs too). The main session commits
  `docs: M2b in the skill, the specs and the decisions (M2b Task 5)`.

Skipped: `docs/progress.md` (the main session's, at merge).

---

### Task 6 (END OF BRANCH, MAIN SESSION, $0, no AWS): the token tests, coverage, and no T2

**Brief:** the main session runs this. It needs the human's one-time setup (D3). It makes no AWS call.

**Files:** none (`docs/progress.md` at merge).

**Interfaces:**
- Consumes: Tasks 1-5. Also `.env`'s `GPUBOX_TEST_HF_TOKEN` and `GPUBOX_TEST_HF_PRIVATE_REPO`.
- Produces: the merge.

- [ ] **Step 1: The setup is there.** Without printing either value:
  `uv run --group dev python -c "from dotenv import dotenv_values, find_dotenv; v = dotenv_values(find_dotenv(usecwd=True)); print(bool(v.get('GPUBOX_TEST_HF_TOKEN')), bool(v.get('GPUBOX_TEST_HF_PRIVATE_REPO')))"`
  prints `True True`.
- [ ] **Step 2: The offline gate.** `make lint 2>&1 | tail -3` and `make test 2>&1 | tail -8`: both pass.
- [ ] **Step 3: The Hub suite with coverage.**
  `COVERAGE_FILE=build/hub.coverage uv run --group dev --group models pytest -m "network and not parity" tests/integration/hub --cov --cov-fail-under=0 --cov-report= -rs 2>&1 | tail -15`:
  all pass, and no `test_gated_*` test is in the skip list.
- [ ] **Step 4: Every M2b line runs in a test.**
  `uv run --group dev coverage combine -q --keep --data-file=build/m2b.coverage build/unit.coverage build/local.coverage build/hub.coverage`,
  then
  `uv run --group dev coverage report -m --data-file=build/m2b.coverage --include='src/gpubox/detect/*,src/gpubox/plan.py,src/gpubox/ship/weights.py,src/gpubox/targets/__init__.py' 2>&1 | tail -10`:
  none of the lines Tasks 1-3 added is in the Missing column. A file below 95% here only for lines the T2s run (the S3
  calls in `ship/weights.py`) waits for the next `make coverage` (W8).
- [ ] **Step 5: No T2 (W8).** For the record only, `uv run --group dev python -m tests.t2_select --base main 2>&1 | tail -3`
  ($0, it runs nothing) prints what it would select. Note the count in progress.md with W8's reason, and run none of
  them.
- [ ] **Step 6: The scope-less 403, once by hand.** The human makes a second fine-grained token that lacks "Read
  access to contents of all public gated repos you can access". They log in with it under a scratch `HF_HOME` (`hf auth
  login`, never in `.env` or any file in the repo; the scratch `HF_HOME` is deleted after, and the shell has no `HF_TOKEN` set, which would override the login). With that `HF_HOME`, `gpubox init pyannote/segmentation-3.0 --dir <scratch>
  --json` should refuse `gated-repo` with `hub.TOKEN_FIX`. Note the code in progress.md, then delete the scratch
  `HF_HOME` and the token.
- [ ] **Step 7:** merge. The main session commits `docs(progress): M2b merged` with the token tests' result and the
  coverage line.

---

## Self-review notes

**Spec coverage:**
- D1 (the person's machine stages, with their own login, and no token anywhere): Task 1, Task 3 and Task 4. Task 1's
  login is huggingface_hub's, never gpubox's. Task 3 is the staging. Task 4 is the scan of every file and output.
  The existing guards (`[env]`, the render lint, the bundle scan, `redact`) stay, and the leak test runs through the
  whole deploy path.
- D2 (show "gated (auto or manual), licence <name>", refuse nothing by licence, re-check on every plan): Task 2 and
  Task 1. Task 2 puts the line on both surfaces and in `gpubox plan`, and no code reads the licence but the card.
  Task 1 adds `test_every_read_checks_the_login_again`, and the check in `fetch` behind both of the approval's
  renders. W3 says what "every plan" covers.
- D3 (the human's account, `.env` only, python-dotenv): Task 1 Step 1 (the keys in `.env.example`, blank), `login.py`
  (read through `tests/testenv.py`), and "Before the token tests run".
- The brief's T2 question: W8, no T2 and no staging into the test bucket, with the reasons.

**Names used across tasks:**
- Task 1: `hub.LOGIN`, `hub.PRIVATE_FIX`, `hub.access_fix`, `hub.licence_of`, `HubMeta.approval`, `.private`,
  `.licence`. Also `login.REPO`, `RECORDS_CHILD`, `HF_LOGIN`, `GATED`, `MANUAL`, `TOKEN`, `PRIVATE`, `needs_token`,
  `needs_private`, `hub_env`, `cli`, `detect_as`.
- Task 2: `hub.access_of`, `plan.build_plan(access=)`, `plan.access_text`, the plan key `hub_access`.
- Task 3: `weights.RELOGIN_FIX`, `login.STAGE`, `login.STAGED`, `login.stage_as`.
- Task 4: `read_all`, `unpacked`, `approver_env` and `filed`, local to `test_gated_deploy_hub.py`.

Each is defined in the task that produces it, with the signature later tasks use.

**Facts this plan rests on, and where they come from:**
- pyannote/segmentation-3.0 at `e66f3d3b9eb0873085418a7b813d3b369bf160bb`: gated `auto`, licence `mit`, a `custom`
  task, and a default selection of LICENSE (1061 bytes), config.yaml (399) and pytorch_model.bin (5905440). Read from
  the Hub's public listing on 2026-10-20.
- meta-llama/Llama-3.2-1B: gated `manual`, licence `llama3.2` (the same read).
- The Hub's answers to an anonymous and to an unknown token (W10): curl on 2026-10-20.
- `HfApi.auth_check` makes one GET to `/api/models/<repo>/auth-check` and raises GatedRepoError or
  RepositoryNotFoundError (huggingface_hub 2.2, `hf_api.py:11813`).

**Risks left:**
- The tests pin the pyannote repo's licence and its files' sizes. They are pinned to a commit. But the gating and
  the model card's licence are read at that commit or live. If the repo's owner changes its gating, two assertions
  move.
- Without the human's setup, the token tests skip and M2b's happy paths are proven only by the unit tests. Task 6 runs
  them before the merge.
- `gpubox deploy` has never run through `records_child`. Task 4 names the fallback.

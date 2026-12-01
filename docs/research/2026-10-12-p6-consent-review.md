# P6 consent design: independent review (2026-10-12)

Reviews `docs/research/2026-10-12-p6-consent-design.md` ("the design"). It's a design-review checklist, not an exploitation exercise. It was done read-only: no AWS calls, no sandboxes, no tests, and no edits to the design.

**What I checked against code or primary docs:**
- **Runtime role.** `gpubox-runtime` has no S3 writes (`gpubox.yaml:49-84` in the worktree). It can `logs:CreateLogGroup` under `/aws/sagemaker/*` and `cloudwatch:PutMetricData` on `*`. So "only the operator writes the bucket" (3.3) holds.
- **Read-denies follow symlinks.** srt mounts each `denyRead` where the path really is, so the deny holds under every name that leads there (srt `README.md:559`). This devbox's `$HOME` is `/home/<user> -> /local/home/<user>`. srt handles that, and N20's `$HOME`-versus-passwd check would not catch it.
- **srt can deny everything and re-allow parts.** It supports `denyRead: ["/"]` with `allowRead` carve-outs (`README.md:561`, `:898`).
- **Projects live outside home here.** They sit under `/workplace/<user>` (mode 755), not under `~`.

Severity means how much the finding weakens the boundary, or how likely the friction is to make users turn the boundary off. **High:** fix before building. **Medium:** fix in the design. **Low:** wording or a test detail.

---

## 1. Threat model

**T1 (high). The read policy is a deny-list on a runtime that allows reads by default.** Sections 2.1, C1 and N20.
- **The gap.** C1 promises the box can't read "any credential that leads to the operator or to any principal with writes". But the policy denies only `~`, the passwd home, temp dirs and the files the AWS config chain names. Everything else stays readable:
  - other project and data trees outside home (on this devbox, every project under `/workplace/<user>`).
  - credential files inside the project root itself (`.env`, service keys, `*.pem`).
  - mounted volumes.
- **Why it matters.** A static key in any of those places defeats rows 1 to 3 of 1.6. Enumerating known files can't establish C1.
- **Mitigation.**
  - Generate `denyRead: ["/"]` with `allowRead` carve-outs for system dirs, the project roots, the gpubox install, the agent install and the Node runtime. srt supports this (`README.md:561`, `:898`).
  - Have human-side `doctor` list the trees that the user owns and the probe box can still read.
  - Have `gpubox agent setup` flag credential-shaped files under the project roots, and offer to read-deny them.
- **Add to 8.1:** "Credentials stored inside your project are readable by your agent. Keep keys out of the project, or let `gpubox agent setup` hide the files it finds."

**T2 (high). The devcontainer box's own definition is writable from inside it.** Sections 2.5 and 5.2 ("source label").
- **The gap.**
  - `gpubox agent setup --devcontainer` patches `.devcontainer/devcontainer.json` in the project, and the container mounts the project read-write.
  - So the agent can change the mounts and firewall that the IDE applies, as the human, at the next rebuild. The broker would still label that box's proposals "from your agent box".
  - The devcontainer also gets none of srt's mandatory write-denies (`.vscode`, `.git/hooks`, `.claude/*`) or the N5 additions.
- **Mitigation.**
  - Keep the box definition outside the project, in a file gpubox owns under `~/.gpubox/box/<id>/`, or mount `.devcontainer/` read-only inside the container.
  - Record the config's hash at setup. Label proposals "box config changed: boundary unknown" when the hash differs.
  - Mount the N5 paths and srt's mandatory list read-only in the container.
  - Add `.devcontainer/` to the srt policy's `denyWrite`, since a human may reopen an srt project in a container.
- **If any of this isn't done, add to 8.1:** "A devcontainer box's configuration lives in your project, and your agent can change it."

**T3 (high). The approval command itself may resolve to an agent-written file.** Sections 2.2 step 3, TA2 and 8.1 item 2.
- **The gap.**
  - The design tells the human to run `gpubox approve` "in any terminal outside the box", and that terminal is often in the project directory.
  - If the project's virtualenv is active, or project-local bin dirs are on `PATH`, the bare name can resolve to a file under a box root.
  - TA2 is checked only by the broker at start, not by whatever binary the human types.
  - This targets asset 3, the approval act.
- **Mitigation.**
  - Make the browser tab the broker opened the primary approval path.
  - Have setup print the approve command with the install's absolute path.
  - Have `doctor` warn when `command -v gpubox` resolves under a box root in the current shell.
- **Add to 8.1 item 5:** "Run `gpubox approve` from a shell where the project's environment is not active."

**T4 (medium). The broker pre-creates box paths, which breaks rule 5.3.5.** Sections 2.1 ("Paths must exist on Linux") and 5.3 rule 5.
- **The gap.** The broker creates the box home's `.claude/` and `.claude.json`, its tmp dir and the outbox "before every launch". Those paths are box-writable and persist from the last session. So these are human-side writes under box-writable paths, which rule 5 forbids.
- **Mitigation.**
  - Create them only with the rule-5 primitives: `mkdirat` or `openat` from a `dir_fd` on the gpubox-owned parent, with `O_NOFOLLOW|O_EXCL`.
  - Replace any entry that isn't the expected regular file or directory, and never truncate or chmod through a name.
  - Either do that, or state this as the one exception, with those rules.
  - Cover it in test 10.1-5.

**T5 (medium). C8 is a deny-list, but 2.2 and test 10.1-8 describe an allowlist.** Sections C8, 2.2 step 1.6 and 4.1.
- **The gap.** A named deny-list misses tokens it doesn't name, such as other cloud CLIs and package-registry tokens.
- **Mitigation.**
  - Restate C8 as "only the variables on gpubox's allowlist reach the box", and list that allowlist.
  - Launch srt itself with the allowlisted environment, not only the inner command. srt's proxy runs outside the box and parses everything the box sends (see T11).

**T6 (medium). The guard Deny stops new actions, not wider resources.** Section 3.2, `NothingElseEver` ("a policy attached later can't widen this role").
- **The gap.**
  - A NotAction Deny blocks actions outside the list. It doesn't stop a later-attached policy, such as a broad managed policy an admin adds, from granting the listed actions on `*`.
  - That would widen `sagemaker:InvokeEndpoint` to non-gpubox endpoints, `logs:FilterLogEvents` to every log group, and `bedrock:InvokeModel` to any model. The last one is uncapped spend, and the 8.2 Bedrock clause relies on it not happening.
- **Mitigation.**
  - Add resource-scoped Denies with `NotResource`:
    - `InvokeEndpoint` outside the `gpubox-*` endpoint and IC ARNs.
    - `FilterLogEvents` outside the gpubox log groups.
    - `bedrock:Invoke*` and `GetInferenceProfile` outside `BedrockModelArns` plus `AgentModelArns`.
    - `DescribeModel` and `DescribeInferenceComponent` outside `gpubox-*`.
  - Have T0 check that these Denies exist.
  - Reword the comment to "can't add actions to this role".

**T7 (medium). The agent session can be used off the machine.** Sections 4.6, 7 and 8.1 item 9.
- **The gap.**
  - Section 7 admits that anything readable can leave over allowed domains, and that includes `creds.json`.
  - While the broker runs, a fresh copy is available every 20 minutes. Read and invoke access from elsewhere therefore continues for the life of the broker.
  - 8.1 frames the residual only as "up to 1 h after the broker exits".
- **Mitigation.**
  - Use `DurationSeconds=900`, the STS minimum, and refresh every 5 minutes. That cuts the post-exit residual to 15 minutes.
  - Keep `RoleSessionName=gpubox-agent-<box-id>` for CloudTrail attribution.
  - Offer an opt-in `aws:SourceIp` condition for users with a stable egress address.
- **Replace 8.1 item 9 with:** "While `gpubox agent` runs, an agent can copy its session out of the box. That agent can then use its read and invoke access from elsewhere, until 15 minutes after you exit."

**T8 (medium). Approval integrity when several plans are pending.** Sections 5.4 steps 1 and 6, 5.5 and 2.2 step 2.
- **The gap.**
  - Up to 20 plans can be pending.
  - The human is steered by a hash the agent quotes in chat.
  - "Matches your agent's plan" is relative to the agent's own claim.
  - Long env or file lists can push resources and cost off the first screen.
- **Mitigation.**
  - Show one plan at a time, oldest first, selected by deployment and command, never by a quoted hash.
  - Diff against the currently deployed state.
  - Put cost and any `Delete*` request in the first lines, and cap long lists with "+N more".
  - Lower the pending cap per box to about 3.
  - Render desktop notification text (5.4 step 6) only from the pending record.
  - Add the display test in X5.

**T9 (low). Look-alike characters.** Sections N6 and 6 item 5.
- **The gap.** N6 covers control and bidi characters only.
- **Mitigation.** Restrict deployment IDs, resource names and env var names to ASCII. Show non-ASCII in values and file names as escapes, with a flag.

**T10 (low). The box home persists across sessions.** Sections 5.1 and 2.2.
- **The gap.** `~/.gpubox/box/<id>/home` carries whatever an injected session left there (shell rc files, agent settings, installed tools) into every later boxed session. It doesn't break the boundary, but it is a way to persist.
- **Mitigation.** Offer `gpubox agent --fresh`.
- **Add to 8.1:** "The box's home persists between sessions. Whatever your agent leaves there is still there in the next session."

**T11 (low). srt's proxy is a human-side process the box talks to.** Sections TA3 and 1.4.
- **The gap.** The domain proxy and socat run outside the box, as the human.
- **Mitigation.** Name them in TA3 and in 1.4's escape list. Make sure they inherit no AWS or token variables (T5).

**T12 (low). The human's own git commands on an agent-written repo.** Section 8.1 item 2.
- **The gap.** srt denies `.git/hooks` and `.git/config`, but git reads more repository files than those.
- **Mitigation.** Add "your own git commands in the project" to the list in item 2, without claiming more coverage.

## 2. Claims

**C1 (high). The 8.2 claim omits the largest residual: agent-written files the human runs.** Sections 0 and 8.2, versus 8.1 items 2 and 5 and T3.
- **The gap.** "It can't create, change or delete anything in your AWS account" reads as a statement about the user's account. But the most common daily actions run agent-written content with the human's full credentials: tests (including `conftest.py`), `make`, scripts, a devcontainer rebuild, and an unboxed agent.
- **Proposed replacement for 8.2 and the 0 summary** (C2 to C4 explain the other changes):

> When your coding agent runs inside `gpubox agent`, its own AWS access lets it plan, watch and call your gpubox deployments, and nothing else. It can't create, change or delete anything in your AWS account, and with the default `wake = "start"` its calls can't scale a deployment up from zero. Each change waits until you approve the plan gpubox shows you, in your own terminal or browser. You approve agent-written code by its file list and hash. After you approve it, it runs with the `gpubox-runtime` role's access. Apart from small request and logging charges, your agent can cause two kinds of spend. The first is traffic to deployments you approved, until the warm window you chose ends. The second is per-token charges on any Bedrock models you let it call. This protects your AWS account from the agent's own access. It does not protect your machine. Anything you run from the project yourself runs with your full access: tests, `make`, scripts, a devcontainer, or an agent started without `gpubox agent`. Run `gpubox doctor` in your own terminal to check the box policy and AWS roles on this machine.

**C2 (medium). "The only spend your agent can cause" is too strong.** Sections 8.2 and 7.
- **The gap.** Section 7 lists CloudWatch Logs ingestion and SageMaker data processing. The Bedrock clause also depends on T6.
- **Fix.** Use "Apart from small request and logging charges" (wording in C1), and land the T6 Denies.

**C3 (medium). "Approve that exact plan" overstates what the human reviews.** Sections 8.2 and 5.5, versus 8.1 item 7.
- **The gap.** The plan carries agent-written code that the human sees only as a file list and a sha. Once approved, that code reads the whole bucket, writes logs and metrics, and, with `network = "open"`, can send data out.
- **Fix.** Use the "You approve agent-written code by its file list and hash" sentence in C1.

**C4 (medium). "Check that this holds" overstates `doctor`.** Sections 8.2 and 2.7.
- **The gap.** Human-side `doctor` tests the generated policy in its own probe box, plus the IAM setup. It can't confirm that the agent the human is talking to was started in a box. It also can't test for srt or kernel bugs, the project-file gap or browser automation (TA1).
- **Fix.**
  - Use "to check the box policy and AWS roles on this machine".
  - Point to the per-plan source label on the consent page.
  - **Add to 8.3:** "`gpubox doctor` proves your agent is sandboxed" and "agent-written code is reviewed before it runs".

**C5 (medium). The claim must wait for its spikes, and the macOS sentence hints where the design needs a limit.** Sections 8.2 and 11.1 (S4, S5, S2, S3).
- **The gap.**
  - "Can't scale anything up" holds only if S5 passes. 11.1 already says the clause drops otherwise. 8.2 should say it ships only after S4 and S5 pass.
  - The macOS add-on reads as a usage tip.
- **Fix.** Replace it with: "On macOS, until gpubox's macOS checks pass, the boundary is partial. Approve in the browser, and sign in to AWS with `aws sso login` rather than keychain-backed tools."

**C6 (low). Absolute wording elsewhere.**
- **1.6 rows 1 to 3** say "Blocked". They hold only if C1 holds (T1). Use "Blocked if the box policy's read denies are complete (C1)".
- **4.2:** "which srt enforces (C1)" should be "which the box policy is meant to enforce. T0 checks it".
- **The 3.2 comment:** see T6.
- **Q1:** "the only one that holds for SSO users" should be "the only one that can hold for SSO users, if the box contract holds".

## 3. Tests

**X1 (medium). 10.1-10 would pass with the weak prefix lint.** Sections 10.1-10 and 5.4 step 2.
- **The gap.** `gpubox-other-abc123` doesn't share the deployment's prefix, so a `gpubox-<id>-*` lint also refuses it, and the test can't tell the strong lint from the weak one.
- **Fix.** Add the case the lint exists for: a ledger record for a deployment whose ID starts with `<id>-`. Assert that `plan_down` refuses it.

**X2 (medium). The 10.1-6 template checks are partly self-referential.** Section 10.1-6.
- **The gap.**
  - The NotAction set must equal the union of Allows, and the Allows must equal `AGENT_ACTIONS` in code. One change that adds a write to all three passes every check.
  - The write-pattern list also misses verb families: `Start*`, `Stop*`, `Set*` (beyond `SetAlarmState`), `Attach*`, `Enable*`, `Disable*`, `Modify*`, `Send*`, `Associate*`, `Copy*`, `Import*`, `Restore*`, and other `Invoke*` actions.
- **Fix.**
  - Freeze a golden list of agent actions in the test file, separate from the code registry.
  - Assert every action matches a read-only verb allowlist (`List*`, `Describe*`, `Get*`, `Filter*`, plus the named invokes).
  - Keep the T2 simulator as the real check.
  - If T6 lands, assert the `NotResource` Denies exist.

**X3 (medium). C7 and C9 have no test.** Sections 10.1-1, C7 and C9.
- **The gap.** Test 1 checks writes to `.git/hooks`, `.envrc`, settings and `state/`. It doesn't try writing to the gpubox install, srt, Node or bwrap, the agent install, or `~/.gpubox/box/<id>/srt.json`.
- **Fix.** Add those write probes, each with its unboxed positive control.

**X4 (medium). TOCTOU covers render-to-click only.** Sections 10.2-2 step 5 and 5.6 ("During the apply").
- **The gap.** Nothing tests that the upload uses the snapshot. An apply that re-read files after the re-render would pass.
- **Fix.** Edit `app/` between the re-render and the upload, through a test hook or a slow-upload fixture. Assert that the S3 object's sha equals the approved bundle sha.

**X5 (medium, missing test). Display completeness.** Sections 5.5 and T8.
- **Fix.** For every request kind, and for long lists, assert that the (action, resource) pairs printed by `gpubox approve` and shown on the consent page equal `P.requests`. Nothing that applies may go unshown.

**X6 (low). The environment tests can pass vacuously.** Sections 10.1-1 and 10.1-8.
- **The gap.** "None of the C8 variables" proves nothing unless the launcher's environment has them set.
- **Fix.** Seed every C8 variable plus a random canary in the launching environment. Assert exact equality with the allowlist, for srt's process as well (T5).

**X7 (low). The 10.1-4 race test can pass without ever racing.**
- **The gap.** "The walk must never escape" passes if the swap never lands mid-walk.
- **Fix.** Count the refusals the swap causes. Fail, or skip with the reason, when the count is 0.

**X8 (low). The 10.1-13 XSS test needs a positive control.**
- **Fix.** Serve the same payloads on a deliberately unescaped test page, and show the detector fires there.

**X9 (low). Isolate the cause in the 10.2-4 instance-cap test.**
- **Fix.** Make the out-of-list call identical to the in-list call except for the instance type (same name pattern, tags, Region and session policy). Then the AccessDenied can only come from the cap.

**X10 (low). Probes for T1.** Section 10.1-1.
- **Fix.** Add canaries in a sibling tree outside home and in a `.env` file in the project (once it's denied). Add a read probe through the second spelling of a symlinked home.

## 4. Usability (the "as simple as HF Spaces" goal)

**U1 (high). The boxed agent starts without the user's setup.** Sections 2.2 ("First run in the box") and Q11.
- **The friction.** The user signs in again, and the box has no MCP servers, plugins, memory or global instructions. The boxed agent feels worse, so users go back to plain `claude`, which turns the boundary off without anything stopping them.
- **Fix.** Take Q11 (b), plus a one-time import step in `gpubox agent setup` that lists what it did not import and why.

**U2 (high). Linux setup needs root installs, and the design understates the step count.** Sections 2.1 and 0 ("5 setup steps against 4").
- **The friction.** Setup needs `bubblewrap`, `socat` and ripgrep, which AL2023's repositories lack. It needs Node.js 22.12 or later, for a Python CLI. Ubuntu 24.04 may need an AppArmor change. Counting the in-box sign-in, the `~/.claude` import and the SSH port forward, a realistic count is 7 to 9 actions, most of them on first run.
- **Fix.**
  - Run one preflight that prints one copy-paste line per distro.
  - Use the agent's bundled ripgrep by default.
  - State the honest count.

**U3 (medium). The default egress allowlist blocks normal agent work.** Section 2.1.
- **The friction.** The allowlist blocks docs, web search and MCP hosts. The design itself says the allowlist is hygiene, not the boundary.
- **Fix.** Default to open public egress with every local and sign-in deny kept (today's `--open-network`), and make the allowlist opt-in.

**U4 (medium). git over SSH and Docker don't work in the box.** Section 2.8.
- **The friction.** Agents that push, or that build own images (M1b), break.
- **Fix.**
  - Have the failure message name the fix: HTTPS with a fine-grained token.
  - Plan a consented, human-side image build for M1b.

**U5 (medium). `wake = "start"` makes shared links go to sleep.** Section 3.6.
- **The friction.** After the window, callers get 400 until the owner approves `start`. HF Spaces wake on visit, so this default surprises anyone who shares a link.
- **Fix.** At first deploy, ask "Will others call this?". If yes, set `wake = "traffic"` with a window and show the maximum cost.

**U6 (medium). Every lifecycle command needs a click in another window, including `stop`.** Sections 5.2 and 2.2.
- **The friction.** The agent can't even stop a costly deployment.
- **Fix (opinion).** Offer a setting that lets the broker apply spend-reducing `stop` plans for deployments without external callers. The broker renders and checks them, so the decision stays human-side.

**U7 (medium). The headless SSH flow takes three steps per session.** Section 2.4.
- **The friction.** A port forward, a second SSH session, then a printed token link.
- **Fix.** Make `gpubox approve` in a second pane the documented default on SSH, and keep the UI optional.

**U8 (low). macOS users get "partial", browser-only approval, and a confusing label.** Sections 4.4 and 8.2. Keychain-backed aws-vault and Granted are common on Macs.
- **Fix.** Give one recommended path and say why.

**U9 (low). IDE agents (Cursor, VS Code) need Docker and a devcontainer.** Section 2.5. With T2 unfixed, they also get a weaker box.
- **Fix.** Say so in the setup output.

**U10 (low). Papercuts.**
- **Agent auto-update.** It can't write its install dir from inside the box.
- **Leftover placeholder files.** bubblewrap's empty placeholder files (`.envrc`, `.claude/settings.json`) can stay in the project after a crash and show up in `git status` (2.1).
- **Fix.** Clean them up at the next launch with the rule-5 primitives, and add both to the 2.8 failure table.

---

**Counts:** high 6 (T1, T2, T3, C1, U1, U2), medium 19, low 13.

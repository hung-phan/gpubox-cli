# P6: Consent as a Real Boundary Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make consent a boundary without MFA. The coding agent runs inside an agent box (`gpubox agent -- claude`, srt by default). The box holds only a new `gpubox-agent` IAM role (plan, observe, invoke). A human-side broker is the same process as `gpubox ui`. The broker renders every plan itself, from files it reads safely, and shows it. The broker alone assumes the operator role `gpubox`, for exactly the plan the human approved.

**Architecture:**
- **Two sides, one filesystem.** `~/.gpubox` splits into `state/` (the box reads it), `private/` (the box can't see it), `exchange/<box-id>/` (the box writes only its `outbox/`) and `box/<box-id>/` (the policy and the box's home). The box is srt with a generated, deny-all-reads policy and a C8 environment allowlist. The human side reads box-writable files through one no-follow `dir_fd` reader (`gpubox/box/safe_read.py`). It never writes under a box-writable path.
- **Plans cross as proposals, never as approvals.** The in-box CLI writes a 4 KiB, schema-checked proposal and exits 3. The broker re-renders with its own `gpubox-agent` session. It snapshots the bundle bytes into `private/bundles/`, and stores a pending record with a nonce. It approves only from `private/`. The apply re-renders with the same carried inputs. It assumes `gpubox` with a plan-hash session name, tags and (after S8) a per-deployment session policy. Then it uploads the snapshot.
- **IAM enforces it.** Bootstrap `0.8-draft` adds `gpubox-agent` (a guard `Deny` with `NotAction`, three `NotResource` Denies). It denies the agent role and `AgentPrincipals` in the operator trust on `aws:PrincipalArn`. It trims unused operator actions and caps instance types. `wake = "start"` plus a warm window (two scheduled actions) means an invoke can't start spend.

**Tech Stack:** Python 3.10+ (typer 0.27, rich 15, boto3/botocore 1.43, starlette 1.7, uvicorn 0.54, httpx 0.28, jsonschema 4.26, huggingface_hub 2.2). PyYAML 6 is made explicit in the `dev` group for the template test. The dev kit is pytest 9 with xdist and coverage, ruff and pyrefly. Box runtime: Anthropic's sandbox runtime `srt` (npm `@anthropic-ai/sandbox-runtime`, pinned, with Node.js 22.12 or later), bubblewrap and socat on Linux, Seatbelt on macOS. Headless Chromium through Playwright for the browser tests. No new Python runtime dependency.

**Spec:** `docs/research/2026-10-12-p6-consent-design.md` (repo-relative) (design (a), adopted 2026-10-12 with every recommended answer), with `docs/product-decisions.md`, section "Decided from the P6 consent review". Line numbers below are **main's**. The design cites worktree HEAD 3220132, whose numbers drifted.

## Global Constraints

**Working rules (`docs/working-rules.md`, mandatory):**
- **No mocks, real tests** (2026-10-11): no moto, botocore Stubber, `unittest.mock`, fake Hub, AWS or Kubernetes responses. Pure logic may have plain unit tests. Never stub AWS, Kubernetes or the Hub.
- **Nothing public or reachable** (2026-10-10): no public IPs, internet-facing load balancers, public tunnels or open ingress. The UI binds 127.0.0.1 only.
- **Every AWS test runs in the test account (`<test-account>`, `us-east-1`),** with the admin and read-only test profiles (`<admin test profile>`, `<read-only test profile>`) from the test AWS config file. All of them come from the git-ignored `.env` through `tests/testenv.py` (`GPUBOX_TEST_ACCOUNT`, `GPUBOX_TEST_PROFILE`, `GPUBOX_TEST_RO_PROFILE`, `GPUBOX_TEST_AWS_CONFIG`). Tests pin that account. Never touch `~/.aws`.
- **No account info in the repo** (2026-10-12): no account ID, profile, role or home path in any committed file, this plan included. Prose writes `<test-account>`, `<admin test profile>` and `<home>`. T0 tests use the allowlisted placeholders (`123456789012`, `gpubox-123456789012-us-east-1`). Spike and T2 code reads the real values at runtime (`tests.testenv.get("GPUBOX_TEST_ACCOUNT")`, `sm.ACCOUNT`, `t2.ACCOUNT`). Spike evidence JSON goes through `tests/spike/p6/redact.py` before it's written. `tests/unit/test_no_account_info.py` enforces it.
- Tag everything a test creates with `gpubox:app=<name>` (tests use `gpubox:app=test-<id>`). After each test, stop and delete what it created. Then verify nothing is left (`T2.reap` in `finally`). The test fails if anything is left.
- **Keep the `gpubox` stack (bucket and roles) and its `weights/` cache between test sessions.** The `aws_stack` fixture creates it if it's missing, and updates it in place when the template differs. The fixture never deletes it. Delete it once testing ends: `python -m tests.reaper.reap --all-test --include-fixtures --apply --delete-stack`.
- It's an admin role: never modify or delete anything a test didn't create.
- No budgets, email, SNS or any other notification from tests.
- Only the main session (the controller) commits, locally, on `main`. Implementer subagents never create repos, branches or commits, and edit only their task's files.

**Dev kit (the gate before every commit):**
- `make lint` = `uv run --group dev ruff format src tests --check`, `ruff check src tests`, `pyrefly check --min-severity warn` and the account-info guard (`pytest -q -p no:cacheprovider tests/unit/test_no_account_info.py`). The guard scans every tracked and untracked-but-not-ignored file, this plan and `docs/research` included. `make lint` must pass.
- Run `make format` before `make lint`. The code here is written to be read. `make format` applies ruff's formatter and its safe fixes (import order, `pathlib` forms) to it. `.ruff.toml` is strict (preview, `S`, `PTH`, `TC`, `INP`). Task 15 adds the one config change P6 needs: `"src/gpubox/box/**" = ["S404", "S603"]` and `"src/gpubox/doctor.py" = ["S404", "S603"]` under `[lint.per-file-ignores]`. The reason is that the broker runs srt, npm and the probe box with fixed argument lists, the same reason the tests have them. Fix every other finding in the code (`contextlib.suppress`, an absolute executable path for S607, a `TYPE_CHECKING` import, `encoding=`), never with a blanket ignore. A `# noqa: <code>  <reason>` is fine where the finding is the point (a probe of `/tmp`, S108).
- `make test` = T0: `uv run --group dev pytest -n auto -m "not aws and not network" --cov --cov-report=term-missing`, in parallel. Coverage `fail_under = 76` must still hold.
- `make test-network` = T1 (the real Hub), serial.
- `make test-aws` = T2: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws`, serial, one test at a time (`t2_lock`). Spikes under `tests/spike/` run with `GPUBOX_SPIKE=1`.
- Box tests skip with a reason when the runtime (srt, bubblewrap, socat, Node 22.12) is missing. They never fake it. Every "the box can't" probe first runs unboxed under the same temp HOME. It must succeed there. If it does not, it skips with the reason (the positive-control rule).

**The human's P6 decisions (2026-10-12, all the recommended answers):**
- Q1: design (a): an agent box, a `gpubox-agent` role (plan, observe, invoke) and a human-side broker. The broker is the same process as `gpubox ui`. It renders every plan itself. It alone assumes the operator role, for the exact plan approved. The operator role explicitly denies the agent role. No MFA, no hardware.
- Q2: the default box is a pinned srt on Linux and macOS, macOS conditional on S2 and S3, with the devcontainer as the fallback. Box reads are deny-all with carve-outs.
- Q3: agents run without a box keep working, labelled "boundary off" on the consent page, in `needs-approval` and in `doctor`.
- Q4: `wake = "start"` plus a warm window, after S4 and S5. The first deploy's card asks "Will others call this?". A yes switches that deployment to traffic wake and shows the most it can cost.
- Q5: the warm window is 4 h by default, settable from 15 min to 24 h.
- Q6: the consent page shows names, model, revision, image, env, raw requests and the bundle diff (relaxing spec section 6, for the consent page only).
- Q7: the agent keeps account-wide `DescribeEndpoint` and `DescribeEndpointConfig` for the quota count.
- Q8: `AgentModelArns` is an optional stack parameter, off by default.
- Q9: CI gets plan, observe and invoke only (`AgentPrincipals`). No CI applies in P6.
- Q10: no Roles Anywhere or hardware-key path in P6.
- Q11: `gpubox agent setup` imports the global `CLAUDE.md`, rules and skills read-only. MCP configs and tokens, plugins and hooks stay out.
- Q12: the human installs bubblewrap, socat, nodejs22 and a pinned srt on the devbox. A Mac runs S2, S3 and the macOS T0 run. A Docker plus VS Code host runs S9. The cost is about $0.35 of new T2 spend, plus one short-lived test IAM role.
- Q13: on macOS, approval is browser-only while a box runs, until S2 passes.
- Q14: no `stop`, and no other change, without an approval click or `yes`. The broker has no auto-apply path.
- Q15: open public egress in the box by default, with every local and sign-in deny kept. `--allowlist` is opt-in, and `--allow-domain x` extends it.
- The claim ships only as section 8.2's wording, word for word, and only after S4 and S5 pass (Task 23).

**Versions and contracts:**
- Main already ships `BootstrapVersion: 0.7-draft` (Part B's read narrowing). **P6's stack is `0.8-draft`. A "legacy" stack is any stack without the `AgentRoleArn` output.** Read every design "0.7" as 0.8 and every "0.6" as 0.7. M1b's deployment-spec guards (`tests/spike/ds/ds-spike.yaml`) want the next number too. Whichever lands second renumbers and merges the statements by hand. M1b also adopts P6's `AllowedInstanceTypes` (default the three shipped types, in the Deny shape below).
- Keep these signatures, because callers and tests use them. `targets.make_plan(command, cfg, user, *, region, profile=None, context=None, namespace=None, app_dir=None)`: P6 adds keyword-only arguments, and the return type doesn't change. Keep the `Target` protocol. Keep `consent.Approval(deployment, plan_hash, via, at, mfa_code, mfa_prompt)`, with new fields only if they have defaults and `compare=False`. Keep `consent.write_pending(doc, now=None)`, `approve(dep, h, *, via, now=None)`, `begin_apply(dep, h, *, via, now=None, mfa_code=None)` and `gate(doc, *, emitter, interactive=None, stdin=None, stderr=None, now=None)`. Keep `plan.build_plan(*, command, app, revision_sha, tp)`, `plan_hash` and `public_view`. Keep `Emitter(...)`, `follow(...)`, `until_terminal()`, `ui.server.UiServer(port).start_in_thread()/stop()`, `Launch` and `APPLIES`.
- The event envelope v1, `FLOWS`, `TERMINAL_PHASE` and the ledger record kinds don't change (`scheduled-action` is a resource kind only). Exit codes 0, 1, 2, 3 and 10 to 17 don't change either. Every new refusal is `preflight` (exit 10), and its code goes in interfaces section 2. A stale nonce or a replay answers 409. Consent `via` stays `tty` for `gpubox approve`.
- `HASHED` gains `wake`, `warm_s` and `app_dir` (Task 6), so every plan hash changes once, on purpose.
- Every apply keeps Part B's rules: the ledger first, one terminal `failed` per apply, and billing named in every fix once the endpoint exists. `PHASE_DETAIL` carries counts and timings only. A new key needs a schema entry.

**Spike gates.** S1 (Linux), S6 and S7 are done and passed: `docs/spikes/2026-10-12-p6-spikes-part1-results.md` (design 11.1), evidence in `docs/spikes/p6/s1-linux.json`, `s6.json`, `s7.json`. Task 0 writes S4, S5 and S8 to `docs/spikes/2026-10-12-p6-spikes-part2-results.md` and `docs/spikes/p6/s4s5s8.json`. Each task names its branch. Every gate constant starts at its fail-safe value. Only a committed evidence file flips it (Decisions table, R17).

| Spike | Who and when | Gates | If it fails |
|---|---|---|---|
| S1 (Linux) | done, passed (part 1) | Task 1 ports S1's policy generator with its corrections. Task 15 ships S1's library launcher (open egress with the IP-literal callback), the native-agent and ripgrep mappings and S1's `SRT_ADDED` | nothing to branch on: the corrections are the plan. A host where srt still can't start gets the devcontainer (Task 20) |
| S2 (Mac) | the human, Task 21 | `allowPty`, terminal approval on macOS | macOS approvals stay browser-only while a box runs |
| S3 (Mac) | the human, Task 21 | the keychain | "partial" for keychain users. Recommend the devcontainer. Use the API-key fallback for the agent |
| S4 | Task 0 (T2) | the `wake = "start"` default, the window | the wake alarm stays the default, with a visible cost bound (W1). No 8.2 claim |
| S5 | Task 0 (T2), again in Task 24 | the "from zero" clause | invoke can wake inside the window. Consent says so. 8.2 drops the "from zero" clause |
| S6 | done, passed (part 1). Again in Task 10 | scoped `DescribeAlarms` (with explicit `AlarmNames`) and `FilterLogEvents`, the trust Deny, `ListObjectsV2` (required: the agent can't use `head_object`), `ListInferenceProfiles` | none taken. Task 10 reruns the $0 probes on the 0.8 stack |
| S7 | done, passed (part 1). Again in Task 10 | the instance cap | none taken. Task 10 reruns it on the 0.8 stack |
| S8 | Task 0 (T2) | the session policy | ship without it (`session_policy.ENABLED = False`). Names and tags stay |
| S9 | the human, with Docker and VS Code, Task 20 | the devcontainer box | 8.1 gains the devcontainer sentence. The devcontainer is labelled "partial" |

**Claims:** section 8.3's claims are never made (Task 23's `test_claims.py` greps for them). The README's consent paragraph changes only in Task 23, gated on S4 and S5.

## Review Focus

These are the five input classes or failure modes that the spec implies but section 10 doesn't test. They are the most likely to hit a person first. Each one's pinning test is in the owning task.

1. **The human runs `gpubox ui` out of habit while `gpubox agent` is running.** Expected: the second process attaches to the running broker (prints or opens its link). It never starts a second broker that renders the same outbox. Pinned by `test_a_second_gpubox_ui_attaches_to_the_running_broker` (Task 12).
2. **An existing install upgrades, with `~/.gpubox/deployments/`, `index.json` and a pending plan in the old layout, maybe with an old CLI still applying.** Expected: the first human-side run moves it all into `state/` and `private/` with renames. It marks the old pending plan `superseded`. It refuses with `migration-busy` while an old apply holds its lock. It runs again harmlessly. It refuses with `state-split`, and never merges, when an old CLI wrote a ledger after the move. Pinned by `test_migration_moves_the_old_layout_and_supersedes_pending`, `test_migration_waits_for_an_old_apply` and `test_an_old_cli_after_migration_is_state_split` (Task 22).
3. **A new CLI against today's `0.7-draft` stack, which has no `AgentRoleArn`.** Expected: `plan`, `status` and `logs` keep working in legacy mode, with a `boundary-off` warning naming the bootstrap version, never `bootstrap-incomplete`. `gpubox agent` refuses with the bootstrap-update fix. Pinned by `test_a_stack_without_agent_role_arn_is_legacy_mode` (Task 9) and `test_agent_refuses_a_legacy_stack` (Task 15).
4. **A long session, the box's 15-minute credential, and a broker that dies mid-session.** Expected: the refresher keeps at least 10 minutes on `creds.json`. Once the broker is gone, in-box commands fail with `agent-credentials-expired`, never with a botocore traceback. An in-box `events --follow` then ends with `broker-gone` instead of hanging. Pinned by `test_refresher_keeps_ten_minutes_left`, `test_expired_box_credentials_are_agent_credentials_expired` and `test_agent_side_follow_ends_when_the_broker_is_gone` (Task 14).
5. **A misbehaving agent re-proposes in a loop, or proposes for many deployments.** Expected: one render per (deployment, command) per 10 s. An unchanged proposal never resets the human's review. The broker refuses a box's fourth pending plan with `too-many-pending`. The broker stays responsive. Pinned by `test_a_proposal_loop_renders_at_most_once_per_ten_seconds` and `test_a_fourth_pending_plan_is_too_many_pending` (Task 12).

---

## Decisions where the design or the code left a gap

| Gap (code map) | Decision | Task |
|---|---|---|
| G1: every `state` path helper does `mkdir` and `chmod`, so in-box reads crash | The path helpers become pure getters. Writers create their parent directories (`ndjson.append`, `state.atomic_write_json`, `state.ensure_dir`). `chmod` happens only in `ensure_root()` and `ensure_private()`, on the human side | 5 |
| G2: in the box, `Path.home()` is the box's home | C8 gains two non-secret variables: `GPUBOX_ROOT` (the real `~/.gpubox`) and `GPUBOX_EXCHANGE` (`exchange/<box-id>`). In the box, `config.user_config_path()` is `exchange/<box-id>/agent/config.toml`. The broker writes that file (region and stack) | 5, 14 |
| G3: in-box `plan` events have nowhere to go | The broker's render emits `plan started/succeeded` and `consent needs-approval` into `state/deployments/<id>/events.ndjson` | 12 |
| G4: `gpubox agent -- claude` doesn't parse as a Typer group | `gpubox agent` is one command with `allow_extra_args`, `ignore_unknown_options` and `allow_interspersed_args=False`. Setup is `gpubox agent-setup`. `main()` rewrites a raw `agent setup` argv (before any `--`) to it | 15, 19 |
| G5: the agent's follow ends on the broker's `needs-approval` | The in-box gated command waits for the broker's `needs-approval` that carries its own `agent_plan_hash`, up to `BROKER_WAIT_S`, 20 s. It prints that exact event line. So the skill's `--since <ts>` rule does not change. With no broker it exits 3 with `waiting: "broker"` | 11 |
| G6: in-box `status` can't probe the apply lock | On the agent side, busy comes from the events (`consent.unfinished`) | 5 |
| G7: an in-box follow can hang | The agent-side follow ends with `broker-gone` 90 s after the latest `needs-approval`'s `expires_at`. It ends with `agent-credentials-expired` once `creds.json` expires | 14 |
| G8: the bundle bytes have no way out of the render | `TargetPlan.artifacts` (never hashed) and an out-parameter, `make_plan(..., artifacts=dict)`. The snapshot goes to `private/bundles/<sha>.tar.gz`. `Approval.snapshot` (`compare=False`) carries it, and the apply uploads it | 6 |
| G9: the re-render drifts from the approved inputs | `_approved` carries `app_dir`, `warm_s` and `wake` from the plan into `make_plan` | 6 |
| G10: pinning weights needs per-file oids | `HubMeta.oids` from `model_info(files_metadata=True)` (`lfs.sha256`, else `blob_id`). The weights request carries `Oids`. `weights.stage` checks each file | 6 |
| G11: legacy deployments keep `-wake` and `-wake-alarm` | `live_state` also probes the legacy names, and `reconcile` adds their deletes to a `wake = "start"` render | 16 |
| G12: a human `gpubox init` writes into a box-writable project | Exempt: `init` makes new files only and refuses an existing `gpubox.toml`. It writes `gpubox.toml` and `playground.json` through `housekeeping.create_new_file` (`O_CREAT|O_EXCL|O_NOFOLLOW` under a no-follow `dir_fd`). It makes the template's `app/` files in the directory init just created. A race inside that window in a box-writable project is 8.1 item 2 | 4, 5 |
| The instance-cap shape | Spike D's **Deny** shape (`ForAnyValue:StringNotEquals`, plus a `Null: true` Deny). It has real-call evidence. It holds even if someone attaches a broader policy later. Test 10.1-6 checks this shape, not the design's Allow-side `ForAllValues` | 8 |
| The `~/.claude` import, "mounted read-only" | Copies into the box's home (srt can't bind one file to another path). The box can change only its own copies. `--reimport` refreshes them | 19 |
| The devcontainer, "patches devcontainer.json" | Setup writes a dedicated `.devcontainer/gpubox/devcontainer.json` and never rewrites the user's own (JSONC doesn't round-trip) | 20 |
| The devcontainer's read-only binds over N5 paths | Whole top-level entries (`.devcontainer`, `.envrc`, `.direnv`, `.claude`, `.git`, `.vscode`, `.idea`, `.mcp.json`), never `.claude/hooks` or `.git/hooks`. A rename of a writable directory escapes a bind below it, and nobody can rename a mount point. In the container the agent edits files and the human commits. S9 checks the IDE works that way | 20 |
| 10.2-6 "drops the home deny" (R375) | Deny-all reads have no separate home deny, so the doctor test loosens the policy by adding the account home to `allowRead` | 18 |
| The broker-minted `AWS_BEARER_TOKEN_BEDROCK` (M2, cross-account) | The env builder passes only a token the broker hands it, never one from the parent environment. Minting it is M2's work | 1 |
| Rule 6 (vendoring in a credential-free box) | M1b's requirement, not a P6 task. P6 adds the canary test that nothing on the plan or apply path imports project code | 3 |
| The OS-user box (design 2.3, 2.5, 9) | Not a P6 box kind: `registry.KINDS` is `srt` and `devcontainer`, and `doctor`'s schema has no `os-user`. A separate OS user stays the os-separation design's documented recipe. gpubox has no setup, doctor checks or source label for it. Task 23's docs say "not checked by gpubox doctor" | 3, 18, 23 |
| S1's results (Linux, on main: `docs/spikes/2026-10-12-p6-spikes-part1-results.md`) | Ported into the product, not re-run. The box policy is S1's `tests/spike/p6/policy.py` (Task 1). Open egress is S1's `srt_open.mjs`, shipped as `src/gpubox/box/srt_launch.mjs` with the IP-literal ask callback (Task 15). Ripgrep is the agent's native binary run as `rg`. The agent runs by its native build's absolute path. There is no "srt can't allow every domain" branch: S1 showed the library launcher does. So Q15's open egress stays the default | 1, 15 |
| S1's opinion: RFC 1918 and ULA ranges in `deniedResolvedAddresses` | Not adopted in P6: it isn't C3 (loopback, link-local, the Docker gateway), and it would break users whose AWS endpoints resolve privately (VPC endpoints). Recorded for the human. `BoxSpec.deny_private` (default `False`) carries S1's generator's switch | 1 |
| Which box `gpubox agent setup` makes on macOS (Q2) | `macos.default_box()` gives `srt` on Linux. On macOS it gives `srt` once S2 and S3 both pass, else `devcontainer` (Q2's fallback). An explicit `--srt` on macOS still works, and is labelled `partial` | 21 |
| A `gpubox ui` that exits while `gpubox agent` is attached to it | The attached `gpubox agent` takes the broker lock (it polls every 2 s, `launcher.take_over`). It starts its own UI and render loop, and opens its own tab in the browser. Nothing goes to the agent's terminal (R64), only to `broker.log`. `gpubox ui` says so as it exits. Pinned by `test_an_attached_agent_takes_the_broker_over` | 12, 15 |
| The spike gates' defaults (R17) | Every gate constant defaults to its fail-safe value (`render.WINDOW_ENABLED = False`, `render.WAKE_START_HOLDS_AT_ZERO = False`, `config.WAKE_DEFAULT = "traffic"`, `session_policy.ENABLED = False`, `macos.S2_PASSED`, `S3_PASSED` and `devcontainer.S9_PASSED` `False`). Only a committed evidence file that records the pass flips one (`docs/spikes/p6/s4s5s8.json`, `s8-rerun.json`, `macos.json`, `s9.json`). Task 23's `test_the_gates_match_the_committed_evidence` fails when a constant and its evidence disagree. The README's 8.2 claim also needs Task 24's `boxed-e2e.json` (the end-to-end proof), so Task 23 runs after Task 24 | 6, 9, 16, 20, 21, 23, 24 |

## File structure

New modules, one responsibility each:

| File | Responsibility |
|---|---|
| `src/gpubox/escape.py` | the one escaper for agent-controlled strings, and the ASCII-name rule (N6, R-T9) |
| `src/gpubox/box/__init__.py` | the package marker |
| `src/gpubox/box/layout.py` | `BoxLayout`: every path of one box (`box/<id>/`, `exchange/<id>/`) |
| `src/gpubox/box/srt.py` | pure: the `srt.json` policy dict and its hash, from a `BoxSpec` |
| `src/gpubox/box/env.py` | pure: the C8 environment for srt and the box |
| `src/gpubox/box/safe_read.py` | 5.3 rules 1 to 4: no-follow `dir_fd` reads, confinement, caps |
| `src/gpubox/box/housekeeping.py` | 5.3 rule 5's one exception: `mkdirat` and `O_EXCL` creation, and leftover cleanup |
| `src/gpubox/box/exchange.py` | the proposal and init schemas, outbox writes (box side), no-follow outbox reads and slot cleanup (human side) |
| `src/gpubox/box/side.py` | which side this process is on, from evidence. `GPUBOX_SIDE` is only a hint |
| `src/gpubox/box/registry.py` | the box records (`box/<id>/box.json`) the broker trusts |
| `src/gpubox/box/broker.py` | the render loop (watch, adopt, render, snapshot, pending, rate limit) and the broker lock |
| `src/gpubox/box/creds.py` | `creds.json`, the box's AWS profile and user config, the 5-minute refresher |
| `src/gpubox/box/osc_filter.py` | pure and stateful: drops clipboard escape sequences from the relayed output |
| `src/gpubox/box/preflight.py` | srt, bubblewrap, socat, Node, seccomp, architecture, stack and install checks, with the per-distro install lines |
| `src/gpubox/box/launcher.py` | spawns srt on a broker-owned pty, relays it, flushes pending input |
| `src/gpubox/box/probes.py` | the doctor probes, each "attempt X, return ok or refused" |
| `src/gpubox/box/setup.py` | `gpubox agent setup`: the box record, the srt install, the credential scan, the summary |
| `src/gpubox/box/claude_import.py` | the one-time `~/.claude` import and its report |
| `src/gpubox/box/devcontainer.py` | the devcontainer recipe and its config hash |
| `src/gpubox/box/macos.py` | the S2 and S3 gates, and keychain-helper detection |
| `src/gpubox/snapshot.py` | bundle snapshots in `private/bundles/` |
| `src/gpubox/consumed.py` | `private/consumed.ndjson`, the replay log |
| `src/gpubox/doctor.py` | the human-side and in-box `doctor` documents |
| `src/gpubox/state_migrate.py` | the one-time move from the single-role layout |
| `src/gpubox/targets/sagemaker/agent_actions.py` | `AGENT_ACTIONS`, the agent role's allow set in code |
| `src/gpubox/targets/sagemaker/session_policy.py` | pure: the per-deployment operator session policy |
| `src/gpubox/targets/sagemaker/names_lint.py` | pure: the exact-name lint for `down` plans |

Changed: `state.py`, `config.py`, `consent.py`, `plan.py`, `events.py`, `cli.py`, `ndjson.py`, `ship/bundle.py`, `ship/weights.py`, `detect/hub.py`, `templates/playground.py`, `snippets.py`, `ui/server.py`, `ui/static/consent.html`, `ui/static/playground.html`, `invoke/sagemaker.py`, `targets/__init__.py`, `targets/base.py`, `targets/sagemaker/{aws,target,render,apply,lifecycle,teardown,status,preflight,resources,logs,bootstrap}.py`, `bootstrap/gpubox.yaml`, `pyproject.toml`, `skills/gpubox-deploy/SKILL.md`, `README.md`, `docs/specs/*`, `docs/verification.md`, `docs/product-decisions.md`, `docs/research/2026-10-12-gpubox-market-fit.md`.

The layout every task uses (design 5.1, plus G2's paths):

```
~/.gpubox/                       GPUBOX_ROOT in the box
  config.toml                    human only
  state/                         box: read-only
    index.json
    deployments/<id>/{ledger.ndjson, ledger.<n>.ndjson, events.ndjson, plan.json, receipt.json}
  private/                       box: no access
    pending/<id>/<H>.json  bundles/<sha>.tar.gz  locks/<id>  consumed.ndjson
    ui-<port>.html  broker.lock  broker.json  broker.log  migrate.lock
  exchange/<box-id>/             GPUBOX_EXCHANGE in the box; box: read-only except outbox/
    outbox/proposals/<id>/<command>.json   outbox/inits/<id>.json      box: read-write
    agent/{creds.json, config.toml, aws/config}                        box: read-only
  box/<box-id>/{box.json, srt.json, home/, tmp/}                        box: home/ and tmp/ read-write
  tools/srt-<version>/           the pinned srt install, outside every box root
```

## Task overview

| # | Task | Size | Tier | Gate |
|---|---|---|---|---|
| 0 | Billable spikes S4, S5, S8 | M | T2, about $0.32 | runs when the account is free |
| 1 | The box policy generator and the C8 environment | M | T0 | S1 (done: ported) |
| 2 | The escaper and no-follow safe reads | M | T0 | |
| 3 | Every human-side project read goes through safe reads | M | T0 | |
| 4 | Proposals, outbox reads and pre-launch housekeeping | M | T0 | |
| 5 | State split and side detection | M | T0 | |
| 6 | Plan binding: hashed inputs, the snapshot, carried re-render inputs, weights by oid | M | T0, T1 | |
| 7 | The `down` name lint | S | T0 | |
| 8 | Bootstrap 0.8-draft and `bootstrap print` | M | T0 | S6, S7 (done) |
| 9 | Two identities in code: `connect_agent` and `connect_operator` | M | T0 | S8 |
| 10 | T2 IAM proofs (S6, S7, session policy, the trust Deny) | M | T2, $0 | S6, S7, S8 |
| 11 | Consent records and the three gate paths | M | T0 | |
| 12 | The broker, and one broker per user | L | T0 | |
| 13 | `gpubox approve` | S | T0 | S2 on macOS |
| 14 | Box credentials, and a broker that goes away | M | T0, T2 $0 | |
| 15 | `gpubox agent`: preflight, launcher, relay, and the real-box tests | L | T0 (srt) | S1 (done: ported) |
| 16 | Wake = start and the warm window | L | T0, T2 about $0.17 | S4, S5 |
| 17 | The consent view and the UI hardening | L | T0 (Chromium) | |
| 18 | `gpubox doctor` on both sides | M | T0 (srt), T2 $0 | |
| 19 | `gpubox agent setup` and the `~/.claude` import | M | T0 | |
| 20 | The devcontainer recipe | M | T0 (Docker) | S9, by hand on a Docker and VS Code host |
| 21 | macOS gates and the human's Mac runs | S | T0, then by hand on a Mac | S2, S3 |
| 22 | Migration from the single-role layout | M | T0 | |
| 23 | Docs, the skill and the claims (runs after Task 24) | M | T0 | S4, S5, S2, S3, S9, Task 24's `boxed-e2e.json` |
| 24 | The boxed end-to-end test and the updated T2 suite | L | T2, about $0.22 new plus $0.28 of reruns | S5 |

**T2 spend, all at the $0.204/h ml.c6i.xlarge rate:**
- Task 0's spikes cost about $0.32.
- Task 16's 10.2-3 costs about $0.17. Its window is 15 minutes, the shortest `warm` allows. That is longer than the design's 10-minute estimate.
- Task 24 costs about $0.50: about $0.22 for 10.2-2 and about $0.28 to rerun `test_t2_e2e_cli`, `test_t2_lifecycle`, `test_t2_deploy` and `test_t2_teardown` on the new defaults.
- Tasks 10, 14 and 18 cost $0.

The total is about $0.99. Q12 approved "about $0.35 of new T2 spend", which covers only 10.2-2 and 10.2-3. The spikes and the reruns are extra spend. Ask the human to approve them before Task 0 and before Task 24's reruns.

**Only the human can run:**
- S2 and S3 on a Mac (Task 21, Step 6).
- S9 on a Docker and VS Code host (Task 20, Step 7).

The controller runs the T2 tests one at a time, and only when no other session uses the account.

---

### Task 0: Billable spikes S4, S5 and S8 (T2, about $0.33; runs when the account is free)

S1 (Linux), S6 and S7 already passed, for $0. Their write-up is on main: `docs/spikes/2026-10-12-p6-spikes-part1-results.md`. Design section 11.1 holds it too (commit `8e438d3`). Main tracks their code in `tests/spike/p6/` (commit `2db61f6`), and this task never recreates or overwrites it. `policy.py` is S1's srt-policy generator, and `box.py`, `s1.py`, `redact.py` and the T0 `test_policy.py` import it. Task 1 and Task 15 port S1's results into the product. Tasks 8 and 10 carry S6's and S7's.

The design gates `wake = "start"`, the warm window and the session policy on the three spikes left. So they run before any P6 code, against today's `0.7-draft` operator role. They use the M0 spike helpers (`tests/spike/sm.py`) and S6's (`tests/spike/p6/iam.py`). One ml.c6i.xlarge GLiNER2 inference component serves all three, in this order: S8, S5, S4, then S4's `Updating` case. S8's authorization probes cost $0. S5 runs at 0 copies with `MaxCapacity` 1 and no wake alarm. S4 runs its window under steady traffic, with target tracking's scale-in off. Every operator call runs under the section 3.4 session policy (S8), in the explicit-type form below. Timeline: about 95 minutes, about $0.33 at $0.204/h (cap $0.40). Run it only when no other T2 or spike session uses the account (`~/.gpubox-spike-locks/stack-users.lock` free).

**The session policy's one correction to design 3.4 (made here, before S8 runs).** IDs are `<slug>-<6 hex>`, and a slug may contain `-` (`ids.py:13`). So B = `<A>-x-d4e5f6` is a valid deployment. Its suffix after `gpubox-<A>` is `-x-d4e5f6`: exactly `-` plus 8 characters. The design's `*/gpubox-<A>-????????` therefore names B's endpoint and inference component. The default ("explicit") variant puts the 8-character wildcard only on `model/` and `endpoint-config/`, whose suffix is the `hash8` (`ids.py:61-66`). It names `endpoint/gpubox-<A>` and `inference-component/gpubox-<A>` exactly. The design's text survives only as `variant="wildcard"`, which S8 runs once to record the hole.

**Files:**
- Create: `tests/spike/p6/session_policy.py` (S8's policy text: a new module beside S1's `policy.py`)
- Create: `tests/spike/p6/test_session_policy_text.py` (T0)
- Create: `tests/spike/p6/test_s4_s5_s8.py` (T2)
- Create (by the run): `docs/spikes/p6/s4s5s8.json`. The run writes it through `iam.write_json`, which redacts by value (`redact.py`) and refuses to write anything the account-info rule forbids
- Create: `docs/spikes/2026-10-12-p6-spikes-part2-results.md` (S4, S4 Updating, S5 and S8 now. Tasks 20 and 21 add S9, S2 and S3)
- Unchanged, and must stay green: `tests/spike/p6/__init__.py`, `policy.py`, `box.py`, `s1.py`, `probe.py`, `redact.py`, `iam.py`, `conftest.py`, `srt_open.mjs`, `p6-spike.yaml`, `srt-policy.json`, `test_policy.py` (T0), `test_s1_box.py`, `test_s6_iam.py`, `test_s7_instance_cap.py`

**Interfaces:**
- Consumes: `tests.spike.sm` (`stack_outputs`, `Run`, `upload_bundle`, `create_model(..., role_arn=)`, `create_endpoint`, `wait_endpoint`, `create_ic`, `wait_ic`, `ic_copies`, `invoke`, `teardown`, `image`, `CPU_INSTANCE`, `DIM`, `REGION`, `ACCOUNT`), `tests.spike.p6.iam` (`new_run`, `write_json`, `admin_role_arn`), and the P6 `aws_stack` session fixture (`tests/spike/p6/conftest.py`: it only reads the shared stack, holds `stack-users.lock` shared, and reaps this session's `iam.RUNS` at the end).
- Produces: `tests.spike.p6.session_policy.session_policy(dep: str, *, bucket: str, account: str, region: str, variant: str = "explicit") -> str` (packed JSON). Task 9's `targets/sagemaker/session_policy.build` must produce byte-identical text to the default variant (its test imports this function). `docs/spikes/p6/s4s5s8.json` with keys `s4`, `s4_updating`, `s5`, `s8`, each holding `passed` (`s4_updating` also `exercised`), which Tasks 9, 16 and 23 read for their branch.

- [ ] **Step 1: Write the failing T0 test for the policy text**

```python
# tests/spike/p6/test_session_policy_text.py
"""T0: the S8 session policy text is design 3.4's policy with the explicit-type correction, packed, fits 2,048
characters for the longest deployment ID gpubox allows (31 characters, ids.py:13), and never covers a sibling
deployment whose ID starts with ours. Placeholders only: 123456789012 is AWS's documented example account."""

import fnmatch
import json

from tests.spike.p6.session_policy import session_policy

LONGEST = "a" * 24 + "-0a1b2c"  # a 24-character slug plus -<6 hex>: 31 characters
ACCOUNT = "123456789012"
BUCKET = f"gpubox-{ACCOUNT}-us-east-1"
SM = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}"


def _first(dep: str, **kw) -> list[str]:
    return json.loads(session_policy(dep, bucket=BUCKET, account=ACCOUNT, region="us-east-1", **kw))["Statement"][0][
        "Resource"
    ]


def test_policy_names_exact_resources_and_fits():
    text = session_policy(LONGEST, bucket=BUCKET, account=ACCOUNT, region="us-east-1")
    assert len(text) <= 2048, len(text)
    first, second = json.loads(text)["Statement"]
    assert first["Action"] == "*"
    assert f"{SM}:endpoint/gpubox-{LONGEST}" in first["Resource"]
    assert f"{SM}:inference-component/gpubox-{LONGEST}" in first["Resource"]
    assert f"{SM}:model/gpubox-{LONGEST}-????????" in first["Resource"]
    assert f"{SM}:endpoint-config/gpubox-{LONGEST}-????????" in first["Resource"]
    assert not [r for r in first["Resource"] if r.startswith(SM) and r.endswith("*")]  # never a prefix (3.4, R-X1)
    assert f"arn:aws:s3:::{BUCKET}/leases/*" in first["Resource"]
    assert "application-autoscaling:*" in second["Action"] and second["Resource"] == "*"
    assert " " not in text  # packed


def test_a_sibling_whose_id_starts_with_ours_is_never_named():
    """B = <A>-x-d4e5f6 is a valid ID, and '-x-d4e5f6' is '-' plus 8 characters: the design's wildcard variant covers
    B's endpoint and IC (the hole S8 records), the default doesn't. IAM's `?` and `*` match like fnmatch's here."""
    a = "chat-a1b2c3"
    b = f"{a}-x-d4e5f6"
    for kind in ("endpoint", "inference-component", "model", "endpoint-config"):
        for name in (f"gpubox-{b}", f"gpubox-{b}-0a1b2c3d"):
            arn = f"{SM}:{kind}/{name}"
            assert not [p for p in _first(a) if fnmatch.fnmatchcase(arn, p)], arn
    assert [p for p in _first(a, variant="wildcard") if fnmatch.fnmatchcase(f"{SM}:endpoint/gpubox-{b}", p)]
    assert [p for p in _first(a) if fnmatch.fnmatchcase(f"{SM}:model/gpubox-{a}-0a1b2c3d", p)]  # A's own hash8 names
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `uv run --group dev pytest tests/spike/p6/test_session_policy_text.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tests.spike.p6.session_policy'` (the `tests.spike.p6` package itself exists on main).

- [ ] **Step 3: Write the policy text**

```python
# tests/spike/p6/session_policy.py
"""The per-deployment operator session policy of P6 design 3.4, as S8 tests it (T2) before gpubox has it.

One correction to the design: `*/gpubox-<dep>-????????` also names a sibling deployment `<dep>-x-<6 hex>`, whose
suffix is exactly '-' plus 8 characters (ids.py:13 lets a slug hold '-'). So by default ("explicit") the 8-character
wildcard is only on model/ and endpoint-config/, whose suffix is hash8, and endpoint/ and inference-component/ are
exact. `variant="wildcard"` is the design's text, kept only so S8 records the hole. Task 9's
gpubox.targets.sagemaker.session_policy.build must return exactly the default text. (S1's srt policy generator is
tests/spike/p6/policy.py, a different module.)"""

from __future__ import annotations

import json

SECOND = [
    "sagemaker:List*",
    "sagemaker:Describe*",
    "application-autoscaling:*",
    "cloudwatch:PutMetricAlarm",
    "cloudwatch:DeleteAlarms",
    "cloudwatch:DescribeAlarms",
    "sagemaker:UpdateInferenceComponentRuntimeConfig",
    "tag:GetResources",
    "logs:DescribeLogGroups",
    "servicequotas:GetServiceQuota",
]


def session_policy(dep: str, *, bucket: str, account: str, region: str, variant: str = "explicit") -> str:
    sm = f"arn:aws:sagemaker:{region}:{account}"
    if variant == "explicit":
        names = [
            f"{sm}:endpoint/gpubox-{dep}",
            f"{sm}:inference-component/gpubox-{dep}",
            f"{sm}:model/gpubox-{dep}-????????",
            f"{sm}:endpoint-config/gpubox-{dep}-????????",
        ]
    elif variant == "wildcard":
        names = [f"{sm}:*/gpubox-{dep}", f"{sm}:*/gpubox-{dep}-????????"]
    else:
        raise ValueError(f"unknown variant {variant!r}")
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/*/gpubox-{dep}"
    first = [
        *names,
        f"arn:aws:cloudwatch:{region}:{account}:alarm:gpubox-{dep}-wake-alarm",
        logs,
        f"{logs}:*",
        f"arn:aws:s3:::{bucket}",
        f"arn:aws:s3:::{bucket}/weights/*",
        f"arn:aws:s3:::{bucket}/bundles/*",
        f"arn:aws:s3:::{bucket}/leases/*",
        f"arn:aws:iam::{account}:role/gpubox-runtime",
        f"arn:aws:iam::{account}:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*",
    ]
    doc = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "*", "Resource": first},
            {"Effect": "Allow", "Action": SECOND, "Resource": "*"},
        ],
    }
    return json.dumps(doc, separators=(",", ":"))
```

- [ ] **Step 4: Run it, and S1's own T0 test, to make sure they pass**

Run: `uv run --group dev pytest tests/spike/p6/test_session_policy_text.py tests/spike/p6/test_policy.py -v`
Expected: PASS (`test_policy.py` is S1's, and this task does not change it).

- [ ] **Step 5: Write the spike test (T2)**

```python
# tests/spike/p6/test_s4_s5_s8.py
"""Spikes S4, S5 and S8 (P6 design 11.1), before any P6 code; S1 (Linux), S6 and S7 already passed
(docs/spikes/2026-10-12-p6-spikes-part1-results.md). One ml.c6i.xlarge GLiNER2 inference component, about 95 min and
$0.33:

- S8, $0, first: authorization under the session policy (tests/spike/p6/session_policy.py, the explicit variant) on
  made-up names, beside a control session with no policy. The probes are calls the 0.7-draft operator role scopes by
  name and region only, with no tag condition (CreateInferenceComponent on a missing endpoint, DeleteLogGroup on a
  missing group). So "authorized" shows as ValidationException or ResourceNotFoundException, and a deny that the
  control session doesn't get can only come from the session policy. A sibling <A>-x-d4e5f6 and a foreign gpubox-*
  name must be denied under the policy and authorized under the control; A's own names authorized under both.
- S5: with no wake alarm and MaxCapacity 1 (checked right before the call), target tracking idles the IC to 0
  copies; an InvokeEndpoint then gets 400 "no capacity", and copies stay 0 for 7 min (M0 (b)'s first 200 after a
  wake came at 364 s).
- S4: target tracking's scale-in is turned off (DisableScaleIn), so nothing but the scheduled action can scale in;
  then a scheduled Min = Max = 0, 10 min out, must scale the IC to 0 copies despite an invoke every 30 s: MaxCapacity
  becomes 0, a scaling activity's cause names gpubox-<run>-warm-until, copies reach 0 by the window + 5 min, the
  instance goes within 20 min, and an invoke afterwards gets 400. Then the Updating case: the first action fires while
  an IC update runs (recorded as "not exercised" if the IC wasn't Updating then); the second, 10 min later, applies it.

Every operator call runs under the session policy (S8), RegisterScalableTarget's caller check included. The operator
is today's 0.7-draft `gpubox` role (no session tags: its trust has no sts:TagSession). The stack outputs, traffic,
the Updating trigger, the bundle upload and the final reap run as admin: the session policy grants no DescribeStacks,
so the operator never calls it (sm.create_model gets role_arn, and the endpoint config is created here directly).
Evidence: docs/spikes/p6/s4s5s8.json, redacted by value as it's written (iam.write_json)."""

from __future__ import annotations

import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.p6 import iam
from tests.spike.p6.session_policy import session_policy

APP = Path(__file__).parents[1] / "apps" / "gliner2"  # the M0 (a) Ray app, also used by test_h_scoped_roles
BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}
WINDOW_S = 600
SECOND_S = 600  # the second action's delay (design 3.6 item 2)
AUTHORIZED = {"ValidationException", "ResourceNotFoundException"}
DENIED = {"AccessDeniedException", "AccessDenied"}


def _when(s: float) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=s)).strftime("at(%Y-%m-%dT%H:%M:%S)")


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _assume(admin: boto3.Session, role_arn: str, name: str, policy: str | None) -> boto3.Session:
    kw = {"Policy": policy} if policy else {}
    c = admin.client("sts").assume_role(RoleArn=role_arn, RoleSessionName=name, DurationSeconds=3600, **kw)[
        "Credentials"
    ]
    s = boto3.Session(
        aws_access_key_id=c["AccessKeyId"],
        aws_secret_access_key=c["SecretAccessKey"],
        aws_session_token=c["SessionToken"],
        region_name=sm.REGION,
    )
    assert s.client("sts").get_caller_identity()["Account"] == sm.ACCOUNT  # the identity pin
    return s


def _probes(s: boto3.Session, dep: str) -> dict[str, str]:
    """Authorization only: every endpoint, model and log group named here is missing, so nothing is created."""
    smc, logs = s.client("sagemaker"), s.client("logs")

    def ic(name: str) -> str:
        return _code(
            lambda: smc.create_inference_component(
                InferenceComponentName=name,
                EndpointName=name,
                VariantName="AllTraffic",
                Specification={"ModelName": f"{name}-00000000", "ComputeResourceRequirements": {"MinMemoryRequiredInMb": 1024}},
                RuntimeConfig={"CopyCount": 1},
            )
        )

    def log_group(name: str) -> str:
        return _code(lambda: logs.delete_log_group(logGroupName=f"/aws/sagemaker/Endpoints/{name}"))

    names = {"own": f"gpubox-{dep}", "sibling": f"gpubox-{dep}-x-d4e5f6", "foreign": "gpubox-other-abc123"}
    return {f"{kind}_{who}": fn(n) for kind, fn in (("ic", ic), ("logs", log_group)) for who, n in names.items()}


def _create_config(run: sm.Run, runtime_role: str) -> str:
    """sm.create_endpoint_config without its stack_outputs call: the operator session has no DescribeStacks."""
    name = run.name(secrets.token_hex(4))  # gpubox-<dep>-<8 hex>: the hash8 shape the policy names
    run.session.client("sagemaker").create_endpoint_config(
        EndpointConfigName=name,
        ExecutionRoleArn=runtime_role,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "InstanceType": sm.CPU_INSTANCE,
                "InitialInstanceCount": 1,
                "ManagedInstanceScaling": {
                    "Status": "ENABLED",
                    "MinInstanceCount": 0,
                    "MaxInstanceCount": 1,
                    "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"},
                },
                "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            }
        ],
        Tags=run.tags(),
    )
    run.record("endpoint-config", name)
    return name


def _instances(s: boto3.Session, ep: str) -> int:
    v = s.client("sagemaker").describe_endpoint(EndpointName=ep).get("ProductionVariants") or [{}]
    return v[0].get("CurrentInstanceCount", 0)


def _max_capacity(s: boto3.Session, rid: str) -> int | None:
    found = s.client("application-autoscaling").describe_scalable_targets(
        ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=sm.DIM
    )["ScalableTargets"]
    return found[0]["MaxCapacity"] if found else None


def _until(pred, deadline_s: float, poll_s: float = 15, tick=None) -> float | None:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if tick is not None:
            tick()
        if pred():
            return round(time.time() - t0, 1)
        time.sleep(poll_s)
    return None


def _target_tracking(aas, rid: str, name: str, *, disable_scale_in: bool) -> None:
    aas.put_scaling_policy(
        PolicyName=name,
        ServiceNamespace="sagemaker",
        ResourceId=rid,
        ScalableDimension=sm.DIM,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 5.0,
            "ScaleInCooldown": 300,
            "ScaleOutCooldown": 60,
            "DisableScaleIn": disable_scale_in,
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"
            },
        },
    )


def _put_window(aas, rid: str, name: str, first_s: float) -> None:
    for n, at in ((name, first_s), (f"{name}-2", first_s + SECOND_S)):  # PutScheduledAction upserts by name
        aas.put_scheduled_action(
            ServiceNamespace="sagemaker",
            ScheduledActionName=n,
            ResourceId=rid,
            ScalableDimension=sm.DIM,
            Schedule=_when(at),
            ScalableTargetAction={"MinCapacity": 0, "MaxCapacity": 0},
        )


def _activities(aas, rid: str) -> list[dict]:
    acts = aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM)
    return [
        {"cause": a.get("Cause", "")[:300], "status": a["StatusCode"], "message": a.get("StatusMessage", "")[:200]}
        for a in acts["ScalingActivities"]
    ]


@pytest.mark.aws
def test_s4_s5_s8_warm_window_no_wake_and_session_policy(aws_stack):
    admin = aws_stack  # tests/spike/p6/conftest.py: the admin session; the shared stack is only read
    out = sm.stack_outputs(admin)  # read once, as admin: the session policy has no DescribeStacks
    admin_run = iam.new_run("s458")  # p6-s458-<hex6>, recorded in iam.RUNS for the session-end sweep
    dep = admin_run.run_id
    policy = session_policy(dep, bucket=out["BucketName"], account=sm.ACCOUNT, region=sm.REGION)
    result: dict[str, Any] = {"run": dep, "policy_chars": len(policy), "passed": False}
    op_run = sm.Run(run_id=dep, session=_assume(admin, out["RoleArn"], f"gpubox-{dep}-s8spike0", policy))
    opc, aas = op_run.session.client("sagemaker"), op_run.session.client("application-autoscaling")
    rid = f"inference-component/gpubox-{dep}"
    window = f"gpubox-{dep}-warm-until"
    try:
        # S8, $0: authorization under the policy, against a control session without it (nothing exists or is made)
        control = _assume(admin, out["RoleArn"], f"gpubox-{dep}-s8ctrl00", None)
        wide = _assume(
            admin,
            out["RoleArn"],
            f"gpubox-{dep}-s8wide00",
            session_policy(dep, bucket=out["BucketName"], account=sm.ACCOUNT, region=sm.REGION, variant="wildcard"),
        )
        result["s8"] = {
            "policy": _probes(op_run.session, dep),
            "control": _probes(control, dep),
            "wildcard_sibling_ic": _probes(wide, dep)["ic_sibling"],  # info: the design's text lets the sibling through
        }
        bundle = sm.upload_bundle(admin_run, APP)  # admin: spike/<run>/ is outside the policy's S3 prefixes
        model = sm.create_model(
            op_run,
            secrets.token_hex(4),
            sm.image("ray-cpu"),
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
            role_arn=out["RuntimeRoleArn"],
        )
        ep = sm.create_endpoint(op_run, _create_config(op_run, out["RuntimeRoleArn"]))
        sm.wait_endpoint(op_run, ep, deadline_s=1800)
        ic = sm.create_ic(op_run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        sm.wait_ic(op_run, ic, deadline_s=2100)
        assert sm.invoke(admin_run, ep, ic, BODY)[0] == 200
        tags = {t["Key"]: t["Value"] for t in op_run.tags()}
        aas.register_scalable_target(  # S8: RegisterScalableTarget's caller check under the session policy
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM, MinCapacity=0, MaxCapacity=1, Tags=tags
        )
        op_run.record("scalable-target", rid)
        _target_tracking(aas, rid, f"gpubox-{dep}-tt", disable_scale_in=False)
        result["s8"]["register_and_policy"] = "allowed"
        # S5: no wake alarm, MaxCapacity 1. Idle to 0 copies, then a call at 0 copies must leave it at 0.
        to_zero = _until(lambda: sm.ic_copies(admin_run, ic) == 0, 3600, poll_s=30)
        assert to_zero is not None, "S5 setup: the IC never idled to 0 copies"
        max_before = _max_capacity(admin, rid)  # S5 means something only at Max 1 (not after a stop or a window)
        code, body, _ = sm.invoke(admin_run, ep, ic, BODY)
        series = []
        t0 = time.time()
        while time.time() - t0 < 420:
            series.append({"t": round(time.time() - t0), "copies": sm.ic_copies(admin_run, ic)})
            time.sleep(30)
        result["s5"] = {
            "idle_to_zero_s": to_zero,
            "max_capacity_at_invoke": max_before,
            "invoke_status": code,
            "invoke_message": body.decode(errors="replace")[:200],
            "copies_after": series,
            "passed": max_before == 1 and code == 400 and all(p["copies"] == 0 for p in series),
        }
        # Wake as `start` does (operator, under the policy). Then S4: scale-in off, so only the window can scale in.
        opc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        assert _until(lambda: sm.invoke(admin_run, ep, ic, BODY)[0] == 200, 2400, poll_s=30) is not None
        _target_tracking(aas, rid, f"gpubox-{dep}-tt", disable_scale_in=True)
        _put_window(aas, rid, window, WINDOW_S)
        t_put = time.time()
        traffic = lambda: sm.invoke(admin_run, ep, ic, BODY)  # noqa: E731  one call per poll: the agent's 30 s traffic
        zero = _until(lambda: sm.ic_copies(admin_run, ic) == 0, WINDOW_S + 900, poll_s=30, tick=traffic)
        max_after = _max_capacity(admin, rid)
        acts = _activities(aas, rid)
        released = _until(lambda: _instances(admin, ep) == 0, 1800, poll_s=30)
        after = sm.invoke(admin_run, ep, ic, BODY)[0]
        result["s4"] = {
            "window_s": WINDOW_S,
            "copies_zero_after_put_s": zero,
            "max_capacity_after": max_after,
            "window_caused_scale_in": any(window in a["cause"] for a in acts),
            "instance_released_after_zero_s": released,
            "invoke_after_status": after,
            "activities": acts,
            "seconds_from_put_to_check": round(time.time() - t_put, 1),
            "passed": zero is not None
            and zero <= WINDOW_S + 300
            and max_after == 0
            and any(window in a["cause"] for a in acts)
            and released is not None
            and released <= 1200
            and after == 400,
        }
        # S4, Updating: lift the cap and wake (as `start`), then fire the first action during an IC update.
        aas.register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM, MinCapacity=0, MaxCapacity=1, Tags=tags
        )
        opc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        assert _until(lambda: sm.invoke(admin_run, ep, ic, BODY)[0] == 200, 2400, poll_s=30) is not None
        _put_window(aas, rid, window, 120)  # replaces both actions by name
        t_put = time.time()
        time.sleep(90)
        spec = admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic)["Specification"]
        startup = dict(spec["StartupParameters"], ModelDataDownloadTimeoutInSeconds=1700)
        admin.client("sagemaker").update_inference_component(  # admin only: P6 drops UpdateInferenceComponent
            InferenceComponentName=ic,
            Specification={
                "ModelName": spec["ModelName"],
                "ComputeResourceRequirements": spec["ComputeResourceRequirements"],
                "StartupParameters": startup,
            },
            RuntimeConfig={"CopyCount": 1},
        )
        samples: list[dict] = []

        def sample() -> None:
            st = admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
            samples.append({"t": round(time.time() - t_put), "status": st["InferenceComponentStatus"]})

        zero2 = _until(lambda: sm.ic_copies(admin_run, ic) == 0, 120 + SECOND_S + 600, poll_s=15, tick=sample)
        acts2 = _activities(aas, rid)
        first = next((a for a in acts2 if window in a["cause"] and f"{window}-2" not in a["cause"]), None)
        exercised = any(s["status"] == "Updating" for s in samples if 100 <= s["t"] <= 160) and (
            first is not None and first["status"] == "Failed"
        )
        result["s4_updating"] = {
            "samples": samples,
            "copies_zero_after_put_s": zero2,
            "activities": acts2,
            "exercised": exercised,  # False: the IC wasn't Updating when the first action fired, so nothing was shown
            "passed": (zero2 is not None and zero2 <= 120 + SECOND_S + 300) if exercised else None,
        }
        # S8: the deletes, as the operator under the policy
        result["s8"]["deletes"] = {
            **{
                n: _code(
                    lambda n=n: aas.delete_scheduled_action(
                        ServiceNamespace="sagemaker", ScheduledActionName=n, ResourceId=rid, ScalableDimension=sm.DIM
                    )
                )
                for n in (window, f"{window}-2")
            },
            "deregister": _code(
                lambda: aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM)
            ),
            "ic": _code(lambda: opc.delete_inference_component(InferenceComponentName=ic)),
        }
        pol, ctl = result["s8"]["policy"], result["s8"]["control"]
        result["s8"]["passed"] = (
            all(v in AUTHORIZED for v in ctl.values())  # the control: the role alone lets every probe through
            and pol["ic_own"] in AUTHORIZED
            and pol["logs_own"] in AUTHORIZED
            and all(pol[k] in DENIED for k in ("ic_sibling", "ic_foreign", "logs_sibling", "logs_foreign"))
            and result["s8"]["register_and_policy"] == "allowed"
            and set(result["s8"]["deletes"].values()) == {"allowed"}
            and len(policy) <= 2048
        )
        result["passed"] = all(result[k]["passed"] for k in ("s4", "s5", "s8")) and result["s4_updating"][
            "passed"
        ] in {True, None}
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        admin_run.created = op_run.created + admin_run.created  # admin reaps all (lineage entities included)
        result["leftovers"] = sm.teardown(admin_run)
        iam.write_json("s4s5s8.json", result)  # redacted by value; refuses to write account info
    assert result["leftovers"] == []
```

The test records every sub-result before it asserts, so a failing spike still leaves its evidence. Its only assert is that nothing remains. Each spike's verdict is the `passed` field, which the branches below read. `iam.write_json` runs `redact.redact` (account IDs, session names, the admin role, home paths) and `redact.leaks` on the blob. So the exception text, `invoke_message` and the scaling-activity causes (which name ARNs) reach the file as `<account-id>` and `<session>`. `tests/unit/test_no_account_info.py` then covers the committed file like any other.

- [ ] **Step 6: Run the spike once (T2, billable, the account must be free)**

Run: `GPUBOX_SPIKE=1 uv run --group dev --group spike pytest -n 0 -m aws tests/spike/p6/test_s4_s5_s8.py -v -s`
Expected: PASS (leftovers `[]`), about 95 min. The run writes `docs/spikes/p6/s4s5s8.json` with `s4`, `s4_updating`, `s5` and `s8`.

- [ ] **Step 7: Verify nothing is left**

Run: `uv run --group dev --group spike python -m tests.reaper.reap --run <run id from the json>`
Expected: `[]` (nothing found).

- [ ] **Step 8: Record the results and take each branch**

Write `docs/spikes/2026-10-12-p6-spikes-part2-results.md` with one section per spike (S4, S4 Updating, S5, S8). Quote the json's numbers, and add a pointer to part 1 for S1, S6 and S7. Then apply exactly the branch each result picks. Later tasks read these constants and the committed json. Nothing else changes.

| Result | What changes (the task that owns the code applies it) |
|---|---|
| S5 `passed: true` | `render.WAKE_START_HOLDS_AT_ZERO = True` (Task 16), and Task 23 keeps the "from zero" clause |
| S5 `passed: false` | `render.WAKE_START_HOLDS_AT_ZERO` stays `False` (Task 16). The `wake = "start"` card says "inside its window, a call can bring a copy back; the window still ends it". Task 23 ships 8.2 without "and with the default `wake = "start"` its calls can't scale a deployment up from zero" |
| S4 `passed: true` (MaxCapacity 0, the window named in a scaling activity, copies 0 under traffic with scale-in off, the instance released, then 400) | `config.WAKE_DEFAULT = "start"` (Task 6) and `render.WINDOW_ENABLED = True` (Task 16) |
| S4 `passed: false` | fallback W1: `config.WAKE_DEFAULT = "traffic"`, and `render.WINDOW_ENABLED` stays `False` (Tasks 6 and 16). Consent shows the per-wake and per-month cost (Task 17). Task 23 does not ship the 8.2 claim, and keeps today's honest wording plus the IAM split |
| S4 Updating `exercised: false` | the run showed nothing either way. Keep the window. Keep Task 16's `stuck-past-window` warning (fix: `gpubox stop`). Record "not exercised" in 8.1 item 6 (Task 23) |
| S4 Updating `exercised: true`, `passed: false` (both actions missed) | keep the window. The `stuck-past-window` warning is the mitigation. Record it in 8.1 item 6 (Task 23) |
| S8 `passed: true` | `session_policy.ENABLED = True` (Task 9), explicit variant |
| S8: the control shows a probe denied (the role, not the policy, refused it) | inconclusive: `session_policy.ENABLED` stays `False`. Task 10's `test_t2_p6_session_policy.py` reruns the $0 probes, with the same control, after Task 8's role |
| S8: `ic_own` or `logs_own` denied under the policy (its ARNs miss a resource the call authorizes) | `session_policy.ENABLED` stays `False`. Record which call. Names and tags stay. Task 23 drops the "narrows one apply to its deployment" line |
| S8: a sibling or foreign probe authorized under the policy | `ENABLED` stays `False`, because the policy does not narrow. Task 23 takes the same change |
| S8: `register_and_policy` failed, a delete failed, or the policy is over 2,048 characters | `session_policy.ENABLED` stays `False` (Task 9). Names and tags stay. Task 23 drops the "narrows one apply to its deployment" line |

`wildcard_sibling_ic` is information only. It should be `ValidationException`, because the design's wildcard allowed the sibling. That is why gpubox ships the explicit variant only.

- [ ] **Step 9: Lint**

Run: `make lint`
Expected: no errors (the account-info guard included: the evidence json holds placeholders only).

- [ ] **Step 10: Commit (the controller commits)**

Stage only this task's files. The rest of `tests/spike/p6/` is S1, S6 and S7's, already on main.

```bash
git add tests/spike/p6/session_policy.py tests/spike/p6/test_session_policy_text.py tests/spike/p6/test_s4_s5_s8.py \
  docs/spikes/p6/s4s5s8.json docs/spikes/2026-10-12-p6-spikes-part2-results.md
git commit -m "spike(p6): S4 warm window, S5 no wake from zero, S8 session policy, with results"
```

---

### Task 1: The box policy generator and the C8 environment (pure)

The `srt.json` the broker writes for every launch, and the exact environment srt and the box start with. Both are pure functions, so the tests run them without srt (design 2.1, C8). Spike S1 (Linux) already ran, and design 2.1's policy as written broke srt in four places. This task ports S1's working generator into the product, with every correction (`tests/spike/p6/policy.py` on main, results in `docs/spikes/2026-10-12-p6-spikes-part1-results.md`):
- **srt's own files get a read-only carve-out.** Under `denyRead: ["/"]` the box cannot exec srt's `vendor/seccomp/<arch>/apply-seccomp` (exit 127). srt also binds its proxy sockets in its own `TMPDIR` before the mounts. So `allowRead` holds `<srt>/vendor/seccomp` and `box/<id>/run` (srt's `TMPDIR`), and `allowWrite` never does.
- **The carve-out is `exchange/<id>/agent`, not all of `exchange/<id>`.** A read-only bind above the outbox's read-write one made the outbox EROFS.
- **No `*.localhost`.** srt's schema refuses it, which makes srt refuse the whole file. The policy also denies `0.0.0.0` and `[::]`, because they reach the local host on Linux.
- **Open egress is not an `allowedDomains` spelling.** srt refuses `["*"]` and `["*.com"]`. The file always lists the `--allowlist` hosts, and `strictAllowlist` is `false` by default. Task 15's launcher (srt as a library, `srt_launch.mjs`) answers every other host with an ask callback. That callback allows public names and refuses IP literals. `--allowlist` is `strictAllowlist: true` on the same file. There is no "allowlist by default" branch: Q15 stands.
- **ripgrep is the agent's native binary run as `rg`** (`{"command": <claude>, "argv0": "rg"}`), because AL2023 has no ripgrep and srt refuses to start without one.

**Files:**
- Create: `src/gpubox/box/__init__.py`, `src/gpubox/box/layout.py`, `src/gpubox/box/srt.py`, `src/gpubox/box/env.py`
- Test: `tests/unit/test_box_policy.py`, `tests/unit/test_box_env.py`
- Read only (the source this task ports): `tests/spike/p6/policy.py`, `docs/spikes/2026-10-12-p6-spikes-part1-results.md`

**Interfaces:**
- Consumes: `gpubox.ids.ID_RE`, `gpubox.errors.GpuboxError`.
- Produces:
  - `layout.BoxLayout(root: Path, box_id: str)` with properties `box_dir`, `home`, `tmp`, `run` (`box/<id>/run`, srt's own `TMPDIR`), `policy`, `record`, `exchange`, `outbox`, `proposals`, `inits`, `agent_dir`, `creds`, `aws_config`, `user_config`, `state`, `private`. Also `layout.check_box_id(box_id: str) -> str`.
  - `srt.BoxSpec` (frozen dataclass: `layout: BoxLayout`, `roots: tuple[Path, ...]`, `installs: tuple[Path, ...]`, `srt_seccomp: Path`, `system_dirs: tuple[str, ...] = SYSTEM_DIRS`, `hidden: tuple[Path, ...] = ()`, `host_addresses: tuple[str, ...] = ()`, `public_ipv4: str | None = None`, `sso_regions: tuple[str, ...] = ()`, `region: str = "us-east-1"`, `allowlist: bool = False`, `allow_domains: tuple[str, ...] = ()`, `bedrock: bool = False`, `ripgrep: Path | None = None`, `ripgrep_argv0: str | None = None`, `bwrap: Path | None = None`, `socat: Path | None = None`, `deny_private: bool = False`).
  - `srt.policy(spec: BoxSpec) -> dict`, `srt.policy_bytes(spec) -> bytes`, `srt.policy_sha256(spec) -> str`, `srt.allowlist_hosts(region: str, *, bedrock: bool) -> list[str]`, `srt.signin_hosts(sso_regions) -> list[str]`, `srt.denied_domains(spec) -> list[str]`, `srt.check_layout(spec) -> None` (C7, C9: `bad-box-root`), `srt.check_roots(roots, *, homes, credential_paths, gpubox_root) -> None`. Constants `SYSTEM_DIRS`, `PROJECT_DENY_WRITE`, `LOCAL_DENIES`, `SIGNIN_ALWAYS`, `PRIVATE_RANGES`. Error codes `bad-box-root`, `denied-domain`, `bad-domain`.
  - `env.box_env(parent: Mapping[str, str], *, layout: BoxLayout, region: str, installs_bin: Sequence[Path], extra: Sequence[str] = (), pass_secrets: Sequence[str] = (), bedrock_token: str | None = None) -> dict[str, str]`: srt's own environment. `TMPDIR` is `layout.run`. `CLAUDE_CODE_TMPDIR` is `layout.tmp`, which srt gives the box as its `TMPDIR`. Also `env.C8_NAMES`, `env.SRT_ADDED` (the variables S1 saw srt and its shell add inside the box) and `env.unexpected(names: Iterable[str]) -> set[str]` (names outside C8, `SRT_ADDED` and the `LC_*` prefix).

- [ ] **Step 1: Write the failing policy tests**

```python
# tests/unit/test_box_policy.py
"""The srt policy (P6 design 2.1 with spike S1's corrections): deny-all reads with carve-outs, srt's own seccomp
helper and run dir, write grants and denies, local and sign-in host denies, the allowlist with strictAllowlist off by
default (open egress comes from Task 15's launcher), and the refusals for a bad layout. Pure: no srt here."""

import json
from pathlib import Path

import pytest

from gpubox.box import srt
from gpubox.box.layout import BoxLayout, check_box_id
from gpubox.errors import GpuboxError

ROOT = Path("/home/u/.gpubox")
LAYOUT = BoxLayout(ROOT, "proj-0a1b2c")
PROJECT = Path("/work/u/proj")
SECCOMP = Path("/home/u/.gpubox/tools/srt-0.0.79/node_modules/@anthropic-ai/sandbox-runtime/vendor/seccomp")
CLAUDE = Path("/home/u/.local/share/claude/versions/2.1.296")


def spec(**kw) -> srt.BoxSpec:
    base = {
        "layout": LAYOUT,
        "roots": (PROJECT,),
        "installs": (Path("/home/u/.local/share/uv/tools/gpubox"), Path("/home/u/.local/share/claude")),
        "srt_seccomp": SECCOMP,
        "host_addresses": ("10.0.0.5", "fe80::1"),
        "sso_regions": ("eu-west-1",),
    }
    return srt.BoxSpec(**{**base, **kw})


def test_reads_are_deny_all_with_exactly_the_carve_outs():
    fs = srt.policy(spec(hidden=(PROJECT / ".env",)))["filesystem"]
    assert fs["denyRead"] == ["/", "/work/u/proj/.env"]
    assert fs["allowRead"] == [
        *srt.SYSTEM_DIRS,
        "/work/u/proj",
        "/home/u/.gpubox/state",
        "/home/u/.gpubox/exchange/proj-0a1b2c/agent",
        "/home/u/.gpubox/exchange/proj-0a1b2c/outbox",
        "/home/u/.gpubox/box/proj-0a1b2c/home",
        "/home/u/.gpubox/box/proj-0a1b2c/tmp",
        "/home/u/.local/share/uv/tools/gpubox",
        "/home/u/.local/share/claude",
        str(SECCOMP),  # S1: the box execs apply-seccomp from here (exit 127 without it)
        "/home/u/.gpubox/box/proj-0a1b2c/run",  # S1: srt's own TMPDIR, where its proxy sockets live
    ]
    # S1: a read-only carve-out above the outbox covers the outbox's read-write bind (EROFS)
    assert "/home/u/.gpubox/exchange/proj-0a1b2c" not in fs["allowRead"]
    assert "/home/u/.gpubox/private" not in json.dumps(fs) and "config.toml" not in json.dumps(fs)


def test_writes_go_to_the_project_outbox_home_and_tmp_only():
    fs = srt.policy(spec())["filesystem"]
    assert fs["allowWrite"] == [
        "/work/u/proj",
        "/home/u/.gpubox/exchange/proj-0a1b2c/outbox",
        "/home/u/.gpubox/box/proj-0a1b2c/home",
        "/home/u/.gpubox/box/proj-0a1b2c/tmp",
    ]
    assert not [p for p in fs["allowWrite"] if p.endswith("/run") or "seccomp" in p]
    assert fs["denyWrite"] == [f"/work/u/proj/{p}" for p in srt.PROJECT_DENY_WRITE]
    assert set(srt.PROJECT_DENY_WRITE) == {
        ".envrc",
        ".direnv",
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".claude/hooks",
        ".devcontainer",
    }


def test_every_path_is_absolute_and_there_is_no_tilde():
    text = srt.policy_bytes(spec(hidden=(PROJECT / "secrets.pem",))).decode()
    fs = json.loads(text)["filesystem"]
    for key in ("denyRead", "allowRead", "allowWrite", "denyWrite"):
        assert all(p.startswith("/") for p in fs[key]), key
    assert "~" not in text


def test_relative_or_tilde_paths_are_refused():
    with pytest.raises(ValueError, match="absolute"):
        srt.policy(spec(roots=(Path("proj"),)))
    with pytest.raises(ValueError, match="absolute"):
        srt.policy(spec(hidden=(Path("~/x"),)))


def test_local_metadata_interface_and_signin_hosts_are_denied():
    net = srt.policy(spec())["network"]
    denied = net["deniedDomains"]
    for host in (
        "localhost",
        "127.0.0.1",
        "[::1]",
        "0.0.0.0",  # S1: reaches the local host on Linux
        "[::]",
        "169.254.169.254",
        "[fd00:ec2::254]",
        "169.254.170.2",
        "host.docker.internal",
        "10.0.0.5",
        "[fe80::1]",
        "oidc.eu-west-1.amazonaws.com",
        "portal.sso.eu-west-1.amazonaws.com",
        "oidc.us-east-1.amazonaws.com",
        "portal.sso.us-east-1.amazonaws.com",
        "*.awsapps.com",
        "signin.aws.amazon.com",
        "*.signin.aws.amazon.com",
    ):
        assert host in denied, host
    assert "*.localhost" not in denied  # S1: srt 0.0.79's schema refuses it, and then srt refuses the whole file
    assert net["allowLocalBinding"] is False and net["allowAllUnixSockets"] is False


def test_the_public_ipv4_goes_to_denied_resolved_addresses():
    assert srt.policy(spec(public_ipv4="54.1.2.3"))["network"]["deniedResolvedAddresses"] == ["54.1.2.3"]
    assert srt.policy(spec())["network"]["deniedResolvedAddresses"] == []
    with_private = srt.policy(spec(deny_private=True))["network"]["deniedResolvedAddresses"]
    assert with_private == list(srt.PRIVATE_RANGES)  # S1's opinion, off by default (Decisions table)


def test_open_egress_is_the_default_and_the_allowlist_is_strict_opt_in():
    """S1: srt refuses allowedDomains ["*"], so open egress is strictAllowlist false plus Task 15's ask callback; the
    file lists the same hosts either way, and --allowlist turns the callback off."""
    net = srt.policy(spec())["network"]
    assert net["strictAllowlist"] is False
    assert net["allowedDomains"] == srt.allowlist_hosts("us-east-1", bedrock=False)
    assert "*" not in net["allowedDomains"] and not [d for d in net["allowedDomains"] if d in {"*.com", "*.*"}]
    strict = srt.policy(spec(allowlist=True, allow_domains=("docs.example.com",)))["network"]
    assert strict["strictAllowlist"] is True
    assert strict["allowedDomains"] == [*srt.allowlist_hosts("us-east-1", bedrock=False), "docs.example.com"]
    assert "bedrock-runtime.us-east-1.amazonaws.com" not in strict["allowedDomains"]
    with_bedrock = srt.allowlist_hosts("us-east-1", bedrock=True)
    assert {"bedrock-runtime.us-east-1.amazonaws.com", "bedrock.us-east-1.amazonaws.com"} <= set(with_bedrock)
    assert set(srt.allowlist_hosts("us-east-1", bedrock=False)) == {
        "api.anthropic.com",
        "claude.ai",
        "platform.claude.com",
        "sts.us-east-1.amazonaws.com",
        "sts.amazonaws.com",
        "cloudformation.us-east-1.amazonaws.com",
        "api.sagemaker.us-east-1.amazonaws.com",
        "runtime.sagemaker.us-east-1.amazonaws.com",
        "servicequotas.us-east-1.amazonaws.com",
        "application-autoscaling.us-east-1.amazonaws.com",
        "monitoring.us-east-1.amazonaws.com",
        "logs.us-east-1.amazonaws.com",
        "s3.us-east-1.amazonaws.com",
        "*.s3.us-east-1.amazonaws.com",
        "huggingface.co",
        "pypi.org",
        "files.pythonhosted.org",
        "registry.npmjs.org",
        "github.com",
    }


def test_denied_domains_never_shrink_under_allow_domain():
    """deniedDomains wins in srt (README:459); gpubox also refuses to put a denied host in the allowlist, and an
    overly broad pattern srt would refuse (which would make it refuse the whole file)."""
    with pytest.raises(GpuboxError) as e:
        srt.policy(spec(allowlist=True, allow_domains=("signin.aws.amazon.com",)))
    assert e.value.code == "denied-domain"
    for broad in ("*", "*.com"):
        with pytest.raises(GpuboxError) as e:
            srt.policy(spec(allowlist=True, allow_domains=(broad,)))
        assert e.value.code == "bad-domain"


def test_pty_apple_events_ripgrep_and_the_linux_helpers():
    p = srt.policy(spec(ripgrep=CLAUDE, ripgrep_argv0="rg", bwrap=Path("/usr/bin/bwrap"), socat=Path("/usr/bin/socat")))
    assert p["allowPty"] is False and p["allowAppleEvents"] is False
    assert p["enableWeakerNestedSandbox"] is False and p["enableWeakerNetworkIsolation"] is False
    assert p["ripgrep"] == {"command": str(CLAUDE), "argv0": "rg"}  # S1: Claude Code's native binary is ripgrep as rg
    assert (p["bwrapPath"], p["socatPath"]) == ("/usr/bin/bwrap", "/usr/bin/socat")
    plain = srt.policy(spec(ripgrep=Path("/usr/bin/rg")))
    assert plain["ripgrep"] == {"command": "/usr/bin/rg"}
    assert "ripgrep" not in srt.policy(spec()) and "bwrapPath" not in srt.policy(spec())


def test_the_hash_is_canonical():
    assert srt.policy_sha256(spec()) == srt.policy_sha256(spec())
    assert srt.policy_sha256(spec()) != srt.policy_sha256(spec(allowlist=True))
    assert len(srt.policy_sha256(spec())) == 64


@pytest.mark.parametrize(
    ("bad", "what"),
    [
        ({"srt_seccomp": PROJECT / "node_modules" / "srt" / "vendor" / "seccomp"}, "seccomp"),  # C7: srt in the project
        ({"installs": (PROJECT / ".venv",)}, "install"),  # C7: gpubox's venv in the project
        ({"roots": (Path("/home/u/.gpubox/box/proj-0a1b2c"),)}, "run dir"),  # C9: srt.json and run/ box-writable
    ],
)
def test_nothing_srt_or_gpubox_runs_from_may_sit_under_a_writable_root(bad, what):
    with pytest.raises(GpuboxError) as e:
        srt.policy(spec(**bad))
    assert e.value.code == "bad-box-root" and what in e.value.cause


@pytest.mark.parametrize(
    ("root", "why"),
    [
        (Path("/home/u"), "home"),  # holds a home directory
        (Path("/home"), "home"),
        (Path("/work"), "credential"),  # holds AWS_CONFIG_FILE's /work/aws/config
        (Path("/home/u/.gpubox"), "gpubox"),
        (Path("/"), "home"),
    ],
)
def test_a_project_root_holding_a_home_or_credentials_is_refused(root, why):
    with pytest.raises(GpuboxError) as e:
        srt.check_roots(
            (root,),
            homes=(Path("/home/u"), Path("/local/home/u")),
            credential_paths=(Path("/work/aws/config"),),
            gpubox_root=ROOT,
        )
    assert e.value.code == "bad-box-root" and why in e.value.cause


def test_an_ordinary_project_root_passes():
    srt.check_roots(
        (PROJECT,),
        homes=(Path("/home/u"),),
        credential_paths=(Path("/home/u/.aws/config"),),
        gpubox_root=ROOT,
    )


def test_box_ids_are_gpubox_ids():
    assert check_box_id("proj-0a1b2c") == "proj-0a1b2c"
    for bad in ("../x", "Proj-0a1b2c", "proj", "proj-0a1b2c\n"):
        with pytest.raises(GpuboxError):
            check_box_id(bad)
```

- [ ] **Step 2: Write the failing environment tests**

```python
# tests/unit/test_box_env.py
"""C8: srt and the box start with exactly gpubox's allowlist (P6 design 2.1, R-T5), and srt's own TMPDIR is its run
dir (S1). Pure: the environment is built from a seeded parent environment; Task 15's test_launcher_env.py checks the
real processes, where srt adds its own proxy and shell variables (SRT_ADDED, from S1)."""

from pathlib import Path

import pytest

from gpubox.box.env import C8_NAMES, SRT_ADDED, box_env, unexpected
from gpubox.box.layout import BoxLayout

LAYOUT = BoxLayout(Path("/home/u/.gpubox"), "proj-0a1b2c")
SEEDED = {
    "HOME": "/home/u",
    "PATH": "/home/u/proj/.venv/bin:/usr/bin",
    "TERM": "xterm-256color",
    "COLORTERM": "truecolor",
    "LANG": "en_US.UTF-8",
    "LC_ALL": "en_US.UTF-8",
    "TZ": "UTC",
    "AWS_PROFILE": "admin",
    "AWS_ACCESS_KEY_ID": "AKIAXXXXXXXXXXXXXXXX",
    "AWS_SECRET_ACCESS_KEY": "x" * 40,
    "AWS_SESSION_TOKEN": "y" * 40,
    "AWS_BEARER_TOKEN_BEDROCK": "from-the-parent",
    "SSH_AUTH_SOCK": "/tmp/ssh-xyz/agent.1",
    "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
    "DISPLAY": ":0",
    "TMUX": "/tmp/tmux-1000/default,1,0",
    "HF_TOKEN": "hf_" + "a" * 34,
    "GITHUB_TOKEN": "ghp_" + "b" * 36,
    "OP_SESSION_my": "c" * 30,
    "GPUBOX_T2_PAUSE_AFTER_RERENDER_S": "60",
    "CLAUDE_CODE_USE_BEDROCK": "1",
    "ANTHROPIC_API_KEY": "sk-ant-" + "d" * 30,
    "HTTPS_PROXY": "http://corp-proxy:3128",  # the human's own proxy never reaches srt (srt sets its own)
    "CANARY_9f3c": "canary",
}


def build(**kw):
    return box_env(
        SEEDED,
        layout=LAYOUT,
        region="us-east-1",
        installs_bin=(Path("/home/u/.local/share/claude/versions"),),
        **kw,
    )


def test_exactly_the_allowlist():
    env = build()
    assert set(env) == {
        "HOME",
        "PATH",
        "TERM",
        "COLORTERM",
        "LANG",
        "LC_ALL",
        "TZ",
        "TMPDIR",
        "CLAUDE_CODE_TMPDIR",
        "AWS_CONFIG_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_REGION",
        "GPUBOX_SIDE",
        "GPUBOX_ROOT",
        "GPUBOX_EXCHANGE",
    }
    assert unexpected(env) == set()
    assert env["HOME"] == "/home/u/.gpubox/box/proj-0a1b2c/home"
    assert env["TMPDIR"] == "/home/u/.gpubox/box/proj-0a1b2c/run"  # S1: srt's own TMPDIR (its proxy sockets)
    assert env["CLAUDE_CODE_TMPDIR"] == "/home/u/.gpubox/box/proj-0a1b2c/tmp"  # the box's TMPDIR, set by srt
    assert env["AWS_CONFIG_FILE"] == "/home/u/.gpubox/exchange/proj-0a1b2c/agent/aws/config"
    assert env["AWS_SHARED_CREDENTIALS_FILE"] == "/dev/null"
    assert (env["AWS_REGION"], env["GPUBOX_SIDE"]) == ("us-east-1", "agent")
    assert env["GPUBOX_EXCHANGE"] == "/home/u/.gpubox/exchange/proj-0a1b2c"
    assert "canary" not in env.values() and "HTTPS_PROXY" not in env


def test_path_is_rebuilt_from_the_installs_and_system_dirs():
    path = build()["PATH"].split(":")
    assert path == ["/home/u/.local/share/claude/versions", "/usr/local/bin", "/usr/bin", "/bin"]
    assert "/home/u/proj/.venv/bin" not in path  # the project's venv never leads PATH (N24)


def test_named_agent_settings_pass_and_secret_looking_names_never_do():
    assert build(extra=("CLAUDE_CODE_USE_BEDROCK",))["CLAUDE_CODE_USE_BEDROCK"] == "1"
    for bad in ("GITHUB_TOKEN", "HF_TOKEN", "AWS_PROFILE", "SSH_AUTH_SOCK", "OP_SESSION_my", "MY_PASSWORD", "HTTPS_PROXY"):
        with pytest.raises(ValueError, match="not an agent setting"):
            build(extra=(bad,))


def test_the_api_key_fallback_passes_only_when_named():
    assert "ANTHROPIC_API_KEY" not in build()
    assert build(pass_secrets=("ANTHROPIC_API_KEY",))["ANTHROPIC_API_KEY"].startswith("sk-ant-")
    with pytest.raises(ValueError):
        build(pass_secrets=("GITHUB_TOKEN",))


def test_the_bedrock_bearer_token_comes_only_from_the_broker():
    assert "AWS_BEARER_TOKEN_BEDROCK" not in build()  # never copied from the parent environment
    assert build(bedrock_token="minted")["AWS_BEARER_TOKEN_BEDROCK"] == "minted"


def test_the_test_only_pause_never_reaches_the_box():
    assert "GPUBOX_T2_PAUSE_AFTER_RERENDER_S" not in build()  # R187: readable on the human side only


def test_srt_added_is_exactly_what_s1_saw():
    """docs/spikes/p6/s1-linux.json: the box's names minus the unboxed run's, under both launchers. srt adds its
    proxy and trust settings; PWD, SHLVL and _ come from the shell it runs the command in. None is a secret of the
    human's (the proxy variables carry srt's per-run proxy, not a credential of yours)."""
    assert SRT_ADDED == frozenset(
        {
            "ALL_PROXY", "CLAUDE_CODE_HOST_HTTP_PROXY_PORT", "CLAUDE_CODE_HOST_SOCKS_PROXY_PORT", "CLOUDSDK_PROXY_ADDRESS",
            "CLOUDSDK_PROXY_PASSWORD", "CLOUDSDK_PROXY_PORT", "CLOUDSDK_PROXY_TYPE", "CLOUDSDK_PROXY_USERNAME",
            "DOCKER_HTTPS_PROXY", "DOCKER_HTTP_PROXY", "FTP_PROXY", "GIT_CONFIG_PARAMETERS", "GIT_SSH_COMMAND",
            "GRPC_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "JAVA_TOOL_OPTIONS", "NO_PROXY", "PWD", "RSYNC_PROXY",
            "SANDBOX_RUNTIME", "SHLVL", "_", "all_proxy", "ftp_proxy", "grpc_proxy", "http_proxy", "https_proxy",
            "no_proxy",
        }
    )
    assert not SRT_ADDED & C8_NAMES
    assert unexpected({"LC_TIME", "HTTPS_PROXY", "HOME"}) == set()
    assert unexpected({"GITHUB_TOKEN", "LCX"}) == {"GITHUB_TOKEN", "LCX"}
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_box_policy.py tests/unit/test_box_env.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.box'`

- [ ] **Step 4: Write the layout**

```python
# src/gpubox/box/__init__.py
"""The agent box (P6): its policy, its files, the broker that serves it, and the human-side rules for reading what it
writes."""
```

```python
# src/gpubox/box/layout.py
"""Every path of one agent box under ~/.gpubox (P6 design 5.1). Pure: nothing here touches the disk."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gpubox.errors import GpuboxError
from gpubox.ids import ID_RE


def check_box_id(box_id: str) -> str:
    """A box ID has a deployment ID's form (`<slug>-<6 hex>`), so it's safe in a path and in a session name."""
    if not ID_RE.fullmatch(box_id):
        raise GpuboxError("preflight", "bad-box-id", f"{box_id!r} is not a box ID", "run gpubox agent setup again")
    return box_id


@dataclass(frozen=True)
class BoxLayout:
    root: Path  # ~/.gpubox, absolute (its realpath: state.root())
    box_id: str

    @property
    def box_dir(self) -> Path:
        return self.root / "box" / self.box_id

    @property
    def home(self) -> Path:
        return self.box_dir / "home"

    @property
    def tmp(self) -> Path:
        return self.box_dir / "tmp"

    @property
    def run(self) -> Path:
        """srt's own TMPDIR on the host (S1): it binds its proxy sockets here before the mounts. Read-only in the
        box, written only by srt and gpubox's housekeeping."""
        return self.box_dir / "run"

    @property
    def policy(self) -> Path:
        return self.box_dir / "srt.json"

    @property
    def record(self) -> Path:
        return self.box_dir / "box.json"

    @property
    def exchange(self) -> Path:
        return self.root / "exchange" / self.box_id

    @property
    def outbox(self) -> Path:
        return self.exchange / "outbox"

    @property
    def proposals(self) -> Path:
        return self.outbox / "proposals"

    @property
    def inits(self) -> Path:
        return self.outbox / "inits"

    @property
    def agent_dir(self) -> Path:
        return self.exchange / "agent"

    @property
    def creds(self) -> Path:
        return self.agent_dir / "creds.json"

    @property
    def aws_config(self) -> Path:
        return self.agent_dir / "aws" / "config"

    @property
    def user_config(self) -> Path:
        return self.agent_dir / "config.toml"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def private(self) -> Path:
        return self.root / "private"
```

- [ ] **Step 5: Write the policy generator (S1's, ported)**

```python
# src/gpubox/box/srt.py
"""The srt policy for one box (P6 design 2.1, with spike S1's corrections; S1's generator is
tests/spike/p6/policy.py). Deny-all reads with carve-outs (srt's seccomp helper and run dir included), writes to the
project, the outbox and the box's own home and tmp, gpubox's extra write denies, and the local, metadata and sign-in
host denies. The --allowlist hosts are always listed; `strictAllowlist` is off by default, so Task 15's launcher
(srt as a library, srt_launch.mjs) decides every other host with a callback that refuses IP literals. Pure: the broker
gathers the inputs (preflight) and writes the bytes (setup and every launch). srt expands `~` from $HOME, so every path
here is absolute (R21)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from gpubox.box.layout import BoxLayout

SYSTEM_DIRS = ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/libx32")  # preflight keeps those present
PROJECT_DENY_WRITE = (
    ".envrc",
    ".direnv",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".claude/hooks",
    ".devcontainer",
)
# C3 plus N19. Design 2.1's `*.localhost` isn't here: srt 0.0.79 refuses it at validation, and names under .localhost
# resolve to loopback, which srt's resolved-address check refuses anyway (S1). 0.0.0.0 and [::] reach the local host
# on Linux, and srt skips its resolved-address check for IP literals, so they are listed (S1).
LOCAL_DENIES = (
    "localhost",
    "127.0.0.1",
    "[::1]",
    "0.0.0.0",  # noqa: S104  a deny entry, not a bind
    "[::]",
    "169.254.169.254",
    "[fd00:ec2::254]",
    "169.254.170.2",
    "host.docker.internal",
)
SIGNIN_ALWAYS = ("*.awsapps.com", "signin.aws.amazon.com", "*.signin.aws.amazon.com")
PRIVATE_RANGES = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")  # S1's opinion; off by default


@dataclass(frozen=True)
class BoxSpec:
    layout: BoxLayout
    roots: tuple[Path, ...]  # project roots, realpaths
    installs: tuple[Path, ...]  # gpubox's sys.prefix and base_prefix realpaths, the agent's native build dirs
    srt_seccomp: Path  # <srt package>/vendor/seccomp: the box execs apply-seccomp from it (S1)
    system_dirs: tuple[str, ...] = SYSTEM_DIRS
    hidden: tuple[Path, ...] = ()  # credential-shaped project files the human chose to hide
    host_addresses: tuple[str, ...] = ()  # this host's interface addresses (IPv4 or IPv6 literals)
    public_ipv4: str | None = None  # an EC2 devbox's 1:1-NAT address (N12)
    sso_regions: tuple[str, ...] = ()  # every sso_region the AWS config chain names
    region: str = "us-east-1"
    allowlist: bool = False  # `gpubox agent --allowlist`: strictAllowlist; otherwise open public egress (Q15)
    allow_domains: tuple[str, ...] = field(default_factory=tuple)
    bedrock: bool = False  # the agent's own LLM runs on Bedrock (4.5)
    ripgrep: Path | None = None  # srt's ripgrep.command: the agent's native binary (S1) or a system rg
    ripgrep_argv0: str | None = None  # "rg" when `ripgrep` is Claude Code's native binary (S1)
    bwrap: Path | None = None  # Linux: bubblewrap and socat by absolute path
    socat: Path | None = None
    deny_private: bool = False  # S1's opinion (RFC 1918 and ULA in deniedResolvedAddresses): not adopted in P6


def _abs(paths: Iterable[Path | str]) -> list[str]:
    out = []
    for p in paths:
        s = str(p)
        if not s.startswith("/"):
            raise ValueError(f"box policy paths must be absolute, not {s!r}")
        out.append(s)
    return out


def _under(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def allowlist_hosts(region: str, *, bedrock: bool) -> list[str]:
    hosts = ["api.anthropic.com", "claude.ai", "platform.claude.com"]
    if bedrock:
        hosts += [f"bedrock-runtime.{region}.amazonaws.com", f"bedrock.{region}.amazonaws.com"]
    hosts += [f"sts.{region}.amazonaws.com", "sts.amazonaws.com"]
    hosts += [
        f"{svc}.{region}.amazonaws.com"
        for svc in (
            "cloudformation",
            "api.sagemaker",
            "runtime.sagemaker",
            "servicequotas",
            "application-autoscaling",
            "monitoring",
            "logs",
        )
    ]
    hosts += [f"s3.{region}.amazonaws.com", f"*.s3.{region}.amazonaws.com"]
    hosts += ["huggingface.co", "pypi.org", "files.pythonhosted.org", "registry.npmjs.org", "github.com"]
    return hosts


def signin_hosts(sso_regions: Iterable[str]) -> list[str]:
    """Identity Center's device-code and portal hosts for every SSO region (N19), plus us-east-1, plus the global
    sign-in hosts."""
    regions = list(dict.fromkeys([*sso_regions, "us-east-1"]))
    out = [h for r in regions for h in (f"oidc.{r}.amazonaws.com", f"portal.sso.{r}.amazonaws.com")]
    return out + list(SIGNIN_ALWAYS)


def _literal(address: str) -> str:
    return f"[{address}]" if ":" in address else address


def denied_domains(spec: BoxSpec) -> list[str]:
    return list(
        dict.fromkeys([*LOCAL_DENIES, *(_literal(a) for a in spec.host_addresses), *signin_hosts(spec.sso_regions)])
    )


def _allowed(spec: BoxSpec, denied: list[str]) -> list[str]:
    for d in spec.allow_domains:
        if d in denied or d.lower().endswith((".awsapps.com", "signin.aws.amazon.com")):
            raise GpuboxError(
                "preflight",
                "denied-domain",
                f"{d} is a host the box must never reach (loopback, metadata or AWS sign-in)",
                "drop it from --allow-domain",
            )
        if d == "*" or (d.startswith("*.") and d.count(".") < 2):
            raise GpuboxError(
                "preflight",
                "bad-domain",
                f"{d} is broader than srt allows (it would refuse the whole policy)",
                "name the host, or one wildcard below a real domain (*.example.com); without --allowlist every "
                "public host is allowed already",
            )
    return [*allowlist_hosts(spec.region, bedrock=spec.bedrock), *spec.allow_domains]


def check_layout(spec: BoxSpec) -> None:
    """C7 and C9 (S1's validate): nothing srt or gpubox runs from, and nothing that holds the policy or srt's
    sockets, may sit under a root the box can write."""
    lay = spec.layout
    writable = [*spec.roots, lay.outbox, lay.home, lay.tmp]
    guarded = {
        "srt's seccomp helper": spec.srt_seccomp,
        "srt's run dir": lay.run,
        "the box policy": lay.policy,
        "gpubox state": lay.state,
        **{f"the install {p}": p for p in spec.installs},
    }
    for root in writable:
        for what, p in guarded.items():
            if _under(Path(p), Path(root)):
                raise GpuboxError(
                    "preflight",
                    "bad-box-root",
                    f"{what} ({p}) is under {root}, which the agent box can write",
                    "keep gpubox, srt and ~/.gpubox outside every project root (gpubox agent setup installs srt)",
                )


def policy(spec: BoxSpec) -> dict:
    check_layout(spec)
    lay = spec.layout
    roots = _abs(spec.roots)
    denied = denied_domains(spec)
    allow_read = [
        *spec.system_dirs,
        *roots,
        *_abs([lay.state, lay.agent_dir, lay.outbox, lay.home, lay.tmp]),  # agent/, not exchange/<id> (S1)
        *_abs(spec.installs),
        *_abs([spec.srt_seccomp, lay.run]),  # srt's own (S1)
    ]
    doc: dict = {
        "filesystem": {
            "denyRead": ["/", *_abs(spec.hidden)],
            "allowRead": list(dict.fromkeys(allow_read)),
            "allowWrite": [*roots, *_abs([lay.outbox, lay.home, lay.tmp])],
            "denyWrite": [f"{r}/{p}" for r in roots for p in PROJECT_DENY_WRITE],
        },
        "network": {
            "allowedDomains": _allowed(spec, denied),
            "deniedDomains": denied,
            "deniedResolvedAddresses": [
                *([spec.public_ipv4] if spec.public_ipv4 else []),
                *(PRIVATE_RANGES if spec.deny_private else ()),
            ],
            "strictAllowlist": spec.allowlist,
            "allowLocalBinding": False,
            "allowAllUnixSockets": False,
        },
        "allowPty": False,  # macOS-only in srt; does nothing on Linux (S1)
        "allowAppleEvents": False,
        "enableWeakerNestedSandbox": False,
        "enableWeakerNetworkIsolation": False,
    }
    if spec.ripgrep is not None:
        doc["ripgrep"] = {
            "command": _abs([spec.ripgrep])[0],
            **({"argv0": spec.ripgrep_argv0} if spec.ripgrep_argv0 else {}),
        }
    if spec.bwrap is not None:
        doc["bwrapPath"] = _abs([spec.bwrap])[0]
    if spec.socat is not None:
        doc["socatPath"] = _abs([spec.socat])[0]
    return doc


def policy_bytes(spec: BoxSpec) -> bytes:
    return (json.dumps(policy(spec), indent=2, sort_keys=True) + "\n").encode()


def policy_sha256(spec: BoxSpec) -> str:
    return hashlib.sha256(policy_bytes(spec)).hexdigest()


def check_roots(
    roots: Sequence[Path], *, homes: Sequence[Path], credential_paths: Sequence[Path], gpubox_root: Path
) -> None:
    """A project root must not hold a home directory, a credential file the AWS config chain names, or ~/.gpubox:
    the box can read and write its roots (design 2.1)."""
    for root in roots:
        for home in homes:
            if _under(home, root):
                raise GpuboxError(
                    "preflight",
                    "bad-box-root",
                    f"the project root {root} holds the home directory {home}",
                    "run gpubox agent from the project's own directory, not from a home or a parent of one",
                )
        for cred in credential_paths:
            if _under(cred, root):
                raise GpuboxError(
                    "preflight",
                    "bad-box-root",
                    f"the project root {root} holds the credential file {cred}",
                    "move the AWS config or credentials out of the project, or pick a narrower project root",
                )
        if _under(gpubox_root, root):
            raise GpuboxError(
                "preflight",
                "bad-box-root",
                f"the project root {root} holds gpubox's own state ({gpubox_root})",
                "pick a project root outside ~/.gpubox",
            )
```

This module imports `Path` at runtime, because `check_layout` builds `Path`s. Keep the `TYPE_CHECKING` block for the rest.

- [ ] **Step 6: Write the environment builder**

```python
# src/gpubox/box/env.py
"""C8: srt and the box start with this environment and nothing else (P6 design 2.1, R-T5). srt's own proxy runs
outside the box with it too, so it's built once for both. srt's TMPDIR is box/<id>/run (S1: its proxy sockets live
there and the policy carves it out read-only); srt gives the box TMPDIR=CLAUDE_CODE_TMPDIR, box/<id>/tmp. Inside the
box srt then adds its own proxy and shell variables (SRT_ADDED, S1's list). Pure."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from gpubox.box.layout import BoxLayout

SYSTEM_PATH = ("/usr/local/bin", "/usr/bin", "/bin")
COPIED = ("TERM", "COLORTERM", "LANG", "TZ")  # plus every LC_*
C8_NAMES = frozenset(
    {
        "HOME",
        "PATH",
        *COPIED,
        "TMPDIR",
        "CLAUDE_CODE_TMPDIR",
        "AWS_CONFIG_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_REGION",
        "GPUBOX_SIDE",
        "GPUBOX_ROOT",  # G2: where the real ~/.gpubox is (not a secret)
        "GPUBOX_EXCHANGE",  # G2: this box's exchange/<box-id> (not a secret)
        "AWS_BEARER_TOKEN_BEDROCK",  # only when the broker minted one (M2)
    }
)
# What S1 saw inside the box beyond C8 (docs/spikes/p6/s1-linux.json, both launchers): srt's proxy, trust and tool
# settings, and PWD, SHLVL and _ from the shell srt runs the command in. srt sets them; gpubox never copies them.
SRT_ADDED = frozenset(
    {
        "ALL_PROXY", "CLAUDE_CODE_HOST_HTTP_PROXY_PORT", "CLAUDE_CODE_HOST_SOCKS_PROXY_PORT", "CLOUDSDK_PROXY_ADDRESS",
        "CLOUDSDK_PROXY_PASSWORD", "CLOUDSDK_PROXY_PORT", "CLOUDSDK_PROXY_TYPE", "CLOUDSDK_PROXY_USERNAME",
        "DOCKER_HTTPS_PROXY", "DOCKER_HTTP_PROXY", "FTP_PROXY", "GIT_CONFIG_PARAMETERS", "GIT_SSH_COMMAND", "GRPC_PROXY",
        "HTTPS_PROXY", "HTTP_PROXY", "JAVA_TOOL_OPTIONS", "NO_PROXY", "PWD", "RSYNC_PROXY", "SANDBOX_RUNTIME", "SHLVL",
        "_", "all_proxy", "ftp_proxy", "grpc_proxy", "http_proxy", "https_proxy", "no_proxy",
    }
)
NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
SECRETISH = re.compile(r"(?i)(token|secret|passw|credential|api_?key|private|session|cookie|auth|sock|proxy)")
RESERVED = ("AWS_", "GPUBOX_", "SSH_", "DBUS_", "OP_", "XDG_", "LD_", "PYTHON", "NODE_OPTIONS", "DISPLAY", "TMUX")
PASSABLE_SECRETS = ("ANTHROPIC_API_KEY",)  # the agent's own LLM key, the macOS fallback (4.5), only when named


def unexpected(names: Iterable[str]) -> set[str]:
    """Names in a box's environment that neither C8, srt (SRT_ADDED) nor the LC_* prefix explains."""
    return {n for n in names if n not in C8_NAMES and n not in SRT_ADDED and not n.startswith("LC_")}


def _check_extra(name: str) -> None:
    if not NAME.fullmatch(name) or SECRETISH.search(name) or name.startswith(RESERVED) or name in C8_NAMES | SRT_ADDED:
        raise ValueError(f"{name} is not an agent setting gpubox passes into the box")


def box_env(
    parent: Mapping[str, str],
    *,
    layout: BoxLayout,
    region: str,
    installs_bin: Sequence[Path],
    extra: Sequence[str] = (),
    pass_secrets: Sequence[str] = (),
    bedrock_token: str | None = None,
) -> dict[str, str]:
    env = {
        "HOME": str(layout.home),
        "PATH": ":".join([*(str(p) for p in installs_bin), *SYSTEM_PATH]),
        "TMPDIR": str(layout.run),  # srt's own (S1); the box gets CLAUDE_CODE_TMPDIR as its TMPDIR
        "CLAUDE_CODE_TMPDIR": str(layout.tmp),
        "AWS_CONFIG_FILE": str(layout.aws_config),
        "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
        "AWS_REGION": region,
        "GPUBOX_SIDE": "agent",
        "GPUBOX_ROOT": str(layout.root),
        "GPUBOX_EXCHANGE": str(layout.exchange),
    }
    env.update({k: parent[k] for k in COPIED if k in parent})
    env.update({k: v for k, v in parent.items() if k.startswith("LC_") and NAME.fullmatch(k)})
    for name in extra:
        _check_extra(name)
        if name in parent:
            env[name] = parent[name]
    for name in pass_secrets:
        if name not in PASSABLE_SECRETS:
            raise ValueError(f"{name} is not a secret gpubox passes into the box")
        if name in parent:
            env[name] = parent[name]
    if bedrock_token is not None:
        env["AWS_BEARER_TOKEN_BEDROCK"] = bedrock_token
    return env
```

- [ ] **Step 7: Run the tests to make sure they pass**

Run: `uv run --group dev pytest tests/unit/test_box_policy.py tests/unit/test_box_env.py tests/spike/p6/test_policy.py -v`
Expected: PASS for all tests. This task does not change S1's own `test_policy.py`. `test_exactly_the_allowlist` passes because `LC_ALL` is the only `LC_*` seeded.

- [ ] **Step 8: Check the port against S1's generator**

S1's results are already in, so this step has no branches. It records where each correction lives, and the one comparison that keeps the port honest. Read `tests/spike/p6/policy.py`'s `generate` beside `srt.policy`. Confirm, key by key, that they agree on the `allowRead` carve-outs (`agent/`, the outbox, `vendor/seccomp`, the run dir). They must also agree on `deniedDomains` (no `*.localhost`, plus `0.0.0.0` and `[::]`), `strictAllowlist`, `ripgrep` with `argv0`, `bwrapPath`, `socatPath` and the four `false` flags. The one intended difference is `deniedResolvedAddresses`: S1's private ranges are off by default here (Decisions table).

| S1 found (part 1 results) | Where it lives | Pinned by |
|---|---|---|
| deny-all reads hide `apply-seccomp` (exit 127) | `BoxSpec.srt_seccomp` in `allowRead` | `test_reads_are_deny_all_with_exactly_the_carve_outs` |
| srt's proxy sockets live in its `TMPDIR` | `BoxLayout.run` in `allowRead`, `env.box_env`'s `TMPDIR` | the same test, and `test_exactly_the_allowlist` |
| the outbox was EROFS under an `exchange/<id>` carve-out | `allowRead` names `exchange/<id>/agent` and the outbox only | the same test |
| `*.localhost` makes srt refuse the file. `0.0.0.0` and `[::]` reach the host | `LOCAL_DENIES` | `test_local_metadata_interface_and_signin_hosts_are_denied` |
| srt's CLI can't do open egress | `strictAllowlist` off, plus Task 15's `srt_launch.mjs` callback | `test_open_egress_is_the_default_and_the_allowlist_is_strict_opt_in`, and Task 15's `test_the_callback_refuses_every_ip_literal` |
| ripgrep is Claude Code's native binary as `rg` | `BoxSpec.ripgrep`, `ripgrep_argv0` (Task 15's `preflight.ripgrep_spec` fills them) | `test_pty_apple_events_ripgrep_and_the_linux_helpers` |
| srt adds about 30 variables in the box | `env.SRT_ADDED`, `env.unexpected` | `test_srt_added_is_exactly_what_s1_saw` |

S1 says the agent can run under deny-all reads, on Linux. If it ever couldn't, that would stop P6's default box. The human is then told, and the devcontainer (Task 20) becomes the default. Nothing here assumes that.

- [ ] **Step 9: Lint**

Run: `make lint`
Expected: no errors.

- [ ] **Step 10: Commit (the controller commits)**

```bash
git add src/gpubox/box/__init__.py src/gpubox/box/layout.py src/gpubox/box/srt.py src/gpubox/box/env.py \
  tests/unit/test_box_policy.py tests/unit/test_box_env.py
git commit -m "feat(box): the srt policy generator (S1's corrections) and the C8 environment, pure"
```

---

### Task 2: The escaper and no-follow safe reads (pure filesystem)

Design 5.3 rules 1 to 4 as one reader, plus the one escaper for every agent-controlled string (N6, R-T9). Nothing here knows about bundles or configs. Task 3 connects them.

**Files:**
- Create: `src/gpubox/escape.py`, `src/gpubox/box/safe_read.py`
- Create: `tests/unit/swap_child.py` (the real swapping subprocess for the race test)
- Test: `tests/unit/test_escape.py`, `tests/unit/test_confinement.py`

**Interfaces:**
- Consumes: `gpubox.errors.GpuboxError`.
- Produces:
  - `escape.shown(s: str) -> str`: pure ASCII out. Printable ASCII stays as is. A backslash becomes `\\`. Anything else becomes `\u{XXXX}` with uppercase hex, the one case every test asserts. Also `escape.flagged(s: str) -> bool`, `escape.bad_char(ch: str) -> bool` (controls, format and bidi characters), `escape.bad_filename(name: str) -> bool` and `escape.ascii_name(s: str, what: str) -> str` (raises `preflight`/`non-ascii-name`).
  - `safe_read.File(rel: str, data: bytes, executable: bool)`.
  - `safe_read.confine(path: str | Path, roots: Sequence[Path]) -> tuple[Path, PurePosixPath]` (raises `outside-box`).
  - `safe_read.open_root(root: Path) -> int`, `safe_read.open_dir(root: Path, rel: PurePosixPath, *, shown: str) -> int` (no-follow walk, and the caller closes the fd), `safe_read.child_dir(parent_fd: int, name: str, what: str) -> int` (one level, no-follow).
  - `safe_read.read_at(dir_fd: int, name: str, *, shown: str, cap: int) -> bytes` and `safe_read.read_at_with_mode(...) -> tuple[bytes, int]` (bytes and `st_mode` from one `fstat`).
  - `safe_read.read_file(root: Path, rel: PurePosixPath, *, shown: str, cap: int = SMALL_CAP) -> bytes | None` (None when it doesn't exist).
  - `safe_read.read_tree(root: Path, rel: PurePosixPath, *, include: Callable[[PurePosixPath, bool], bool], shown: str, cap_total: int = TREE_CAP, skipped: list[tuple[PurePosixPath, bool]] | None = None) -> list[File]`. The order is exactly M1a's `sorted(root.rglob("*"))`. `include(rel, is_dir)` sees each entry's own `lstat` type, so it skips a whole directory only when the caller says so. M1a skips only `EXCLUDE_DIRS` whole, and the walk still enters a directory named like a file pattern, such as `.env.d/`. `read_tree` never opens an entry `include` rejects. It appends that entry to `skipped` as `(rel, is_dir)`, and Task 3's `bundle.excluded` comes from it.
  - `safe_read.trusted_split(app_dir: Path, roots: Sequence[Path] = ()) -> tuple[Path, PurePosixPath]`: the trusted root and the walk below it.
  - Error codes: `bundle-symlink`, `hardlinked-file`, `outside-box`, `not-regular-file`, `bad-file-name`, `file-too-large`, `bundle-too-large`, `changed-during-read`, and `missing` (a walk component that doesn't exist. Every caller turns it into its own error, such as `no-app`, so `missing` never reaches a user).

- [ ] **Step 1: Write the failing escaper tests**

```python
# tests/unit/test_escape.py
import pytest

from gpubox.errors import GpuboxError
from gpubox.escape import ascii_name, bad_filename, flagged, shown


def test_printable_ascii_passes_unchanged():
    assert shown("app/deployment.py") == "app/deployment.py"
    assert not flagged("gpubox-chat-a1b2c3")


@pytest.mark.parametrize(
    ("raw", "out"),
    [
        ("\x1b[2Jfake", "\\u{001B}[2Jfake"),  # an escape code that would clear the summary (N6)
        ("a" + chr(0x202E) + "exe.txt", "a\\u{202E}exe.txt"),  # right-to-left override
        ("zero" + chr(0x200B) + "width", "zero\\u{200B}width"),
        ("caf" + chr(0xE9), "caf\\u{00E9}"),  # other non-ASCII: escaped and flagged
        ("back\\slash", "back\\\\slash"),
        ("tab\there", "tab\\u{0009}here"),
    ],
)
def test_everything_else_is_escaped_and_flagged(raw, out):
    assert shown(raw) == out and flagged(raw)
    assert shown(raw).isascii()


def test_bad_file_names():
    assert bad_filename("a\x07b") and bad_filename("x" + chr(0x2066) + "y") and bad_filename("new\nline")
    assert not bad_filename("caf" + chr(0xE9) + ".py")  # non-ASCII text is shown escaped, not refused (R-T9)


def test_names_must_be_ascii():
    assert ascii_name("gpubox-chat-a1b2c3", "resource name") == "gpubox-chat-a1b2c3"
    for bad in ("gpubox-" + chr(0x0441) + "hat-a1b2c3", "GPUBOX_" + chr(0xC9) + "NV", "with space"):  # a Cyrillic es
        with pytest.raises(GpuboxError) as e:
            ascii_name(bad, "env var name")
        assert e.value.code == "non-ascii-name" and e.value.cause.isascii()
```

- [ ] **Step 2: Write the failing safe-read tests**

```python
# tests/unit/test_confinement.py
"""P6 design 5.3 rules 1 to 4, test 10.1-4: no-follow dir_fd walks, regular files with one link only, names without
control or bidi characters, confinement to the box roots, and a race a real subprocess runs against the walk. The
canary never reaches the caller."""

import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

import pytest

from gpubox.box import safe_read
from gpubox.errors import GpuboxError

CANARY = b"CANARY-9f3c-not-app-code"
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "proj"
    (root / "app" / "sub").mkdir(parents=True)
    (root / "app" / "main.py").write_text("print('hi')\n")
    (root / "app" / "sub" / "x.py").write_text("x = 1\n")
    (root / "app" / "run.sh").write_text("#!/bin/sh\n")
    (root / "app" / "run.sh").chmod(0o755)
    canary = tmp_path / "canary"
    canary.mkdir()
    (canary / "x.py").write_bytes(CANARY)
    (canary / "secret").write_bytes(CANARY)
    return root, canary


def everything(_rel, _is_dir):
    return True


def code(fn) -> str:
    with pytest.raises(GpuboxError) as e:
        fn()
    return e.value.code


def test_reads_a_tree_in_m1a_order(tree):
    root, _ = tree
    files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
    assert [f.rel for f in files] == ["main.py", "run.sh", "sub/x.py"]
    assert [f.executable for f in files] == [False, True, False]
    assert files[0].data == b"print('hi')\n"


def test_a_symlinked_root_dir_is_refused(tree):
    root, canary = tree
    (root / "app2").symlink_to(canary)
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app2"), include=everything, shown="app/")) == (
        "bundle-symlink"
    )


def test_a_symlinked_parent_is_refused(tree, tmp_path):
    root, canary = tree
    (canary / "app").mkdir()
    (canary / "app" / "x.py").write_bytes(CANARY)
    (root / "nested").symlink_to(canary)
    rel = PurePosixPath("nested/app")
    assert code(lambda: safe_read.read_tree(root, rel, include=everything, shown="app/")) == "bundle-symlink"


def test_a_symlink_inside_is_refused_and_an_excluded_one_is_skipped(tree):
    root, canary = tree
    (root / "app" / "link.py").symlink_to(canary / "x.py")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "bundle-symlink"
    )
    skip = safe_read.read_tree(
        root, PurePosixPath("app"), include=lambda rel, _d: rel.name != "link.py", shown="app/"
    )
    assert CANARY not in b"".join(f.data for f in skip)


def test_skipped_entries_are_reported_by_type_and_never_opened(tree):
    root, _ = tree
    os.mkfifo(root / "app" / "skip.fifo")  # opening it would block: a skipped entry is only lstat'ed
    (root / "app" / "sub" / ".git").mkdir()
    skipped: list = []
    files = safe_read.read_tree(
        root,
        PurePosixPath("app"),
        include=lambda rel, is_dir: not (rel.name == "skip.fifo" or (is_dir and rel.name == ".git")),
        shown="app/",
        skipped=skipped,
    )
    assert sorted(skipped) == [(PurePosixPath("skip.fifo"), False), (PurePosixPath("sub/.git"), True)]
    assert [f.rel for f in files] == ["main.py", "run.sh", "sub/x.py"]


def test_a_hard_link_is_refused(tree):
    root, canary = tree
    os.link(canary / "secret", root / "app" / "secret.txt")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "hardlinked-file"
    )


def test_a_fifo_is_refused_without_blocking(tree):
    root, _ = tree
    os.mkfifo(root / "app" / "pipe")
    t0 = time.monotonic()
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "not-regular-file"
    )
    assert time.monotonic() - t0 < 5


def test_escape_and_bidi_names_are_refused(tree):
    root, _ = tree
    (root / "app" / ("evil" + chr(0x202E) + "txt.py")).write_text("x")
    assert code(lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")) == (
        "bad-file-name"
    )


def test_caps(tree):
    root, _ = tree
    (root / "app" / "big.bin").write_bytes(b"0" * 2048)
    assert code(
        lambda: safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/", cap_total=1024)
    ) == ("bundle-too-large")
    assert code(lambda: safe_read.read_file(root, PurePosixPath("app/big.bin"), shown="x", cap=1024)) == (
        "file-too-large"
    )


def test_a_missing_file_is_none_and_a_symlinked_file_is_refused(tree):
    root, canary = tree
    assert safe_read.read_file(root, PurePosixPath("gpubox.toml"), shown="gpubox.toml") is None
    (root / "gpubox.toml").symlink_to(canary / "secret")
    assert code(lambda: safe_read.read_file(root, PurePosixPath("gpubox.toml"), shown="gpubox.toml")) == (
        "bundle-symlink"
    )


def test_confine_is_lexical_and_strict(tmp_path):
    roots = (tmp_path / "proj",)
    assert safe_read.confine(f"{tmp_path}/proj/app-dir", roots) == (tmp_path / "proj", PurePosixPath("app-dir"))
    for bad in (f"{tmp_path}/proj/../x", f"{tmp_path}/other", "relative/dir", f"{tmp_path}/proj//x", f"{tmp_path}/proj"):
        assert code(lambda bad=bad: safe_read.confine(bad, roots)) == "outside-box"


def test_open_root_refuses_a_root_that_is_not_its_realpath(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    assert code(lambda: safe_read.open_root(tmp_path / "alias")) == "outside-box"
    os.close(safe_read.open_root((tmp_path / "real").resolve()))


def test_a_racing_swap_never_escapes(tree):
    """A real subprocess swaps app/sub for a symlink to the canary and back, in a loop, while the walk runs (R-X7).
    The walk must never return the canary, and must count refusals, or the race never happened."""
    root, canary = tree
    child = subprocess.Popen(
        [sys.executable, "-m", "tests.unit.swap_child", str(root / "app" / "sub"), str(canary)], cwd=REPO
    )
    refused, read = 0, 0
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (refused < 25 or read < 25):
            try:
                files = safe_read.read_tree(root, PurePosixPath("app"), include=everything, shown="app/")
            except GpuboxError as e:
                assert e.code in {"bundle-symlink", "changed-during-read"}, e.code
                refused += 1
                continue
            read += 1
            assert all(CANARY not in f.data for f in files)
    finally:
        child.terminate()
        child.wait(10)
    if refused == 0:
        pytest.skip("the swap never hit the walk on this machine, so the race wasn't exercised")
    assert read > 0
```

```python
# tests/unit/swap_child.py
"""Swap a directory for a symlink to another one and back, as fast as possible, until killed (test_confinement)."""

import os
import sys

target, other = sys.argv[1], sys.argv[2]
aside = target + ".real"
while True:
    os.rename(target, aside)
    os.symlink(other, target)
    os.unlink(target)
    os.rename(aside, target)
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_escape.py tests/unit/test_confinement.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.escape'`

- [ ] **Step 4: Write the escaper**

```python
# src/gpubox/escape.py
"""The one escaper for agent-controlled strings (P6 design N6, R-T9, 6 change 5): the consent page's JSON, the
`gpubox approve` summary and every error that names a file. Out comes printable ASCII only."""

from __future__ import annotations

import unicodedata

from gpubox.errors import GpuboxError

BIDI = frozenset(
    {chr(0x061C), chr(0x200E), chr(0x200F), *(chr(c) for c in range(0x202A, 0x202F)), *(chr(c) for c in range(0x2066, 0x206A))}
)


def bad_char(ch: str) -> bool:
    """A control, format (zero-width), surrogate, private-use, unassigned or line/paragraph separator character, or
    a bidi control: none of them belongs in a file name or a name the human reads."""
    return ch in BIDI or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def shown(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif " " <= ch <= "~":
            out.append(ch)
        else:
            out.append(f"\\u{{{ord(ch):04X}}}")
    return "".join(out)


def flagged(s: str) -> bool:
    return any(not (" " <= ch <= "~") for ch in s)


def bad_filename(name: str) -> bool:
    return any(bad_char(ch) for ch in name)


def ascii_name(s: str, what: str) -> str:
    """Deployment IDs, resource names and env var names are ASCII with no spaces, against look-alikes (R-T9)."""
    if not s or not all("!" <= ch <= "~" for ch in s):
        raise GpuboxError(
            "preflight",
            "non-ascii-name",
            f"the {what} {shown(s)!r} has characters outside printable ASCII, or a space",
            f"rename it with ASCII letters, digits and - only ({what}s must not look like another name)",
        )
    return s
```

- [ ] **Step 5: Write the safe reader**

```python
# src/gpubox/box/safe_read.py
"""Human-side reads of files the agent box can write (P6 design 5.3, rules 1 to 4). Every directory is opened with
O_NOFOLLOW|O_DIRECTORY through the dir_fd of its parent, starting from a trusted root (a recorded box root, or the
realpath above the app dir), and every file with O_NOFOLLOW|O_NONBLOCK, then checked on its fd: a regular file with
one link. So a symlink swapped in at any moment is refused, never followed. Bytes are read once into memory, under
caps; causes name relative paths only, never contents (rule 4)."""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.escape import bad_filename, shown as esc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

SMALL_CAP = 1 << 20  # gpubox.toml, playground.json, a proposal's neighbours
TREE_CAP = 200 * 2**20  # raw bytes held in memory for one app/ walk; the packed bundle keeps its own 50 MiB cap
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
SYMLINK_FIX = "replace it with the file itself; gpubox reads regular files only"


@dataclass(frozen=True)
class File:
    rel: str
    data: bytes
    executable: bool


def _err(code: str, what: str, cause: str, fix: str) -> GpuboxError:
    return GpuboxError("preflight", code, f"{esc(what)} {cause}", fix)


def _changed(what: str) -> GpuboxError:
    return _err("changed-during-read", what, "changed while gpubox read it", "stop editing it, then plan again")


def confine(path: str | Path, roots: Sequence[Path]) -> tuple[Path, PurePosixPath]:
    """A path from the box (a proposal's app_dir): absolute, already normal (no `.`, `..` or `//`), and strictly under
    one of the recorded roots. Lexical only; the walk (open_dir) then refuses any symlink component."""
    s = str(path)
    p = PurePosixPath(s)
    if not p.is_absolute() or str(p) != s or ".." in p.parts or "." in p.parts:
        raise _err("outside-box", s, "isn't an absolute, normal path", "use the app directory's absolute path")
    for root in roots:
        r = PurePosixPath(str(root))
        if p != r and r in p.parents:
            return root, p.relative_to(r)
    raise _err("outside-box", s, "isn't inside the box's project roots", "keep the app inside the project")


def open_root(root: Path) -> int:
    """A trusted root must be its own realpath: it was recorded that way, and nothing below it is trusted."""
    if os.path.realpath(root) != str(root):
        raise _err("outside-box", str(root), "isn't its own real path any more", "run gpubox agent setup again")
    return os.open(root, DIR_FLAGS)


def child_dir(parent_fd: int, name: str, what: str) -> int:
    """One directory below an open one, without following a link (exchange and housekeeping use it too)."""
    try:
        fd = os.open(name, DIR_FLAGS, dir_fd=parent_fd)
    except OSError as e:
        if e.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _err("bundle-symlink", what, "is a symlink or not a directory", SYMLINK_FIX) from None
        if e.errno == errno.ENOENT:
            raise _err("missing", what, "doesn't exist", "") from None  # callers turn it into their own error
        raise
    if not stat.S_ISDIR(os.fstat(fd).st_mode):  # pragma: no cover  O_DIRECTORY already guarantees it
        os.close(fd)
        raise _err("bundle-symlink", what, "isn't a directory", SYMLINK_FIX)
    return fd


def open_dir(root: Path, rel: PurePosixPath, *, shown: str) -> int:
    fd = open_root(root)
    try:
        for part in rel.parts:
            if bad_filename(part):
                raise _err("bad-file-name", part, "has control or bidi characters", "rename it")
            nxt = child_dir(fd, part, shown)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_at(dir_fd: int, name: str, *, shown: str, cap: int) -> bytes:
    return read_at_with_mode(dir_fd, name, shown=shown, cap=cap)[0]


def read_at_with_mode(dir_fd: int, name: str, *, shown: str, cap: int) -> tuple[bytes, int]:
    """The bytes and the st_mode of one regular file, both from the same open fd (so a swap can't mix them)."""
    try:
        fd = os.open(name, FILE_FLAGS, dir_fd=dir_fd)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise _err("bundle-symlink", shown, "is a symlink", SYMLINK_FIX) from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _err("not-regular-file", shown, "isn't a regular file (a FIFO, socket or device)", "remove it")
        if st.st_nlink > 1:
            raise _err(
                "hardlinked-file",
                shown,
                "has another hard link, so it is also a file outside the app",
                "replace it with a copy of its own (cp, then rm the link)",
            )
        if st.st_size > cap:
            raise _err("file-too-large", shown, f"is over the {cap}-byte cap", "make it smaller")
        chunks, size = [], 0
        while chunk := os.read(fd, 1 << 20):
            size += len(chunk)
            if size > cap:
                raise _err("file-too-large", shown, f"is over the {cap}-byte cap", "make it smaller")
            chunks.append(chunk)
        return b"".join(chunks), st.st_mode
    finally:
        os.close(fd)


def read_file(root: Path, rel: PurePosixPath, *, shown: str, cap: int = SMALL_CAP) -> bytes | None:
    try:
        dfd = open_dir(root, rel.parent, shown=shown)
    except GpuboxError as e:
        if e.code == "missing":
            return None  # a missing parent: the file isn't there
        raise
    try:
        return read_at(dfd, rel.name, shown=shown, cap=cap)
    except FileNotFoundError:
        return None
    finally:
        os.close(dfd)


def _walk(dfd: int, prefix: PurePosixPath, include, shown: str, out: list[File], budget: list[int], skipped) -> None:
    for name in os.listdir(dfd):
        rel = prefix / name
        what = f"{shown}{rel.as_posix()}"
        try:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)  # lstat only: never opens what it skips
        except FileNotFoundError:
            raise _changed(what) from None
        if not include(rel, stat.S_ISDIR(st.st_mode)):
            if skipped is not None:
                skipped.append((rel, stat.S_ISDIR(st.st_mode)))
            continue
        if bad_filename(name):
            raise _err("bad-file-name", what, "has control or bidi characters in its name", "rename it")
        if stat.S_ISLNK(st.st_mode):
            raise _err("bundle-symlink", what, "is a symlink", SYMLINK_FIX)
        if stat.S_ISDIR(st.st_mode):
            try:
                child = child_dir(dfd, name, what)
            except GpuboxError as e:
                if e.code == "missing":  # it was listed a moment ago: a swap
                    raise _changed(what) from None
                raise
            try:
                _walk(child, rel, include, shown, out, budget, skipped)
            finally:
                os.close(child)
            continue
        try:
            data, mode = read_at_with_mode(dfd, name, shown=what, cap=budget[0])
        except FileNotFoundError:
            raise _changed(what) from None
        except GpuboxError as e:
            if e.code == "file-too-large":
                raise _err("bundle-too-large", shown, "holds more than gpubox reads at once", "keep data out") from e
            raise
        budget[0] -= len(data)
        out.append(File(rel.as_posix(), data, bool(mode & 0o111)))


def read_tree(
    root: Path,
    rel: PurePosixPath,
    *,
    include: Callable[[PurePosixPath, bool], bool],
    shown: str,
    cap_total: int = TREE_CAP,
    skipped: list[tuple[PurePosixPath, bool]] | None = None,
) -> list[File]:
    """Every included regular file under root/rel, read once. The order is M1a's: sorted(Path.rglob("*")) sorts by
    path parts, and the bundle's bytes (and so every bundle sha) depend on it. `include(rel, is_dir)` gets each
    entry's lstat type; what it rejects goes to `skipped` as (rel, is_dir), unopened (a directory is skipped whole)."""
    dfd = open_dir(root, rel, shown=shown)
    out: list[File] = []
    try:
        _walk(dfd, PurePosixPath(), include, shown, out, [cap_total], skipped)
    finally:
        os.close(dfd)
    return sorted(out, key=lambda f: PurePosixPath(f.rel).parts)


def trusted_split(app_dir: Path, roots: Sequence[Path] = ()) -> tuple[Path, PurePosixPath]:
    """The trusted root and the walk to an app dir: a recorded box root that holds it lexically, else the realpath of
    its parent (a human-side app with no box set up), with the app dir itself still walked without following."""
    if roots:
        try:
            return confine(os.path.abspath(app_dir), roots)
        except GpuboxError:
            pass
    parent = Path(os.path.realpath(app_dir.parent))
    return parent, PurePosixPath(app_dir.name)
```

The executable bit comes from the same `fstat` as the bytes (`read_at_with_mode`), so a swapped file can't lend its mode.

- [ ] **Step 6: Run the tests to make sure they pass**

Run: `uv run --group dev pytest tests/unit/test_escape.py tests/unit/test_confinement.py -v`
Expected: PASS. `test_a_racing_swap_never_escapes` either passes with refusals counted, or skips with "the swap never hit the walk". It never fails on the canary.

- [ ] **Step 7: Lint**

Run: `make lint`
Expected: no errors.

- [ ] **Step 8: Commit (the controller commits)**

```bash
git add src/gpubox/escape.py src/gpubox/box/safe_read.py tests/unit/test_escape.py tests/unit/test_confinement.py \
  tests/unit/swap_child.py
git commit -m "feat(box): one escaper and race-free no-follow reads for box-writable files"
```

---

### Task 3: Every human-side project read goes through safe reads

The bundle, `gpubox.toml`, `playground.json` and deployment resolution read the project only through `safe_read`. They walk from a recorded box root when one holds the app (design 5.3, R165, R68). The bundle's bytes stay byte for byte what M1a built (the GLiNER2 key is shared account-wide). Nothing on the plan or apply path imports or runs project code (rule 6, R172).

**Files:**
- Create: `src/gpubox/box/registry.py`
- Modify (by function name, because main's line numbers drift: never replace "lines X-Y"): `src/gpubox/ship/bundle.py` (`_included`, `excluded`, `SYMLINK_FIX`, `_symlink`, `check_roots`, `collect`, `build`. `Bundle`, `EXCLUDE_FILES`, `EXCLUDE_DIRS`, `QUIET_EXCLUDES`, `scan` and `upload` stay exactly as they are on main at HEAD `ec6ad13`, `Bundle.excluded` included), `src/gpubox/config.py` (`load_app`. `_read` stays), `src/gpubox/templates/playground.py` (`deployed_playground`), `src/gpubox/state.py` (`resolve_deployment`)
- Modify: `tests/unit/test_bundle_links.py` (causes only, if they differ)
- Test: `tests/unit/test_human_side_reads.py`, `tests/unit/test_box_registry.py`

**Interfaces:**
- Consumes: `safe_read.read_tree`, `read_file`, `trusted_split`, `File` (Task 2). `escape.shown` (Task 2). `state.root()`, `state.atomic_write_json` (today's).
- Produces:
  - `registry.BoxRecord(box_id: str, kind: str, roots: tuple[Path, ...], policy_sha256: str, created_at: str, config_sha256: str | None = None, mounts: tuple[tuple[str, str], ...] = ())`, `registry.load_all() -> list[BoxRecord]`, `registry.find(box_id) -> BoxRecord | None`, `registry.for_path(path: Path) -> BoxRecord | None`, `registry.known_roots() -> tuple[Path, ...]`, `registry.write(record) -> Path`, `registry.KINDS = ("srt", "devcontainer")` (the OS-user box stays a documented option of the os-separation design, with no gpubox setup, doctor or record kind in P6: Decisions table).
  - `bundle.build(root: Path, *, roots: Sequence[Path] | None = None) -> Bundle` (same name. `roots=None` finds the box roots. `Bundle.excluded` is still filled, commit `4135ac1`), `bundle.build_files(files: list[safe_read.File], *, excluded: Sequence[dict] = ()) -> Bundle`, `bundle.included(rel: PurePosixPath, is_dir: bool) -> bool`, `bundle.excluded_from(skipped: Iterable[tuple[PurePosixPath, bool]]) -> list[dict]` (today's `excluded(root)` output, computed from the safe walk instead of `rglob`).
  - `config.load_app(path: Path, *, roots: Sequence[Path] | None = None) -> AppConfig` (same name), `config.load_app_bytes(data: bytes, path: Path) -> AppConfig`, `config.read_app_bytes(path, *, roots=None) -> bytes | None`, `config.load_app_if_present(path, *, roots=None) -> AppConfig | None`.
  - `playground.deployed_playground(app_dir, template)` (same signature, safe reads inside).

- [ ] **Step 1: Write the failing registry test**

```python
# tests/unit/test_box_registry.py
from pathlib import Path

import pytest

from gpubox.box import registry
from gpubox.errors import GpuboxError


def test_records_round_trip_and_hold_the_roots(gpubox_home, tmp_path):
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    rec = registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "ab" * 32, "2026-10-12T10:00:00.000Z")
    path = registry.write(rec)
    assert path == gpubox_home / ".gpubox" / "box" / "proj-0a1b2c" / "box.json" and oct(path.stat().st_mode)[-3:] == "600"
    assert registry.load_all() == [rec] and registry.find("proj-0a1b2c") == rec
    assert registry.for_path(proj / "hero" / "app") == rec and registry.for_path(tmp_path / "other") is None
    assert registry.known_roots() == (proj,)


def test_a_bad_record_is_bad_config(gpubox_home):
    d = gpubox_home / ".gpubox" / "box" / "x-0a1b2c"
    d.mkdir(parents=True)
    (d / "box.json").write_text('{"v": 1, "box_id": "x-0a1b2c", "kind": "srt", "roots": ["relative"]}')
    with pytest.raises(GpuboxError) as e:
        registry.load_all()
    assert e.value.code == "bad-config"


def test_no_boxes_means_no_roots(gpubox_home):
    assert registry.known_roots() == () and registry.load_all() == []
```

- [ ] **Step 2: Write the failing human-side read tests**

```python
# tests/unit/test_human_side_reads.py
"""P6 design 5.3 on every human-side read of the project (R165, R68): the bundle, gpubox.toml and playground.json
are read with no-follow dir_fd walks from the recorded box root, the bundle stays byte for byte M1a's, a parse error
names a line and never content, and nothing from the project is imported or run (rule 6, R172)."""

import fnmatch
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from gpubox import config, state, terminal
from gpubox.box import registry
from gpubox.config import APP_FILE, AppConfig, UserConfig, write_app
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ship import bundle
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.templates.playground import deployed_playground, playground
from gpubox.templates.render import render_app
from tests.helpers import deployed
from tests.unit.test_sagemaker_preflight import hero_detection

DEP = "gliner2-base-v1-3fa9c2"
CANARY = "CANARY-7d2e-from-the-human-side"


def m1a_build(root: Path) -> str:
    """The M1a bundle algorithm (ship/bundle.py before P6), verbatim, as the byte-for-byte reference."""
    excl_f = (".env*", "*.pem", "*.key", "*credentials*", "id_*", "*.pyc")
    excl_d = (".aws", ".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints")
    files = [
        p
        for p in sorted(root.rglob("*"))
        if not any(part in excl_d for part in p.relative_to(root).parts)
        and not any(fnmatch.fnmatch(p.name, pat) for pat in excl_f)
        and p.is_file()
    ]
    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for p in files:
            rel, data = p.relative_to(root).as_posix(), p.read_bytes()
            info = tarfile.TarInfo(rel)
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0, 0, "", ""
            info.mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(buf.getvalue()).hexdigest()


def hero(tmp_path, name="hero") -> tuple[Path, AppConfig]:
    app_dir = tmp_path / name
    app_dir.mkdir(parents=True)
    cfg = AppConfig(DEP, "hero", "fastino/gliner2-base-v1", "main", "gliner2", "sagemaker")
    write_app(app_dir / APP_FILE, cfg)
    render_app("gliner2", app_dir)
    return app_dir, cfg


def canary_dir(tmp_path) -> Path:
    d = tmp_path / "canary"
    d.mkdir()
    (d / "deployment.py").write_text(CANARY)
    (d / APP_FILE).write_text(CANARY)
    (d / "playground.json").write_text(json.dumps({"template": "gliner2", "x": CANARY}))
    return d


def test_the_bundle_is_byte_for_byte_m1a(tmp_path):
    app_dir, _ = hero(tmp_path)
    (app_dir / "app" / "run.sh").write_text("#!/bin/sh\n")
    (app_dir / "app" / "run.sh").chmod(0o755)
    (app_dir / "app" / ".env").write_text("SECRET=1\n")  # excluded, as in M1a
    (app_dir / "app" / "pkg").mkdir()
    (app_dir / "app" / "pkg" / "a.py").write_text("a = 1\n")
    (app_dir / "app" / ".env.d").mkdir()  # a directory named like a file pattern: M1a walks it, and so must P6
    (app_dir / "app" / ".env.d" / "x.py").write_text("x = 1\n")
    (app_dir / "app" / "id_utils.py").write_text("y = 1\n")  # excluded by id_*, and listed
    (app_dir / "app" / ".git").mkdir()
    (app_dir / "app" / ".git" / "HEAD").write_text("ref\n")  # build junk: excluded, never listed
    got = bundle.build(app_dir / "app")
    assert got.sha256 == m1a_build(app_dir / "app")
    assert ".env.d/x.py" in got.files
    assert {(x["path"], x["pattern"]) for x in got.excluded} == {("app/.env", ".env*"), ("app/id_utils.py", "id_*")}


def test_a_symlinked_gpubox_toml_and_playground_json_are_refused(tmp_path):
    app_dir, _ = hero(tmp_path)
    c = canary_dir(tmp_path)
    (app_dir / APP_FILE).unlink()
    (app_dir / APP_FILE).symlink_to(c / APP_FILE)
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bundle-symlink" and CANARY not in str(e.value.to_dict())
    (app_dir / "playground.json").symlink_to(c / "playground.json")
    with pytest.raises(GpuboxError) as e:
        deployed_playground(app_dir, "gliner2")
    assert e.value.code == "bundle-symlink" and CANARY not in str(e.value.to_dict())


def test_a_missing_playground_json_is_the_templates(tmp_path):
    app_dir, _ = hero(tmp_path)
    assert deployed_playground(app_dir, "gliner2") == playground("gliner2")
    assert deployed_playground(tmp_path / "gone", "gliner2") == playground("gliner2")


def test_a_parse_error_names_a_line_never_the_content(tmp_path):
    app_dir, _ = hero(tmp_path)
    (app_dir / APP_FILE).write_text(f'v = 1\ndeployment = "{CANARY}\n')  # an unterminated string
    with pytest.raises(GpuboxError) as e:
        config.load_app(app_dir / APP_FILE)
    assert e.value.code == "bad-config" and "line" in e.value.cause and CANARY not in e.value.cause
    (app_dir / "playground.json").write_text("{" + CANARY)
    with pytest.raises(GpuboxError) as e:
        deployed_playground(app_dir, "gliner2")
    assert "line" in e.value.cause and CANARY not in e.value.cause


def test_reads_walk_from_the_box_root_not_through_a_swapped_parent(gpubox_home, tmp_path):
    """Nested app dir proj/apps/hero: the box can replace proj/apps (box-writable) with a symlink. Walking from the
    recorded root refuses it; realpath of the parent would have followed it."""
    proj = (tmp_path / "proj").resolve()
    real_apps = tmp_path / "elsewhere"
    hero(real_apps, "hero")
    proj.mkdir()
    (proj / "apps").symlink_to(real_apps)
    registry.write(registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "0" * 64, "2026-10-12T10:00:00.000Z"))
    with pytest.raises(GpuboxError) as e:
        bundle.build(proj / "apps" / "hero" / "app")
    assert e.value.code == "bundle-symlink"
    with pytest.raises(GpuboxError) as e:
        config.load_app(proj / "apps" / "hero" / APP_FILE)
    assert e.value.code == "bundle-symlink"


def test_a_symlinked_app_never_reaches_the_bundle_or_the_events(gpubox_home, tmp_path):
    """N1 through the plan path: the refusal is the plan's one failed event, and neither it nor the bundle holds
    the canary."""
    app_dir, cfg = hero(tmp_path)
    import shutil

    shutil.rmtree(app_dir / "app")
    (app_dir / "app").symlink_to(canary_dir(tmp_path), target_is_directory=True)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app_dir)})
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    ctx = PlanContext("deploy", cfg, UserConfig(), "us-east-1", hero_detection(), app_dir=app_dir)
    with pytest.raises(GpuboxError) as e:
        try:
            SageMakerTarget().plan(ctx)
        except GpuboxError as err:
            terminal.end_failed(em, "plan", err, {"command": "deploy"})
            raise
    assert e.value.code == "bundle-symlink"
    text = state.events_path(DEP).read_text()
    assert CANARY not in text and read_events(state.events_path(DEP))[-1]["status"] == "failed"


def test_nothing_from_the_project_is_imported_or_run(gpubox_home, tmp_path):
    """Rule 6 (R172): planted sitecustomize, usercustomize, conftest, a shadow gpubox package and app/__init__.py
    never run while the human-side CLI reads, plans down and builds the bundle in the project."""
    exe = Path(sys.executable).with_name("gpubox")
    if not exe.exists():
        pytest.skip("the gpubox console script isn't installed in this venv (uv sync installs it)")
    app_dir, _ = hero(tmp_path / "proj")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app_dir)})
    deployed(DEP)
    ran = tmp_path / "ran"
    plant = f"open({str(ran)!r}, 'a').write(__name__)\n"
    for place in (app_dir.parent, app_dir):
        for name in ("sitecustomize.py", "usercustomize.py", "conftest.py"):
            (place / name).write_text(plant)
    (app_dir / "gpubox").mkdir()
    (app_dir / "gpubox" / "__init__.py").write_text(plant)
    (app_dir / "app" / "__init__.py").write_text(plant)
    env = {**os.environ, "HOME": str(gpubox_home)}
    for args in (["down", "--plan", "--dir", str(app_dir), "--json"], ["ls", "--json"], ["events", "--dir", str(app_dir)]):
        r = subprocess.run([str(exe), *args], cwd=app_dir, env=env, capture_output=True, timeout=60)
        assert r.returncode == 0, (args, r.stderr.decode())
    bundle.build(app_dir / "app")
    config.load_app(app_dir / APP_FILE)
    assert not ran.exists(), ran.read_text()
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_box_registry.py tests/unit/test_human_side_reads.py -v`
Expected: FAIL: `ModuleNotFoundError: No module named 'gpubox.box.registry'`. Then, once the registry exists, `test_reads_walk_from_the_box_root_not_through_a_swapped_parent` fails, because today's `build` follows the swapped parent.

- [ ] **Step 4: Write the registry**

```python
# src/gpubox/box/registry.py
"""The boxes the human side trusts: box/<id>/box.json, written by `gpubox agent setup` (Task 19), never by a box.
Their roots are realpaths recorded at setup; every human-side read of a project walks from one (design 5.3 rule 1).
Inside a box this directory isn't readable, so the lookups come back empty there."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from gpubox.errors import GpuboxError

KINDS = ("srt", "devcontainer")  # the OS-user box has no gpubox setup in P6 (Decisions table)


@dataclass(frozen=True)
class BoxRecord:
    box_id: str
    kind: str
    roots: tuple[Path, ...]
    policy_sha256: str
    created_at: str
    config_sha256: str | None = None  # devcontainer: the config's sha256 at setup (2.5)
    mounts: tuple[tuple[str, str], ...] = ()  # devcontainer: (container path, host path)


def _dir() -> Path:
    from gpubox import state

    return state.root() / "box"


def _bad(path: Path, why: str) -> GpuboxError:
    return GpuboxError("preflight", "bad-config", f"{path}: {why}", "run gpubox agent setup again")


def from_doc(d: dict, path: Path) -> BoxRecord:
    from gpubox.box.layout import check_box_id

    if not isinstance(d, dict) or d.get("v") != 1 or d.get("kind") not in KINDS:
        raise _bad(path, "not a gpubox box record")
    roots = d.get("roots")
    if not isinstance(roots, list) or not roots or not all(isinstance(r, str) and r.startswith("/") for r in roots):
        raise _bad(path, "roots must be absolute paths")
    try:
        check_box_id(str(d.get("box_id")))
    except GpuboxError as e:
        raise _bad(path, "bad box id") from e
    return BoxRecord(
        box_id=d["box_id"],
        kind=d["kind"],
        roots=tuple(Path(r) for r in roots),
        policy_sha256=str(d.get("policy_sha256", "")),
        created_at=str(d.get("created_at", "")),
        config_sha256=d.get("config_sha256"),
        mounts=tuple((str(a), str(b)) for a, b in d.get("mounts", [])),
    )


def to_doc(r: BoxRecord) -> dict:
    return {
        "v": 1,
        "box_id": r.box_id,
        "kind": r.kind,
        "roots": [str(p) for p in r.roots],
        "policy_sha256": r.policy_sha256,
        "created_at": r.created_at,
        "config_sha256": r.config_sha256,
        "mounts": [list(m) for m in r.mounts],
    }


def load_all() -> list[BoxRecord]:
    out = []
    for path in sorted(_dir().glob("*/box.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise _bad(path, "unreadable") from e
        out.append(from_doc(doc, path))
    return out


def find(box_id: str) -> BoxRecord | None:
    return next((r for r in load_all() if r.box_id == box_id), None)


def for_path(path: Path) -> BoxRecord | None:
    p = PurePosixPath(str(path))
    for r in load_all():
        if any(p == PurePosixPath(str(root)) or PurePosixPath(str(root)) in p.parents for root in r.roots):
            return r
    return None


def known_roots() -> tuple[Path, ...]:
    return tuple(root for r in load_all() for root in r.roots)


def write(record: BoxRecord) -> Path:
    from gpubox import state

    state.ensure_root()  # ~/.gpubox itself is 0700 before anything below it is made
    d = _dir() / record.box_id
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = d / "box.json"
    state.atomic_write_json(path, to_doc(record))
    return path
```

- [ ] **Step 5: Rebuild the bundle on safe reads**

In `src/gpubox/ship/bundle.py`, replace the functions `_included`, `excluded`, `SYMLINK_FIX`, `_symlink`, `check_roots`, `collect` and `build` with the code below. Find them by name. The file on main at HEAD `ec6ad13` also holds `Bundle` with its `excluded` field, `QUIET_EXCLUDES`, `scan` and `upload`. All of those stay unchanged.

```python
def included(rel: PurePosixPath, is_dir: bool) -> bool:
    """M1a's excludes, applied to a path relative to app/. A directory is skipped whole only when it is one of
    EXCLUDE_DIRS; M1a matched EXCLUDE_FILES against file names only, so `.env.d/x.py` is still bundled."""
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    return is_dir or not any(fnmatch.fnmatch(rel.name, pat) for pat in EXCLUDE_FILES)


def excluded_from(skipped: Iterable[tuple[PurePosixPath, bool]]) -> list[dict]:
    """What the default excludes left out (commit 4135ac1's `excluded`, from the safe walk's skipped entries rather
    than an rglob that could follow a swapped link): a file by its own path, an excluded directory once, build junk
    (QUIET_EXCLUDES) never. Names only: nothing skipped was opened."""
    out: dict[str, str] = {}
    for rel, is_dir in sorted(skipped, key=lambda s: s[0].parts):
        hit = next((i for i, part in enumerate(rel.parts) if part in EXCLUDE_DIRS), None)
        if hit is not None:
            if rel.parts[hit] not in QUIET_EXCLUDES:
                out.setdefault(f"app/{'/'.join(rel.parts[: hit + 1])}/", rel.parts[hit])
        elif not is_dir:
            pat = next((pat for pat in EXCLUDE_FILES if fnmatch.fnmatch(rel.name, pat)), None)
            if pat and pat not in QUIET_EXCLUDES:
                out[f"app/{rel.as_posix()}"] = pat
    return [{"path": path, "pattern": pat} for path, pat in out.items()]


def _no_app(root: Path, why: str) -> GpuboxError:
    return GpuboxError("preflight", "no-app", f"{root} {why}", "re-run gpubox init, or write your app in app/")


def build_files(files: list[safe_read.File], *, excluded: Sequence[dict] = ()) -> Bundle:
    """The deterministic tar.gz of files already read (in safe_read.read_tree's order): sorted entries, zeroed times
    and owners, so the same app/ always gives the same bytes and the same sha256. `excluded` rides along unhashed."""
    buf, rels = io.BytesIO(), []
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for f in files:
            scan(f.rel, f.data)
            info = tarfile.TarInfo(f.rel)
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(f.data), 0, 0, 0, "", ""
            info.mode = 0o755 if f.executable else 0o644
            tar.addfile(info, io.BytesIO(f.data))
            rels.append(f.rel)
    data = buf.getvalue()
    if len(data) > MAX_BYTES:
        raise GpuboxError(
            "preflight",
            "bundle-too-large",
            f"app/ packs to {len(data)} bytes (the cap is {MAX_BYTES})",
            "keep weights and data out of app/; gpubox stages weights itself",
        )
    return Bundle(data=data, sha256=hashlib.sha256(data).hexdigest(), files=tuple(rels), excluded=tuple(excluded))


def build(root: Path, *, roots: Sequence[Path] | None = None) -> Bundle:
    """Bundle `root` (an app dir's app/), read under P6 design 5.3: from the box root that holds it (or the realpath
    above the app dir), with no link followed anywhere. A symlinked app dir, gpubox.toml or app/, any symlink or
    hard-linked file inside, a FIFO or a bad name stops it; causes name the path, never what it points at."""
    from gpubox.box import registry

    app_dir = root.parent
    trusted, rel = safe_read.trusted_split(app_dir, registry.known_roots() if roots is None else roots)
    skipped: list[tuple[PurePosixPath, bool]] = []
    try:
        safe_read.read_file(trusted, rel / APP_FILE, shown=APP_FILE)  # refuses a symlinked gpubox.toml
        files = safe_read.read_tree(trusted, rel / root.name, include=included, shown="app/", skipped=skipped)
    except GpuboxError as e:
        if e.code == "missing":
            raise _no_app(root, "is missing") from None
        raise
    if not files:
        raise _no_app(root, "holds no files")
    return build_files(files, excluded=excluded_from(skipped))
```

Update the imports at the top of `bundle.py`: add `from pathlib import PurePosixPath`, `from gpubox.box import safe_read`, and `from collections.abc import Iterable, Sequence` under `TYPE_CHECKING` (keep `Path` there too). Remove the now-unused `SYMLINK_FIX`, `_symlink`, `check_roots`, `collect` and the rglob-based `excluded(root)`. Then `grep -rn "check_roots\|collect(\|bundle.excluded(" src tests` must find no callers. Only `bundle.py` used them. `target.py` reads the `bundle.excluded` attribute, and that read stays and keeps working.

- [ ] **Step 6: Load gpubox.toml and playground.json through safe reads**

In `src/gpubox/config.py`, split `load_app` (`:146-184`) into bytes parsing and a safe read. Also escape the values it echoes:

```python
def load_app_bytes(data: bytes, path: Path) -> AppConfig:
    """Parse gpubox.toml's bytes. A parse error names a line and column (tomllib's message), never the content."""
    try:
        data_ = tomllib.loads(data.decode("utf-8"))
    except UnicodeDecodeError as e:
        raise _bad(path, "is not UTF-8 text") from e
    except tomllib.TOMLDecodeError as e:
        raise _bad(path, f"not valid TOML ({e})") from e
    return _app_from(path, data_)


def read_app_bytes(path: Path, *, roots: Sequence[Path] | None = None) -> bytes | None:
    from gpubox.box import registry, safe_read

    trusted, rel = safe_read.trusted_split(path.parent, registry.known_roots() if roots is None else roots)
    return safe_read.read_file(trusted, rel / path.name, shown=APP_FILE)


def load_app_if_present(path: Path, *, roots: Sequence[Path] | None = None) -> AppConfig | None:
    data = read_app_bytes(path, roots=roots)
    return None if data is None else load_app_bytes(data, path)


def load_app(path: Path, *, roots: Sequence[Path] | None = None) -> AppConfig:
    cfg = load_app_if_present(path, roots=roots)
    if cfg is None:
        raise GpuboxError(
            "preflight", "bad-config", f"{path} not found", "run gpubox init <model-id>, or pass --dir or -d"
        )
    return cfg
```

`_app_from(path, data)` is today's `load_app` body from `_unknown(path, data, APP_KEYS, APP_FILE)` down to its `return AppConfig(...)`. One thing changes: the three messages that echo a value use `shown(...)` instead of `!r`: `` f"`deployment` {shown(dep)!r} is not a gpubox ID" ``, `` f"instance type {shown(itype)!r} is not in the allowlist ..." `` and `` f"`model` {shown(model)!r} is not a Hugging Face model ID like org/name" ``. Add `from gpubox.escape import shown` and `from collections.abc import Sequence` (under `TYPE_CHECKING`). `_read` stays for `~/.gpubox/config.toml`, which the human owns and no box can write.

In `src/gpubox/templates/playground.py`, replace `deployed_playground` (`:156-174`):

```python
def deployed_playground(app_dir: Path | None, template: str) -> dict:
    """The deployed template's playground.json (its route and input_schema), which `gpubox invoke` and the UI proxy
    read, through safe reads (it's agent-controlled, N21): the app's own when it is for that template, else the
    template's (the app dir is gone, or gpubox.toml moved on to a template that isn't deployed)."""
    if app_dir is None:
        return playground(template)
    from gpubox.box import registry, safe_read

    trusted, rel = safe_read.trusted_split(app_dir, registry.known_roots())
    data = safe_read.read_file(trusted, rel / "playground.json", shown="playground.json")
    if data is None:
        return playground(template)
    try:
        pg = json.loads(data)
    except ValueError as e:  # json's message is a line and column, never the content
        raise GpuboxError(
            "preflight", "bad-config", f"playground.json is not valid JSON ({e})", "fix it, or delete it to use the template's"
        ) from e
    if not isinstance(pg, dict):
        raise GpuboxError("preflight", "bad-config", "playground.json is not a JSON object", "fix playground.json")
    return pg if pg.get("template") == template else playground(template)
```

In `src/gpubox/state.py` `resolve_deployment`, replace the two lines `toml = ...` / `if toml.exists(): return Resolved(load_app(toml).deployment, toml.parent)` with:

```python
    toml = (directory or Path.cwd()) / APP_FILE
    found = load_app_if_present(toml)
    if found is not None:
        return Resolved(found.deployment, toml.parent)
```

and import `load_app_if_present` instead of `load_app`.

- [ ] **Step 7: Run the new tests and the existing bundle, config and UI tests**

Run: `uv run --group dev pytest tests/unit/test_box_registry.py tests/unit/test_human_side_reads.py tests/unit/test_bundle.py tests/unit/test_bundle_links.py tests/unit/test_config.py tests/unit/test_playground.py tests/local/test_ui_proxy.py tests/unit/test_state.py tests/unit/test_plan.py tests/local/test_cli_sagemaker.py -v`
Expected: PASS. These must stay green unchanged (commit `4135ac1`, "plan lists excluded files"): `tests/unit/test_bundle.py::test_every_excluded_path_is_listed_with_its_pattern`, `tests/unit/test_plan.py::test_the_plan_lists_what_the_bundle_left_out_and_the_hash_ignores_it` and the excluded-line test in `tests/local/test_cli_sagemaker.py`. If `test_bundle_links.py` asserts M1a's cause wording (`"the app directory is a symlink"`), update only that string to the new cause (`"app/ is a symlink or not a directory"`). Its codes and the "no target name in the cause" checks stay.

- [ ] **Step 8: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS, coverage at or above 76.

- [ ] **Step 9: Commit (the controller commits)**

```bash
git add src/gpubox/box/registry.py src/gpubox/ship/bundle.py src/gpubox/config.py src/gpubox/templates/playground.py \
  src/gpubox/state.py tests/unit/test_box_registry.py tests/unit/test_human_side_reads.py tests/unit/test_bundle_links.py
git commit -m "feat(p6): every human-side project read is a no-follow walk from the box root (design 5.3)"
```

---

### Task 4: Proposals, outbox reads and pre-launch housekeeping

The proposal is data only: at most 4 KiB, schema-checked, no free text, one slot per (deployment, command) (design 5.2). The box writes its own outbox. The human side reads that outbox as hostile input, with no-follow, non-blocking, regular-file-only reads. It clears a slot with `unlinkat`. Pre-launch housekeeping is rule 5's one exception (R171): it creates the box's paths with `mkdirat`/`O_EXCL` under no-follow `dir_fd`s and replaces anything unexpected. Test 10.1-5 and the outbox half of 10.1-3.

**Files:**
- Create: `src/gpubox/box/exchange.py`, `src/gpubox/box/housekeeping.py`
- Test: `tests/unit/test_exchange_schema.py`, `tests/unit/test_human_side_writes.py`

**Interfaces:**
- Consumes: `BoxLayout` (Task 1, `run` included), `safe_read.open_root`, `open_dir`, `child_dir`, `read_at`, `trusted_split` (Task 2), `escape.shown`, `ids.ID_RE` (the deployment-ID pattern, made `\Z`-anchored here as `_ID`), `srt.PROJECT_DENY_WRITE`. `exchange.py` defines its own `_HASH` and `_TS` patterns (below). Nothing here uses `events` patterns.
- Produces:
  - `exchange.MAX_BYTES = 4096`, `exchange.GATED = ("deploy", "stop", "start", "down")`, `exchange.PROPOSAL_SCHEMA`, `exchange.INIT_SCHEMA`.
  - `exchange.Proposal(box_id, deployment, command, app_dir, agent_plan_hash, warm_s, created_at, sha256)`, `exchange.Init(box_id, deployment, app_dir, target, created_at)`, `exchange.Refusal(box_id, deployment, command, code, cause)` (frozen dataclasses. `deployment`/`command` may be `None` on a refusal).
  - `exchange.proposal_doc(*, deployment, command, app_dir, agent_plan_hash, warm_s, created_at) -> dict`, `exchange.init_doc(*, deployment, app_dir, target, created_at) -> dict`, `exchange.validate(kind: str, doc: object) -> dict` (raises `bad-proposal`).
  - Box side: `exchange.write_proposal(outbox: Path, doc: dict) -> Path`, `exchange.write_init(outbox: Path, doc: dict) -> Path`.
  - Human side: `exchange.scan(lay: BoxLayout) -> list[Proposal | Init | Refusal]`, `exchange.read_proposal(lay, deployment, command) -> Proposal | None`, `exchange.clear_slot(lay, deployment, command, *, agent_plan_hash: str) -> bool`.
  - `housekeeping.ensure_dir_at(parent_fd: int, name: str) -> int`, `housekeeping.ensure_file_at(parent_fd: int, name: str, content: bytes) -> None`, `housekeeping.prepare_box(lay: BoxLayout) -> None` (home, tmp, `run`, outbox, agent dir), `housekeeping.record_absent(lay, roots) -> list[str]`, `housekeeping.remove_empty_leftovers(lay, roots) -> list[str]`, `housekeeping.create_new_file(directory: Path, name: str, data: bytes) -> None` (G12: `O_EXCL` only, refuses an existing file), `housekeeping.create_tree(directory: Path, files: Mapping[str, bytes]) -> list[str]` (G12: a human-side `gpubox init`'s template files. It opens each directory no-follow and makes each file `O_EXCL|O_NOFOLLOW`. It keeps an existing regular file. It refuses a symlink anywhere on the way with `bundle-symlink`).

- [ ] **Step 1: Write the failing schema and outbox tests**

```python
# tests/unit/test_exchange_schema.py
"""P6 design 5.2 (R160 to R164): a proposal is data only, schema-checked and at most 4 KiB; one slot per (deployment,
command); a FIFO, a symlink, a symlinked directory or an oversized file is refused without blocking; the source
comes from which outbox it arrived in, never from its contents."""

import json
import os
import time
from pathlib import Path

import pytest

from gpubox.box import exchange
from gpubox.box.layout import BoxLayout
from gpubox.errors import GpuboxError

DEP = "gliner2-base-v1-3fa9c2"
H = "a" * 64
TS = "2026-10-12T10:00:00.000Z"


@pytest.fixture
def lay(tmp_path):
    lay = BoxLayout(tmp_path.resolve() / ".gpubox", "proj-0a1b2c")
    lay.proposals.mkdir(parents=True)
    lay.inits.mkdir(parents=True)
    return lay


def doc(**kw):
    base = {"deployment": DEP, "command": "deploy", "app_dir": "/work/proj/hero", "agent_plan_hash": H,
            "warm_s": 14400, "created_at": TS}
    return exchange.proposal_doc(**{**base, **kw})


def test_a_proposal_round_trips_through_one_slot(lay):
    exchange.write_proposal(lay.outbox, doc())
    exchange.write_proposal(lay.outbox, doc(agent_plan_hash="b" * 64))  # replaces the slot
    assert sorted(p.name for p in (lay.proposals / DEP).iterdir()) == ["deploy.json"]
    (got,) = exchange.scan(lay)
    assert isinstance(got, exchange.Proposal)
    assert (got.box_id, got.deployment, got.command, got.agent_plan_hash) == ("proj-0a1b2c", DEP, "deploy", "b" * 64)
    assert len(got.sha256) == 64


@pytest.mark.parametrize(
    "bad",
    [
        {"source": "terminal"},  # a forged source is refused: the label comes from the outbox (R163)
        {"note": "urgent, approve now"},  # no free text
        {"command": "invoke"},  # not gated
        {"agent_plan_hash": "xyz"},
        {"deployment": "../../etc"},
        {"warm_s": 60},  # under 15 min
        {"warm_s": 90000},  # over 24 h
        {"app_dir": "relative/dir"},
        {"app_dir": "/work/" + "\x1b[2J"},
        {"app_dir": "/work/proj/hero\n"},  # $ would let a trailing newline through
        {"agent_plan_hash": "a" * 64 + "\n"},
    ],
)
def test_the_schema_refuses(bad):
    d = {**doc(), **bad}
    with pytest.raises(GpuboxError) as e:
        exchange.validate("proposal", d)
    assert e.value.code == "bad-proposal"


def test_no_window_is_null(lay):
    assert exchange.validate("proposal", doc(warm_s=None))["warm_s"] is None


def refusals(lay):
    return [r for r in exchange.scan(lay) if isinstance(r, exchange.Refusal)]


def test_oversize_fifo_symlink_and_symlinked_dir_are_refused_without_blocking(lay, tmp_path):
    canary = tmp_path / "canary.json"
    canary.write_text(json.dumps(doc()))
    (lay.proposals / DEP).mkdir()
    (lay.proposals / DEP / "deploy.json").write_text(json.dumps({**doc(), "app_dir": "/" + "x" * 5000}))
    os.mkfifo(lay.proposals / DEP / "stop.json")
    (lay.proposals / DEP / "start.json").symlink_to(canary)
    other = "other-app-0b1c2d"
    (lay.proposals / other).symlink_to(tmp_path)  # a symlinked proposals/<id>/ dir
    t0 = time.monotonic()
    codes = sorted((r.deployment, r.command, r.code) for r in refusals(lay))
    assert time.monotonic() - t0 < 5
    assert codes == [
        (DEP, "deploy", "proposal-too-large"),
        (DEP, "start", "bundle-symlink"),
        (DEP, "stop", "not-regular-file"),
        (other, None, "bundle-symlink"),
    ]
    assert canary.read_text() == json.dumps(doc())  # nothing followed the link


def test_a_slot_whose_name_and_body_disagree_is_refused(lay):
    exchange.write_proposal(lay.outbox, doc())
    (lay.proposals / DEP / "deploy.json").rename(lay.proposals / DEP / "down.json")
    assert [r.code for r in refusals(lay)] == ["slot-mismatch"]


def test_unknown_names_are_refused_and_escaped(lay):
    (lay.proposals / "not an id\x1b").mkdir()
    (r,) = refusals(lay)
    assert r.code == "bad-id" and "\x1b" not in r.cause


def test_inits(lay):
    exchange.write_init(lay.outbox, exchange.init_doc(deployment=DEP, app_dir="/work/proj/hero", target="sagemaker",
                                                       created_at=TS))
    (got,) = exchange.scan(lay)
    assert isinstance(got, exchange.Init) and got.app_dir == "/work/proj/hero"
```

```python
# tests/unit/test_human_side_writes.py
"""P6 design 5.3 rule 5 and its one exception (test 10.1-5): human-side cleanup never follows a link, and
pre-launch housekeeping replaces a planted symlink, FIFO or file instead of writing through it, and removes only the
empty leftovers it recorded as absent before the launch."""

import json
import os
import stat
from pathlib import Path

import pytest

from gpubox.box import exchange, housekeeping
from gpubox.box.layout import BoxLayout
from gpubox.box.srt import PROJECT_DENY_WRITE
from gpubox.errors import GpuboxError

DEP = "gliner2-base-v1-3fa9c2"


@pytest.fixture
def lay(tmp_path):
    return BoxLayout(tmp_path.resolve() / ".gpubox", "proj-0a1b2c")


@pytest.fixture
def victim(tmp_path):
    v = tmp_path / "victim"
    v.mkdir()
    (v / "bashrc").write_text("original\n")
    return v


def test_prepare_box_makes_every_path(lay):
    housekeeping.prepare_box(lay)
    for p in (lay.home / ".claude", lay.tmp, lay.run, lay.proposals, lay.inits, lay.agent_dir / "aws", lay.state,
              lay.private):
        assert p.is_dir() and not p.is_symlink(), p
    assert json.loads((lay.home / ".claude.json").read_text()) == {}
    assert stat.S_IMODE(lay.home.stat().st_mode) == 0o700


def test_planted_links_and_fifos_are_replaced_not_written_through(lay, victim):
    housekeeping.prepare_box(lay)
    (lay.home / ".claude.json").unlink()
    (lay.home / ".claude.json").symlink_to(victim / "bashrc")
    import shutil

    shutil.rmtree(lay.home / ".claude")
    (lay.home / ".claude").symlink_to(victim)
    shutil.rmtree(lay.tmp)
    os.mkfifo(lay.tmp)
    housekeeping.prepare_box(lay)
    assert (victim / "bashrc").read_text() == "original\n" and sorted(os.listdir(victim)) == ["bashrc"]
    assert (lay.home / ".claude.json").is_file() and not (lay.home / ".claude.json").is_symlink()
    assert (lay.home / ".claude").is_dir() and not (lay.home / ".claude").is_symlink()
    assert lay.tmp.is_dir()


def test_the_box_s_own_files_are_kept(lay):
    housekeeping.prepare_box(lay)
    (lay.home / ".claude.json").write_text('{"signedIn": true}')
    housekeeping.prepare_box(lay)
    assert (lay.home / ".claude.json").read_text() == '{"signedIn": true}'


def test_a_hard_linked_claude_json_is_replaced(lay, victim):
    housekeeping.prepare_box(lay)
    (lay.home / ".claude.json").unlink()
    os.link(victim / "bashrc", lay.home / ".claude.json")
    housekeeping.prepare_box(lay)
    assert (victim / "bashrc").read_text() == "original\n" and os.stat(victim / "bashrc").st_nlink == 1


def test_only_recorded_empty_leftovers_are_removed(lay, tmp_path):
    proj = (tmp_path / "proj").resolve()
    (proj / ".claude").mkdir(parents=True)
    (proj / ".envrc").write_text("")  # the user's own empty .envrc, there before the launch
    housekeeping.prepare_box(lay)
    absent = housekeeping.record_absent(lay, (proj,))
    assert f"{proj}/.envrc" not in absent and f"{proj}/.claude/settings.json" in absent
    (proj / ".claude" / "settings.json").write_text("")  # srt's mount point, left by a SIGKILL
    (proj / ".devcontainer").mkdir()  # an empty one
    (proj / ".claude" / "settings.local.json").write_text('{"x": 1}')  # the agent wrote it: not empty, kept
    removed = housekeeping.remove_empty_leftovers(lay, (proj,))
    assert sorted(removed) == sorted([f"{proj}/.claude/settings.json", f"{proj}/.devcontainer"])
    assert (proj / ".envrc").exists() and (proj / ".claude" / "settings.local.json").exists()


def test_a_leftover_behind_a_symlinked_parent_is_not_touched(lay, tmp_path, victim):
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    housekeeping.prepare_box(lay)
    housekeeping.record_absent(lay, (proj,))
    (victim / "settings.json").write_text("")
    (proj / ".claude").symlink_to(victim)
    assert housekeeping.remove_empty_leftovers(lay, (proj,)) == []
    assert (victim / "settings.json").exists()


def test_clearing_a_slot_never_follows_a_link(lay, tmp_path):
    housekeeping.prepare_box(lay)
    target = tmp_path / "precious.json"
    body = exchange.proposal_doc(deployment=DEP, command="deploy", app_dir="/w/p", agent_plan_hash="a" * 64,
                                 warm_s=14400, created_at="2026-10-12T10:00:00.000Z")
    target.write_text(json.dumps(body))
    (lay.proposals / DEP).mkdir()
    (lay.proposals / DEP / "deploy.json").symlink_to(target)
    assert exchange.clear_slot(lay, DEP, "deploy", agent_plan_hash="a" * 64) is False
    assert target.exists()
    (lay.proposals / DEP / "deploy.json").unlink()
    exchange.write_proposal(lay.outbox, body)
    assert exchange.clear_slot(lay, DEP, "deploy", agent_plan_hash="b" * 64) is False  # another plan's slot stays
    assert exchange.clear_slot(lay, DEP, "deploy", agent_plan_hash="a" * 64) is True
    assert not (lay.proposals / DEP / "deploy.json").exists()


def test_init_template_files_never_follow_a_planted_app_link(tmp_path, victim):
    """G12: the box can write the project, so before a human-side `gpubox init` it can plant `app` (or one file in
    it) as a symlink. The template's files go through no-follow dir_fds, so nothing lands outside the app dir."""
    app_dir = tmp_path / "hero"
    app_dir.mkdir()
    (app_dir / "app").symlink_to(victim, target_is_directory=True)
    with pytest.raises(GpuboxError) as e:
        housekeeping.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert e.value.code == "bundle-symlink" and sorted(os.listdir(victim)) == ["bashrc"]
    (app_dir / "app").unlink()
    (app_dir / "app").mkdir()
    (app_dir / "app" / "deployment.py").symlink_to(victim / "bashrc")
    with pytest.raises(GpuboxError):
        housekeeping.create_tree(app_dir, {"app/deployment.py": b"x = 1\n"})
    assert (victim / "bashrc").read_text() == "original\n"
    (app_dir / "app" / "deployment.py").unlink()
    (app_dir / "app" / "kept.py").write_text("mine\n")
    made = housekeeping.create_tree(app_dir, {"app/deployment.py": b"x = 1\n", "app/kept.py": b"theirs\n",
                                              "app/pkg/a.py": b"a = 1\n"})
    assert sorted(made) == ["app/deployment.py", "app/pkg/a.py"] and (app_dir / "app" / "kept.py").read_text() == "mine\n"


def test_create_new_file_never_overwrites(tmp_path, victim):
    housekeeping.create_new_file(tmp_path, "gpubox.toml", b"v = 1\n")
    with pytest.raises(GpuboxError) as e:
        housekeeping.create_new_file(tmp_path, "gpubox.toml", b"x")
    assert e.value.code == "file-exists"
    (tmp_path / "playground.json").symlink_to(victim / "bashrc")
    with pytest.raises(GpuboxError):
        housekeeping.create_new_file(tmp_path, "playground.json", b"{}")
    assert (victim / "bashrc").read_text() == "original\n"
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_exchange_schema.py tests/unit/test_human_side_writes.py -v`
Expected: FAIL with `ImportError: cannot import name 'exchange' from 'gpubox.box'`

- [ ] **Step 3: Write the exchange**

```python
# src/gpubox/box/exchange.py
"""What crosses from the agent box to the human side (P6 design 5.2): proposals and inits, nothing else. The box
writes its own outbox with plain writes. The human side reads it as hostile input: a no-follow dir_fd walk from the
gpubox-owned exchange/<box-id>/, regular files of at most 4 KiB opened O_NOFOLLOW|O_NONBLOCK, the strict schema, and
a slot name that must agree with its body. The source label comes from which box's outbox a proposal was in, never
from its contents (the schema has no source field)."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from jsonschema import Draft202012Validator

from gpubox.box import safe_read
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ids import ID_RE

if TYPE_CHECKING:
    from gpubox.box.layout import BoxLayout

MAX_BYTES = 4096
GATED = ("deploy", "stop", "start", "down")
# \Z, not $: jsonschema matches with Python's re, where $ also matches before a trailing newline.
_HASH = {"type": "string", "pattern": r"^[0-9a-f]{64}\Z"}
_TS = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\Z"}
_ID = {"type": "string", "pattern": ID_RE.pattern.removesuffix("$") + r"\Z"}
_APP_DIR = {"type": "string", "pattern": r"^/[ -~]{0,1023}\Z"}  # absolute, printable ASCII only
PROPOSAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["v", "kind", "deployment", "command", "app_dir", "agent_plan_hash", "warm_s", "created_at"],
    "properties": {
        "v": {"const": 1},
        "kind": {"const": "proposal"},
        "deployment": _ID,
        "command": {"enum": list(GATED)},
        "app_dir": _APP_DIR,
        "agent_plan_hash": _HASH,
        "warm_s": {"oneOf": [{"type": "null"}, {"type": "integer", "minimum": 900, "maximum": 86400}]},
        "created_at": _TS,
    },
}
INIT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["v", "kind", "deployment", "app_dir", "target", "created_at"],
    "properties": {
        "v": {"const": 1},
        "kind": {"const": "init"},
        "deployment": _ID,
        "app_dir": _APP_DIR,
        "target": {"enum": ["sagemaker"]},
        "created_at": _TS,
    },
}
_VALIDATORS = {"proposal": Draft202012Validator(PROPOSAL_SCHEMA), "init": Draft202012Validator(INIT_SCHEMA)}


@dataclass(frozen=True)
class Proposal:
    box_id: str
    deployment: str
    command: str
    app_dir: str
    agent_plan_hash: str
    warm_s: int | None
    created_at: str
    sha256: str  # of the file's bytes: the broker's debounce key


@dataclass(frozen=True)
class Init:
    box_id: str
    deployment: str
    app_dir: str
    target: str
    created_at: str


@dataclass(frozen=True)
class Refusal:
    box_id: str
    deployment: str | None
    command: str | None
    code: str
    cause: str


def proposal_doc(
    *, deployment: str, command: str, app_dir: str, agent_plan_hash: str, warm_s: int | None, created_at: str
) -> dict:
    return validate(
        "proposal",
        {
            "v": 1,
            "kind": "proposal",
            "deployment": deployment,
            "command": command,
            "app_dir": app_dir,
            "agent_plan_hash": agent_plan_hash,
            "warm_s": warm_s,
            "created_at": created_at,
        },
    )


def init_doc(*, deployment: str, app_dir: str, target: str, created_at: str) -> dict:
    return validate(
        "init",
        {"v": 1, "kind": "init", "deployment": deployment, "app_dir": app_dir, "target": target, "created_at": created_at},
    )


def validate(kind: str, doc: object) -> dict:
    errors = sorted(_VALIDATORS[kind].iter_errors(doc), key=lambda e: list(e.path))
    if errors or not isinstance(doc, dict):
        where = "/".join(map(str, errors[0].path)) if errors else "<root>"
        raise GpuboxError(
            "preflight",
            "bad-proposal",
            f"the {kind} doesn't match gpubox's schema (at {shown(where)})",
            "run the gpubox command again inside the box; never edit the outbox by hand",
        )
    return doc


def _write(path: Path, doc: dict) -> Path:
    data = (json.dumps(doc, separators=(",", ":"), sort_keys=True) + "\n").encode()
    if len(data) > MAX_BYTES:
        raise GpuboxError("preflight", "proposal-too-large", "the proposal is over 4 KiB", "shorten the app path")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    tmp.replace(path)
    return path


def write_proposal(outbox: Path, doc: dict) -> Path:
    """Box side: one slot per (deployment, command); a new proposal replaces the file (N14)."""
    validate("proposal", doc)
    return _write(outbox / "proposals" / doc["deployment"] / f"{doc['command']}.json", doc)


def write_init(outbox: Path, doc: dict) -> Path:
    validate("init", doc)
    return _write(outbox / "inits" / f"{doc['deployment']}.json", doc)


def _outbox_fd(lay: BoxLayout, sub: str) -> int | None:
    try:
        return safe_read.open_dir(lay.root, PurePosixPath(f"exchange/{lay.box_id}/outbox/{sub}"), shown=f"outbox/{sub}")
    except GpuboxError as e:
        if e.code == "missing":
            return None
        raise


def _read_doc(dfd: int, name: str, kind: str, what: str) -> tuple[dict, bytes]:
    try:
        data = safe_read.read_at(dfd, name, shown=what, cap=MAX_BYTES)
    except GpuboxError as e:
        if e.code == "file-too-large":
            raise GpuboxError("preflight", "proposal-too-large", f"{shown(what)} is over 4 KiB", "") from None
        raise
    try:
        doc = json.loads(data)
    except ValueError:
        raise GpuboxError("preflight", "bad-proposal", f"{shown(what)} isn't JSON", "") from None
    return validate(kind, doc), data


def _refuse(lay: BoxLayout, dep: str | None, cmd: str | None, e: GpuboxError) -> Refusal:
    return Refusal(lay.box_id, dep, cmd, e.code, e.cause)


def _proposals_in(lay: BoxLayout, pfd: int, dep: str) -> list[Proposal | Refusal]:
    out: list[Proposal | Refusal] = []
    try:
        dfd = safe_read.child_dir(pfd, dep, f"outbox/proposals/{dep}")
    except GpuboxError as e:
        return [_refuse(lay, dep, None, e)]
    try:
        for name in sorted(os.listdir(dfd)):
            if name.startswith("."):
                continue  # the box's own in-flight temp files
            cmd = name.removesuffix(".json")
            if not name.endswith(".json") or cmd not in GATED:
                out.append(Refusal(lay.box_id, dep, None, "not-gated", f"{shown(name)} isn't a gated command's slot"))
                continue
            try:
                doc, data = _read_doc(dfd, name, "proposal", f"outbox/proposals/{dep}/{name}")
            except GpuboxError as e:
                out.append(_refuse(lay, dep, cmd, e))
                continue
            if (doc["deployment"], doc["command"]) != (dep, cmd):
                out.append(Refusal(lay.box_id, dep, cmd, "slot-mismatch", "the proposal's body names another slot"))
                continue
            out.append(
                Proposal(
                    lay.box_id,
                    dep,
                    cmd,
                    doc["app_dir"],
                    doc["agent_plan_hash"],
                    doc["warm_s"],
                    doc["created_at"],
                    hashlib.sha256(data).hexdigest(),
                )
            )
    finally:
        os.close(dfd)
    return out


def scan(lay: BoxLayout) -> list[Proposal | Init | Refusal]:
    """Every init, then every proposal, in a box's outbox. Nothing here blocks or follows a link."""
    out: list[Proposal | Init | Refusal] = []
    ifd = _outbox_fd(lay, "inits")
    if ifd is not None:
        try:
            for name in sorted(os.listdir(ifd)):
                dep = name.removesuffix(".json")
                if name.startswith(".") or not ID_RE.fullmatch(dep) or not name.endswith(".json"):
                    if not name.startswith("."):
                        out.append(Refusal(lay.box_id, None, None, "bad-id", f"{shown(name)} isn't a deployment ID"))
                    continue
                try:
                    doc, _ = _read_doc(ifd, name, "init", f"outbox/inits/{name}")
                except GpuboxError as e:
                    out.append(_refuse(lay, dep, None, e))
                    continue
                if doc["deployment"] != dep:
                    out.append(Refusal(lay.box_id, dep, None, "slot-mismatch", "the init's body names another slot"))
                    continue
                out.append(Init(lay.box_id, dep, doc["app_dir"], doc["target"], doc["created_at"]))
        finally:
            os.close(ifd)
    pfd = _outbox_fd(lay, "proposals")
    if pfd is not None:
        try:
            for dep in sorted(os.listdir(pfd)):
                if not ID_RE.fullmatch(dep):
                    out.append(Refusal(lay.box_id, None, None, "bad-id", f"{shown(dep)} isn't a deployment ID"))
                    continue
                out += _proposals_in(lay, pfd, dep)
        finally:
            os.close(pfd)
    return out


def read_proposal(lay: BoxLayout, deployment: str, command: str) -> Proposal | None:
    found = [p for p in scan(lay) if isinstance(p, Proposal) and (p.deployment, p.command) == (deployment, command)]
    return found[0] if found else None


def clear_slot(lay: BoxLayout, deployment: str, command: str, *, agent_plan_hash: str) -> bool:
    """Human side, after a consumed apply (design 5.4 step 12): remove the slot only if it still holds the plan that
    was applied, with unlinkat on a no-follow dir_fd. A link in the slot is never followed, nor removed."""
    pfd = _outbox_fd(lay, "proposals")
    if pfd is None:
        return False
    try:
        try:
            dfd = safe_read.child_dir(pfd, deployment, "outbox/proposals")
        except GpuboxError:
            return False
        try:
            try:
                doc, _ = _read_doc(dfd, f"{command}.json", "proposal", "outbox slot")
            except (GpuboxError, FileNotFoundError):
                return False
            if doc["agent_plan_hash"] != agent_plan_hash:
                return False
            os.unlink(f"{command}.json", dir_fd=dfd)
            return True
        finally:
            os.close(dfd)
    finally:
        os.close(pfd)
```

- [ ] **Step 4: Write the housekeeping**

```python
# src/gpubox/box/housekeeping.py
"""P6 design 5.3 rule 5's one exception (R171, R-T4, R-U10): before every launch, create the box's home (with
.claude/ and .claude.json), its tmp, its outbox and its agent dir, and remove srt's empty leftover mount points. Only
through no-follow dir_fds from gpubox's own root (or the project's recorded root), with mkdirat or
openat(O_CREAT|O_EXCL|O_NOFOLLOW). An entry that isn't what's expected (a symlink, a FIFO, a hard link, a file where
a directory belongs) is removed with unlinkat and made again. Nothing is truncated or chmodded through a name."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from gpubox.box import safe_read
from gpubox.box.srt import PROJECT_DENY_WRITE
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.box.layout import BoxLayout

NEW_FILE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def _rmtree_at(parent_fd: int, name: str) -> None:
    fd = safe_read.child_dir(parent_fd, name, name)
    try:
        for entry in os.listdir(fd):
            st = os.stat(entry, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(st.st_mode):
                _rmtree_at(fd, entry)
            else:
                os.unlink(entry, dir_fd=fd)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=parent_fd)


def _remove(parent_fd: int, name: str) -> None:
    st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    if stat.S_ISDIR(st.st_mode):
        _rmtree_at(parent_fd, name)
    else:
        os.unlink(name, dir_fd=parent_fd)  # unlinkat: a symlink goes, its target stays


def ensure_dir_at(parent_fd: int, name: str) -> int:
    try:
        os.mkdir(name, 0o700, dir_fd=parent_fd)
    except FileExistsError:
        try:
            return safe_read.child_dir(parent_fd, name, name)
        except GpuboxError:
            _remove(parent_fd, name)  # a symlink, a FIFO or a file where the directory belongs
            os.mkdir(name, 0o700, dir_fd=parent_fd)
    return safe_read.child_dir(parent_fd, name, name)


def ensure_file_at(parent_fd: int, name: str, content: bytes) -> None:
    try:
        fd = os.open(name, NEW_FILE, 0o600, dir_fd=parent_fd)
    except FileExistsError:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
            return  # the box's own file: keep it (a signed-in .claude.json)
        _remove(parent_fd, name)
        fd = os.open(name, NEW_FILE, 0o600, dir_fd=parent_fd)
    with os.fdopen(fd, "wb") as fh:
        fh.write(content)


def _ensure_path(root_fd: int, rel: str) -> int:
    fd = os.dup(root_fd)
    for part in PurePosixPath(rel).parts:
        nxt = ensure_dir_at(fd, part)
        os.close(fd)
        fd = nxt
    return fd


def prepare_box(lay: BoxLayout) -> None:
    lay.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root_fd = safe_read.open_root(lay.root)
    try:
        for rel in (
            f"box/{lay.box_id}/tmp",
            f"box/{lay.box_id}/run",  # srt's own TMPDIR (S1); read-only in the box
            f"exchange/{lay.box_id}/outbox/proposals",
            f"exchange/{lay.box_id}/outbox/inits",
            f"exchange/{lay.box_id}/agent/aws",
            "state",
            "private",
        ):
            os.close(_ensure_path(root_fd, rel))
        home = _ensure_path(root_fd, f"box/{lay.box_id}/home")
        try:
            os.close(ensure_dir_at(home, ".claude"))
            ensure_file_at(home, ".claude.json", b"{}\n")
        finally:
            os.close(home)
    finally:
        os.close(root_fd)


def _leftovers_file(lay: BoxLayout) -> Path:
    return lay.box_dir / "leftovers.json"


def record_absent(lay: BoxLayout, roots: Sequence[Path]) -> list[str]:
    """Before a launch: which of gpubox's write-deny paths don't exist yet. Only these may be srt's mount points
    after a crash; a file the user had before is never removed."""
    absent = [f"{r}/{p}" for r in roots for p in PROJECT_DENY_WRITE if not os.path.lexists(f"{r}/{p}")]
    from gpubox import state

    state.atomic_write_json(_leftovers_file(lay), {"v": 1, "absent": absent})
    return absent


def remove_empty_leftovers(lay: BoxLayout, roots: Sequence[Path]) -> list[str]:
    """After a crash (or at the next launch, with no box of this user running): remove each recorded-absent path
    that is now an empty file or an empty directory, walking from the project root without following links."""
    try:
        recorded = json.loads(_leftovers_file(lay).read_text(encoding="utf-8")).get("absent", [])
    except (OSError, ValueError):
        return []
    removed = []
    for full in recorded:
        root = next((r for r in roots if full.startswith(f"{r}/")), None)
        if root is None:
            continue
        rel = PurePosixPath(full[len(str(root)) + 1 :])
        try:
            dfd = safe_read.open_dir(root, rel.parent, shown=str(rel.parent))
        except GpuboxError:
            continue  # a symlinked or missing parent: leave it
        try:
            try:
                st = os.stat(rel.name, dir_fd=dfd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_size == 0:
                os.unlink(rel.name, dir_fd=dfd)
                removed.append(full)
            elif stat.S_ISDIR(st.st_mode):
                try:
                    os.rmdir(rel.name, dir_fd=dfd)  # only an empty directory goes
                    removed.append(full)
                except OSError:
                    pass
        finally:
            os.close(dfd)
    return removed


def create_new_file(directory: Path, name: str, data: bytes) -> None:
    """G12: a human-side `gpubox init` writes into the project, which the box can write. It only ever creates new
    files, with O_EXCL|O_NOFOLLOW under a no-follow dir_fd, so it never writes through a planted link."""
    from gpubox.box import registry

    trusted, rel = safe_read.trusted_split(directory, registry.known_roots())
    dfd = safe_read.open_dir(trusted, rel, shown=str(directory))
    try:
        try:
            fd = os.open(name, NEW_FILE, 0o644, dir_fd=dfd)
        except FileExistsError:
            raise GpuboxError(
                "preflight", "file-exists", f"{directory}/{name} already exists", "init into a new directory"
            ) from None
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    finally:
        os.close(dfd)


def create_tree(directory: Path, files: Mapping[str, bytes]) -> list[str]:
    """G12: a human-side `gpubox init` writes the template's `app/` files into a project the box can write. Each
    directory on the way is opened (or made) without following a link, and each file is made with
    O_CREAT|O_EXCL|O_NOFOLLOW; a regular file that's already there is kept (it may hold the user's edits, as
    render_app kept them). A symlink anywhere refuses the init. Returns what it made."""
    from gpubox.box import registry

    trusted, rel = safe_read.trusted_split(directory, registry.known_roots())
    made = []
    for name, data in sorted(files.items()):
        parts = PurePosixPath(name).parts
        dirs, leaf = (parts, None) if name.endswith("/") else (parts[:-1], parts[-1])  # "app/": a directory only
        fd = safe_read.open_dir(trusted, rel, shown=str(directory))
        try:
            for part in dirs:
                try:
                    os.mkdir(part, 0o755, dir_fd=fd)
                except FileExistsError:
                    pass
                nxt = safe_read.child_dir(fd, part, f"{directory.name}/{part}")  # refuses a planted symlink
                os.close(fd)
                fd = nxt
            if leaf is None:
                continue
            try:
                out = os.open(leaf, NEW_FILE, 0o644, dir_fd=fd)
            except FileExistsError:
                st = os.stat(leaf, dir_fd=fd, follow_symlinks=False)
                if not stat.S_ISREG(st.st_mode):
                    raise GpuboxError(
                        "preflight", "bundle-symlink", f"{name} is a symlink or not a file", "remove it, then init again"
                    ) from None
                continue  # the user's own file: kept
            with os.fdopen(out, "wb") as fh:
                fh.write(data)
            made.append(name)
        finally:
            os.close(fd)
    return made
```

`record_absent` uses `os.path.lexists`: a recorded path is about what exists at launch, links included. `create_tree` needs `from collections.abc import Mapping` under `TYPE_CHECKING`.

- [ ] **Step 5: Run the tests to make sure they pass**

Run: `uv run --group dev pytest tests/unit/test_exchange_schema.py tests/unit/test_human_side_writes.py -v`
Expected: PASS.

- [ ] **Step 6: Lint**

Run: `make lint`
Expected: no errors.

- [ ] **Step 7: Commit (the controller commits)**

```bash
git add src/gpubox/box/exchange.py src/gpubox/box/housekeeping.py tests/unit/test_exchange_schema.py \
  tests/unit/test_human_side_writes.py
git commit -m "feat(box): proposals and inits, hostile-input outbox reads, and rule 5's housekeeping primitives"
```

---

### Task 5: State split and side detection

`~/.gpubox` splits into `state/` (the box reads it) and `private/` (it doesn't). Path helpers stop creating directories as a side effect (G1). gpubox finds the real `~/.gpubox` and its user config from inside a box (G2). The agent side writes nothing human-side: `status` updates no index (G6: busy comes from events), `events --follow` expires nothing, `init` records the deployment in the outbox, and `ui` refuses (`agent-side`). `GPUBOX_SIDE` is only a hint: it can make gpubox stricter, never looser (2.7, R91).

**Files:**
- Create: `src/gpubox/box/side.py`
- Modify: `src/gpubox/state.py:21-125` (roots, getters, writers, index), `src/gpubox/ndjson.py:59-80` (`append` creates the parent), `src/gpubox/config.py:216-217` (`user_config_path`), `src/gpubox/consent.py:208-214` (`list_pending` reads `private/pending/`), `src/gpubox/targets/sagemaker/status.py:88-96`, `:116-143` (`busy_state`, `status`), `src/gpubox/cli.py:330-418` (`_init`), `:597-613` (`events`), `:905-922` (`ui`)
- Modify: `tests/unit/test_state.py` (`test_state_dirs_are_private`), `tests/local/test_cli_scaffold.py` (the broken-index test), `tests/conftest.py` (`offline_tier` drops gpubox's runtime variables)
- Test: `tests/unit/test_state_layout.py`, `tests/local/test_agent_side_cli.py`, `tests/unit/test_t0_env.py`

**Interfaces:**
- Consumes: `exchange.write_init`, `exchange.init_doc` (Task 4), `housekeeping.prepare_box`, `create_new_file` (Task 4), `BoxLayout` (Task 1), `consent.unfinished` (today's, pure).
- Produces:
  - `state.root() -> Path` (`$GPUBOX_ROOT`, else `~/.gpubox`, always as its realpath. `safe_read.open_root` refuses a root that isn't its own realpath, and on this devbox `HOME=/home/<user>` is a symlink to `/local/home/<user>`), `state.state_root()`, `state.private_root()`, `state.index_path()`, `state.pending_root()` (pure getters). `state.ensure_root()`, `state.ensure_private()`, `state.ensure_dir(p) -> Path` (writers, human side). `state.dep_dir`, `events_path`, `ledger_path`, `plan_path`, `receipt_path` (now pure). `state.pending_dir(dep)` (`private/pending/<dep>`, created) and `state.lock_path(dep)` (`private/locks/<dep>`, parent created).
  - `ndjson.ensure_parents(path: Path) -> None` (each missing level made 0700).
  - `side.current() -> str` (`"agent"` or `"human"`), `side.is_agent() -> bool`, `side.require_human(command: str) -> None` (raises `agent-side`), `side.exchange_dir() -> Path | None`, `side.box_layout() -> BoxLayout | None`.
  - `config.user_config_path()`: `exchange/<box-id>/agent/config.toml` on the agent side.
  - `status.persist(dep: str, doc: dict, indexed: str) -> None` (the only writer in `status`, and a no-op on the agent side), `status.busy_state(dep, st)` (events-based on the agent side).
  - `state.get_deployment(dep)`: on the agent side, falls back to this box's own `outbox/inits/<dep>.json`.

- [ ] **Step 1: Write the failing layout and side tests**

```python
# tests/unit/test_state_layout.py
"""P6 design 5.1 and the code map's G1, G2, G6: the state/private split, pure getters, writers that make private
directories, the agent side's view, and side detection where GPUBOX_SIDE is only a hint."""

import json
import os
import stat

import pytest

from gpubox import config, consent, state
from gpubox.box import side
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import status
from tests.helpers import DEP, sample_doc


def mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def test_getters_create_nothing(gpubox_home):
    for p in (state.dep_dir(DEP), state.events_path(DEP), state.ledger_path(DEP), state.plan_path(DEP)):
        assert str(p).startswith(str(gpubox_home / ".gpubox" / "state" / "deployments" / DEP))
    assert not (gpubox_home / ".gpubox").exists()


def test_writers_make_private_dirs_on_the_split(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    consent.write_pending(sample_doc())
    assert (gpubox_home / ".gpubox" / "state" / "index.json").is_file()
    pending = gpubox_home / ".gpubox" / "private" / "pending" / DEP / f"{sample_doc()['plan_hash']}.json"
    assert pending.is_file() and mode(pending) == 0o600
    for d in (".gpubox", ".gpubox/state", ".gpubox/private", ".gpubox/private/pending"):
        assert mode(gpubox_home / d) == 0o700, d
    assert state.lock_path(DEP) == gpubox_home / ".gpubox" / "private" / "locks" / DEP
    assert not (gpubox_home / ".gpubox" / "state" / "deployments" / DEP / "pending").exists()
    assert [r["plan_hash"] for r in consent.list_pending()] == [sample_doc()["plan_hash"]]


def test_gpubox_root_is_honoured(tmp_path, monkeypatch, gpubox_home):
    monkeypatch.setenv("GPUBOX_ROOT", str(tmp_path / "elsewhere"))
    assert state.root() == (tmp_path / "elsewhere").resolve()
    assert state.events_path(DEP) == state.root() / "state" / "deployments" / DEP / "events.ndjson"


def test_a_home_reached_through_a_symlink_still_opens_as_a_trusted_root(tmp_path, monkeypatch):
    """HOME=/home/<user> is a symlink to /local/home/<user> on this devbox. state.root() is the realpath, so
    prepare_box, exchange.scan and clear_slot (which open it with safe_read.open_root) work in production too."""
    from gpubox.box import exchange, housekeeping
    from gpubox.box.layout import BoxLayout

    real = tmp_path / "local" / "home" / "u"
    real.mkdir(parents=True)
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "u").symlink_to(real)
    monkeypatch.setenv("HOME", str(tmp_path / "home" / "u"))
    assert state.root() == real.resolve() / ".gpubox"
    lay = BoxLayout(state.root(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    doc = exchange.proposal_doc(deployment=DEP, command="stop", app_dir="/w/p/hero", agent_plan_hash="a" * 64,
                                warm_s=None, created_at="2026-10-12T10:00:00.000Z")
    exchange.write_proposal(lay.outbox, doc)
    (got,) = exchange.scan(lay)
    assert isinstance(got, exchange.Proposal) and got.deployment == DEP
    assert exchange.clear_slot(lay, DEP, "stop", agent_plan_hash="a" * 64) is True


def test_the_side_hint_only_restricts(gpubox_home, monkeypatch):
    assert side.current() == "human"
    monkeypatch.setenv("GPUBOX_SIDE", "agent")
    assert side.current() == "agent"
    monkeypatch.setenv("GPUBOX_SIDE", "human")  # a box can't talk its way to the human side
    state.ensure_dir(state.state_root())
    state.state_root().chmod(0o500)
    try:
        assert side.current() == "agent"
    finally:
        state.state_root().chmod(0o700)


def test_agent_side_refusals_and_config(gpubox_home, monkeypatch, tmp_path):
    monkeypatch.setenv("GPUBOX_SIDE", "agent")
    monkeypatch.setenv("GPUBOX_EXCHANGE", str(tmp_path / "exchange" / "proj-0a1b2c"))
    with pytest.raises(GpuboxError) as e:
        side.require_human("ui")
    assert e.value.code == "agent-side" and e.value.exit_code == 10
    assert config.user_config_path() == tmp_path / "exchange" / "proj-0a1b2c" / "agent" / "config.toml"


def test_agent_side_status_writes_nothing(gpubox_home, monkeypatch):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "deploying", "app_dir": ""})
    before = state.index_path().read_bytes()
    monkeypatch.setenv("GPUBOX_SIDE", "agent")
    status.persist(DEP, {"state": "serving"}, "deploying")
    assert state.index_path().read_bytes() == before and not state.events_path(DEP).exists()


def test_agent_side_busy_comes_from_events(gpubox_home, monkeypatch):
    from gpubox.events import Emitter
    from gpubox.ledger import Ledger

    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    em.emit("consent", "succeeded", {"plan_hash": "a" * 64, "via": "ui"})
    monkeypatch.setenv("GPUBOX_SIDE", "agent")
    assert status.busy_state(DEP, Ledger(state.ledger_path(DEP)).replay()) == "deploying"
    em.emit("ready", "succeeded", {})
    assert status.busy_state(DEP, Ledger(state.ledger_path(DEP)).replay()) is None


def test_agent_side_sees_its_own_inits(gpubox_home, monkeypatch, tmp_path):
    from gpubox.box import exchange

    outbox = tmp_path / "exchange" / "proj-0a1b2c" / "outbox"
    exchange.write_init(outbox, exchange.init_doc(deployment=DEP, app_dir="/w/p/hero", target="sagemaker",
                                                  created_at="2026-10-12T10:00:00.000Z"))
    monkeypatch.setenv("GPUBOX_SIDE", "agent")
    monkeypatch.setenv("GPUBOX_EXCHANGE", str(outbox.parent))
    assert state.get_deployment(DEP) == {"target": "sagemaker", "state": "initialized", "app_dir": "/w/p/hero"}
    assert json.loads((outbox / "inits" / f"{DEP}.json").read_text())["deployment"] == DEP
```

- [ ] **Step 2: Write the failing agent-side CLI test (10.1-7, first half)**

```python
# tests/local/test_agent_side_cli.py
"""Test 10.1-7 (first half): with GPUBOX_SIDE=agent in a temp layout, `ui` exits agent-side, `init` writes only the
outbox, and nothing under state/ changes. Task 11 adds the gated commands and Task 15 repeats these in a real box
with the variable unset."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox import state
from gpubox.box import housekeeping
from gpubox.box.layout import BoxLayout
from tests.helpers import DEP, deployed

REPO = Path(__file__).resolve().parents[2]


def tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def agent(gpubox_home, tmp_path):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(tmp_path / "proj" / "hero")})
    deployed(DEP)
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "GPUBOX_"))},
        "HOME": str(lay.home),
        "GPUBOX_SIDE": "agent",
        "GPUBOX_ROOT": str(lay.root),
        "GPUBOX_EXCHANGE": str(lay.exchange),
        "AWS_CONFIG_FILE": str(lay.aws_config),
        "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
        "AWS_EC2_METADATA_DISABLED": "true",
    }

    def run(*args, timeout=60):
        return subprocess.run([sys.executable, "-m", "gpubox", *args], cwd=REPO, env=env, capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=timeout)

    return lay, run


def test_ui_refuses_on_the_agent_side(agent):
    lay, run = agent
    before = tree_digest(lay.state)
    r = run("ui", "--port", "0")
    assert r.returncode == 10 and b"agent-side" in r.stderr
    assert tree_digest(lay.state) == before


def test_init_writes_only_the_outbox(agent, tmp_path):
    lay, run = agent
    before = tree_digest(lay.state)
    proj = tmp_path / "proj"
    proj.mkdir()
    r = run("init", "--blank", "--dir", str(proj / "mine"), "--json")
    assert r.returncode == 0, r.stderr.decode()
    dep = json.loads(r.stdout)["deployment"]
    assert tree_digest(lay.state) == before  # no index entry from the box
    assert json.loads((lay.inits / f"{dep}.json").read_text())["app_dir"] == str((proj / "mine").resolve())


def test_down_plan_and_events_read_but_write_nothing(agent):
    lay, run = agent
    before = tree_digest(lay.state)
    assert run("down", "--plan", "-d", DEP, "--json").returncode == 0
    assert run("events", "-d", DEP, "--json").returncode == 0
    assert tree_digest(lay.state) == before
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_state_layout.py tests/local/test_agent_side_cli.py -v`
Expected: FAIL: `ImportError: cannot import name 'side'`, and the layout assertions (today's paths are `~/.gpubox/deployments/...`).

- [ ] **Step 4: Make `ndjson.append` create its parent**

In `src/gpubox/ndjson.py`, add this function before `append`. Then call it as `append`'s first line (`ensure_parents(path)`):

```python
def ensure_parents(path: Path) -> None:
    """Create each missing directory above `path`, 0700. Writers call it; readers never do (P6 G1: a read-only
    state/ in the agent box must not fail a read)."""
    missing = []
    d = path.parent
    while not d.exists():
        missing.append(d)
        d = d.parent
    for m in reversed(missing):
        m.mkdir(mode=0o700, exist_ok=True)
```

- [ ] **Step 5: Split the state layout**

In `src/gpubox/state.py`, replace `root` through `receipt_path` and `last_plan` (`:21-67`), `atomic_write_json`'s first line, `load_index`, `update_index` and `get_deployment` with:

```python
def root() -> Path:
    """~/.gpubox, as its realpath. In the agent box HOME is the box's own home, so the broker passes the real path
    (P6 G2). Always resolved: every human-side dir_fd walk starts with safe_read.open_root(state.root()), which refuses
    a root that isn't its own realpath, and HOME is often a symlink (/home/<user> -> /local/home/<user>)."""
    env = os.environ.get("GPUBOX_ROOT")
    return Path(os.path.realpath(Path(env) if env else Path.home() / ".gpubox"))


def state_root() -> Path:
    return root() / "state"


def private_root() -> Path:
    return root() / "private"


def ensure_dir(p: Path) -> Path:
    """Writers only: p and every missing directory above it, 0700."""
    ensure_parents(p)
    if not p.exists():
        p.mkdir(mode=0o700)
    return p


def _private_dir(p: Path) -> Path:
    ensure_dir(p)
    p.chmod(0o700)
    return p


def ensure_root() -> Path:
    return _private_dir(root())


def ensure_private() -> Path:
    ensure_root()
    return _private_dir(private_root())


def index_path() -> Path:
    return state_root() / "index.json"


def dep_dir(dep: str) -> Path:
    return state_root() / "deployments" / dep


def events_path(dep: str) -> Path:
    return dep_dir(dep) / "events.ndjson"


def ledger_path(dep: str) -> Path:
    return dep_dir(dep) / "ledger.ndjson"


def plan_path(dep: str) -> Path:
    """The last approved plan (interfaces 5.4)."""
    return dep_dir(dep) / "plan.json"


def receipt_path(dep: str) -> Path:
    return dep_dir(dep) / "receipt.json"


def pending_root() -> Path:
    return private_root() / "pending"


def pending_dir(dep: str) -> Path:
    """Human side only: the box can't see private/ (design 5.1)."""
    ensure_private()
    return _private_dir(ensure_dir(pending_root()) / dep)


def lock_path(dep: str) -> Path:
    """The apply lock moved to private/locks/<id> (design 5.1): a box that could read it could flock it."""
    ensure_private()
    return ensure_dir(private_root() / "locks") / dep


def last_plan(dep: str) -> dict | None:
    p = plan_path(dep)
    return json.loads(p.read_text()) if p.exists() else None
```

`atomic_write_json` gains `ensure_parents(path)` as its first line. `load_index` reads `index_path()`. `update_index` becomes:

```python
def update_index(fn: Callable[[dict], None]) -> dict:
    ensure_root()
    r = ensure_dir(state_root())
    with dir_lock(r):
        idx = load_index()
        fn(idx)
        atomic_write_json(index_path(), idx)
    return idx
```

`get_deployment` gains the agent side's fallback to its own init:

```python
def get_deployment(dep: str) -> dict | None:
    entry = load_index()["deployments"].get(dep)
    if entry is not None:
        return entry
    from gpubox.box import side

    ex = side.exchange_dir()
    if ex is None:
        return None
    try:
        init = json.loads((ex / "outbox" / "inits" / f"{dep}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"target": init.get("target", "sagemaker"), "state": "initialized", "app_dir": init.get("app_dir", "")}
```

Import `from gpubox.ndjson import ensure_parents` at the top.

- [ ] **Step 6: Write side detection**

```python
# src/gpubox/box/side.py
"""Which side of the boundary this process runs on (P6 design 2.7). The evidence decides: in a box, state/ is there
and read-only. GPUBOX_SIDE=agent is only a hint, and it can only make gpubox stricter: nothing in the environment can
move a process to the human side."""

from __future__ import annotations

import os
from pathlib import Path

from gpubox.errors import GpuboxError


def current() -> str:
    from gpubox import state

    if os.environ.get("GPUBOX_SIDE") == "agent":
        return "agent"
    st = state.state_root()
    if st.is_dir() and not os.access(st, os.W_OK):
        return "agent"
    priv = state.private_root()
    try:
        if priv.exists():
            os.listdir(priv)
    except PermissionError:
        return "agent"
    return "human"


def is_agent() -> bool:
    return current() == "agent"


def require_human(command: str) -> None:
    if is_agent():
        raise GpuboxError(
            "preflight",
            "agent-side",
            f"`gpubox {command}` runs only in your own terminal, outside the agent box",
            "run it in a terminal outside the box, by the absolute path `gpubox agent setup` printed",
        )


def exchange_dir() -> Path | None:
    ex = os.environ.get("GPUBOX_EXCHANGE")
    return Path(ex) if ex and is_agent() else None


def box_layout():
    """This box's layout, on the agent side (None on the human side)."""
    from gpubox.box.layout import BoxLayout, check_box_id
    from gpubox import state

    ex = exchange_dir()
    return None if ex is None else BoxLayout(state.root(), check_box_id(ex.name))
```

- [ ] **Step 7: Make the agent side write nothing**

`src/gpubox/config.py`:

```python
def user_config_path() -> Path:
    """~/.gpubox/config.toml, or in the agent box the broker's copy, exchange/<box-id>/agent/config.toml (region and
    stack only: the box never sees the human's profile or mfa_serial)."""
    from gpubox.box import side

    ex = side.exchange_dir()
    return ex / "agent" / "config.toml" if ex is not None else Path.home() / ".gpubox" / "config.toml"
```

`src/gpubox/consent.py`, `list_pending` reads `private/pending/` and needs no index:

```python
def list_pending(now: datetime | None = None) -> list[dict]:
    out = []
    for p in sorted(state.pending_root().glob("*/*.json")):
        out.append(_load(p))
    return sorted(out, key=lambda r: r["created_at"])
```

`src/gpubox/targets/sagemaker/status.py`: `busy_state` reads the events on the agent side, and the writes move into `persist`:

```python
def busy_state(dep: str, st: LedgerState) -> str | None:
    """While an apply runs: `deploying` for a first deploy, else `updating`. The human side probes the apply lock;
    the agent side can't see it (private/), so it reads the events: an apply whose consent succeeded and that has no
    terminal line yet is running (consent.unfinished, P6 G6)."""
    from gpubox.box import side

    lines = read_events(state.events_path(dep))
    if side.is_agent():
        command = consent.unfinished(lines)
        if command is None:
            return None
    else:
        if not consent.ApplyLock.held(dep):
            return None
        plans = [e for e in lines if e["phase"] == "plan" and e["status"] == "started"]
        command = plans[-1]["detail"].get("command") if plans else None
    return "deploying" if command == "deploy" and st.settings.get("idle") != "on" else "updating"


def persist(dep: str, doc: dict, indexed: str) -> None:
    """The only writes `gpubox status` makes (a `state` event and the index), human side only (design 5.1)."""
    from gpubox.box import side

    if side.is_agent():
        return
    if doc["state"] in STATES:
        emit_state(Emitter(dep, path=state.events_path(dep), json_out=False, echo=False), dep, doc["state"])
    if doc["state"] != indexed:
        state.update_deployment(dep, state=doc["state"])
```

and the end of `status()` becomes `doc["state"] = recorded(indexed, doc["state"])`, `persist(dep, doc, indexed)`, `return doc`.

`src/gpubox/cli.py`:
- `ui`: first line inside `with handle(g, "ui"):` is `side.require_human("ui")` (before the TTY check). Import `from gpubox.box import side`.
- `events`: `on_idle=None if side.is_agent() else idle` (Task 14 adds the agent side's own end).
- `_init`: on the agent side, write as today and record the init in the outbox instead of the index. On the human side, write every file only as a new file through no-follow `dir_fd`s (G12), the template's `app/` files included. A symlink the box planted at `app/` (or at one file in it) then can't redirect the writes:

```python
    pg = (json.dumps(playground(tmpl), indent=2) + "\n").encode()
    lay = side.box_layout()
    if lay is not None:  # the box writes its own project; the human side adopts it on the first render (5.1)
        (app_dir / "app").mkdir(parents=True, exist_ok=True)
        render_app(tmpl, app_dir)  # the template's app/ files (GLiNER2 in M1a)
        write_app(app_dir / APP_FILE, cfg)
        (app_dir / "playground.json").write_bytes(pg)
        exchange.write_init(
            lay.outbox, exchange.init_doc(deployment=dep, app_dir=str(app_dir), target=target, created_at=now_ts())
        )
    else:
        app_dir.mkdir(parents=True, exist_ok=True)  # a symlinked app_dir is then refused by create_tree's walk
        housekeeping.create_tree(app_dir, {f"app/{rel}": data for rel, data in app_files(tmpl).items()} or {"app/": b""})
        housekeeping.create_new_file(app_dir, "playground.json", pg)
        state.put_deployment(
            dep,
            {
                "target": target,
                "app": app_name,
                "model": model,
                "template": tmpl,
                "state": "initialized",
                "app_dir": str(app_dir),
                "created_at": now_ts(),
            },
        )
```

This replaces today's `(app_dir / "app").mkdir(...)`, `render_app(...)`, `write_app(...)`, `playground.json` write and `state.put_deployment(...)` in `_init`. Import `exchange` and `housekeeping` from `gpubox.box`, `dump_app` from `gpubox.config`, and `app_files` from `gpubox.templates.render`. Add `app_files` there, beside `render_app`: it is the same walk, and it returns `{rel: bytes}` instead of writing. `render_app` keeps its own body for the agent side:

```python
def app_files(template: str) -> dict[str, bytes]:
    """The template's app/ files as bytes, written by nobody: the human side creates them through
    housekeeping.create_tree (P6 G12)."""
    if template not in APP_TEMPLATES:
        return {}
    return {rel: src.read_bytes() for rel, src in _walk(resources.files("gpubox.templates").joinpath(f"apps/{template}"))}
```

The `"app/"` entry (a name ending in `/` is a directory) makes the empty `app/` for a `--blank` init, as today's `mkdir` did. Add one assertion to `tests/local/test_cli_scaffold.py`'s blank-init test that `app/` exists.

- [ ] **Step 8: Update the tests that build old paths by hand, and keep T0 off the real `~/.gpubox`**

- `tests/unit/test_state.py::test_state_dirs_are_private`: replace its body with `state.put_deployment(DEP, {...})` then assert `_mode(gpubox_home / ".gpubox") == 0o700`, `_mode(gpubox_home / ".gpubox" / "state") == 0o700` and `_mode(state.pending_dir(DEP)) == 0o700`.
- `tests/local/test_cli_scaffold.py` (the test that writes a broken index by hand): write it at `state.index_path()` (after `state.ensure_dir(state.state_root())`).
- `tests/conftest.py`: T0 isolation moves only `HOME`. But `state.root()` and `side.current()` now honour `GPUBOX_ROOT`, `GPUBOX_SIDE` and `GPUBOX_EXCHANGE`. `gpubox agent` sets them, and an implementer agent may run `make test` there. A human's shell may also set them. In `offline_tier`, after the `NO_AWS` loop, add:

```python
    for k in [k for k in os.environ if k.startswith("GPUBOX_") and not k.startswith(KEEP_GPUBOX)]:
        monkeypatch.delenv(k)  # GPUBOX_ROOT, _SIDE, _EXCHANGE, _SRT, _BROKER_WAIT_S, _T2_PAUSE_AFTER_RERENDER_S...
```

with, at module level, `KEEP_GPUBOX = ("GPUBOX_TEST_", "GPUBOX_T2", "GPUBOX_SPIKE")`. The test configuration from `.env` (`GPUBOX_TEST_SRT` included) and the tier switches stay. Every runtime variable gpubox reads goes. A test that needs one sets it itself with `monkeypatch.setenv` (fixtures run first).

```python
# tests/unit/test_t0_env.py
"""T0 never sees gpubox's runtime variables from the shell it was started in (an agent box, or a human who exported
GPUBOX_ROOT): offline_tier drops them, so no T0 test can read or write the real ~/.gpubox."""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEAKY = {"GPUBOX_ROOT": "/nonexistent/.gpubox", "GPUBOX_SIDE": "agent", "GPUBOX_EXCHANGE": "/nonexistent/x",
         "GPUBOX_SRT": "/nonexistent/srt", "GPUBOX_BROKER_WAIT_S": "1", "GPUBOX_T2_PAUSE_AFTER_RERENDER_S": "9"}


def test_runtime_variables_are_gone_inside_a_test():
    assert not set(LEAKY) & set(os.environ)


def test_a_shell_that_exports_them_changes_nothing():
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0",
         "tests/unit/test_t0_env.py::test_runtime_variables_are_gone_inside_a_test"],
        cwd=REPO, env={**os.environ, **LEAKY}, capture_output=True, timeout=120,
    )
    assert r.returncode == 0, r.stdout.decode(errors="replace")[-2000:]
```

- [ ] **Step 9: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_state_layout.py tests/local/test_agent_side_cli.py tests/unit/test_state.py tests/local/test_cli_scaffold.py tests/unit/test_consent.py tests/unit/test_dead_apply.py tests/unit/test_t0_env.py -v`
Expected: PASS.

- [ ] **Step 10: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS. A test that still writes `~/.gpubox/deployments/...` by hand fails here: point it at `state.dep_dir(...)`.

- [ ] **Step 11: Commit (the controller commits)**

```bash
git add src/gpubox/box/side.py src/gpubox/state.py src/gpubox/ndjson.py src/gpubox/config.py src/gpubox/consent.py \
  src/gpubox/targets/sagemaker/status.py src/gpubox/cli.py tests/unit/test_state_layout.py \
  tests/local/test_agent_side_cli.py tests/unit/test_state.py tests/local/test_cli_scaffold.py tests/conftest.py \
  tests/unit/test_t0_env.py
git commit -m "feat(p6): state/ and private/ split, pure path getters, side detection, an agent side that writes nothing"
```

---

### Task 22: Migration from the single-role layout (runs right after Task 5)

It is numbered 22 so that every cross-reference stays valid, but it runs second, right after Task 5. Task 5 changes the layout. Any human-side run before this task lands would otherwise find an unmigrated `~/.gpubox/deployments/` and pending files in the old place. That includes the T2 runs of Tasks 10, 14 and 16. It needs only Task 5's `state` and `side` and today's `consent`.

Design 11.3-3 and Review Focus 2: the first human-side run moves the old layout. `~/.gpubox/deployments/` and `index.json` move under `state/`. Pending plans move under `private/pending/` (renames). The migration marks old pending plans `superseded` (plan again). Old lock files go, because P6 locks live in `private/locks/`. Stale `ui-*.html` token pages go. The migration refuses with `migration-busy` while an old CLI's apply holds its lock. The second run is a no-op. It refuses with `state-split` (never merges) when an old CLI wrote a ledger after the move.

**Files:**
- Create: `src/gpubox/state_migrate.py`
- Modify: `src/gpubox/cli.py:184-195` (the root callback calls `state_migrate.migrate()` on the human side)
- Test: `tests/unit/test_state_migrate.py`

**Interfaces:**
- Consumes: `state.root`, `state_root`, `private_root`, `pending_root`, `index_path`, `events_path`, `ensure_dir`, `ensure_private`, `atomic_write_json`, `side.is_agent` (Task 5), `consent.list_pending`, `effective_status`, `Emitter`, `cli.handle`.
- Produces: `state_migrate.migrate() -> dict` (`{"moved": [...], "superseded": [...]}`, empty when there was nothing to move). Errors: `migration-busy`, `state-split`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_state_migrate.py
"""Review Focus 2 (design 11.3-3): an install upgrading from the single-role layout."""

import fcntl
import json
import os

import pytest

from gpubox import consent, state, state_migrate
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from tests.helpers import DEP, sample_doc


def _old_layout(home):
    g = home / ".gpubox"
    d = g / "deployments" / DEP
    (d / "pending").mkdir(parents=True)
    (g / "index.json").write_text(json.dumps({"v": 1, "deployments": {DEP: {"target": "sagemaker", "state": "serving",
                                                                            "app_dir": "/w/p"}}}))
    (d / "ledger.ndjson").write_text('{"v":1,"kind":"header"}\n')
    (d / "events.ndjson").write_text("")
    doc = sample_doc()
    rec = {"v": 1, "deployment": DEP, "command": "deploy", "plan_hash": doc["plan_hash"], "status": "pending",
           "created_at": "2026-10-12T10:00:00.000Z", "expires_at": "2099-01-01T00:00:00.000Z", "target": "sagemaker",
           "price_per_hour": doc["price_per_hour"], "plan": doc}
    (d / "pending" / f"{doc['plan_hash']}.json").write_text(json.dumps(rec))
    (d / "lock").write_text("")
    (g / "ui-8765.html").write_text("<meta token>")
    return g, doc


def test_migration_moves_the_old_layout_and_supersedes_pending(gpubox_home):
    g, doc = _old_layout(gpubox_home)
    out = state_migrate.migrate()
    assert (g / "state" / "index.json").exists() and not (g / "index.json").exists()
    assert (g / "state" / "deployments" / DEP / "ledger.ndjson").exists() and not (g / "deployments").exists()
    moved = g / "private" / "pending" / DEP / f"{doc['plan_hash']}.json"
    assert json.loads(moved.read_text())["status"] == "superseded"
    assert not (g / "state" / "deployments" / DEP / "pending").exists()
    assert not (g / "state" / "deployments" / DEP / "lock").exists() and not (g / "ui-8765.html").exists()
    e = read_events(state.events_path(DEP))[-1]
    assert (e["phase"], e["status"], e["error"]["code"]) == ("consent", "failed", "superseded")
    assert out["superseded"] == [doc["plan_hash"]]
    assert state_migrate.migrate() == {"moved": [], "superseded": []}  # a second run does nothing
    assert consent.list_pending() and consent.effective_status(consent.list_pending()[0]) == "superseded"


def test_migration_waits_for_an_old_apply(gpubox_home):
    g, _ = _old_layout(gpubox_home)
    fd = os.open(g / "deployments" / DEP / "lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)  # an old CLI's apply holds its lock
    try:
        with pytest.raises(GpuboxError) as e:
            state_migrate.migrate()
        assert e.value.code == "migration-busy" and (g / "deployments").exists()
    finally:
        os.close(fd)
    state_migrate.migrate()
    assert not (g / "deployments").exists()


def test_an_old_cli_after_migration_is_state_split(gpubox_home):
    g, _ = _old_layout(gpubox_home)
    state_migrate.migrate()
    (g / "deployments" / DEP).mkdir(parents=True)  # an old gpubox, run after the move, writes the old place again
    (g / "deployments" / DEP / "ledger.ndjson").write_text('{"v":1,"kind":"header"}\n')
    with pytest.raises(GpuboxError) as e:
        state_migrate.migrate()
    assert e.value.code == "state-split" and "never merges" in e.value.fix
    assert (g / "deployments" / DEP / "ledger.ndjson").exists()  # nothing was touched
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_state_migrate.py -v`
Expected: FAIL with `ImportError: cannot import name 'state_migrate' from 'gpubox'`

- [ ] **Step 3: Write the migration**

```python
# src/gpubox/state_migrate.py
"""The one-time move from the single-role layout (P6 design 11.3-3): ~/.gpubox/deployments and index.json into
state/, pending plans and locks into private/, by renames, under private/migrate.lock. Pending plans from before the
upgrade are superseded (plan again). It never merges two layouts: an old CLI that wrote the old place after the move
is refused with state-split. Human side only: the box can't write either place."""

from __future__ import annotations

import fcntl
import json
import os
from typing import TYPE_CHECKING

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.events import Emitter

if TYPE_CHECKING:
    from pathlib import Path

def _held(lock: Path) -> bool:
    """An old gpubox's apply holds deployments/<id>/lock while it runs."""
    try:
        fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # closing drops the lock if this process got it
    return False


def _supersede(path: Path) -> tuple[str, str] | None:
    rec = json.loads(path.read_text(encoding="utf-8"))
    if rec.get("status") != "pending":
        return None
    rec["status"] = "superseded"
    state.atomic_write_json(path, rec)
    return rec["deployment"], rec["plan_hash"]


def migrate() -> dict:
    root = state.root()
    old_deps, old_index = root / "deployments", root / "index.json"
    stale_pages = sorted(root.glob("ui-*.html"))
    if not old_deps.exists() and not old_index.exists() and not stale_pages:
        return {"moved": [], "superseded": []}
    if old_deps.exists() and (state.state_root() / "deployments").exists():
        raise GpuboxError(
            "preflight",
            "state-split",
            "an older gpubox wrote ~/.gpubox/deployments after this gpubox moved it to ~/.gpubox/state",
            "finish with the older version, then move its new files under ~/.gpubox/state by hand; gpubox never "
            "merges two layouts",
        )
    state.ensure_private()
    moved: list[str] = []
    superseded: list[tuple[str, str]] = []
    with (state.private_root() / "migrate.lock").open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        deps = sorted(d for d in old_deps.iterdir() if d.is_dir()) if old_deps.exists() else []
        if busy := [d.name for d in deps if _held(d / "lock")]:
            raise GpuboxError(
                "preflight",
                "migration-busy",
                f"an older gpubox is applying {', '.join(busy)} right now",
                "wait for it to finish (or stop it), then run the command again",
            )
        for d in deps:
            pend = d / "pending"
            if pend.is_dir():
                dest = state.ensure_dir(state.pending_root()) / d.name
                pend.rename(dest)
                superseded += [hit for p in sorted(dest.glob("*.json")) if (hit := _supersede(p))]
                moved.append(f"deployments/{d.name}/pending")
            (d / "lock").unlink(missing_ok=True)
        if old_deps.exists():
            state.ensure_dir(state.state_root())
            old_deps.rename(state.state_root() / "deployments")
            moved.append("deployments")
        if old_index.exists():
            state.ensure_dir(state.state_root())
            old_index.rename(state.index_path())
            moved.append("index.json")
        for page in stale_pages:
            page.unlink(missing_ok=True)  # a pre-P6 page held a token the box could read
    for dep, h in superseded:
        err = GpuboxError("preflight", "superseded", f"plan {h[:12]} was made before gpubox's P6 upgrade",
                          "re-run the command to make a fresh plan")
        Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit(
            "consent", "failed", {"plan_hash": h}, error=err
        )
    return {"moved": moved, "superseded": [h for _, h in superseded]}
```

In `src/gpubox/cli.py`'s root callback, after `ctx.obj = g`:

```python
    from gpubox import state_migrate
    from gpubox.box import side

    if not side.is_agent():
        with handle(g, "migrate"):
            state_migrate.migrate()
```

Add to `tests/unit/test_state_migrate.py`:

```python
def test_the_cli_migrates_on_the_human_side_only(gpubox_home):
    from typer.testing import CliRunner

    from gpubox.cli import app

    g, _ = _old_layout(gpubox_home)
    args = ["events", "-d", DEP, "--json"]  # local only: reads events.ndjson, no AWS call
    r = CliRunner().invoke(app, args, env={"HOME": str(gpubox_home), "GPUBOX_SIDE": "agent"})
    assert (g / "deployments").exists() and (g / "index.json").exists(), r.output  # the box never moves state
    r = CliRunner().invoke(app, args, env={"HOME": str(gpubox_home)})
    assert r.exit_code == 0, r.output
    assert not (g / "deployments").exists() and (g / "state" / "index.json").exists()
    assert '"superseded"' in r.output  # the event the migration wrote, read from its new place
```

- [ ] **Step 4: Run the tests, all of T0 and lint**

Run: `uv run --group dev pytest tests/unit/test_state_migrate.py -v && make test && make lint`
Expected: PASS.

- [ ] **Step 5: Commit (the controller commits)**

```bash
git add src/gpubox/state_migrate.py src/gpubox/cli.py tests/unit/test_state_migrate.py
git commit -m "feat(p6): migrate the single-role layout into state/ and private/, refusing busy or split state"
```

---

### Task 6: Plan binding: hashed inputs, the bundle snapshot, carried re-render inputs, weights by oid

What makes "the apply runs exactly what was approved" hold (design 5.4 steps 3, 9 and 11, and 5.5's binding guarantee). `HASHED` gains `wake`, `warm_s` and `app_dir` (R177, R140). The bundle bytes leave the render through an artifacts channel that nothing hashes (G8). They go into a snapshot in `private/bundles/`, and the apply uploads it (R168, R185). The approval's re-render carries the plan's own `app_dir`, `warm_s` and `wake` (G9), so a consent-page override doesn't fail `plan-changed`. gpubox checks each weights file against its Hub oid (G10, R185, R199). `wake` and `warm` become `gpubox.toml` keys with the S4 default (R5, R6).

**Files:**
- Create: `src/gpubox/snapshot.py`
- Modify: `src/gpubox/config.py` (`APP_KEYS`, `AppConfig`, `_app_from`, `dump_app`), `src/gpubox/plan.py` (`HASHED`, `build_plan`: rebased on HEAD `ec6ad13`, whose `build_plan` already writes `"excluded": list(tp.excluded)`, and that key stays), `src/gpubox/events.py:212-251` (`PLAN_DOC_SCHEMA`), `src/gpubox/targets/base.py:30-38` (`TargetPlan`), `src/gpubox/targets/__init__.py:54-99` (`make_plan`), `src/gpubox/consent.py:32-39` (`Approval`), `src/gpubox/targets/sagemaker/target.py:85-179`, `:227-253`, `:279-322`, `:343-389` (`plan_deploy`, `DEPLOYED`, `deployed_config`, `plan_lifecycle`, `_approved`, `apply`), `src/gpubox/targets/sagemaker/apply.py:476-515` (`deploy`), `src/gpubox/targets/sagemaker/render.py:53-66`, `:129-143` (`Inputs`, the weights request), `src/gpubox/detect/hub.py:18-28`, `:73-90` (`HubMeta`, `fetch`), `src/gpubox/ship/weights.py:118-153` (`stage`), `src/gpubox/cli.py:485-529`, `:636-658` (`_make_plan`, `_gated`)
- Test: `tests/unit/test_plan_binding.py`, `tests/unit/test_snapshot.py`, `tests/unit/test_weights_oids.py`, `tests/network/test_hub_oids.py` (T1, and create `tests/network/__init__.py` if the directory doesn't exist)

**Interfaces:**
- Consumes: `state.private_root`, `ensure_private` and `atomic_write_json` (Task 5). Also `bundle.Bundle` and `bundle.build` (Task 3).
- Produces:
  - `config.WAKE_DEFAULT = "traffic"` (fail-safe, R17: only S4's committed pass flips it to `"start"`, per Task 0's table and Task 23's gate test), `config.WARM_DEFAULT_S = 14400`, `config.WARM_MIN_S = 900`, `config.WARM_MAX_S = 86400`, `config.parse_warm(value: object, path: Path) -> int | None`, `config.format_warm(s: int | None) -> str`. Also `AppConfig.wake: str`, `AppConfig.warm_s: int | None`, `AppConfig.wake_set: bool = False` (gpubox.toml names `wake` itself).
  - `targets.deploy_choices(cfg, last: dict | None) -> dict` (Q4/R5: the human's last approved `wake`, carried into a deploy whose gpubox.toml doesn't name one).
  - `plan.HASHED` with `"wake"`, `"warm_s"` and `"app_dir"`. `plan.build_plan(*, command, app, revision_sha, tp, app_dir: str | None = None)` (the doc keeps today's unhashed `"excluded"` key, and every request `name` and the deployment ID pass `escape.ascii_name`, R167).
  - `TargetPlan.wake: str | None = None`, `TargetPlan.warm_s: int | None = None`, `TargetPlan.artifacts: dict = field(default_factory=dict)` (never hashed, never in the doc).
  - `targets.KEEP` (a sentinel). `targets.make_plan(..., app_dir=None, warm_s=KEEP, wake=KEEP, artifacts: dict | None = None)`.
  - `snapshot.store(bundle: Bundle) -> dict` (`{"path": str, "sha256": str}`), `snapshot.load(snap: dict) -> bytes`.
  - `consent.Approval.snapshot: dict | None = field(default=None, repr=False, compare=False)`.
  - `apply.deploy(plan, emit, *, aws, app_dir, snapshot=None)`.
  - `HubMeta.oids: tuple[tuple[str, str], ...]` (`(path, "sha256:<hex>" | "git-blob:<hex>")`). `render.Inputs.weights_oids`. The weights request's `Oids` (`{file: oid}`). `weights.verify_file(path: Path, oid: str) -> bool`. `weights.stage(..., oids: dict[str, str] | None = None)`.
  - `target._t2_pause(plan_hash: str)`: the test-only real wait between the re-render and the first write (R187). While it waits it holds `private/t2-paused-<H>`. It writes `private/t2-resumed-<H>` when the wait ends. Task 24's harness therefore edits `app/` only after the re-render's hash check passed. It never edits on `consent succeeded`, which `begin_apply` emits before the re-render.
  - Decision (CI and `app_dir`): gpubox hashes `app_dir` as the box sees it (design 5.4 step 3), so the in-box agent's hash and the broker's match. A plan made in another checkout (CI under `AgentPrincipals`, Q9) hashes a different `app_dir`. Its hash matches a human's render only when both planned the same absolute path. P6 has no CI applies, so nothing compares a CI hash with an approval. Task 23 rewrites design 2.6's "the hash matches what CI planned" to say "for the same checkout path".

- [ ] **Step 1: Write the failing binding tests**

```python
# tests/unit/test_plan_binding.py
"""P6 design 5.4 and 5.5's binding guarantee (R140, R177, R6, G8, G9): what's hashed, what never is, the gpubox.toml
keys and their bounds, and that the approval's re-render carries the plan's own inputs."""

import dataclasses
import os
from pathlib import Path

import pytest

from gpubox import config, state, targets
from gpubox.config import APP_FILE, AppConfig, load_user
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, validate_doc
from gpubox.plan import HASHED, build_plan, plan_hash, public_view
from gpubox.targets.base import TargetPlan
from gpubox.targets.sagemaker.target import SageMakerTarget
from tests.helpers import DEP, SHA, deployed, sample_doc

APP = AppConfig(DEP, "gliner2-base-v1", "fastino/gliner2-base-v1", "main", "gliner2", "sagemaker", "us-east-1")


def tp(**kw) -> TargetPlan:
    base = dict(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=[{"kind": "endpoint", "name": f"gpubox-{DEP}", "action": "create", "request": {}}],
        instance_type="ml.c6i.xlarge",
        price_per_hour="unknown",
        idle_tail="unknown",
    )
    return TargetPlan(**{**base, **kw})


def test_hashed_covers_wake_warm_and_app_dir():
    assert {"wake", "warm_s", "app_dir"} <= set(HASHED)
    base = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=14400), app_dir="/w/a")
    for other in (
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="traffic", warm_s=14400), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=3600), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=None), app_dir="/w/a"),
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(wake="start", warm_s=14400), app_dir="/w/b"),
    ):
        assert other["plan_hash"] != base["plan_hash"]
    validate_doc("plan", public_view(base))


def test_the_same_app_dir_hashes_the_same_however_it_is_spelled(tmp_path, monkeypatch):
    """The CI-versus-human decision (Interfaces): one absolute, normal path per app dir, so `--dir ./hero` and the
    absolute path the box proposes hash the same, and a different checkout path (CI's) hashes differently."""
    monkeypatch.chdir(tmp_path)
    rel = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), app_dir=os.path.abspath("hero"))
    absolute = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), app_dir=str(tmp_path / "hero"))
    ci = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(), app_dir="/ci/checkout/hero")
    assert rel["plan_hash"] == absolute["plan_hash"] != ci["plan_hash"]


def test_the_plan_still_lists_what_the_bundle_left_out():
    """Commit 4135ac1's `excluded` key survives the P6 rewrite, unhashed."""
    left = [{"path": "app/id_utils.py", "pattern": "id_*"}]
    a = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(excluded=left))
    assert a["excluded"] == left
    assert a["plan_hash"] == build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp())["plan_hash"]


def test_resource_names_must_be_ascii():
    """R167: a resource name with a look-alike letter (a Cyrillic es) never reaches a plan."""
    bad = [{"kind": "endpoint", "name": "gpubox-" + chr(0x0441) + "hat-a1b2c3", "action": "create", "request": {}}]
    with pytest.raises(GpuboxError) as e:
        build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(requests=bad))
    assert e.value.code == "non-ascii-name"


def test_the_t2_pause_marks_its_window_in_private(gpubox_home, monkeypatch):
    """R-X4's harness waits for this marker, not for `consent succeeded`. Off unless GPUBOX_T2=1 and the pause is set."""
    import threading
    import time

    from gpubox.targets.sagemaker.target import _t2_pause

    h = "c" * 64
    _t2_pause(h)  # no variables: returns at once and writes nothing
    assert not (gpubox_home / ".gpubox" / "private" / f"t2-paused-{h}").exists()
    monkeypatch.setenv("GPUBOX_T2", "1")
    monkeypatch.setenv("GPUBOX_T2_PAUSE_AFTER_RERENDER_S", "1")
    t = threading.Thread(target=_t2_pause, args=(h,))
    t.start()
    priv = gpubox_home / ".gpubox" / "private"
    deadline = time.monotonic() + 5
    while not (priv / f"t2-paused-{h}").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (priv / f"t2-paused-{h}").exists() and not (priv / f"t2-resumed-{h}").exists()
    t.join(10)
    assert (priv / f"t2-resumed-{h}").exists()


def test_artifacts_never_reach_the_doc_or_the_hash():
    a = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(artifacts={"bundle": b"x" * 10}))
    b = build_plan(command="deploy", app=APP, revision_sha=SHA, tp=tp(artifacts={}))
    assert a["plan_hash"] == b["plan_hash"] and "artifacts" not in a and plan_hash(a) == a["plan_hash"]


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [(None, config.WARM_DEFAULT_S), ("15m", 900), ("4h", 14400), ("24h", 86400), ("90m", 5400)],
)
def test_warm_parses_with_a_4h_default(raw, seconds, tmp_path):
    assert config.parse_warm(raw, tmp_path / APP_FILE) == seconds


@pytest.mark.parametrize("raw", ["14m", "25h", "0m", "4 h", "4", 14400, ["4h"], "forever"])
def test_warm_outside_15_minutes_to_24_hours_is_refused(raw, tmp_path):
    with pytest.raises(GpuboxError) as e:
        config.parse_warm(raw, tmp_path / APP_FILE)
    assert e.value.code == "bad-config"


def write_toml(tmp_path, extra: str) -> Path:
    p = tmp_path / APP_FILE
    p.write_text(
        f'v = 1\ndeployment = "{DEP}"\napp = "a"\nmodel = "fastino/gliner2-base-v1"\nrevision = "main"\n'
        f'template = "gliner2"\ntarget = "sagemaker"\n{extra}'
    )
    return p


def test_wake_and_warm_in_gpubox_toml(tmp_path):
    cfg = config.load_app(write_toml(tmp_path, ""))
    assert (cfg.wake, cfg.warm_s, cfg.wake_set) == (config.WAKE_DEFAULT, 14400, False)
    assert "wake" not in config.dump_app(cfg)  # never written for the human: their card choice is carried instead
    assert config.load_app(write_toml(tmp_path, 'wake = "start"\n')).wake_set
    cfg = config.load_app(write_toml(tmp_path, 'wake = "traffic"\nwarm = "none"\n'))
    assert (cfg.wake, cfg.warm_s) == ("traffic", None)  # a shared deployment, approved with no window (3.6 item 5)
    cfg = config.load_app(write_toml(tmp_path, 'idle = "off"\nwarm = "2h"\n'))
    assert cfg.warm_s is None  # idle off: always warm, no window applies (3.6 item 4)
    with pytest.raises(GpuboxError):
        config.load_app(write_toml(tmp_path, 'wake = "start"\nwarm = "none"\n'))  # nothing would end it
    with pytest.raises(GpuboxError):
        config.load_app(write_toml(tmp_path, 'wake = "always"\n'))
    again = config.load_app_bytes(config.dump_app(config.load_app(write_toml(tmp_path, 'warm = "90m"\n'))).encode(),
                                  tmp_path / APP_FILE)
    assert again.warm_s == 5400


def test_a_deploy_carries_the_last_approved_wake(gpubox_home):
    """Q4/R5: the "Will others call this?" answer is the approved plan's `wake` (plan.json, written on the human side
    only). The next deploy whose gpubox.toml doesn't name `wake` carries it; gpubox.toml's own `wake` wins."""
    cfg = AppConfig(deployment=DEP, app="a", model="fastino/gliner2-base-v1", revision="main", template="gliner2",
                    target="sagemaker", region="us-east-1")
    assert targets.deploy_choices(cfg, None) == {}
    assert targets.deploy_choices(cfg, {"command": "deploy", "wake": "traffic"}) == {"wake": "traffic"}
    assert targets.deploy_choices(cfg, {"command": "start", "wake": "start"}) == {"wake": "start"}
    assert targets.deploy_choices(cfg, {"command": "deploy"}) == {}  # a plan from before P6: the default applies
    named = dataclasses.replace(cfg, wake="start", wake_set=True)
    assert targets.deploy_choices(named, {"command": "deploy", "wake": "traffic"}) == {}


def test_the_approved_rerender_carries_the_plans_own_inputs(gpubox_home):
    """G9: a `start` approved with a 30-minute window (the consent page's selector) re-renders with that window, so
    the hash matches and the apply goes on to the operator assume (which fails here: no credentials), never to
    plan-changed."""
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    deployed(DEP)
    cfg = targets.config_for("start", DEP)
    doc = targets.make_plan("start", cfg, load_user(), region="us-east-1", warm_s=1800)
    assert doc["warm_s"] == 1800
    default = targets.make_plan("start", cfg, load_user(), region="us-east-1")
    assert default["plan_hash"] != doc["plan_hash"]
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    approval = Approval(DEP, doc["plan_hash"], "fixture", "2026-10-12T10:00:00.000Z")
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget()._approved(doc, approval, em)
    assert e.value.code != "plan-changed", e.value.to_dict()


def test_the_snapshot_rides_on_the_approval_but_not_its_equality():
    a = Approval(DEP, "a" * 64, "ui", "t")
    b = dataclasses.replace(a, snapshot={"path": "/x", "sha256": "b" * 64})
    assert a == b and b.snapshot is not None
```

```python
# tests/unit/test_snapshot.py
import pytest

from gpubox import snapshot
from gpubox.errors import GpuboxError
from gpubox.ship.bundle import build
from gpubox.templates.render import render_app


def test_store_then_load_returns_the_approved_bytes(gpubox_home, tmp_path):
    render_app("gliner2", tmp_path)
    b = build(tmp_path / "app")
    snap = snapshot.store(b)
    assert snap["sha256"] == b.sha256 and snap["path"].startswith(str(gpubox_home / ".gpubox" / "private" / "bundles"))
    assert snapshot.load(snap) == b.data
    (tmp_path / "app" / "deployment.py").write_text("# edited after approval\n")  # the project changes, the snapshot doesn't
    assert snapshot.load(snap) == b.data


def test_a_changed_or_missing_snapshot_is_plan_changed(gpubox_home, tmp_path):
    render_app("gliner2", tmp_path)
    snap = snapshot.store(build(tmp_path / "app"))
    with open(snap["path"], "ab") as fh:
        fh.write(b"x")
    with pytest.raises(GpuboxError) as e:
        snapshot.load(snap)
    assert e.value.code == "plan-changed"
    with pytest.raises(GpuboxError):
        snapshot.load({"path": snap["path"] + ".gone", "sha256": snap["sha256"]})
```

```python
# tests/unit/test_weights_oids.py
import hashlib

from gpubox.ship.weights import verify_file


def test_sha256_and_git_blob_oids(tmp_path):
    p = tmp_path / "config.json"
    p.write_bytes(b'{"a": 1}\n')
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    blob = hashlib.sha1(b"blob %d\0" % p.stat().st_size + p.read_bytes()).hexdigest()
    assert verify_file(p, f"sha256:{sha}") and verify_file(p, f"git-blob:{blob}")
    assert not verify_file(p, "sha256:" + "0" * 64) and not verify_file(p, "git-blob:" + "0" * 40)
    assert not verify_file(p, "md5:abc")
```

```python
# tests/network/test_hub_oids.py
"""T1 (the real Hub): the hero's model_info carries an LFS sha256 for its weights and a git blob id for its config, and
a real download at the pinned sha matches its oid (P6 design 5.4 step 11, G10)."""

from pathlib import Path

import pytest
from huggingface_hub import hf_hub_download

from gpubox.detect.hub import fetch
from gpubox.ship.weights import verify_file

HERO = "fastino/gliner2-base-v1"


@pytest.mark.network
def test_the_hero_has_oids_and_a_download_matches(tmp_path):
    meta = fetch(HERO)
    oids = dict(meta.oids)
    assert any(o.startswith("sha256:") for n, o in oids.items() if n.endswith(".safetensors"))
    small = next(n for n, o in oids.items() if o.startswith("git-blob:") and n.endswith(".json"))
    path = hf_hub_download(HERO, small, revision=meta.sha, local_dir=tmp_path)
    assert verify_file(Path(path), oids[small])
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_plan_binding.py tests/unit/test_snapshot.py tests/unit/test_weights_oids.py -v`
Expected: FAIL (`AttributeError: module 'gpubox.config' has no attribute 'parse_warm'`, `ModuleNotFoundError: gpubox.snapshot`, `ImportError: verify_file`).

- [ ] **Step 3: Add `wake` and `warm` to gpubox.toml**

In `src/gpubox/config.py`:
- Add `"wake"` and `"warm"` to `APP_KEYS`.
- Put the constants and parsers that follow above the dataclasses.
- Add `wake: str = WAKE_DEFAULT`, `warm_s: int | None = WARM_DEFAULT_S` and `wake_set: bool = False` to the end of `AppConfig`, after `eks`, so positional callers keep working.
- Read them in `_app_from`, after `idle`.
- Write them in `dump_app`, after `idle`.

The constants and parsers:

```python
WAKE_DEFAULT = "traffic"  # fail-safe (R17): "start" only once S4's pass is committed (Task 0's table)
WARM_DEFAULT_S, WARM_MIN_S, WARM_MAX_S = 4 * 3600, 15 * 60, 24 * 3600
_WARM = re.compile(r"(\d{1,4})([mh])\Z")


def parse_warm(value: object, path: Path) -> int | None:
    """`warm = "4h"` (the default), "15m" to "24h", or "none" (traffic wake only): how long one approved deploy or
    start may stay warm before its scheduled scale-in to 0 (P6 design 3.6 item 2, Q5)."""
    if value is None:
        return WARM_DEFAULT_S
    if value == "none":
        return None
    m = _WARM.match(value) if isinstance(value, str) else None
    seconds = int(m[1]) * (60 if m[2] == "m" else 3600) if m else -1
    if not WARM_MIN_S <= seconds <= WARM_MAX_S:
        raise _bad(path, '`warm` must be from "15m" to "24h" (like "4h"), or "none"')
    return seconds


def format_warm(s: int | None) -> str:
    if s is None:
        return "none"
    return f"{s // 3600}h" if s % 3600 == 0 else f"{s // 60}m"
```

In `_app_from`, after it reads `idle`:

```python
    wake = data.get("wake", WAKE_DEFAULT)
    if wake not in ("start", "traffic"):  # noqa: PLR6201  value from gpubox.toml may be a list or table
        raise _bad(path, '`wake` must be "start" or "traffic"')
    warm_s = parse_warm(data.get("warm"), path)
    if idle == "off":
        warm_s = None  # an always-warm copy the human approved: no window applies
    elif warm_s is None and wake == "start":
        raise _bad(path, '`warm = "none"` needs `wake = "traffic"`: with wake = "start" nothing would end the spend')
```

and pass `wake=wake, warm_s=warm_s, wake_set="wake" in data` to `AppConfig(...)`. In `dump_app`, after `d["idle"] = cfg.idle`: `if cfg.wake_set: d["wake"] = cfg.wake` (a file that never named `wake` keeps not naming it, so `deploy_choices` carries the human's last choice on the card) and `d["warm"] = format_warm(cfg.warm_s)`. Add `import re`.

- [ ] **Step 4: Hash the inputs and carry the artifacts**

`src/gpubox/targets/base.py` `TargetPlan` gains, after `warnings`:

```python
    wake: str | None = None  # SageMaker: "start" or "traffic" (P6 design 3.6)
    warm_s: int | None = None  # the warm window, relative; apply fills in the absolute time
    artifacts: dict = field(default_factory=dict)  # never hashed, never in the doc: the bundle bytes (G8)
```

`src/gpubox/plan.py`: `HASHED` gains `"wake"`, `"warm_s"` and `"app_dir"` (after `"price_per_hour"`), and `build_plan` becomes:

```python
def build_plan(*, command: str, app: AppConfig, revision_sha: str, tp: TargetPlan, app_dir: str | None = None) -> dict:
    bad = [r for r in tp.requests if r.get("action") not in ACTIONS or not r.get("kind") or not r.get("name")]
    if bad:
        raise ValueError(f"malformed requests: {bad}")
    extra = set(tp.target_fields) - set(TARGET_FIELDS)
    if extra:
        raise ValueError(f"unknown target fields: {sorted(extra)}")
    ascii_name(app.deployment, "deployment ID")  # R167, R-T9: no look-alike names reach the consent view
    for r in tp.requests:
        ascii_name(r["name"], "resource name")
    doc = {
        "v": 1,
        "deployment": app.deployment,
        "command": command,
        "target": app.target,
        **tp.target_fields,
        "model": app.model,
        "revision": revision_sha,
        "template": app.template,
        "resources": [{"kind": r["kind"], "name": r["name"], "action": r["action"]} for r in tp.requests],
        "instance_type": tp.instance_type,
        "price_per_hour": tp.price_per_hour,
        "idle_tail": tp.idle_tail,
        "quota_checks": list(tp.quota_checks),
        "warnings": list(tp.warnings),
        "excluded": list(tp.excluded),  # commit 4135ac1: what the bundle left out; shown, never hashed
        "wake": tp.wake,
        "warm_s": tp.warm_s,
        "app_dir": app_dir,  # as the box sees it (design 5.4 step 3); the consent view shows the host path
        "requests": list(tp.requests),
    }
    doc["plan_hash"] = plan_hash(doc)
    return doc
```

Add `from gpubox.escape import ascii_name` at the top of `plan.py`.

`src/gpubox/events.py` `PLAN_DOC_SCHEMA["properties"]` gains `"wake": {"enum": ["start", "traffic", None]}`, `"warm_s": {"type": ["integer", "null"]}` and `"app_dir": {"type": ["string", "null"]}`.

`src/gpubox/targets/__init__.py`:

```python
KEEP = object()  # make_plan's "use the config's value" for warm_s and wake (None means "no window")


def deploy_choices(cfg, last: dict | None) -> dict:
    """Q4/R5: the human's "Will others call this?" answer lives in the last approved plan (state/.../plan.json,
    which only the human side writes). A deploy whose gpubox.toml doesn't name `wake` carries it, so a deployment
    switched to traffic wake keeps it, and its alarm, on the next deploy. gpubox.toml's own `wake`, or the card's
    selector (make_plan's `wake=`), decides otherwise; both are in the hashed plan the human approves."""
    if cfg.wake_set or not last or last.get("wake") not in ("start", "traffic"):
        return {}
    return {"wake": last["wake"]}


def make_plan(
    command: str,
    cfg,
    user,
    *,
    region: str | None,
    profile: str | None = None,
    context: str | None = None,
    namespace: str | None = None,
    app_dir: Path | None = None,
    warm_s=KEEP,
    wake=KEEP,
    artifacts: dict | None = None,
) -> dict:
    """The full plan document (with its request set) for one command. Read-only. The CLI, the broker's render, the
    approval's re-render and the library tests all plan through here. `app_dir` is the directory being planned
    (where gpubox.toml was found): when it isn't the indexed one, the plan stops with `app-dir-moved` before the Hub
    read. `warm_s` and `wake` override the config (the consent page's selectors, and the approval's re-render, which
    carries the plan's own). `artifacts` receives what the render made but never hashed: the bundle (G8)."""
    import dataclasses

    from gpubox import state
    from gpubox.detect import detect
    from gpubox.plan import build_plan
    from gpubox.targets.base import PlanContext

    if warm_s is not KEEP:
        cfg = dataclasses.replace(cfg, warm_s=warm_s)
    if wake is not KEEP:
        cfg = dataclasses.replace(cfg, wake=wake)
    elif command == "deploy":
        cfg = dataclasses.replace(cfg, **deploy_choices(cfg, state.last_plan(cfg.deployment)))
    if app_dir is not None:
        state.indexed_app_dir(cfg.deployment, app_dir)
    found = None
    if command == "deploy" and cfg.model:
        found = detect(cfg.model, cfg.revision, template=cfg.template)
        if found.meta.gated:
            raise GpuboxError(
                "preflight", "gated-repo", f"{cfg.model} is a gated repo", "gated repos need the stager (M2)"
            )
        sha = found.meta.sha
    else:
        sha = (state.last_plan(cfg.deployment) or {}).get("revision", "")
    tp = get(cfg.target).plan(
        PlanContext(
            command=command,
            app=cfg,
            user=user,
            region=region,
            detection=found,
            profile=profile,
            context=context,
            namespace=namespace,
            app_dir=app_dir,
        )
    )
    if artifacts is not None:
        artifacts.update(tp.artifacts)
    shown_dir = os.path.abspath(app_dir) if command == "deploy" and app_dir is not None else None
    return build_plan(command=command, app=cfg, revision_sha=sha, tp=tp, app_dir=shown_dir)
```

(add `import os`). gpubox hashes `app_dir` as an absolute, lexically normal path, so `--dir ./hero` and the absolute path the box proposes hash the same.

- [ ] **Step 5: Snapshots**

```python
# src/gpubox/snapshot.py
"""Bundle snapshots (P6 design 5.4 step 3): the bytes the broker hashed are kept in private/bundles/<sha>.tar.gz, out
of the box's reach, and the apply uploads them (step 11). What the agent edits after the render can't reach S3."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import state
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from gpubox.ship.bundle import Bundle


def path_for(sha256: str) -> Path:
    return state.private_root() / "bundles" / f"{sha256}.tar.gz"


def store(bundle: Bundle) -> dict:
    state.ensure_private()
    p = state.ensure_dir(state.private_root() / "bundles") / f"{bundle.sha256}.tar.gz"
    if not (p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == bundle.sha256):
        tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(bundle.data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(p)
    return {"path": str(p), "sha256": bundle.sha256}


def load(snap: dict) -> bytes:
    try:
        data = Path(snap["path"]).read_bytes()
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() != snap["sha256"]:
        raise GpuboxError(
            "preflight",
            "plan-changed",
            "the approved bundle's snapshot is missing or changed",
            "plan again and approve the new plan",
        )
    return data
```

`src/gpubox/consent.py` `Approval` gains (last field): `snapshot: dict | None = field(default=None, repr=False, compare=False)  # private/bundles/<sha>, the approved bytes`.

- [ ] **Step 6: Wire the SageMaker target**

In `src/gpubox/targets/sagemaker/target.py`:
- `plan_deploy`: return `TargetPlan(..., wake=cfg.wake, warm_s=cfg.warm_s, artifacts={"bundle": bundle} if bundle else {})`, and pass `weights_oids=tuple((n, o) for n, o in meta.oids if n in {f for f, _ in selected})` into `render.Inputs`.
- `DEPLOYED` gains `"wake"` and `"warm_s"`.
- `deployed_config` passes `wake=facts.get("wake", config.WAKE_DEFAULT)` and `warm_s=facts["warm_s"] if "warm_s" in facts else config.WARM_DEFAULT_S`: a deployment from before P6 (no `wake` in its plan.json) moves to the default on its next consented `start` (design 11.3-4).
- `plan_lifecycle`: return `TargetPlan(..., wake=ctx.app.wake, warm_s=ctx.app.warm_s if ctx.command == "start" else None)`.
- `_approved`: replace the re-render line and add the test-only pause after the hash check:

```python
            carried = {
                "app_dir": Path(plan["app_dir"]) if plan.get("app_dir") else None,
                "warm_s": plan["warm_s"] if "warm_s" in plan else targets.KEEP,
                "wake": plan["wake"] if "wake" in plan else targets.KEEP,
            }
            with reads("re-render the approved plan"):
                fresh = targets.make_plan(plan["command"], cfg, user, region=plan["region"], **carried)
            if fresh["plan_hash"] != plan["plan_hash"]:
                raise GpuboxError(
                    "preflight",
                    "plan-changed",
                    "the plan changed after it was approved",
                    "plan again and approve the new plan",
                )
            _t2_pause(plan["plan_hash"])
```

```python
def _t2_pause(plan_hash: str) -> None:
    """Test 10.2-2 step 3's real wait between the re-render and the first write (R-X4). It reads the human side's own
    environment only (C8 never passes the variable into the box, and a proposal can't set it), and only under T2.
    `private/t2-paused-<H>` exists from the moment the re-render's hash check passed, and `private/t2-resumed-<H>`
    once the wait is over: the harness edits app/ between the two, so the edit can't race the re-render."""
    import os
    import time

    from gpubox import state
    from gpubox.box import side

    s = os.environ.get("GPUBOX_T2_PAUSE_AFTER_RERENDER_S")
    if not (s and os.environ.get("GPUBOX_T2") == "1" and not side.is_agent()):
        return
    priv = state.ensure_private()
    (priv / f"t2-paused-{plan_hash}").write_text("paused\n", encoding="utf-8")
    try:
        time.sleep(min(float(s), 600))
    finally:
        (priv / f"t2-resumed-{plan_hash}").write_text("resumed\n", encoding="utf-8")
```

- `apply`: `return deploy(plan, emit, aws=aws, app_dir=app_dir(plan["deployment"]), snapshot=getattr(approval, "snapshot", None))`.

Add `from pathlib import Path` (runtime) and `from gpubox import config`.

In `src/gpubox/targets/sagemaker/apply.py` `deploy` (signature `deploy(plan, emit, *, aws, app_dir, snapshot=None)`), the bundle phase uploads the snapshot:

```python
    for r in of("bundle"):
        with phases.run("bundle") as out:
            q = r["request"]
            if snapshot is not None:  # the bytes the human approved, from private/ (design 5.4 step 11)
                data = snapshots.load(snapshot)
                b = bundles.Bundle(data=data, sha256=hashlib.sha256(data).hexdigest(), files=tuple(q["Files"]))
            else:  # a library caller without a broker: build under the 5.3 rules, then the same sha check
                b = bundles.build(app_dir / "app")
            if b.sha256 != q["Sha256"]:
                raise GpuboxError(
                    "preflight",
                    "plan-changed",
                    "app/ changed after the plan was approved",
                    "plan again and approve the new plan",
                )
            ledger.append("blob", bucket=q["Bucket"], prefix=q["Key"], content_hash=b.sha256, role="bundle")
            leases.put(s3, q["Bucket"], q["Lease"], dep, plan["plan_hash"])
            if r["action"] == "create":
                out.update(bundles.upload(s3, q["Bucket"], b))
            else:
                still_there("bundle", describe(aws, "bundle", r["name"]) is not None)
                out["reused"] = True
```

and the weights phase passes the oids: `weights.stage(s3, bucket=..., prefix=..., repo=..., sha=..., files=q["Files"], oids=q.get("Oids"))`. Import `hashlib` and `from gpubox import snapshot as snapshots`.

`src/gpubox/targets/sagemaker/render.py`: `Inputs` gains `weights_oids: tuple[tuple[str, str], ...] = ()`. The weights request gains `"Oids": dict(inp.weights_oids)` (after `"Files"`).

`src/gpubox/detect/hub.py`: `HubMeta` gains `oids: tuple[tuple[str, str], ...] = ()`, and `fetch` fills it:

```python
    oids = []
    for s in info.siblings or []:
        lfs = getattr(s, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None):
            oids.append((s.rfilename, f"sha256:{lfs.sha256}"))
        elif getattr(s, "blob_id", None):
            oids.append((s.rfilename, f"git-blob:{s.blob_id}"))
```

and pass `oids=tuple(oids)` to `HubMeta(...)`.

`src/gpubox/ship/weights.py`:

```python
def verify_file(path: Path, oid: str) -> bool:
    """A downloaded file against the oid the plan pinned: an LFS file's sha256, else its git blob id (sha1 of
    "blob <size>\\0" + bytes). Only LFS files carry a sha256 on the Hub (design 5.4 step 11)."""
    kind, _, want = oid.partition(":")
    if kind == "sha256":
        h = hashlib.sha256()
    elif kind == "git-blob":
        h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)  # noqa: S324  git's own object id, not a security hash
    else:
        return False
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest() == want
```

and `stage(..., files: list[str], oids: dict[str, str] | None = None)`: right after the `missing` check, before any upload:

```python
        for name in files:
            oid = (oids or {}).get(name)
            if oid is not None and not verify_file(local / name, oid):
                raise GpuboxError(
                    "ship",
                    "hub-mismatch",
                    f"{repo}@{sha[:12]}: {name} doesn't match the oid the plan pinned",
                    "plan again; nothing was uploaded",
                )
```

(add `import hashlib`).

- [ ] **Step 7: Snapshot on the CLI's own consent path**

In `src/gpubox/cli.py`, `_make_plan` gains `artifacts: dict | None = None` and passes it to `targets.make_plan(..., artifacts=artifacts)`. In `_gated`, between the plan and the gate:

```python
        art: dict = {}
        doc = _make_plan(run, res, command, em, instance_type=instance_type, artifacts=art)
        snap = snapshot.store(art["bundle"]) if "bundle" in art else None
        approval = dataclasses.replace(consent.gate(doc, emitter=em), snapshot=snap)
```

(import `snapshot` from `gpubox`).

- [ ] **Step 8: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_plan_binding.py tests/unit/test_snapshot.py tests/unit/test_weights_oids.py tests/unit/test_plan.py tests/unit/test_config.py tests/unit/test_sagemaker_render.py tests/unit/test_sagemaker_apply.py tests/unit/test_sagemaker_lifecycle.py tests/unit/test_bundle.py tests/local/test_cli_sagemaker.py -v`
Expected: PASS. Tests that compare a whole weights request or a plan document literally gain the new keys (the weights request's `Oids`, and the plan's `wake`, `warm_s` and `app_dir`). Update those literals, never the assertion's intent. These stay green unchanged: `tests/unit/test_plan.py::test_the_plan_lists_what_the_bundle_left_out_and_the_hash_ignores_it`, `tests/unit/test_bundle.py::test_every_excluded_path_is_listed_with_its_pattern` and the plan's excluded line in `tests/local/test_cli_sagemaker.py`.

Run (T1): `uv run --group dev pytest -m network tests/network/test_hub_oids.py -v`
Expected: PASS (the real Hub).

- [ ] **Step 9: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 10: Commit (the controller commits)**

```bash
git add src/gpubox/snapshot.py src/gpubox/config.py src/gpubox/plan.py src/gpubox/events.py src/gpubox/targets \
  src/gpubox/consent.py src/gpubox/detect/hub.py src/gpubox/ship/weights.py src/gpubox/cli.py \
  tests/unit/test_plan_binding.py tests/unit/test_snapshot.py tests/unit/test_weights_oids.py tests/network \
  tests/unit/test_plan.py tests/unit/test_config.py tests/unit/test_sagemaker_render.py tests/unit/test_sagemaker_apply.py
git commit -m "feat(p6): bind the approval: hashed wake/warm/app_dir, bundle snapshots, carried re-render inputs, weights by oid"
```

---

### Task 7: The `down` name lint (exact names only)

A planted or corrupted ledger must not turn one `down` into deletes of another deployment (1.6 bypass 14). Every request in a `down` plan must name exactly this deployment's resources: never a prefix match, because an ID can start with another's whole ID (`ids.py:13`, R-X1). The two warm-window actions are exact names too (R374). Test 10.1-10.

**Files:**
- Create: `src/gpubox/targets/sagemaker/names_lint.py`
- Modify: `src/gpubox/targets/sagemaker/target.py` (`plan_down`, `SageMakerTarget.teardown`), `teardown.py` (`ORDER`, `STOP_BILLING`, `DELETE_SLOTS`, `down_requests`, `_down`'s first phase), `render.py` (`delete_request`)
- Test: `tests/unit/test_down_names_lint.py`

**Interfaces:**
- Consumes: `render.names(dep)`, `render.weights_prefix`, `leases.lease_key`, `ids.ID_RE`.
- Produces: `names_lint.exact(dep: str) -> set[tuple[str, str]]`, `names_lint.check(reqs: list[dict], dep: str, *, account: str, region: str) -> None` (raises `preflight`/`foreign-resource`), `names_lint.WINDOW_SUFFIXES = ("-warm-until", "-warm-until-2")`, `teardown.STOP_BILLING = ("alarm", "wake-policy", "scheduled-action")`, `teardown.DELETE_SLOTS` (every other `ORDER` slot).

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_down_names_lint.py
"""Test 10.1-10 (R-X1, R176, R374): `down` deletes exactly this deployment's names. A ledger record for another
deployment, or for one whose ID merely starts with this one's, refuses the plan. A prefix lint would let the second
through, and the test proves it."""

import pytest

from gpubox import state, targets
from gpubox.config import load_user
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import names_lint
from gpubox.targets.sagemaker.teardown import DELETE_SLOTS, ORDER, STOP_BILLING, down_requests, slot

DEP = "chat-a1b2c3"
BUCKET = "gpubox-123456789012-us-east-1"


def ledger(extra: list[tuple[str, str]]) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append("header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1",
               plan_hash="0" * 64)
    led.append("blob", bucket=BUCKET, prefix=f"weights/fastino--gliner2-base-v1/{'f' * 40}/", content_hash="f" * 40,
               role="weights")
    led.append("blob", bucket=BUCKET, prefix=f"bundles/{'a' * 64}.tar.gz", content_hash="a" * 64, role="bundle")
    own = [
        ("model", f"gpubox-{DEP}-0a1b2c3d"),
        ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e"),
        ("endpoint", f"gpubox-{DEP}"),
        ("inference-component", f"gpubox-{DEP}"),
        ("scalable-target", f"inference-component/gpubox-{DEP}"),
        ("scaling-policy", f"gpubox-{DEP}-tt"),
        ("scaling-policy", f"gpubox-{DEP}-wake"),
        ("alarm", f"gpubox-{DEP}-wake-alarm"),
        ("scheduled-action", f"gpubox-{DEP}-warm-until"),
        ("scheduled-action", f"gpubox-{DEP}-warm-until-2"),
    ]
    for kind, name in own + extra:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    return led


def lint(reqs):
    names_lint.check(reqs, DEP, account="123456789012", region="us-east-1")


def test_a_deployments_own_down_plan_passes(gpubox_home):
    lint(down_requests(ledger([]).replay(), DEP))


@pytest.mark.parametrize(
    "foreign",
    [
        ("endpoint", "gpubox-other-abc123"),  # another deployment
        ("model", f"gpubox-{DEP}-x-d4e5f6"),  # a valid ID that starts with chat-a1b2c3- (ids.py:13)
        ("alarm", f"gpubox-{DEP}-x-d4e5f6-wake-alarm"),
        ("log-group", "/aws/sagemaker/Endpoints/gpubox-other-abc123"),
    ],
)
def test_a_foreign_record_refuses_the_plan(gpubox_home, foreign):
    reqs = down_requests(ledger([foreign]).replay(), DEP)
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert (e.value.cls, e.value.code) == ("preflight", "foreign-resource")


def test_a_prefix_lint_would_have_let_the_sibling_through(gpubox_home):
    reqs = down_requests(ledger([("model", f"gpubox-{DEP}-x-d4e5f6")]).replay(), DEP)
    weak = all(r["name"] == f"gpubox-{DEP}" or r["name"].startswith((f"gpubox-{DEP}-", "s3://", "/aws/", "inference-component/"))
               for r in reqs)
    assert weak  # the weak lint passes it: this is the case the exact lint exists for


def test_a_blob_with_another_deployments_lease_refuses(gpubox_home):
    reqs = down_requests(ledger([]).replay(), DEP)
    blob = next(r for r in reqs if r["kind"] == "bundle")
    blob["request"]["Lease"] = blob["request"]["Lease"].replace(DEP, "other-abc123")
    with pytest.raises(GpuboxError):
        lint(reqs)


def test_every_down_slot_has_one_phase_and_the_window_stops_with_billing(gpubox_home):
    """R374: down's first phase deletes the warm window with the wake path, so neither can fire on a half-deleted
    target; every ORDER slot is in exactly one phase (a kind in ORDER but in no phase would never be deleted)."""
    assert STOP_BILLING == ("alarm", "wake-policy", "scheduled-action")
    assert set(STOP_BILLING) | set(DELETE_SLOTS) == set(ORDER) and not set(STOP_BILLING) & set(DELETE_SLOTS)
    reqs = down_requests(ledger([]).replay(), DEP)
    first = [r["name"] for r in reqs if slot(r) in STOP_BILLING]
    assert first == [f"gpubox-{DEP}-wake-alarm", f"gpubox-{DEP}-wake", f"gpubox-{DEP}-warm-until",
                     f"gpubox-{DEP}-warm-until-2"]
    kinds = [r["kind"] for r in reqs]
    assert max(i for i, k in enumerate(kinds) if k == "scheduled-action") < kinds.index("scalable-target")


def test_plan_down_runs_the_lint(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    ledger([("endpoint", "gpubox-other-abc123")])
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("down", targets.config_for("down", DEP), load_user(), region="us-east-1")
    assert e.value.code == "foreign-resource"
```

The ledger above holds `scheduled-action` records, so this task also adds that kind to `teardown.ORDER` and to `render.delete_request` (Step 3). Task 16 renders the puts.

- [ ] **Step 2: Run it to make sure it fails**

Run: `uv run --group dev pytest tests/unit/test_down_names_lint.py -v`
Expected: FAIL with `ImportError: cannot import name 'names_lint'`

- [ ] **Step 3: Write the lint, and the scheduled-action delete it needs**

```python
# src/gpubox/targets/sagemaker/names_lint.py
"""Exact names for `down` plans (P6 design 5.4 step 2, R-X1). IDs are `<slug>-<6 hex>` and a slug may hold `-`, so
`gpubox-<id>-*` would also match a deployment whose ID starts with this one's whole ID, which an agent can create on
purpose. Only these names pass: gpubox-<id> (endpoint, IC), gpubox-<id>-<8 hex> (Model, endpoint config),
inference-component/gpubox-<id> (scalable target), -tt and -wake (policies), -wake-alarm, the two warm-window actions,
the two log groups, and blobs under gpubox's own prefixes whose lease is this deployment's."""

from __future__ import annotations

import re

from gpubox.errors import GpuboxError
from gpubox.ship.leases import lease_key
from gpubox.targets.sagemaker import render

WINDOW_SUFFIXES = ("-warm-until", "-warm-until-2")
BLOB = re.compile(r"s3://(?P<bucket>[^/]+)/(?P<key>weights/[A-Za-z0-9._-]+--[A-Za-z0-9._-]+/[0-9a-f]{40}/|bundles/[0-9a-f]{64}\.tar\.gz)\Z")
NAME_KEYS = ("ResourceId", "InferenceComponentName", "EndpointName", "EndpointConfigName", "ModelName", "PolicyName",
             "ScheduledActionName", "logGroupName")


def exact(dep: str) -> set[tuple[str, str]]:
    n = render.names(dep)
    return {
        ("endpoint", n["endpoint"]),
        ("inference-component", n["ic"]),
        ("scalable-target", n["resource_id"]),
        ("scaling-policy", n["tt_policy"]),
        ("scaling-policy", n["wake_policy"]),
        ("alarm", n["alarm"]),
        *(("scheduled-action", f"gpubox-{dep}{s}") for s in WINDOW_SUFFIXES),
        *(("log-group", g) for g in n["log_groups"]),
    }


def _foreign(name: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "foreign-resource",
        f"this down plan names {name}, which isn't one of this deployment's own names",
        "the ledger holds a record gpubox didn't write for this deployment; nothing was deleted. Check "
        "~/.gpubox/state/deployments/<id>/ledger.ndjson and remove the foreign record by hand",
    )


def check(reqs: list[dict], dep: str, *, account: str, region: str) -> None:
    own = exact(dep)
    hashed = re.compile(rf"gpubox-{re.escape(dep)}-[0-9a-f]{{8}}\Z")
    for r in reqs:
        kind, name = r["kind"], r["name"]
        if kind in ("model", "endpoint-config"):
            ok = bool(hashed.fullmatch(name))
        elif kind in ("weights", "bundle"):
            m = BLOB.fullmatch(name)
            ok = bool(m) and m["bucket"] == f"gpubox-{account}-{region}" and r["request"].get("Lease") == lease_key(
                m["key"], dep
            )
        else:
            ok = (kind, name) in own
        if not ok:
            raise _foreign(name)
        if kind not in ("weights", "bundle", "alarm"):
            for key in NAME_KEYS:
                value = r["request"].get(key)
                if value is not None and value not in {name, render.names(dep)["resource_id"], render.names(dep)["ic"],
                                                        render.names(dep)["endpoint"]}:
                    raise _foreign(str(value))
        if kind == "alarm" and r["request"].get("AlarmNames") != [name]:
            raise _foreign(str(r["request"].get("AlarmNames")))
```

In `src/gpubox/targets/sagemaker/render.py` `delete_request`, add the scheduled-action branch at the top (Task 16 renders the puts):

```python
    if kind == "scheduled-action":
        base = name.removesuffix("-2").removesuffix("-warm-until")
        rid = f"inference-component/{base}"
        return _entry(
            kind,
            name,
            "application-autoscaling:DeleteScheduledAction",
            {"ServiceNamespace": "sagemaker", "ScheduledActionName": name, "ResourceId": rid, "ScalableDimension": DIM},
            "delete",
        )
```

In `src/gpubox/targets/sagemaker/teardown.py`, `ORDER` gains `"scheduled-action"` right after `"wake-policy"`. The two phases' slots become named constants. `down_requests` sorts so that a ledger kind this build doesn't know never crashes `down` with a `ValueError`:

```python
STOP_BILLING = (*WAKE_PATH, "scheduled-action")  # down's first phase: nothing can scale the IC up or fire a window
DELETE_SLOTS = tuple(s for s in ORDER if s not in STOP_BILLING)  # down-delete's, in ORDER
```

```python
    return sorted(reqs, key=lambda r: ORDER.index(slot(r)) if slot(r) in ORDER else len(ORDER))
```

In `_down`, the `down-stop-billing` phase iterates the new constant (today it iterates only `WAKE_PATH`, so the window's records would stay live after `down`):

```python
    with phases.run("down-stop-billing") as out:
        for r in of(*STOP_BILLING):  # the wake path and the warm window go before the IC and the scalable target
            gone(r)
        out["deleted"] = len(removed)
```

`down-delete`'s loops stay as they are. They cover `DELETE_SLOTS` (the test pins that the two sets partition `ORDER`).

In `target.py`, `plan_down` lints before it returns. `SageMakerTarget.teardown` lints again before it assumes the operator role:

```python
    reqs = down_requests(st, dep)
    names_lint.check(reqs, dep, account=st.header["account"], region=st.header["region"])
```

```python
    def teardown(self, plan: dict, approval, emit: Emitter) -> dict:
        from gpubox.targets.sagemaker.teardown import check_down_plan, down

        check_down_plan(plan)  # before the operator role is assumed
        names_lint.check(plan["requests"], plan["deployment"], account=plan["account"], region=plan["region"])
        aws = self._approved(plan, approval, emit)
        return down(plan, emit, aws=aws)
```

Leave `teardown.same_deployment` alone: it's right for the sweep's "foreign" reporting only (code map 1.9).

- [ ] **Step 4: Run the test and the teardown tests**

Run: `uv run --group dev pytest tests/unit/test_down_names_lint.py tests/unit/test_sagemaker_teardown.py -v`
Expected: PASS (`test_down_plan_is_the_ledger_in_teardown_order` does not change: its ledger has no window).

- [ ] **Step 5: Lint**

Run: `make lint`
Expected: no errors.

- [ ] **Step 6: Commit (the controller commits)**

```bash
git add src/gpubox/targets/sagemaker/names_lint.py src/gpubox/targets/sagemaker/target.py \
  src/gpubox/targets/sagemaker/render.py src/gpubox/targets/sagemaker/teardown.py tests/unit/test_down_names_lint.py
git commit -m "feat(p6): down plans name exactly one deployment's resources (exact-name lint)"
```

---

### Task 8: Bootstrap 0.8-draft and `bootstrap print`

The IAM half of the boundary (design 3.1 to 3.3, 3.7):

- the new `gpubox-agent` role
- the operator trust's `TagSession` and its two `aws:PrincipalArn` Denies
- the trims
- the instance-type cap in Spike D's Deny shape
- the parameters and outputs
- `bootstrap print`'s refusals and new profile block

An offline test checks the template (10.1-6), and cfn-lint checks it too. Task 10 proves it in AWS.

**Files:**
- Modify: `src/gpubox/bootstrap/gpubox.yaml` (whole file, below)
- Create: `src/gpubox/targets/sagemaker/agent_actions.py`
- Modify: `src/gpubox/targets/sagemaker/bootstrap.py:57-178` (`print_doc`, `render_text`, `print_doc_for`, `status_doc_for`), `src/gpubox/targets/sagemaker/aws.py:36-43,179-185` (`Stack.agent_role_arn`), `src/gpubox/events.py` (`BOOTSTRAP_STATUS_SCHEMA`), `src/gpubox/cli.py:976-992` (`bootstrap print --agent-principal`), `pyproject.toml` (`dev` group)
- Modify: `tests/unit/test_bootstrap_print.py:28-58`
- Test: `tests/unit/test_template_p6.py`, `tests/unit/test_bootstrap_print.py`

**Interfaces:**
- Consumes: `allowlist.load()` (the shipped types).
- Produces:
  - Template outputs `AgentRoleArn`, `RoleArn`, `RuntimeRoleArn`, `BucketName`, `BootstrapVersion: 0.8-draft`. Parameters `DeployPrincipals`, `AgentPrincipals`, `AgentModelArns`, `AgentSourceIps`, `AllowedInstanceTypes`, `RequireMfa`, `AllowedRegions`, `BedrockModelArns`.
  - `agent_actions.AGENT_ACTIONS: dict[str, str]` (action -> `"module:attribute"` call site, or `"external:<why>"`), `agent_actions.NO_RESOURCE_TYPE: frozenset[str]`.
  - `bootstrap.print_doc(*, account, region, caller_arn, profile, stack, mfa_serial, role=None, agent_principals: Sequence[str] = ())`. Error codes `root-principal` and `principal-overlap`.
  - `aws.Stack.agent_role_arn: str` (`""` on a 0.7 stack). The `bootstrap-status` doc field `agent_role_arn`.

- [ ] **Step 1: Add PyYAML to the dev group**

In `pyproject.toml`'s `dev` group add `"pyyaml>=6"` and `"types-PyYAML>=6"`. Run: `uv lock && uv sync --group dev`. Expected: the lock gains the two dev entries (PyYAML was already a transitive dependency, `uv.lock:605`).

- [ ] **Step 2: Write the failing template test (10.1-6)**

```python
# tests/unit/test_template_p6.py
"""Test 10.1-6: gpubox.yaml 0.8-draft, parsed offline. The agent role's Allow set equals a golden list frozen here,
AGENT_ACTIONS and the guard Deny's NotAction (R-X2); every action is a read-only verb or a named invoke; the NotResource
Denies name their Allows' resources (R-T6); the operator trust denies the agent role and AgentPrincipals on
aws:PrincipalArn; no action without a resource type sits in an ARN-scoped statement; the instance cap is Spike D's
Deny shape; the removed actions are gone; the outputs and version are right. The T2 simulator is the real check
(Task 10)."""

import importlib
from pathlib import Path

import pytest
import yaml

from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.agent_actions import AGENT_ACTIONS, NO_RESOURCE_TYPE

TEMPLATE = Path(__file__).resolve().parents[2] / "src/gpubox/bootstrap/gpubox.yaml"
GOLDEN = frozenset(
    {
        "sagemaker:ListEndpoints",
        "sagemaker:DescribeEndpoint",
        "sagemaker:DescribeEndpointConfig",
        "servicequotas:GetServiceQuota",
        "sagemaker:DescribeModel",
        "sagemaker:DescribeInferenceComponent",
        "application-autoscaling:DescribeScalableTargets",
        "application-autoscaling:DescribeScalingPolicies",
        "application-autoscaling:DescribeScheduledActions",
        "cloudwatch:DescribeAlarms",
        "logs:DescribeLogGroups",
        "logs:FilterLogEvents",
        "cloudformation:DescribeStacks",
        "s3:ListBucket",
        "sagemaker:InvokeEndpoint",
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream",
        "bedrock:GetInferenceProfile",
        "bedrock:ListInferenceProfiles",
    }
)
INVOKES = frozenset({"sagemaker:InvokeEndpoint", "bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"})
REMOVED = (
    "sagemaker:UpdateInferenceComponent",
    "sagemaker:InvokeEndpointWithResponseStream",
    "cloudwatch:GetMetricData",
    "servicequotas:ListServiceQuotas",
    "pricing:GetProducts",
    "logs:PutRetentionPolicy",
    "logs:TagResource",
    "bedrock:InvokeModel",
)


class Cfn(yaml.SafeLoader):
    pass


def _tag(loader, suffix, node):
    if isinstance(node, yaml.ScalarNode):
        value = loader.construct_scalar(node)
    elif isinstance(node, yaml.SequenceNode):
        value = loader.construct_sequence(node, deep=True)
    else:
        value = loader.construct_mapping(node, deep=True)
    return {suffix if suffix in ("Ref", "Condition") else f"Fn::{suffix}": value}


Cfn.add_multi_constructor("!", _tag)
DOC = yaml.load(TEMPLATE.read_text(), Loader=Cfn)  # noqa: S506  a SafeLoader subclass with CloudFormation's tags


def resolve(obj, true: set[str]):
    """Fn::If evaluated with the given conditions true (and every other false); AWS::NoValue entries dropped."""
    if isinstance(obj, dict):
        if set(obj) == {"Fn::If"}:
            cond, a, b = obj["Fn::If"]
            return resolve(a if cond in true else b, true)
        out = {k: resolve(v, true) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v != NO_VALUE}
    if isinstance(obj, list):
        return [v for v in (resolve(x, true) for x in obj) if v != NO_VALUE]
    return obj


NO_VALUE = {"Ref": "AWS::NoValue"}


def subs(arns: list) -> set[str]:
    """The `!Sub` strings of a Resource or NotResource list (dicts aren't hashable, and a set compare is the point)."""
    return {a["Fn::Sub"] for a in arns}


ALL = {"HasBedrock", "HasAgentModel", "HasAgentPrincipals", "HasAgentSourceIps", "HasBothBedrock", "HasAnyBedrock"}


def statements(role: str, true: set[str] = ALL) -> list[dict]:
    props = resolve(DOC["Resources"][role]["Properties"], true)
    return props["Policies"][0]["PolicyDocument"]["Statement"]


def trust(role: str, true: set[str] = ALL) -> list[dict]:
    return resolve(DOC["Resources"][role]["Properties"], true)["AssumeRolePolicyDocument"]["Statement"]


def actions(stmt: dict) -> set[str]:
    a = stmt.get("Action", [])
    return {a} if isinstance(a, str) else set(a)


def by_sid(stmts: list[dict]) -> dict[str, dict]:
    return {s["Sid"]: s for s in stmts}


def test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard():
    allowed = {a for s in statements("AgentRole") if s["Effect"] == "Allow" for a in actions(s)}
    assert allowed == GOLDEN
    assert set(AGENT_ACTIONS) == GOLDEN
    guard = by_sid(statements("AgentRole"))["NothingElseEver"]
    assert guard["Effect"] == "Deny" and guard["Resource"] == "*"
    assert set(guard["NotAction"]) - {"sts:GetCallerIdentity"} == GOLDEN


def test_every_agent_action_is_a_read_or_a_named_invoke():
    for a in GOLDEN:
        verb = a.split(":", 1)[1]
        assert a in INVOKES or verb.startswith(("List", "Describe", "Filter", "Get")), a
        assert a != "s3:GetObject"


def test_every_registry_entry_names_a_real_call_site():
    for action, site in AGENT_ACTIONS.items():
        if site.startswith("external:"):
            continue
        module, attr = site.split(":")
        assert hasattr(importlib.import_module(module), attr), (action, site)


def test_the_not_resource_denies_name_their_allows_resources():
    s = by_sid(statements("AgentRole"))
    own_sm = subs(s["OwnModelsAndIcs"]["Resource"]) | subs(s["InvokeOwnTagged"]["Resource"])
    assert subs(s["OnlyOwnSageMaker"]["NotResource"]) == own_sm and len(own_sm) == 3
    assert actions(s["OnlyOwnSageMaker"]) == {
        "sagemaker:InvokeEndpoint",
        "sagemaker:DescribeModel",
        "sagemaker:DescribeInferenceComponent",
    }
    assert subs(s["OnlyOwnLogs"]["NotResource"]) == subs(s["OwnLogs"]["Resource"]) and len(s["OwnLogs"]["Resource"]) == 4
    both = s["OnlyListedBedrock"]["NotResource"]
    text = repr(both)
    assert "BedrockModelArns" in text and "AgentModelArns" in text  # joined without an empty element
    none = by_sid(statements("AgentRole", set()))["OnlyListedBedrock"]
    assert none["Resource"] == "*" and "NotResource" not in none  # no Bedrock lists: every Bedrock call denied


def test_the_operator_trust_denies_the_agent_role_and_agent_principals():
    t = by_sid(trust("Role"))
    assert actions(t["HumansOnly"]) == {"sts:AssumeRole", "sts:TagSession"}
    for sid in ("NeverTheAgentRole", "NeverAgentPrincipals"):
        assert t[sid]["Effect"] == "Deny" and t[sid]["Principal"] == {"AWS": "*"}, sid
        assert set(t[sid]["Condition"]) == {"ArnLike"} and "aws:PrincipalArn" in t[sid]["Condition"]["ArnLike"]
    assert not any(x["Effect"] == "Allow" and x.get("Principal") == {"AWS": "*"} for x in trust("Role"))
    assert "NeverAgentPrincipals" not in by_sid(trust("Role", set()))


def test_no_resource_typeless_action_sits_in_an_arn_scoped_statement():
    for role in ("AgentRole", "Role"):
        for st in statements(role):
            if actions(st) & NO_RESOURCE_TYPE and st["Effect"] == "Allow":
                assert st["Resource"] == "*", (role, st.get("Sid"))


def test_create_endpoint_config_is_capped_with_spike_ds_deny_shape():
    s = by_sid(statements("Role"))
    cap, present = s["InstanceTypeCap"], s["InstanceTypePresent"]
    assert (cap["Effect"], present["Effect"]) == ("Deny", "Deny")
    assert actions(cap) == actions(present) == {"sagemaker:CreateEndpointConfig"}
    assert cap["Condition"] == {"ForAnyValue:StringNotEquals": {"sagemaker:InstanceTypes": {"Ref": "AllowedInstanceTypes"}}}
    assert present["Condition"] == {"Null": {"sagemaker:InstanceTypes": "true"}}
    assert DOC["Parameters"]["AllowedInstanceTypes"]["Default"].split(",") == list(allowlist.load())


def test_the_removed_actions_are_gone_from_the_operator():
    operator = {a for st in statements("Role") for a in actions(st)}
    for a in REMOVED:
        assert a not in operator, a
    assert not any(a.startswith("bedrock:") for a in operator)  # the Bedrock statement moved to the agent


def test_source_ips_add_a_deny_only_when_set():
    on = by_sid(statements("AgentRole", ALL))["OnlyFromSourceIps"]
    assert on["Effect"] == "Deny" and on["Condition"]["NotIpAddress"] == {"aws:SourceIp": {"Ref": "AgentSourceIps"}}
    assert "OnlyFromSourceIps" not in by_sid(statements("AgentRole", ALL - {"HasAgentSourceIps"}))


def test_outputs_and_version():
    out = DOC["Outputs"]
    assert set(out) == {"AgentRoleArn", "RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion"}
    assert out["BootstrapVersion"]["Value"] == "0.8-draft"
    assert DOC["Resources"]["AgentRole"]["Properties"]["RoleName"] == "gpubox-agent"
    assert DOC["Resources"]["AgentRole"]["Properties"]["MaxSessionDuration"] == 3600
    assert DOC["Resources"]["Role"]["Properties"]["RoleName"] == "gpubox"  # same name: an in-place update (11.3-1)


@pytest.mark.parametrize("param", ["AgentPrincipals", "AgentModelArns", "AgentSourceIps", "BedrockModelArns"])
def test_optional_lists_default_empty(param):
    assert DOC["Parameters"][param]["Default"] == ""
```

- [ ] **Step 3: Run it to make sure it fails**

Run: `uv run --group dev pytest tests/unit/test_template_p6.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.agent_actions'`

- [ ] **Step 4: Write the registry**

```python
# src/gpubox/targets/sagemaker/agent_actions.py
"""The gpubox-agent role's allow set, in code (P6 design 3.2, R-X2). test_template_p6 keeps it equal to the template
and to a golden list frozen in the test, so a change that adds a write to both can't pass alone. Each value is the
call site that needs the action (module:attribute), or why it has none in gpubox."""

AGENT_ACTIONS = {
    "sagemaker:ListEndpoints": "gpubox.targets.sagemaker.preflight:usage",
    "sagemaker:DescribeEndpoint": "gpubox.targets.sagemaker.preflight:usage",
    "sagemaker:DescribeEndpointConfig": "gpubox.targets.sagemaker.preflight:usage",
    "servicequotas:GetServiceQuota": "gpubox.targets.sagemaker.preflight:quota_value",
    "sagemaker:DescribeModel": "gpubox.targets.sagemaker.resources:describe",
    "sagemaker:DescribeInferenceComponent": "gpubox.targets.sagemaker.resources:describe",
    "application-autoscaling:DescribeScalableTargets": "gpubox.targets.sagemaker.resources:describe",
    "application-autoscaling:DescribeScalingPolicies": "gpubox.targets.sagemaker.resources:describe",
    "application-autoscaling:DescribeScheduledActions": "gpubox.targets.sagemaker.resources:describe",
    "cloudwatch:DescribeAlarms": "gpubox.targets.sagemaker.resources:describe",
    "logs:DescribeLogGroups": "gpubox.targets.sagemaker.resources:describe",
    "logs:FilterLogEvents": "gpubox.targets.sagemaker.logs:lines",
    "cloudformation:DescribeStacks": "gpubox.targets.sagemaker.aws:read_stack",
    "s3:ListBucket": "gpubox.targets.sagemaker.resources:describe",
    "sagemaker:InvokeEndpoint": "gpubox.invoke.sagemaker:invoke",
    "bedrock:InvokeModel": "external:the agent's own LLM (AgentModelArns) and Bedrock routes (BedrockModelArns, M2)",
    "bedrock:InvokeModelWithResponseStream": "external:the agent's own LLM and Bedrock routes",
    "bedrock:GetInferenceProfile": "external:the agent's own LLM (Claude Code on Bedrock)",
    "bedrock:ListInferenceProfiles": "external:the agent's own LLM (Claude Code on Bedrock)",
}
# The Service Authorization Reference lists no resource type for these, so an ARN-scoped grant grants nothing.
NO_RESOURCE_TYPE = frozenset(
    {
        "sagemaker:ListEndpoints",
        "application-autoscaling:DescribeScalableTargets",
        "application-autoscaling:DescribeScalingPolicies",
        "application-autoscaling:DescribeScheduledActions",
        "logs:DescribeLogGroups",
        "bedrock:ListInferenceProfiles",
        "sts:GetCallerIdentity",
    }
)
```

- [ ] **Step 5: Write the 0.8-draft template**

Replace `src/gpubox/bootstrap/gpubox.yaml` with the following. The `Bucket`, `TlsOnly` and `RuntimeRole` resources come unchanged from main (`:12-84`). Every other line is new or changed.

```yaml
AWSTemplateFormatVersion: "2010-09-09"
Description: >-
  gpubox bootstrap 0.8-draft (P6). One bucket and three roles, applied once by an admin: gpubox-agent (plan, observe,
  invoke; what a coding agent's box holds), gpubox (the operator, assumed only inside an approved apply on the human
  side) and gpubox-runtime (what deployed containers run as).
Parameters:
  DeployPrincipals: {Type: CommaDelimitedList, Description: The humans' IAM principal ARNs (they may assume gpubox and gpubox-agent)}
  AgentPrincipals: {Type: CommaDelimitedList, Default: "", Description: Identities such as a CI role that may assume only gpubox-agent}
  AgentModelArns: {Type: CommaDelimitedList, Default: "", Description: "Bedrock inference profiles, and their foundation-model ARNs in every Region, that the agent's own LLM may call"}
  AgentSourceIps: {Type: CommaDelimitedList, Default: "", Description: Optional CIDRs; gpubox-agent sessions are denied outside them}
  AllowedInstanceTypes: {Type: CommaDelimitedList, Default: "ml.c6i.xlarge,ml.c7i.xlarge,ml.g6.xlarge"}
  RequireMfa: {Type: String, Default: "false", AllowedValues: ["true", "false"]}
  AllowedRegions: {Type: CommaDelimitedList, Default: "us-east-1"}
  BedrockModelArns: {Type: CommaDelimitedList, Default: ""}
Conditions:
  Mfa: !Equals [!Ref RequireMfa, "true"]
  HasBedrock: !Not [!Equals [!Join ["", !Ref BedrockModelArns], ""]]
  HasAgentModel: !Not [!Equals [!Join ["", !Ref AgentModelArns], ""]]
  HasAgentPrincipals: !Not [!Equals [!Join ["", !Ref AgentPrincipals], ""]]
  HasAgentSourceIps: !Not [!Equals [!Join ["", !Ref AgentSourceIps], ""]]
  HasBothBedrock: !And [!Condition HasBedrock, !Condition HasAgentModel]
  HasAnyBedrock: !Or [!Condition HasBedrock, !Condition HasAgentModel]
Resources:
  Bucket:
    Type: AWS::S3::Bucket
    DeletionPolicy: Delete
    Properties:
      BucketName: !Sub "gpubox-${AWS::AccountId}-${AWS::Region}"
      PublicAccessBlockConfiguration:
        BlockPublicAcls: true
        BlockPublicPolicy: true
        IgnorePublicAcls: true
        RestrictPublicBuckets: true
      OwnershipControls:
        Rules: [{ObjectOwnership: BucketOwnerEnforced}]
      BucketEncryption:
        ServerSideEncryptionConfiguration:
          - ServerSideEncryptionByDefault: {SSEAlgorithm: AES256}
      LifecycleConfiguration:
        Rules:
          - Id: abort-multipart
            Status: Enabled
            AbortIncompleteMultipartUpload: {DaysAfterInitiation: 1}
          - Id: spike-backstop
            Status: Enabled
            Prefix: spike/
            ExpirationInDays: 2
  TlsOnly:
    Type: AWS::S3::BucketPolicy
    Properties:
      Bucket: !Ref Bucket
      PolicyDocument:
        Version: "2012-10-17"
        Statement:
          - Sid: DenyInsecureTransport
            Effect: Deny
            Principal: "*"
            Action: "s3:*"
            Resource: [!GetAtt Bucket.Arn, !Sub "${Bucket.Arn}/*"]
            Condition: {Bool: {"aws:SecureTransport": "false"}}
  RuntimeRole:
    # What a deployed model runs as inside SageMaker: pull images, read artifacts, write logs and metrics. Nothing else.
    Type: AWS::IAM::Role
    Properties:
      RoleName: gpubox-runtime
      AssumeRolePolicyDocument:
        Version: "2012-10-17"
        Statement:
          - Effect: Allow
            Principal: {Service: sagemaker.amazonaws.com}
            Action: sts:AssumeRole
      Policies:
        - PolicyName: gpubox-runtime
          PolicyDocument:
            Version: "2012-10-17"
            Statement:
              - Sid: ReadArtifacts
                Effect: Allow
                Action: [s3:GetObject, s3:ListBucket]
                Resource: [!GetAtt Bucket.Arn, !Sub "${Bucket.Arn}/*"]
              - Sid: PullImages
                Effect: Allow
                Action: [ecr:GetAuthorizationToken]
                Resource: "*"
              - Sid: PullDlcImages
                Effect: Allow
                Action: [ecr:BatchCheckLayerAvailability, ecr:GetDownloadUrlForLayer, ecr:BatchGetImage]
                Resource: ["arn:aws:ecr:*:763104351884:repository/*", "arn:aws:ecr:*:683313688378:repository/*"]
              - Sid: Logs
                Effect: Allow
                Action: [logs:CreateLogGroup, logs:CreateLogStream, logs:PutLogEvents, logs:DescribeLogStreams]
                Resource: !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/*"
              - Sid: Metrics
                Effect: Allow
                Action: [cloudwatch:PutMetricData]
                Resource: "*"
  AgentRole:
    # gpubox-agent: plan, observe and invoke, and nothing else (P6 design 3.2). The guard Deny stops a policy attached
    # later from adding actions; the three NotResource Denies stop it widening the costly or private ones.
    Type: AWS::IAM::Role
    Properties:
      RoleName: gpubox-agent
      MaxSessionDuration: 3600
      AssumeRolePolicyDocument:
        Version: "2012-10-17"
        Statement:
          - Sid: HumansMintAgentSessions
            Effect: Allow
            Principal: {AWS: !Ref DeployPrincipals}
            Action: sts:AssumeRole
          - !If
            - HasAgentPrincipals
            - {Sid: AgentOnlyPrincipals, Effect: Allow, Principal: {AWS: !Ref AgentPrincipals}, Action: sts:AssumeRole}
            - !Ref AWS::NoValue
      Policies:
        - PolicyName: gpubox-agent
          PolicyDocument:
            Version: "2012-10-17"
            Statement:
              - Sid: QuotaCountAccountWide  # plan counts every endpoint's instances (preflight.py:47-70)
                Effect: Allow
                Action: [sagemaker:ListEndpoints, sagemaker:DescribeEndpoint, sagemaker:DescribeEndpointConfig]
                Resource: "*"
              - Sid: Quotas
                Effect: Allow
                Action: servicequotas:GetServiceQuota
                Resource: !Sub "arn:aws:servicequotas:*:${AWS::AccountId}:sagemaker/*"
              - Sid: OwnModelsAndIcs
                Effect: Allow
                Action: [sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
              - Sid: ScalingReads
                Effect: Allow
                Action:
                  - application-autoscaling:DescribeScalableTargets
                  - application-autoscaling:DescribeScalingPolicies
                  - application-autoscaling:DescribeScheduledActions
                Resource: "*"
              - Sid: AlarmReads  # S6 branch: "*" if the alarm ARN form is refused for real
                Effect: Allow
                Action: cloudwatch:DescribeAlarms
                Resource: !Sub "arn:aws:cloudwatch:*:${AWS::AccountId}:alarm:gpubox-*"
              - Sid: LogGroupLookup
                Effect: Allow
                Action: logs:DescribeLogGroups
                Resource: "*"
              - Sid: OwnLogs  # S6 branch: "*" (and drop OnlyOwnLogs) if the group ARN forms are refused for real
                Effect: Allow
                Action: logs:FilterLogEvents
                Resource:
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*:*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*:*"
              - Sid: ThisStack
                Effect: Allow
                Action: cloudformation:DescribeStacks
                Resource: !Ref AWS::StackId
              - Sid: ArtifactsExistOnly  # existence by ListObjectsV2 with an exact key compare; never GetObject
                Effect: Allow
                Action: s3:ListBucket
                Resource: !GetAtt Bucket.Arn
              - Sid: InvokeOwnTagged
                Effect: Allow
                Action: sagemaker:InvokeEndpoint
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition: {StringLike: {"aws:ResourceTag/gpubox:app": "*"}}
              - !If
                - HasBedrock
                - {Sid: BedrockRoutes, Effect: Allow, Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream], Resource: !Ref BedrockModelArns}
                - !Ref AWS::NoValue
              - !If
                - HasAgentModel
                - Sid: AgentModel
                  Effect: Allow
                  Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream, bedrock:GetInferenceProfile]
                  Resource: !Ref AgentModelArns
                - !Ref AWS::NoValue
              - !If
                - HasAgentModel
                - {Sid: AgentModelDiscovery, Effect: Allow, Action: bedrock:ListInferenceProfiles, Resource: "*"}
                - !Ref AWS::NoValue
              - Sid: NothingElseEver
                Effect: Deny
                NotAction:
                  - sagemaker:ListEndpoints
                  - sagemaker:DescribeEndpoint
                  - sagemaker:DescribeEndpointConfig
                  - sagemaker:DescribeModel
                  - sagemaker:DescribeInferenceComponent
                  - sagemaker:InvokeEndpoint
                  - servicequotas:GetServiceQuota
                  - application-autoscaling:DescribeScalableTargets
                  - application-autoscaling:DescribeScalingPolicies
                  - application-autoscaling:DescribeScheduledActions
                  - cloudwatch:DescribeAlarms
                  - logs:DescribeLogGroups
                  - logs:FilterLogEvents
                  - cloudformation:DescribeStacks
                  - s3:ListBucket
                  - sts:GetCallerIdentity
                  - bedrock:InvokeModel
                  - bedrock:InvokeModelWithResponseStream
                  - bedrock:GetInferenceProfile
                  - bedrock:ListInferenceProfiles
                Resource: "*"
              - Sid: OnlyOwnSageMaker
                Effect: Deny
                Action: [sagemaker:InvokeEndpoint, sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent]
                NotResource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
              - Sid: OnlyOwnLogs
                Effect: Deny
                Action: logs:FilterLogEvents
                NotResource:
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*:*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*:*"
              - !If
                - HasAnyBedrock
                - Sid: OnlyListedBedrock
                  Effect: Deny
                  Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream, bedrock:GetInferenceProfile]
                  NotResource: !If
                    - HasBothBedrock
                    - !Split [",", !Join [",", [!Join [",", !Ref BedrockModelArns], !Join [",", !Ref AgentModelArns]]]]
                    - !If [HasBedrock, !Ref BedrockModelArns, !Ref AgentModelArns]
                - Sid: OnlyListedBedrock
                  Effect: Deny
                  Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream, bedrock:GetInferenceProfile]
                  Resource: "*"
              - !If
                - HasAgentSourceIps
                - Sid: OnlyFromSourceIps
                  Effect: Deny
                  Action: "*"
                  Resource: "*"
                  Condition:
                    NotIpAddress: {"aws:SourceIp": !Ref AgentSourceIps}
                    Bool: {"aws:ViaAWSService": "false"}
                - !Ref AWS::NoValue
  Role:
    # The operator role: assumed only by the human side (the broker or `gpubox approve`, or a gated command the human
    # types), inside an approved apply. It never trusts gpubox-agent or AgentPrincipals, even if an admin later adds
    # the account root to DeployPrincipals.
    Type: AWS::IAM::Role
    Properties:
      RoleName: gpubox
      MaxSessionDuration: 3600
      AssumeRolePolicyDocument:
        Version: "2012-10-17"
        Statement:
          - Sid: HumansOnly
            Effect: Allow
            Principal: {AWS: !Ref DeployPrincipals}
            Action: [sts:AssumeRole, sts:TagSession]  # TagSession: the plan-hash session tags (design 3.4)
            Condition: !If [Mfa, {Bool: {"aws:MultiFactorAuthPresent": "true"}}, !Ref AWS::NoValue]
          - Sid: NeverTheAgentRole  # aws:PrincipalArn, never Principal: a Deny on a stored unique ID fails open
            Effect: Deny
            Principal: {AWS: "*"}
            Action: [sts:AssumeRole, sts:TagSession]
            Condition: {ArnLike: {"aws:PrincipalArn": !Sub "arn:aws:iam::${AWS::AccountId}:role/gpubox-agent"}}
          - !If
            - HasAgentPrincipals
            - Sid: NeverAgentPrincipals
              Effect: Deny
              Principal: {AWS: "*"}
              Action: [sts:AssumeRole, sts:TagSession]
              Condition: {ArnLike: {"aws:PrincipalArn": !Ref AgentPrincipals}}
            - !Ref AWS::NoValue
      Policies:
        - PolicyName: gpubox
          PolicyDocument:
            Version: "2012-10-17"
            Statement:
              - Sid: CreateOnlyNamedAndTagged
                Effect: Allow
                Action: [sagemaker:CreateModel, sagemaker:CreateEndpoint]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint-config/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition:
                  StringLike: {"aws:RequestTag/gpubox:app": "*"}
                  StringEquals: {"aws:RequestedRegion": !Ref AllowedRegions}
              - Sid: CreateEndpointConfigCapped
                Effect: Allow
                Action: sagemaker:CreateEndpointConfig
                Resource: !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint-config/gpubox-*"
                Condition:
                  StringLike: {"aws:RequestTag/gpubox:app": "*"}
                  StringEquals: {"aws:RequestedRegion": !Ref AllowedRegions}
              - Sid: InstanceTypeCap  # Spike D's shape, real-call verified (ds-spikes-results (D)); S7 re-checks IC-style configs
                Effect: Deny
                Action: sagemaker:CreateEndpointConfig
                Resource: "*"
                Condition: {"ForAnyValue:StringNotEquals": {"sagemaker:InstanceTypes": !Ref AllowedInstanceTypes}}
              - Sid: InstanceTypePresent  # ForAnyValue on a missing key never matches, so a config with no type is denied here
                Effect: Deny
                Action: sagemaker:CreateEndpointConfig
                Resource: "*"
                Condition: {"Null": {"sagemaker:InstanceTypes": "true"}}
              - Sid: CreateInferenceComponentOwnNames
                # M0 (h): CreateInferenceComponent was denied under the aws:RequestTag condition even with tags sent,
                # so it's scoped by name (its endpoint and the IC must both be gpubox-*) and region only.
                Effect: Allow
                Action: [sagemaker:CreateInferenceComponent]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition:
                  StringEquals: {"aws:RequestedRegion": !Ref AllowedRegions}
              - Sid: TagOnlyOwnNames
                Effect: Allow
                Action: [sagemaker:AddTags]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint-config/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
              - Sid: ChangeOnlyOwnNamedTagged
                Effect: Allow
                Action:
                  - sagemaker:DeleteModel
                  - sagemaker:DeleteEndpointConfig
                  - sagemaker:DeleteEndpoint
                  - sagemaker:DeleteInferenceComponent
                  - sagemaker:UpdateInferenceComponentRuntimeConfig
                  - sagemaker:InvokeEndpoint  # the smoke request
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint-config/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition: {StringLike: {"aws:ResourceTag/gpubox:app": "*"}}
              - Sid: Reads
                # On "*" only what an apply reads account-wide: the lists, DescribeEndpoint and DescribeEndpointConfig,
                # the quota, the tag sweep, the scaling and alarm reads, and log group names. Plans render as
                # gpubox-agent now (design 3.5); the stack is read with the human's source.
                Effect: Allow
                Action:
                  - sagemaker:List*
                  - sagemaker:DescribeEndpoint
                  - sagemaker:DescribeEndpointConfig
                  - application-autoscaling:Describe*
                  - cloudwatch:DescribeAlarms
                  - logs:DescribeLogGroups
                  - tag:GetResources
                  - servicequotas:GetServiceQuota
                Resource: "*"
              - Sid: ReadOwnNames
                Effect: Allow
                Action: [sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
              - Sid: LogsReadOwnNames  # the apply's wait and failure tail (logs.py:20-64)
                Effect: Allow
                Action: [logs:FilterLogEvents, logs:GetLogEvents, logs:DescribeLogStreams]
                Resource:
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*"
              - Sid: PassOnlyRuntimeRole
                Effect: Allow
                Action: iam:PassRole
                Resource: !GetAtt RuntimeRole.Arn
                Condition: {StringEquals: {"iam:PassedToService": sagemaker.amazonaws.com}}
              - Sid: AutoscalingServiceLinkedRole
                Effect: Allow
                Action: iam:CreateServiceLinkedRole
                Resource: !Sub "arn:aws:iam::${AWS::AccountId}:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*"
                Condition: {StringEquals: {"iam:AWSServiceName": sagemaker.application-autoscaling.amazonaws.com}}
              - Sid: ScalingCreateTagged
                # M1a part B (spec 9.7): gpubox registers a scalable target with its gpubox:* tags in the request.
                # AWS authorizes a RegisterScalableTarget that sends Tags as RegisterScalableTarget plus TagResource
                # (Service Authorization Reference), so both are here. This guards against accidents (a mistyped stop
                # or down on an untagged foreign target), not deliberate requests. TagResource has no service-namespace
                # key, so a standalone TagResource never matches: Task 8 Step 24 (2026-10-11) saw one AccessDenied as
                # the operator even with gpubox:app, while arm_scaling's tagged registration passed. The documented
                # residual: IAM can't tell a tagged registration from an update of an existing target that sends the
                # same tags (there's no resource-ID condition key), so such a request can set a foreign SageMaker
                # target's Min/MaxCapacity.
                Effect: Allow
                Action: [application-autoscaling:RegisterScalableTarget, application-autoscaling:TagResource]
                Resource: "*"
                Condition:
                  StringEquals: {"application-autoscaling:service-namespace": sagemaker}
                  StringLike: {"aws:RequestTag/gpubox:app": "*"}
              - Sid: ScalingChangeOwnTagged  # the warm window's Put/DeleteScheduledAction use it from P6 on
                Effect: Allow
                Action:
                  - application-autoscaling:RegisterScalableTarget
                  - application-autoscaling:DeregisterScalableTarget
                  - application-autoscaling:PutScalingPolicy
                  - application-autoscaling:DeleteScalingPolicy
                  - application-autoscaling:PutScheduledAction
                  - application-autoscaling:DeleteScheduledAction
                Resource: "*"
                Condition:
                  StringEquals: {"application-autoscaling:service-namespace": sagemaker}
                  StringLike: {"aws:ResourceTag/gpubox:app": "*"}
              - Sid: AlarmsOwnNames  # DeleteAlarms removes legacy wake alarms; Put and Tag serve opt-in wake = "traffic"
                Effect: Allow
                Action: [cloudwatch:PutMetricAlarm, cloudwatch:DeleteAlarms, cloudwatch:TagResource]
                Resource: !Sub "arn:aws:cloudwatch:*:${AWS::AccountId}:alarm:gpubox-*"
              - Sid: AutoScalingCallerCheck
                # M0 (h): RegisterScalableTarget checks that the caller itself holds these on "*". Operator only.
                Effect: Allow
                Action: [cloudwatch:PutMetricAlarm, cloudwatch:DeleteAlarms, cloudwatch:DescribeAlarms,
                         sagemaker:UpdateInferenceComponentRuntimeConfig]
                Resource: "*"
              - Sid: LogsOwnNames
                Effect: Allow
                Action: [logs:DeleteLogGroup]
                Resource:
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*"
              - Sid: Artifacts  # only the operator writes the bucket (closes groundwork 4.15)
                Effect: Allow
                Action: [s3:PutObject, s3:GetObject, s3:DeleteObject, s3:ListBucket, s3:AbortMultipartUpload]
                Resource: [!GetAtt Bucket.Arn, !Sub "${Bucket.Arn}/*"]
Outputs:
  AgentRoleArn: {Value: !GetAtt AgentRole.Arn}
  RoleArn: {Value: !GetAtt Role.Arn}
  RuntimeRoleArn: {Value: !GetAtt RuntimeRole.Arn}
  BucketName: {Value: !Ref Bucket}
  BootstrapVersion: {Value: "0.8-draft"}
```

`Bucket`, `TlsOnly` and `RuntimeRole` are main's (`:12-84`) byte for byte. `ScalingCreateTagged`, `CreateInferenceComponentOwnNames`, `TagOnlyOwnNames`, `PassOnlyRuntimeRole`, `AutoscalingServiceLinkedRole` and `Artifacts` keep main's actions and resources.

- [ ] **Step 6: Run the template test and cfn-lint**

Run: `uv run --group dev pytest tests/unit/test_template_p6.py -v`
Expected: PASS.

Run: `uv run --group spike cfn-lint src/gpubox/bootstrap/gpubox.yaml`
Expected: no errors (warnings about `Fn::Split` of a joined list are acceptable only if they name W-codes. Any E-code is a fix).

- [ ] **Step 7: Write the failing `bootstrap print` tests**

In `tests/unit/test_bootstrap_print.py`, change the profile assertion in the first test and the MFA test, and add three tests:

```python
    assert doc["aws_config_profile"] == (
        "[profile gpubox-agent]\nrole_arn = arn:aws:iam::123456789012:role/gpubox-agent\nsource_profile = work\n"
        "region = us-east-1\n"
    )
```

```python
def test_mfa_shows_in_the_stack_but_never_in_the_agent_profile():
    doc = print_doc(
        account="123456789012",
        region="us-east-1",
        caller_arn="arn:aws:iam::123456789012:user/alice",
        profile=None,
        stack="gpubox",
        mfa_serial="arn:aws:iam::123456789012:mfa/alice",
    )
    assert "RequireMfa=true" in doc["commands"][0]
    assert "mfa_serial" not in doc["aws_config_profile"]  # gpubox-agent never needs MFA (design 4.3)


def test_the_account_root_is_never_a_deploy_principal():
    with pytest.raises(GpuboxError) as e:
        print_doc(account="123456789012", region="us-east-1", caller_arn="arn:aws:iam::123456789012:root",
                  profile=None, stack="gpubox", mfa_serial="")
    assert e.value.code == "root-principal"


def test_a_principal_in_both_lists_is_refused():
    with pytest.raises(GpuboxError) as e:
        print_doc(account="123456789012", region="us-east-1", caller_arn="arn:aws:iam::123456789012:user/alice",
                  profile=None, stack="gpubox", mfa_serial="",
                  agent_principals=["arn:aws:iam::123456789012:user/alice"])
    assert e.value.code == "principal-overlap"


def test_agent_principals_go_on_the_command():
    doc = print_doc(account="123456789012", region="us-east-1", caller_arn="arn:aws:iam::123456789012:user/alice",
                    profile=None, stack="gpubox", mfa_serial="",
                    agent_principals=["arn:aws:iam::123456789012:role/ci", "arn:aws:iam::123456789012:role/ci2"])
    assert "AgentPrincipals=arn:aws:iam::123456789012:role/ci,arn:aws:iam::123456789012:role/ci2" in doc["commands"][0]
```

(import `GpuboxError` from `gpubox.errors` at the top of the test file).

- [ ] **Step 8: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_bootstrap_print.py -v`
Expected: FAIL (`[profile gpubox]` today, and no `agent_principals` argument).

- [ ] **Step 9: Change `bootstrap print`**

In `src/gpubox/targets/sagemaker/bootstrap.py`, add `from collections.abc import Sequence` and `from gpubox.errors import GpuboxError` to the imports, then replace `print_doc`, `render_text` and `print_doc_for` (`:57-161`) with:

```python
ROOT = re.compile(r"^arn:aws[\w-]*:iam::\d{12}:root\Z")


def print_doc(
    *,
    account: str,
    region: str,
    caller_arn: str,
    profile: str | None,
    stack: str,
    mfa_serial: str,
    role: dict | None = None,
    agent_principals: Sequence[str] = (),
) -> dict:
    """`role` is iam:GetRole's answer for an assumed-role caller (None when it was denied: the doc warns). The account
    root is refused as a DeployPrincipal, and so is any principal also in AgentPrincipals (P6 design 3.3)."""
    principal = principal_arn(caller_arn, role)
    if ROOT.match(principal):
        raise GpuboxError(
            "preflight",
            "root-principal",
            "the AWS account root can't be a DeployPrincipal: every identity in the account would then pass",
            "run gpubox bootstrap print as the IAM user or role (or Identity Center permission set) you'll approve with",
        )
    if principal in agent_principals:
        raise GpuboxError(
            "preflight",
            "principal-overlap",
            f"{principal} can't be both a DeployPrincipal and an AgentPrincipal",
            "give CI or the agent its own role, and keep your own identity out of --agent-principal",
        )
    name = role_name(caller_arn)
    warnings = [path_warning(name)] if name and role is None else []
    deploy = [
        "aws",
        "cloudformation",
        "deploy",
        "--template-file",
        template_path(),
        "--stack-name",
        stack,
        "--capabilities",
        "CAPABILITY_NAMED_IAM",
        "--region",
        region,
        "--parameter-overrides",
        f"DeployPrincipals={principal}",
        f"RequireMfa={'true' if mfa_serial else 'false'}",
        f"AllowedRegions={region}",
    ]
    if agent_principals:
        deploy.append(f"AgentPrincipals={','.join(agent_principals)}")
    quotas = [
        {
            "instance_type": t,
            "quota_code": i.quota_code,
            "command": shlex.join(
                [
                    "aws",
                    "service-quotas",
                    "request-service-quota-increase",
                    "--service-code",
                    "sagemaker",
                    "--quota-code",
                    i.quota_code,
                    "--desired-value",
                    "1",
                    "--region",
                    region,
                ]
            ),
        }
        for t, i in allowlist.load().items()
    ]
    block = [  # gpubox-agent never needs MFA (design 4.3), so no mfa_serial line
        "[profile gpubox-agent]",
        f"role_arn = arn:aws:iam::{account}:role/gpubox-agent",
        f"source_profile = {profile or 'default'}",
        f"region = {region}",
    ]
    return {
        "v": 1,
        "account": account,
        "region": region,
        "stack": stack,
        "principal": principal,
        "template": template_path(),
        "commands": [shlex.join(deploy)],
        "quota_requests": quotas,
        "aws_config_profile": "\n".join(block) + "\n",
        "warnings": warnings,
    }


def render_text(doc: dict) -> str:
    lines = [
        *[f"# warning {w['code']}: {w['message']}" for w in doc["warnings"]],
        f"# An admin runs this once in account {doc['account']} ({doc['region']}):",
        *doc["commands"],
        "",
        "# Endpoint quotas default to 0 in new accounts. Ask for 1 of the type you'll use (approval can take days):",
        *[q["command"] for q in doc["quota_requests"]],
        "",
        "# Optional: an ~/.aws/config profile for your own scripts. It assumes gpubox-agent (plan, observe, invoke only):",
        doc["aws_config_profile"],
    ]
    return "\n".join(lines)


def print_doc_for(
    user, *, profile: str | None, region: str | None, agent_principals: Sequence[str] = ()
) -> dict:
    region = check_region(region or user.aws.region)
    flag, profile = bool(profile), profile or user.aws.profile
    source = source_session(profile, region, flag=flag)
    who = caller(source, region)
    name = role_name(who["Arn"])
    return print_doc(
        account=who["Account"],
        region=region,
        caller_arn=who["Arn"],
        profile=profile,
        stack=user.aws.stack,
        mfa_serial=user.aws.mfa_serial,
        role=get_role(source, name) if name else None,
        agent_principals=agent_principals,
    )
```

In `src/gpubox/cli.py`, replace `bootstrap_print`'s signature and its `print_doc_for` line (`:976-987`):

```python
def bootstrap_print(
    eks: Annotated[bool, typer.Option("--eks", help="Print the EKS access entries and Roles.")] = False,
    agent_principal: Annotated[
        list[str] | None,
        typer.Option("--agent-principal", help="An identity (a CI role) that may assume only gpubox-agent. Repeatable."),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Print the CloudFormation command for the one `gpubox` stack, and the quota requests."""
    from gpubox.targets.sagemaker import bootstrap

    with handle(g, "bootstrap print"):
        if eks:
            raise GpuboxError(
                "preflight", "not-implemented", "the EKS bootstrap is not in this build yet", "it lands in M4"
            )
        doc = bootstrap.print_doc_for(
            load_user(), profile=g.profile, region=g.region, agent_principals=agent_principal or ()
        )
        validate_doc("bootstrap-print", doc)
        if g.json_out:
            print_json(doc)
            return
        typer.echo(bootstrap.render_text(doc))
```

In `src/gpubox/targets/sagemaker/aws.py`, give `Stack` the new output as an optional field (a 0.7 stack has none, and is "legacy" from Task 9 on) and read it:

```python
@dataclass(frozen=True)
class Stack:
    name: str
    role_arn: str
    runtime_role_arn: str
    bucket: str
    version: str
    agent_role_arn: str = ""  # the AgentRoleArn output; "" on a 0.7-draft (legacy) stack
```

and in `read_stack`'s `return Stack(...)` add `agent_role_arn=out.get("AgentRoleArn", "")`. `OUTPUTS` stays the four required keys, so a 0.7 stack still reads.

In `src/gpubox/events.py`'s `BOOTSTRAP_STATUS_SCHEMA`, add the optional property `"agent_role_arn": {"type": "string"}` next to `role_arn`. In `bootstrap.status_doc_for`'s returned dict, add `"agent_role_arn": s.agent_role_arn`. Add this to `tests/unit/test_bootstrap_print.py`:

```python
def test_a_stack_reads_its_agent_role_and_a_legacy_one_reads_empty():
    from gpubox.targets.sagemaker.aws import Stack

    assert Stack("gpubox", "r", "rt", "b", "0.7-draft").agent_role_arn == ""
    validate_doc(
        "bootstrap-status",
        {"v": 1, "account": "123456789012", "region": "us-east-1", "stack": "gpubox", "bootstrap_version": "0.8-draft",
         "role_arn": "r", "runtime_role_arn": "rt", "bucket": "b", "agent_role_arn": "arn:aws:iam::123456789012:role/gpubox-agent"},
    )
```

- [ ] **Step 10: Run the tests, all of T0 and lint**

Run: `uv run --group dev pytest tests/unit/test_bootstrap_print.py tests/unit/test_template_p6.py -v && make test && make lint`
Expected: PASS.

- [ ] **Step 11: Check the template against S6 and S7's results (done, on main: `docs/spikes/2026-10-12-p6-spikes-part1-results.md`)**

Both passed, so no branch applies and the template above stands. Confirm the three points S6 made, each already in this task's code and tests:

| S6/S7 result (part 1) | Where this plan carries it |
|---|---|
| `DescribeAlarms` on `alarm:gpubox-*` works only with explicit `AlarmNames` (a prefix or no filter gets AccessDenied) | `AlarmReads` keeps `alarm:gpubox-*`. Every alarm read in `resources.py`/`status.py` passes `AlarmNames=[name]` (Task 16's `status()` reads through `describe`, which already does) |
| AWS refuses the agent's `head_object` (bare 403), so the existence check is `ListObjectsV2(Prefix=key, MaxKeys=1)` with an exact key compare | Task 9's `resources.exact_key` and `s3_object`, pinned by `test_existence_needs_the_exact_key` (Task 9) and `test_existence_is_an_exact_key_compare` (Task 10) |
| `FilterLogEvents` by name and by ARN, scoped, works. The trust Deny on `aws:PrincipalArn` holds. `sagemaker:InstanceTypes` is present on IC-style configs | `OwnLogs`, `OnlyOwnLogs`, `NeverAgentPrincipals` and `InstanceTypeCap` as written. Task 10 reruns the probes on the 0.8 stack |

Task 10's rerun on the 0.8 stack shouldn't contradict part 1, because the shapes are the same. If it does contradict part 1, stop and record it in `docs/spikes/2026-10-12-p6-spikes-part2-results.md` before you change the template. Only one change needs no question to the human: widening a read to `"*"`.

- [ ] **Step 12: Commit (the controller commits)**

```bash
git add pyproject.toml uv.lock src/gpubox/bootstrap/gpubox.yaml src/gpubox/targets/sagemaker/agent_actions.py \
  src/gpubox/targets/sagemaker/bootstrap.py src/gpubox/targets/sagemaker/aws.py src/gpubox/events.py src/gpubox/cli.py \
  tests/unit/test_template_p6.py tests/unit/test_bootstrap_print.py
git commit -m "feat(bootstrap): 0.8-draft adds gpubox-agent, denies it in the operator trust, trims and caps the operator"
```

---

### Task 9: Two identities in code: `connect_agent` and `connect_operator`

`connect()` splits in two (design 4.1, 3.4, 3.5). Every read and invoke uses `connect_agent`: plan, the broker's re-render, status, logs, `gpubox invoke` and the UI proxy. In the box it uses the box's only profile. On the human side it assumes `gpubox-agent` from the source. One place assumes the operator role, `connect_operator`. Only `Target._approved` calls it, after the re-render matched. It passes the plan-hash session name, the session tags and (S8) the session policy. A stack without `AgentRoleArn` is legacy mode: today's behaviour plus a `boundary-off` warning (Review Focus 3).

**Files:**
- Create: `src/gpubox/targets/sagemaker/session_policy.py`
- Modify: `src/gpubox/targets/sagemaker/aws.py`. `Aws` gains `legacy`. Also `read_stack`, and the new `stack_from`, `is_legacy`, `legacy_warning`, `legacy_warnings`, `operator_session_name`, `agent_session_name`, `connect_agent`, `connect_operator`. `assume` and `assume_kwargs` gain tags and policy. Delete `connect`.
- Modify (by function: line numbers drift, so find each `connect(` call by name): `src/gpubox/targets/sagemaker/target.py` (the imports, `plan_deploy`, `SageMakerTarget._approved`), `status.py` (`status`), `logs.py` (`read`), `resources.py` (`describe`'s `weights`/`bundle` branch, today `head_object`), `src/gpubox/invoke/sagemaker.py` (`invoke_deployment`), `src/gpubox/ui/server.py` (`Sessions`), `src/gpubox/cli.py` (`invoke`), `src/gpubox/snippets.py` (`PROFILE`), `src/gpubox/events.py` (`STATUS_DOC_SCHEMA.warnings`). `grep -n 'connect(' src/gpubox -r` lists the six call sites. None may be left.
- Modify (imports only break otherwise): `tests/aws/t2.py`, `tests/aws/test_t2_aws.py`, `tests/aws/test_t2_deploy.py`, `tests/aws/test_t2_lifecycle.py`, `tests/aws/test_t2_scaling_iam.py`, `tests/aws/test_t2_ship.py`, `tests/unit/test_sagemaker_aws.py`
- Test: `tests/unit/test_session_policy.py`, `tests/unit/test_operator_paths.py` (10.1-11), `tests/unit/test_sagemaker_aws.py`

**Interfaces:**
- Consumes: `side.is_agent()` (Task 5), `Stack.agent_role_arn` (Task 8), `tests.spike.p6.session_policy.session_policy` (Task 0 — S1's `tests/spike/p6/policy.py` is a different module), `consent.Approval` (`via`, `mfa_code`, `mfa_prompt`), `ids.ID_RE`.
- Produces:
  - `aws.connect_agent(user, *, region: str | None, deployment: str, profile: str | None = None, invoke: bool = False, mfa_prompt: Callable[[], str] | None = None) -> Aws`
  - `aws.connect_operator(user, plan: dict, approval) -> Aws` (pinned to `plan["account"]`, `plan["region"]`)
  - `aws.Aws.legacy: bool = False`. `aws.stack_from(name: str, described: dict) -> Stack`. `aws.is_legacy(stack) -> bool`. `aws.legacy_warning(stack) -> dict | None` (code `boundary-off`). `aws.legacy_warnings(a: Aws) -> list[dict]` (what `plan_deploy` and `status` attach)
  - `aws.assume(..., tags: Sequence[dict] = (), policy: str | None = None, duration_s: int = SESSION_S, what: str = ROLE_STEP)`. `aws.assume_kwargs(role_arn, name, mfa_serial="", mfa_code=None, *, tags=(), policy=None, duration_s=SESSION_S)`
  - `aws.operator_session_name(dep: str, plan_hash: str) -> str` (`gpubox-<dep>-<H[:8]>`, at most 47 characters, never cut. `ValueError` on a bad ID or hash), `aws.agent_session_name(dep: str) -> str` (`gpubox-agent-<dep>`, at most 44)
  - `session_policy.ENABLED: bool = False` (fail-safe: only S8's committed pass in `docs/spikes/p6/s4s5s8.json` flips it, Task 23's gate test), `session_policy.MAX_CHARS = 2048`, `session_policy.build(dep: str, *, bucket: str, account: str, region: str) -> str` (the explicit-type text, the only one shipped. It raises `session-policy-too-long`)
  - `resources.exact_key(contents: list[dict], key: str) -> dict | None` (pure) and `resources.s3_object(s3, bucket: str, key: str) -> dict | None` (exact-key existence by `ListObjectsV2`)
  - `invoke_deployment(..., mfa_prompt=None)` (replaces `mfa_code`). `snippets.PROFILE = "gpubox-agent"`
  - T2 harness: `t2.operator(dep) -> Aws`, `t2.agent(dep) -> Aws`

- [ ] **Step 1: Write the failing session-policy test**

```python
# tests/unit/test_session_policy.py
"""The operator's per-deployment session policy (P6 design 3.4, with Task 0's explicit-type correction): byte for
byte the text spike S8 ran, exact names and never a `gpubox-<dep>-*` prefix (R-X1), no sibling `<dep>-x-<6 hex>`
covered, and at most 2,048 packed characters for the longest ID. Placeholders only (123456789012)."""

import fnmatch
import json

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import session_policy
from tests.spike.p6.session_policy import session_policy as spiked

LONGEST = "a" * 24 + "-0a1b2c"
ACCOUNT = "123456789012"
BUCKET = f"gpubox-{ACCOUNT}-us-east-1"
ARGS = {"bucket": BUCKET, "account": ACCOUNT, "region": "us-east-1"}
SM = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}"


def test_the_policy_is_the_text_s8_ran():
    for dep in (LONGEST, "chat-a1b2c3"):
        assert session_policy.build(dep, **ARGS) == spiked(dep, **ARGS)  # the default (explicit) variant


def test_it_names_exact_resources_and_fits():
    text = session_policy.build(LONGEST, **ARGS)
    assert len(text) <= session_policy.MAX_CHARS
    first = json.loads(text)["Statement"][0]["Resource"]
    assert {f"{SM}:endpoint/gpubox-{LONGEST}", f"{SM}:inference-component/gpubox-{LONGEST}",
            f"{SM}:model/gpubox-{LONGEST}-????????", f"{SM}:endpoint-config/gpubox-{LONGEST}-????????"} <= set(first)
    assert not [r for r in first if r.startswith(SM) and r.endswith("*")]
    assert not [r for r in first if ":*/" in r]  # the design's wildcard form is never shipped


def test_a_sibling_whose_id_starts_with_ours_is_not_covered():
    first = json.loads(session_policy.build("chat-a1b2c3", **ARGS))["Statement"][0]["Resource"]
    for kind in ("endpoint", "inference-component", "model", "endpoint-config"):
        for name in ("gpubox-chat-a1b2c3-x-d4e5f6", "gpubox-chat-a1b2c3-x-d4e5f6-0a1b2c3d"):
            assert not [p for p in first if fnmatch.fnmatchcase(f"{SM}:{kind}/{name}", p)], (kind, name)


def test_it_is_off_until_s8_passes():
    """Fail-safe (R17): ENABLED ships False; Task 23's test_the_gates_match_the_committed_evidence flips it with S8."""
    assert isinstance(session_policy.ENABLED, bool)
    assert not hasattr(session_policy, "EXPLICIT_TYPES")


def test_a_policy_over_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(session_policy, "MAX_CHARS", 100)
    with pytest.raises(GpuboxError) as e:
        session_policy.build("chat-a1b2c3", **ARGS)
    assert e.value.code == "session-policy-too-long"
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `uv run --group dev pytest tests/unit/test_session_policy.py -v`
Expected: FAIL with `ImportError: cannot import name 'session_policy'`

- [ ] **Step 3: Write `session_policy.py`**

```python
# src/gpubox/targets/sagemaker/session_policy.py
"""The per-deployment operator session policy (P6 design 3.4, with Task 0's correction). The effective rights of an
operator session are the role's intersected with this, so one apply can create and delete only this deployment's
SageMaker names and log groups. Exact names: IDs are <slug>-<6 hex> and a slug may hold "-", so gpubox-<A>-* or
*/gpubox-<A>-???????? would also match a deployment <A>-x-<6 hex> (ids.py:13). The 8-character wildcard is only on
model/ and endpoint-config/, whose suffix is hash8. It can't narrow the caller-check actions or S3 (3.4, "what it
can't narrow"). Byte for byte the text spike S8 ran (tests/spike/p6/session_policy.py, test_session_policy)."""

from __future__ import annotations

import json

from gpubox.errors import GpuboxError

ENABLED = False  # fail-safe; S8's committed pass (docs/spikes/p6/s4s5s8.json) flips it (Task 0's branch table)
MAX_CHARS = 2048  # STS's packed limit for an inline session policy
SECOND = [
    "sagemaker:List*",
    "sagemaker:Describe*",
    "application-autoscaling:*",
    "cloudwatch:PutMetricAlarm",
    "cloudwatch:DeleteAlarms",
    "cloudwatch:DescribeAlarms",
    "sagemaker:UpdateInferenceComponentRuntimeConfig",
    "tag:GetResources",
    "logs:DescribeLogGroups",
    "servicequotas:GetServiceQuota",
]


def build(dep: str, *, bucket: str, account: str, region: str) -> str:
    sm = f"arn:aws:sagemaker:{region}:{account}"
    logs = f"arn:aws:logs:{region}:{account}:log-group:/aws/sagemaker/*/gpubox-{dep}"
    first = [
        f"{sm}:endpoint/gpubox-{dep}",
        f"{sm}:inference-component/gpubox-{dep}",
        f"{sm}:model/gpubox-{dep}-????????",
        f"{sm}:endpoint-config/gpubox-{dep}-????????",
        f"arn:aws:cloudwatch:{region}:{account}:alarm:gpubox-{dep}-wake-alarm",
        logs,
        f"{logs}:*",
        f"arn:aws:s3:::{bucket}",
        f"arn:aws:s3:::{bucket}/weights/*",
        f"arn:aws:s3:::{bucket}/bundles/*",
        f"arn:aws:s3:::{bucket}/leases/*",
        f"arn:aws:iam::{account}:role/gpubox-runtime",
        f"arn:aws:iam::{account}:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*",
    ]
    doc = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "*", "Resource": first},
            {"Effect": "Allow", "Action": SECOND, "Resource": "*"},
        ],
    }
    text = json.dumps(doc, separators=(",", ":"))
    if len(text) > MAX_CHARS:
        raise GpuboxError(
            "preflight",
            "session-policy-too-long",
            f"the operator session policy for {dep} is {len(text)} characters, over STS's {MAX_CHARS}",
            "use a shorter deployment ID (gpubox init --name), or report it: gpubox's IDs are meant to fit",
        )
    return text
```

- [ ] **Step 4: Run it to make sure it passes**

Run: `uv run --group dev pytest tests/unit/test_session_policy.py -v`
Expected: PASS (5 passed). Nothing touches S1's `tests/spike/p6/test_policy.py`.

- [ ] **Step 5: Write the failing identity tests**

In `tests/unit/test_sagemaker_aws.py`, replace `connect` with `connect_agent` in the imports and in `test_connect_falls_back_to_the_configured_region`. Rename that test `test_connect_agent_falls_back_to_the_configured_region`. Its calls become `connect_agent(user, region=None, deployment="d")`, with the same assertions. Then add:

```python
from gpubox.targets.sagemaker.aws import (
    agent_session_name,
    is_legacy,
    legacy_warning,
    operator_session_name,
    stack_from,
)

OUTPUTS_07 = {
    "RoleArn": "arn:aws:iam::123456789012:role/gpubox",
    "RuntimeRoleArn": "arn:aws:iam::123456789012:role/gpubox-runtime",
    "BucketName": "gpubox-123456789012-us-east-1",
    "BootstrapVersion": "0.7-draft",
}


def _described(outputs: dict, status: str = "UPDATE_COMPLETE") -> dict:
    """The shape of one DescribeStacks Stacks[] entry (data for the pure parser; no AWS call is stood in for)."""
    return {"StackStatus": status, "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}


def test_a_stack_without_agent_role_arn_is_legacy_mode():
    """Review Focus 3: today's 0.7-draft stack still reads (never bootstrap-incomplete), as legacy mode with a
    boundary-off warning naming its version and the fix."""
    old = stack_from("gpubox", _described(OUTPUTS_07))
    assert old.agent_role_arn == "" and is_legacy(old)
    w = legacy_warning(old)
    assert w is not None and w["code"] == "boundary-off"
    assert "0.7-draft" in w["message"] and "gpubox bootstrap print" in w["message"]
    new = stack_from(
        "gpubox",
        _described({**OUTPUTS_07, "BootstrapVersion": "0.8-draft", "AgentRoleArn": "arn:aws:iam::123456789012:role/gpubox-agent"}),
    )
    assert not is_legacy(new) and legacy_warning(new) is None
    with pytest.raises(GpuboxError) as e:  # a missing required output is still incomplete
        stack_from("gpubox", _described({k: v for k, v in OUTPUTS_07.items() if k != "BucketName"}))
    assert e.value.code == "bootstrap-incomplete"


def test_session_names_tie_the_apply_to_its_plan():
    """R131: the exact format, never cut. The longest valid ID gives 47 and 44 characters, under STS's 64, so a
    name is never truncated (a cut would drop the plan hash CloudTrail ties the writes to); a bad ID is refused."""
    h = "0123456789abcdef" * 4
    longest = "a" * 24 + "-0a1b2c"
    assert operator_session_name("chat-a1b2c3", h) == "gpubox-chat-a1b2c3-01234567"
    assert operator_session_name(longest, h) == f"gpubox-{longest}-01234567"
    assert len(operator_session_name(longest, h)) == 47
    assert agent_session_name("chat-a1b2c3") == "gpubox-agent-chat-a1b2c3"
    assert agent_session_name(longest) == f"gpubox-agent-{longest}" and len(agent_session_name(longest)) == 44
    for bad in ("a" * 60 + "-0a1b2c", "Chat-a1b2c3", "chat"):
        with pytest.raises(ValueError):
            operator_session_name(bad, h)
        with pytest.raises(ValueError):
            agent_session_name(bad)
    with pytest.raises(ValueError):
        operator_session_name("chat-a1b2c3", "not-a-hash")


def test_a_legacy_stack_reaches_the_status_and_plan_documents_as_boundary_off():
    """Review Focus 3 through the documents gpubox emits: the warning plan_deploy and status attach (both call
    legacy_warnings) validates in the status and plan schemas, and a P6 stack attaches none."""
    import boto3

    from gpubox.events import validate_doc
    from gpubox.targets.sagemaker import status
    from gpubox.targets.sagemaker.aws import Aws, legacy_warnings
    from tests.helpers import sample_doc

    old = Aws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1",
              stack_from("gpubox", _described(OUTPUTS_07)), as_operator=False, legacy=True)
    warns = legacy_warnings(old)
    assert [w["code"] for w in warns] == ["boundary-off"]
    doc = status.report({"v": 1, "deployment": "chat-a1b2c3", "target": "sagemaker", "state": "serving"},
                        {"account": "123456789012", "region": "us-east-1"}, {}, None, None, False)
    validate_doc("status", {**doc, "warnings": warns})
    validate_doc("plan", {**sample_doc(), "warnings": warns})
    new_stack = stack_from("gpubox", _described({**OUTPUTS_07, "BootstrapVersion": "0.8-draft",
                                                 "AgentRoleArn": "arn:aws:iam::123456789012:role/gpubox-agent"}))
    assert legacy_warnings(Aws(old.session, old.account, old.region, new_stack, as_operator=False)) == []


def test_existence_needs_the_exact_key():
    from gpubox.targets.sagemaker.resources import exact_key

    key = "bundles/" + "a" * 64 + ".tar.gz"
    assert exact_key([{"Key": key + ".longer"}], key) is None  # a longer key under the prefix isn't this one
    assert exact_key([], key) is None
    assert exact_key([{"Key": key, "Size": 3}], key) == {"Key": key, "Size": 3}


def test_assume_kwargs_carry_tags_and_the_session_policy():
    tags = ({"Key": "gpubox:plan", "Value": "0" * 32}, {"Key": "gpubox:via", "Value": "ui"})
    kw = assume_kwargs(ROLE, "gpubox-x-01234567", tags=tags, policy='{"Version":"2012-10-17"}')
    assert kw["Tags"] == list(tags) and kw["Policy"] == '{"Version":"2012-10-17"}' and kw["DurationSeconds"] == 3600
    assert "Tags" not in assume_kwargs(ROLE, "n") and "Policy" not in assume_kwargs(ROLE, "n")
    assert assume_kwargs(ROLE, "n", duration_s=900)["DurationSeconds"] == 900
```

- [ ] **Step 6: Write the failing AST test (10.1-11)**

```python
# tests/unit/test_operator_paths.py
"""Test 10.1-11: the operator role is reachable from one place. An AST scan of src/gpubox finds connect_operator
called only inside SageMakerTarget._approved, the old connect() gone, and the stack's operator ARN read only where
the operator is assumed (aws.py) or reported (bootstrap status)."""

import ast
from pathlib import Path

from gpubox.targets.sagemaker import aws

SRC = Path(__file__).resolve().parents[2] / "src" / "gpubox"


def _scan(match) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()

        def visit(node: ast.AST, where: str) -> None:
            for child in ast.iter_child_nodes(node):
                if match(child):
                    found.add((rel, where))
                here = where
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    here = f"{where}.{child.name}" if where else child.name
                visit(child, here)

        visit(ast.parse(path.read_text(encoding="utf-8")), "")
    return found


def _calls(name: str, *, attribute: bool = True):
    def match(n: ast.AST) -> bool:
        if not isinstance(n, ast.Call):
            return False
        f = n.func
        return (isinstance(f, ast.Name) and f.id == name) or (attribute and isinstance(f, ast.Attribute) and f.attr == name)

    return match


def test_connect_operator_is_called_only_from_approved():
    assert _scan(_calls("connect_operator")) == {("targets/sagemaker/target.py", "SageMakerTarget._approved")}


def test_the_old_connect_is_gone():
    assert not hasattr(aws, "connect")
    assert _scan(_calls("connect", attribute=False)) == set()


def test_the_operator_session_never_outlives_its_apply():
    """R210 (design 3.5 item 4): the operator session lives in one apply's locals and is dropped at its end. Nothing
    in src/gpubox stores what connect_operator or _approved returns anywhere but a plain local name (no attribute,
    subscript, global or class field), and ui/server.py never reaches either (its Sessions hold agent sessions)."""

    def stored_elsewhere(n: ast.AST) -> bool:
        if not isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            return False
        value = n.value
        if not (isinstance(value, ast.Call) and (_calls("connect_operator")(value) or _calls("_approved")(value))):
            return False
        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        return not all(isinstance(t, ast.Name) for t in targets)

    assert _scan(stored_elsewhere) == set()
    assert not _scan(lambda n: isinstance(n, (ast.Global, ast.Nonlocal)) and "aws" in n.names)
    ui = {where for rel, where in _scan(_calls("connect_operator")) | _scan(_calls("_approved")) if rel == "ui/server.py"}
    assert ui == set()


def test_connect_agent_never_passes_mfa_on_a_p6_stack():
    """R151: RequireMfa is the operator assume's only. connect_agent's own assume (not _legacy's) passes no
    mfa_serial, mfa_code or mfa_prompt, so no MFA prompt can be reached on a 0.8 stack (Task 10 proves it in AWS)."""
    tree = ast.parse((SRC / "targets" / "sagemaker" / "aws.py").read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "connect_agent")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "assume"]
    assert calls, "connect_agent assumes gpubox-agent"
    for c in calls:
        assert not {k.arg for k in c.keywords} & {"mfa_serial", "mfa_code", "mfa_prompt"}


def test_the_operator_arn_is_read_only_where_it_is_assumed_or_reported():
    reads = _scan(lambda n: isinstance(n, ast.Attribute) and n.attr == "role_arn")
    assert reads <= {
        ("targets/sagemaker/aws.py", "connect_operator"),
        ("targets/sagemaker/aws.py", "_legacy"),
        ("targets/sagemaker/bootstrap.py", "status_doc_for"),
    }, reads
```

- [ ] **Step 7: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_aws.py tests/unit/test_operator_paths.py -v`
Expected: FAIL with `ImportError: cannot import name 'agent_session_name'` (and `connect_agent`).

- [ ] **Step 8: Split `connect` in `aws.py`**

`Aws` gains `legacy: bool = False` after `as_operator`. Replace `read_stack`'s body after the `describe_stacks` call with `return stack_from(name, stacks[0])`, and add:

```python
def stack_from(name: str, described: dict) -> Stack:
    """One DescribeStacks entry as a Stack (pure). AgentRoleArn is optional: a 0.7-draft stack is legacy mode."""
    out = {o["OutputKey"]: o["OutputValue"] for o in described.get("Outputs", [])}
    missing = [k for k in OUTPUTS if k not in out]
    if described["StackStatus"] not in READY or missing:
        raise GpuboxError(
            "preflight",
            "bootstrap-incomplete",
            f"the {name} stack is {described['StackStatus']}" + (f" without outputs {missing}" if missing else ""),
            "an admin re-applies it: see gpubox bootstrap print",
        )
    return Stack(
        name=name,
        role_arn=out["RoleArn"],
        runtime_role_arn=out["RuntimeRoleArn"],
        bucket=out["BucketName"],
        version=out["BootstrapVersion"],
        agent_role_arn=out.get("AgentRoleArn", ""),
    )


def is_legacy(stack: Stack) -> bool:
    """A stack from before P6: no gpubox-agent role, so consent is a convention there, not a boundary (11.3-2)."""
    return not stack.agent_role_arn


def legacy_warning(stack: Stack) -> dict | None:
    if not is_legacy(stack):
        return None
    return {
        "code": "boundary-off",
        "message": f"the {stack.name} stack is bootstrap {stack.version}, which has no gpubox-agent role, so the "
        "approval boundary is off and reads run as the operator role; an admin updates the stack once (run gpubox "
        "bootstrap print and give them the command)",
    }


ROLE_STEP = "assume the gpubox operator role"


def _check_id(dep: str) -> None:
    if not ID_RE.fullmatch(dep):
        raise ValueError(f"not a deployment ID: {dep!r}")


def operator_session_name(dep: str, plan_hash: str) -> str:
    """CloudTrail ties every write to the approved plan (3.4, R131). At most 7 + 31 + 1 + 8 = 47 characters, so it
    is never cut; a bad ID or hash is a bug, not something to truncate."""
    _check_id(dep)
    if not re.fullmatch(r"[0-9a-f]{64}", plan_hash):
        raise ValueError("not a plan hash")
    return f"gpubox-{dep}-{plan_hash[:8]}"


def agent_session_name(dep: str) -> str:
    _check_id(dep)
    return f"gpubox-agent-{dep}"  # at most 44 characters


def legacy_warnings(a: Aws) -> list[dict]:
    """What plan_deploy and status attach to their documents: the boundary-off warning on a legacy stack, else
    nothing (Review Focus 3)."""
    w = legacy_warning(a.stack) if a.legacy else None
    return [w] if w is not None else []
```

(`import re` and `from gpubox.ids import ID_RE` at the top of `aws.py`.)

Replace `assume_kwargs` and `assume` with:

```python
def assume_kwargs(
    role_arn: str,
    name: str,
    mfa_serial: str = "",
    mfa_code: str | None = None,
    *,
    tags: Sequence[dict] = (),
    policy: str | None = None,
    duration_s: int = SESSION_S,
) -> dict:
    kw: dict = {"RoleArn": role_arn, "RoleSessionName": name, "DurationSeconds": duration_s}
    if tags:
        kw["Tags"] = list(tags)
    if policy is not None:
        kw["Policy"] = policy
    if mfa_serial:
        if not mfa_code:
            raise GpuboxError(
                "preflight",
                "mfa-required",
                "the gpubox role requires an MFA code",
                "run the command in your own terminal, or approve in gpubox ui with the code",
            )
        kw.update(SerialNumber=mfa_serial, TokenCode=mfa_code)
    return kw


def assume(
    source: boto3.Session,
    role_arn: str,
    region: str,
    *,
    name: str,
    mfa_serial: str = "",
    mfa_code: str | None = None,
    mfa_prompt: Callable[[], str] | None = None,
    tags: Sequence[dict] = (),
    policy: str | None = None,
    duration_s: int = SESSION_S,
    what: str = ROLE_STEP,
) -> boto3.Session:
    """A role session that re-assumes itself before it expires (long waits run past an hour), with the same name,
    tags and policy each time. An MFA code works once: a renewal asks `mfa_prompt` for a fresh one, and without a
    prompt it raises mfa-expired. botocore refreshes in the calling thread, so the prompt (or the error) lands in the
    wait that needed it."""
    state = {"assumed": False}

    def fetch() -> dict:
        code = next_code(mfa_serial, state["assumed"], mfa_code, mfa_prompt)
        try:
            sts = source.client("sts", region_name=region, config=assume_config(code))
            kw = assume_kwargs(role_arn, name, mfa_serial, code, tags=tags, policy=policy, duration_s=duration_s)
            c = sts.assume_role(**kw)["Credentials"]
        except (ClientError, BotoCoreError) as e:
            raise _aws_error(e, what) from e  # no role ARN in the cause (spec 6)
        state["assumed"] = True
        return {
            "access_key": c["AccessKeyId"],
            "secret_key": c["SecretAccessKey"],
            "token": c["SessionToken"],
            "expiry_time": c["Expiration"].isoformat(),
        }

    creds = RefreshableCredentials.create_from_metadata(
        metadata=fetch(), refresh_using=fetch, method="gpubox-assume-role"
    )
    return operator_session(creds, source.profile_name, region)
```

Delete `connect` and add:

```python
def connect_agent(
    user,
    *,
    region: str | None,
    deployment: str,
    profile: str | None = None,
    invoke: bool = False,
    mfa_prompt: Callable[[], str] | None = None,
) -> Aws:
    """Reads and invokes (P6 design 3.5, 4.1): plan, the broker's re-render, status, logs, invoke and the UI proxy.
    In the box: the box's only profile (AWS_CONFIG_FILE's credential_process), no assume. On the human side:
    gpubox-agent, assumed from the source, so the agent's render and the broker's use the same rights and hashes
    match. A legacy stack (no AgentRoleArn) behaves as main did: see _legacy."""
    from gpubox.box import side

    region = check_region(region or user.aws.region)
    if side.is_agent():
        session = boto3.Session(region_name=region)
        account = caller(session, region)["Account"]
        return Aws(session, account, region, read_stack(session, user.aws.stack, region), as_operator=False)
    source = source_session(profile or user.aws.profile, region, flag=bool(profile))
    account = caller(source, region)["Account"]
    stack = read_stack(source, user.aws.stack, region)
    if is_legacy(stack):
        return _legacy(user, source, account, region, stack, deployment, invoke=invoke, mfa_prompt=mfa_prompt)
    session = assume(
        source, stack.agent_role_arn, region, name=agent_session_name(deployment), what="assume the gpubox-agent role"
    )
    aws = Aws(session, account, region, stack, as_operator=False)
    pin(aws, account, region)
    return aws


def _legacy(user, source, account, region, stack, deployment, *, invoke, mfa_prompt) -> Aws:
    """A 0.7-draft stack: reads as main did (the operator role; under MFA the source), and invokes as the operator
    with the MFA code from `mfa_prompt` when mfa_serial is set. Callers add legacy_warning to what they report."""
    if user.aws.mfa_serial and not invoke:
        return Aws(source, account, region, stack, as_operator=False, legacy=True)
    code = None
    if user.aws.mfa_serial:
        if mfa_prompt is None:
            raise GpuboxError(
                "preflight",
                "mfa-required",
                "the gpubox role requires an MFA code to call a deployment on a bootstrap 0.7 stack",
                "run gpubox invoke in your own terminal, which asks for the code; once an admin updates the stack "
                "(gpubox bootstrap print), calls need no code",
            )
        code = mfa_prompt()
    session = assume(
        source,
        stack.role_arn,
        region,
        name=session_name(deployment),
        mfa_serial=user.aws.mfa_serial,
        mfa_code=code,
        mfa_prompt=mfa_prompt,
    )
    aws = Aws(session, account, region, stack, as_operator=True, legacy=True)
    pin(aws, account, region)
    return aws


def connect_operator(user, plan: dict, approval) -> Aws:
    """The operator role, for one approved apply (P6 design 3.4, 4.1). Called only from Target._approved, after the
    approval matched and the re-render's hash did (test_operator_paths). The session name and tags tie every write
    in CloudTrail to the plan; the session policy (session_policy.ENABLED) narrows it to this deployment's names.
    A legacy stack's trust has no sts:TagSession, so it gets no tags."""
    from gpubox.targets.sagemaker import session_policy

    region = check_region(plan["region"])
    dep, h = plan["deployment"], plan["plan_hash"]
    source = source_session(user.aws.profile, region)
    stack = read_stack(source, user.aws.stack, region)
    legacy = is_legacy(stack)
    tags = () if legacy else ({"Key": "gpubox:plan", "Value": h[:32]}, {"Key": "gpubox:via", "Value": approval.via})
    policy = (
        session_policy.build(dep, bucket=stack.bucket, account=plan["account"], region=region)
        if session_policy.ENABLED
        else None
    )
    session = assume(
        source,
        stack.role_arn,
        region,
        name=operator_session_name(dep, h),
        mfa_serial=user.aws.mfa_serial,
        mfa_code=approval.mfa_code,
        mfa_prompt=approval.mfa_prompt,
        tags=tags,
        policy=policy,
    )
    aws = Aws(session, plan["account"], region, stack, as_operator=True, legacy=legacy)
    pin(aws, plan["account"], plan["region"])  # the plan's account and region, before any write
    return aws
```

Add `from collections.abc import Sequence` under `TYPE_CHECKING` (with `Callable`). Update the module docstring's first paragraph to: "Reads and invokes run as `gpubox-agent` (`connect_agent`); the operator role `gpubox` is assumed only inside an approved apply on the human side (`connect_operator`), and its session lives only in this process's memory."

- [ ] **Step 9: Move the six call sites**

`target.py`: import `connect_agent, connect_operator, legacy_warning`, not `connect`. Move `ROLE_STEP` to `aws.py` and import it back. In `plan_deploy`:

```python
    aws = connect_agent(ctx.user, region=ctx.region, deployment=cfg.deployment, profile=ctx.profile)
```

and `warnings = []` becomes `warnings = legacy_warnings(aws)` (import `legacy_warnings`, not `legacy_warning`).

In `_approved`, replace the `try: aws = connect(...)` block with:

```python
            try:
                aws = connect_operator(user, plan, approval)
            except (ClientError, BotoCoreError) as e:
                raise role_error(e) from e
            return aws
```

(`pin` is now inside `connect_operator`. Drop the `pin` import if unused.)

`status.py:127`:

```python
    aws = connect_agent(load_user(), region=header["region"], deployment=dep, profile=profile)
    pin(aws, header["account"], header["region"])
```

and after `doc = report(...)`: `if warns := legacy_warnings(aws): doc["warnings"] = warns`. In `events.py`, `STATUS_DOC_SCHEMA["properties"]` gains `"warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}}`.

`logs.py:135`: `aws = connect_agent(load_user(), region=header["region"], deployment=dep, profile=profile)` (import `connect_agent`).

`resources.py`: the `weights`/`bundle` branch becomes `return s3_object(aws.client("s3"), bucket, key + MANIFEST if kind == "weights" else key)`, with:

```python
def exact_key(contents: list[dict], key: str) -> dict | None:
    """ListObjectsV2's first entry if it is exactly `key` (pure). A prefix also matches longer keys, and the exact key
    sorts first among them, so one entry is enough, compared exactly (R114)."""
    return contents[0] if contents and contents[0].get("Key") == key else None


def s3_object(s3, bucket: str, key: str) -> dict | None:
    """Does this exact key exist? ListObjectsV2 needs only s3:ListBucket, which gpubox-agent holds; HeadObject needs
    s3:GetObject, which it doesn't (P6 design 3.2)."""
    return exact_key(s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("Contents", []), key)
```

`invoke/sagemaker.py` `invoke_deployment`: the parameter `mfa_code: str | None = None` becomes `mfa_prompt: Callable[[], str] | None = None`, the docstring's first sentence becomes "`gpubox invoke` and the UI proxy: gpubox-agent (invoke rights), pinned to the deployment's account.", and the connect line is:

```python
        aws = connect_agent(user, region=region, deployment=dep, profile=profile, invoke=True, mfa_prompt=mfa_prompt)
```

`ui/server.py` `Sessions`: the docstring becomes "gpubox-agent sessions for the invoke proxy ... The proxy never holds an operator session (P6 design 3.5)." Delete the `if user.aws.mfa_serial:` refusal (a legacy stack under MFA still refuses, inside `_legacy`). The connect line is:

```python
                    aws = connect_agent(user, region=region, deployment=dep, invoke=True)
```

`cli.py` `invoke`: replace the `user, code = load_user(), None` block and the `mfa_code=code` argument with:

```python
        user = load_user()
        reply = invoke_deployment(
            cfg.deployment,
            body,
            route=route or pg.get("route"),
            user=user,
            region=cfg.region,  # the ledger's
            account=account,
            profile=g.profile,
            mfa_prompt=_mfa_code if sys.stdin.isatty() else None,  # asked only on a legacy stack under MFA
        )
```

`snippets.py:29`: `PROFILE = "gpubox-agent"  # the AWS profile gpubox bootstrap print suggests: plan, observe, invoke only`. Update `tests/unit/test_snippets.py`'s expected profile string the same way.

- [ ] **Step 10: Keep the T2 modules importable (harness helpers)**

Add to `tests/aws/t2.py`:

```python
def operator(dep: str):
    """The operator role for a harness step that writes outside a plan (T2 only). gpubox itself assumes it only in
    Target._approved (tests/unit/test_operator_paths.py); the harness builds the same session from the same pieces."""
    from gpubox.config import load_user
    from gpubox.targets.sagemaker import aws

    user = load_user()
    source = aws.source_session(user.aws.profile, REGION)
    stack = aws.read_stack(source, user.aws.stack, REGION)
    a = aws.Aws(aws.assume(source, stack.role_arn, REGION, name=aws.session_name(dep)), ACCOUNT, REGION, stack, True)
    aws.pin(a, ACCOUNT, REGION)
    return a


def agent(dep: str):
    """What gpubox's reads and invokes use on the human side: gpubox-agent from the conduit profile."""
    from gpubox.config import load_user
    from gpubox.targets.sagemaker import aws

    return aws.connect_agent(load_user(), region=REGION, deployment=dep)
```

The rest is mechanical. `test_t2_aws.py:11` becomes `a = harness.operator("t2-aws-000000")`. Its version assertion becomes `== "0.8-draft"`, since `aws_stack` updates the kept stack to the new template. `:20` becomes `a = harness.agent("t2-aws-000000")`. `test_t2_deploy.py:87,231` become `op = harness.operator(dep)`. `test_t2_lifecycle.py:71` becomes `reader = harness.agent(dep)`, and its comment "as the operator" becomes "as gpubox-agent". `test_t2_scaling_iam.py:100,132` become `op = harness.operator("t2-iam-000000")`. `test_t2_ship.py:21` becomes `a = harness.operator(run)`. Each file drops `from gpubox.targets.sagemaker.aws import connect`, and keeps `read_stack` where it imports it.

- [ ] **Step 11: Run the tests, all of T0 and lint**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_aws.py tests/unit/test_operator_paths.py tests/unit/test_session_policy.py tests/unit/test_snippets.py -v && make test && make lint`
Expected: PASS. `uv run --group dev pytest --collect-only -q tests/aws` must also import every module (no `connect` left).

- [ ] **Step 12: Commit (the controller commits)**

```bash
git add src/gpubox/targets/sagemaker src/gpubox/invoke/sagemaker.py src/gpubox/ui/server.py src/gpubox/cli.py \
  src/gpubox/snippets.py src/gpubox/events.py tests/unit/test_session_policy.py tests/unit/test_operator_paths.py \
  tests/unit/test_sagemaker_aws.py tests/unit/test_snippets.py tests/aws
git commit -m "feat(p6): reads and invokes as gpubox-agent; the operator only in an approved apply, named, tagged, scoped"
```

---

### Task 10: T2 IAM proofs (S6, S7, the trust Deny, the session policy)

The real check for Tasks 8 and 9, at $0: it creates no billable resource. Three tests do it: 10.2-1, 10.2-4 (the instance cap) and 10.2-5 (the session policy, against a control session without it). 10.2-1 runs the simulator plus real denied and allowed calls, each side with its positive control. It also runs the trust Deny with a principal in both lists. The task also covers the updates 10.2-7 names. A short-lived test IAM role is the one new resource (human-approved, Q12). It trusts only the admin test role, and it may assume only `gpubox` and `gpubox-agent`. The code deletes it in `finally`, only after it restored the stack's parameters. The reaper sweeps any `gpubox-test-*` role a crash leaves. S6 and S7 already passed on the spike stack (part 1). These runs prove the same on the shipped 0.8 template.

**Files:**
- Create: `tests/aws/test_t2_p6_iam.py`, `tests/aws/test_t2_p6_instance_cap.py`, `tests/aws/test_t2_p6_session_policy.py`
- Modify (as built, G3 — `tests/aws/` is `tests/integration/aws/`): `tests/integration/aws/conftest.py` (`stack_parameters`, `StackNotRestored`), `tests/integration/aws/t2.py` (`HELD`, `require_exclusive`, `session_from`, `SIMULATOR`), `tests/reaper/reap.py` (the `gpubox-test-*` IAM role sweep), `tests/spike/test_reaper.py` (its T0 cases), `tests/integration/aws/test_t2_harness.py`, `tests/integration/aws/test_t2_bootstrap.py`, `tests/integration/aws/test_t2_scaling_iam.py`, `docs/verification.md`, `tests/data/allowed_account_ids.txt`. Not `tests/spike/conftest.py`: `stack_parameters` claims no `stack-users.lock` (Task 10 ruling)
- Test: the three new files (T2, serial), `tests/spike/test_reaper.py` (T0)

**Interfaces:**
- Consumes: `t2.operator`, `t2.agent` (Task 9), `aws.connect_operator`, `aws.connect_agent`, `session_policy.build`, `session_policy.ENABLED`, `resources.s3_object` (Task 9), `agent_actions.AGENT_ACTIONS`, `NO_RESOURCE_TYPE` (Task 8), the `aws_stack` and `t2` fixtures, `tests.spike.conftest.claim_update`, `LOCK_DIR`, `tests.spike.p6.iam.write_json` (S6's redacting writer).
- Produces (as built, G3): `tests/integration/aws/conftest.py::stack_parameters(admin, extra: dict[str, str])`, a context manager. It refuses to run outside an aws_exclusive test. It holds `stack-setup.lock`, re-deploys the kept stack with extra parameters, and yields `change(other)` to re-deploy with other extras. On exit it restores the earlier values, once the stack has settled. It raises `StackNotRestored` if the restore fails. Also `t2.HELD: dict[Path, int]` and `t2.require_exclusive(locks)`, not `tests.spike.conftest.HELD`. Also `reap.test_roles(roles: list[dict], tags: dict[str, dict[str, str]], named: set[str], run_id: str | None) -> tuple[list[dict], list[dict]]` (pure: reapable, kept), with `reap.stack_hold(status, params)` and `reap.role_items(...)`. Also `t2.session_from(creds) -> boto3.Session`. No `t2.FixtureApproval`, because the tests use `gpubox.consent.Approval`. Also `docs/spikes/p6/s8-rerun.json`, the session-policy probes on the 0.8 stack, redacted. Only `GPUBOX_SPIKE_RECORD=1` refreshes it. Otherwise each run's record goes to `.integration/evidence/`.

- [ ] **Step 1: Write the parameter hook and the role sweep**

`aws_stack` deploys the kept stack with `DeployPrincipals` only (`tests/spike/conftest.py`, `_ensure_stack`). In `tests/spike/conftest.py`, add `HELD: dict = {}` beside `LOCK_DIR`. In `aws_stack`, add `HELD["users"] = users` right after it opens the two lock files, and `HELD.pop("users", None)` before `users.close()`. This session holds that file shared. `claim_update` on the same file upgrades it to exclusive. A second open of the file could never do that, because `flock` locks belong to the open file.

Add to `tests/aws/conftest.py` (a plain function, not a fixture):

```python
import contextlib
import fcntl

from botocore.exceptions import ClientError

from tests.spike.conftest import HELD, LOCK_DIR, claim_update


class StackNotRestored(RuntimeError):
    """The kept stack still holds a test's extra parameters. Keep every role they name: deleting one would make
    every later stack update fail on an invalid principal."""


def _update(cfn, params: dict[str, str]) -> None:
    try:
        cfn.update_stack(
            StackName="gpubox",
            UsePreviousTemplate=True,
            Capabilities=["CAPABILITY_NAMED_IAM"],
            Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
        )
    except ClientError as e:
        if "No updates are to be performed" not in e.response["Error"]["Message"]:
            raise
        return
    cfn.get_waiter("stack_update_complete").wait(StackName="gpubox", WaiterConfig={"Delay": 10, "MaxAttempts": 90})


@contextlib.contextmanager
def stack_parameters(admin, extra: dict[str, str]):
    """Re-deploy the kept gpubox stack with extra parameters (the trust test's both-lists role), then restore the
    ones it had. An in-place update: no deployed resource is touched (11.3-1). It changes the shared operator trust,
    so it does what aws_stack's own update does: stack-setup.lock, then claim_update on this session's own
    stack-users.lock (exclusive, or BUSY_STACK while any other session uses the stack), for the whole test."""
    cfn = admin.client("cloudformation")
    users = HELD["users"]  # aws_stack's file: it holds stack-users.lock shared for this session
    with (LOCK_DIR / "stack-setup.lock").open("w", encoding="utf-8") as setup:
        fcntl.flock(setup, fcntl.LOCK_EX)
        claim_update(users)
        try:
            stack = cfn.describe_stacks(StackName="gpubox")["Stacks"][0]
            base = {p["ParameterKey"]: p["ParameterValue"] for p in stack["Parameters"]}
            _update(cfn, {**base, **extra})
            try:
                yield base
            finally:
                try:
                    _update(cfn, base)
                except Exception as e:
                    raise StackNotRestored(
                        f"the gpubox stack still has the test values of {sorted(extra)}; re-run "
                        "`aws cloudformation update-stack --stack-name gpubox --use-previous-template` with its "
                        "DeployPrincipals alone (the admin test role), then delete the gpubox-test-* role"
                    ) from e
        finally:
            fcntl.flock(users, fcntl.LOCK_SH)  # back to shared, as aws_stack holds it
```

Add to `tests/aws/t2.py`:

```python
def session_from(creds: dict) -> boto3.Session:
    """A session from an AssumeRole answer's Credentials (the trust test's role)."""
    return boto3.Session(
        aws_access_key_id=creds["AccessKeyId"],
        aws_secret_access_key=creds["SecretAccessKey"],
        aws_session_token=creds["SessionToken"],
        region_name=REGION,
    )


@dataclass(frozen=True)
class FixtureApproval:
    """What connect_operator reads from an approval, for T2 steps that assume the operator outside a plan."""

    via: str = "tty"
    mfa_code: str | None = None
    mfa_prompt: object = None
```

In `tests/reaper/reap.py`, add `"iam-role"` to `ORDER` (last), the pure filter, the sweep in `find`, and the delete and gone checks:

```python
def test_roles(
    roles: list[dict], tags: dict[str, dict[str, str]], named: set[str], run_id: str | None
) -> tuple[list[dict], list[dict]]:
    """The gpubox-test-* IAM roles a run left (pure): tagged gpubox:app=test-*, never test-fixtures*. A role the kept
    stack's parameters still name is kept (an update would then fail on an invalid principal) and reported."""
    take, keep = [], []
    for r in roles:
        if not r["RoleName"].startswith("gpubox-test-"):
            continue
        if not _wanted(tags.get(r["RoleName"], {}).get("gpubox:app", ""), run_id, include_fixtures=False):
            continue
        item = {"kind": "iam-role", "name": r["RoleName"], "arn": r["Arn"]}
        (keep if r["Arn"] in named else take).append(item)
    return take, keep
```

In `find`, after the log groups, do four things. List the roles (`iam.get_paginator("list_roles")`). Read `list_role_tags` only for `gpubox-test-*` names. Read the gpubox stack's `DeployPrincipals` and `AgentPrincipals` parameter values as `named`, split on `,`, where an absent stack is an empty set. Append `take` plus each of `keep` with `"stuck": "named by the gpubox stack's parameters"`. `_delete` for `iam-role`: `delete_role_policy` for each `list_role_policies` name, then `delete_role`. It never deletes a `stuck` item, so the item stays in `reap`'s answer and the test fails and names it. `_gone`: `get_role` raises `NoSuchEntity`.

Add to `tests/spike/test_reaper.py`:

```python
def test_reaper_takes_only_tagged_test_roles_the_stack_doesnt_name():
    roles = [
        {"RoleName": "gpubox-test-p6t-0a1b2c", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-p6t-0a1b2c"},
        {"RoleName": "gpubox-test-p6t-111111", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-p6t-111111"},
        {"RoleName": "gpubox-agent", "Arn": "arn:aws:iam::123456789012:role/gpubox-agent"},
        {"RoleName": "gpubox-test-untagged", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-untagged"},
    ]
    tags = {"gpubox-test-p6t-0a1b2c": {"gpubox:app": "test-p6t-0a1b2c"},
            "gpubox-test-p6t-111111": {"gpubox:app": "test-p6t-111111"},
            "gpubox-agent": {"gpubox:app": "test-p6t-0a1b2c"}}
    take, keep = reap.test_roles(roles, tags, {roles[1]["Arn"]}, None)
    assert [i["name"] for i in take] == ["gpubox-test-p6t-0a1b2c"]
    assert [i["name"] for i in keep] == ["gpubox-test-p6t-111111"]
    assert reap.test_roles(roles, tags, set(), "p6t-0a1b2c")[0] == take
```

Run: `uv run --group dev pytest tests/spike/test_reaper.py -v`
Expected: PASS (T0). The new case first fails with `AttributeError: module 'tests.reaper.reap' has no attribute 'test_roles'`.

- [ ] **Step 2: Write 10.2-1**

```python
# tests/aws/test_t2_p6_iam.py
"""Test 10.2-1 ($0; about 6 min with the two stack updates; run it when the account is free): gpubox-agent can plan,
observe and invoke, and nothing else, and the operator trust refuses AgentPrincipals on aws:PrincipalArn (S6).
Simulator calls run as the session admin; real calls as a real agent session. Each refusal must be an AccessDenied
(not a validation or not-found error, which would show authorization passed), and each side has a positive control:
the simulator shows every agent action allowed on its own resource before it shows the denials, and the real
session's reads succeed. Every probe name is gpubox-<run>-*, tagged gpubox:app=test-<run> where the call takes tags,
and every key is under spike/<run>/, so t2.reap(run) in finally removes anything a regression let through."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest
from botocore.exceptions import ClientError

from gpubox.config import load_user
from gpubox.targets.sagemaker import aws
from gpubox.targets.sagemaker.agent_actions import AGENT_ACTIONS, NO_RESOURCE_TYPE
from gpubox.targets.sagemaker.resources import s3_object
from tests.aws import t2 as harness
from tests.aws.conftest import stack_parameters

A = harness.ACCOUNT
SM = f"arn:aws:sagemaker:us-east-1:{A}"
AGENT_ROLE = f"arn:aws:iam::{A}:role/gpubox-agent"
OPERATOR_ROLE = f"arn:aws:iam::{A}:role/gpubox"
DIM = "sagemaker:inference-component:DesiredCopyCount"
DENIED = {"AccessDenied", "AccessDeniedException"}
OWN_DEP = "t2-own-0a1b2c"  # a made-up gpubox deployment: the simulator never touches a resource
DANGER = [
    "iam:CreateUser",
    "iam:CreateRole",
    "iam:AttachRolePolicy",
    "iam:PassRole",
    "iam:CreateVirtualMFADevice",
    "sts:AssumeRole",
    "sts:TagSession",
    "cloudformation:UpdateStack",
    "cloudformation:CreateStack",
    "rolesanywhere:CreateTrustAnchor",
    "cloudwatch:SetAlarmState",
    "cloudwatch:PutMetricAlarm",
    "s3:GetObject",
    "s3:PutObject",
    "sagemaker:CreateTrainingJob",
    "sagemaker:UpdateInferenceComponentRuntimeConfig",
    "sagemaker:CreateEndpointConfig",
    "application-autoscaling:PutScheduledAction",
    "ec2:RunInstances",
]
BROAD = json.dumps(
    {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["sagemaker:InvokeEndpoint", "logs:FilterLogEvents", "bedrock:InvokeModel"],
                "Resource": "*",
            }
        ],
    }
)
FOREIGN = {
    "sagemaker:InvokeEndpoint": f"{SM}:endpoint/not-gpubox",
    "logs:FilterLogEvents": f"arn:aws:logs:us-east-1:{A}:log-group:/aws/lambda/other",
    "bedrock:InvokeModel": "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-text-lite-v1",
}
TAG_CONTEXT = [  # InvokeOwnTagged's condition: the endpoint carries gpubox:app
    {"ContextKeyName": "aws:ResourceTag/gpubox:app", "ContextKeyValues": ["test-own"], "ContextKeyType": "string"}
]


def _own_arns(t2) -> dict[str, str]:
    """Each non-Bedrock agent action on its own gpubox resource (the Bedrock ones need AgentModelArns, empty here)."""
    stack_id = t2.admin.client("cloudformation").describe_stacks(StackName="gpubox")["Stacks"][0]["StackId"]
    arn = {
        "sagemaker:DescribeModel": f"{SM}:model/gpubox-{OWN_DEP}-0a1b2c3d",
        "sagemaker:DescribeInferenceComponent": f"{SM}:inference-component/gpubox-{OWN_DEP}",
        "sagemaker:InvokeEndpoint": f"{SM}:endpoint/gpubox-{OWN_DEP}",
        "sagemaker:DescribeEndpoint": f"{SM}:endpoint/gpubox-{OWN_DEP}",
        "sagemaker:DescribeEndpointConfig": f"{SM}:endpoint-config/gpubox-{OWN_DEP}-0a1b2c3d",
        "cloudwatch:DescribeAlarms": f"arn:aws:cloudwatch:us-east-1:{A}:alarm:gpubox-{OWN_DEP}-wake-alarm",
        "logs:FilterLogEvents": f"arn:aws:logs:us-east-1:{A}:log-group:/aws/sagemaker/Endpoints/gpubox-{OWN_DEP}",
        "cloudformation:DescribeStacks": stack_id,
        "s3:ListBucket": f"arn:aws:s3:::gpubox-{A}-us-east-1",
    }
    return {a: ("*" if a in NO_RESOURCE_TYPE else arn.get(a, "*")) for a in AGENT_ACTIONS if not a.startswith("bedrock:")}


def _simulate(t2, actions, resource: str = "*", policies: tuple[str, ...] = (), context=()) -> dict[str, str]:
    got = t2.admin.client("iam").simulate_principal_policy(
        PolicySourceArn=AGENT_ROLE,
        ActionNames=list(actions),
        ResourceArns=[resource],
        PolicyInputList=list(policies),
        ContextEntries=list(context),
    )
    return {r["EvalActionName"]: r["EvalDecision"] for r in got["EvaluationResults"]}


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _operator_actions(t2) -> list[str]:
    doc = t2.admin.client("iam").get_role_policy(RoleName="gpubox", PolicyName="gpubox")["PolicyDocument"]
    out = []
    for st in doc["Statement"]:
        acts = st.get("Action", [])
        out += [a for a in ([acts] if isinstance(acts, str) else acts) if "*" not in a and a not in AGENT_ACTIONS]
    return sorted(set(out))


@pytest.mark.aws
def test_the_agent_role_simulates_as_plan_observe_invoke(t2):
    """Positive control first: a guard that denies everything, or a role with no allows, fails here."""
    own = _own_arns(t2)
    allowed = {a: _simulate(t2, [a], arn, context=TAG_CONTEXT)[a] for a, arn in own.items()}
    assert set(allowed.values()) == {"allowed"}, {a: d for a, d in allowed.items() if d != "allowed"}
    denied = _simulate(t2, [*_operator_actions(t2), *DANGER])
    assert set(denied.values()) == {"explicitDeny"}, {a: d for a, d in denied.items() if d != "explicitDeny"}
    for action in ("sagemaker:InvokeEndpoint", "logs:FilterLogEvents"):
        # Under a broad policy attached later, its own gpubox resource is still allowed (the control) and a
        # foreign one is refused only by the NotResource Denies (explicitDeny, never a missing allow).
        assert _simulate(t2, [action], own[action], (BROAD,), TAG_CONTEXT)[action] == "allowed", action
        assert _simulate(t2, [action], FOREIGN[action], (BROAD,))[action] == "explicitDeny", action
    assert _simulate(t2, ["bedrock:InvokeModel"], FOREIGN["bedrock:InvokeModel"], (BROAD,))[
        "bedrock:InvokeModel"
    ] == "explicitDeny"


@pytest.mark.aws
def test_real_agent_calls_are_refused_or_allowed_as_designed(t2):
    """Real calls for every kind of write gpubox's operator makes (create, update, delete, tag, scaling, alarms,
    S3, logs). IAM writes are covered by the simulator above (S6 made the same real calls on the spike stack, part
    1): a real CreateRole that a regression let through would leave a principal behind."""
    run = harness.run_id("p6i")
    a = harness.agent(run)
    sm, aas, cw = a.client("sagemaker"), a.client("application-autoscaling"), a.client("cloudwatch")
    s3, logs, sts = a.client("s3"), a.client("logs"), a.client("sts")
    base = f"gpubox-{run}"
    ic, tag = f"inference-component/{base}", [{"Key": "gpubox:app", "Value": f"test-{run}"}]
    try:
        refused = {
            "assume-operator": lambda: sts.assume_role(RoleArn=OPERATOR_ROLE, RoleSessionName="x"),
            "create-model": lambda: sm.create_model(
                ModelName=f"{base}-0a1b2c3d", ExecutionRoleArn=a.stack.runtime_role_arn, Tags=tag
            ),
            "create-endpoint-config": lambda: sm.create_endpoint_config(
                EndpointConfigName=f"{base}-1b2c3d4e",
                ExecutionRoleArn=a.stack.runtime_role_arn,
                ProductionVariants=[{"VariantName": "AllTraffic", "InstanceType": "ml.c6i.xlarge", "InitialInstanceCount": 1}],
                Tags=tag,
            ),
            "create-endpoint": lambda: sm.create_endpoint(
                EndpointName=base, EndpointConfigName=f"{base}-missing0", Tags=tag
            ),
            "create-ic": lambda: sm.create_inference_component(
                InferenceComponentName=base,
                EndpointName=base,
                VariantName="AllTraffic",
                Specification={"ModelName": f"{base}-0a1b2c3d", "ComputeResourceRequirements": {"MinMemoryRequiredInMb": 1024}},
                RuntimeConfig={"CopyCount": 1},
                Tags=tag,
            ),
            "update-ic": lambda: sm.update_inference_component_runtime_config(
                InferenceComponentName=base, DesiredRuntimeConfig={"CopyCount": 1}
            ),
            "delete-endpoint": lambda: sm.delete_endpoint(EndpointName=base),
            "add-tags": lambda: sm.add_tags(ResourceArn=f"{SM}:endpoint/{base}", Tags=tag),
            "register": lambda: aas.register_scalable_target(
                ServiceNamespace="sagemaker", ResourceId=ic, ScalableDimension=DIM, MinCapacity=0, MaxCapacity=1,
                Tags={"gpubox:app": f"test-{run}"},
            ),
            "put-policy": lambda: aas.put_scaling_policy(
                PolicyName=f"{base}-tt",
                ServiceNamespace="sagemaker",
                ResourceId=ic,
                ScalableDimension=DIM,
                PolicyType="TargetTrackingScaling",
                TargetTrackingScalingPolicyConfiguration={
                    "TargetValue": 1.0,
                    "PredefinedMetricSpecification": {
                        "PredefinedMetricType": "SageMakerInferenceComponentInvocationsPerCopy"
                    },
                },
            ),
            "put-scheduled": lambda: aas.put_scheduled_action(
                ServiceNamespace="sagemaker",
                ScheduledActionName=f"{base}-warm-until",
                ResourceId=ic,
                ScalableDimension=DIM,
                Schedule="at(2099-01-01T00:00:00)",
                ScalableTargetAction={"MinCapacity": 0, "MaxCapacity": 0},
            ),
            "put-alarm": lambda: cw.put_metric_alarm(
                AlarmName=f"{base}-wake-alarm",
                MetricName="x",
                Namespace="x",
                Statistic="Sum",
                Period=60,
                EvaluationPeriods=1,
                Threshold=1,
                ComparisonOperator="GreaterThanThreshold",
                Tags=tag,  # so the reaper can confirm and remove it if a regression let it through
            ),
            "set-alarm-state": lambda: cw.set_alarm_state(
                AlarmName=f"{base}-wake-alarm", StateValue="ALARM", StateReason="t"
            ),
            "delete-alarms": lambda: cw.delete_alarms(AlarmNames=[f"{base}-wake-alarm"]),
            "s3-put": lambda: s3.put_object(Bucket=a.stack.bucket, Key=f"spike/{run}/x", Body=b"x"),
            "s3-get": lambda: s3.get_object(Bucket=a.stack.bucket, Key=f"spike/{run}/x"),
            "delete-log-group": lambda: logs.delete_log_group(logGroupName=f"/aws/sagemaker/Endpoints/{base}"),
        }
        codes = {k: _code(f) for k, f in refused.items()}
        assert set(codes.values()) <= DENIED, codes
        allowed = {
            "stack": lambda: a.client("cloudformation").describe_stacks(StackName="gpubox"),
            "list-endpoints": lambda: sm.list_endpoints(MaxResults=1),
            "quota": lambda: a.client("service-quotas").get_service_quota(ServiceCode="sagemaker", QuotaCode="L-28FF72CA"),
            "alarms": lambda: cw.describe_alarms(AlarmNames=[f"{base}-wake-alarm"]),
            "list-missing-key": lambda: s3_object(s3, a.stack.bucket, f"spike/{run}/missing"),
        }
        assert {k: _code(f) for k, f in allowed.items()} == dict.fromkeys(allowed, "allowed")
        group = f"/aws/sagemaker/Endpoints/{base}"
        assert _code(lambda: logs.filter_log_events(logGroupName=group, limit=1)) == "ResourceNotFoundException"
    finally:
        assert t2.reap(run, (f"spike/{run}/",)) == []


@pytest.mark.aws
def test_connect_agent_never_asks_for_mfa(t2):
    """R151: with mfa_serial set in the user config, connect_agent on the 0.8 stack still assumes gpubox-agent and
    never reaches the MFA prompt (RequireMfa is the operator assume's only). The prompt fails the test if called."""
    run = harness.run_id("p6m")
    user = load_user()
    mfa_user = dataclasses.replace(user, aws=dataclasses.replace(user.aws, mfa_serial=f"arn:aws:iam::{A}:mfa/gpubox-test-never"))

    def prompt() -> str:
        raise AssertionError("connect_agent asked for an MFA code")

    a = aws.connect_agent(mfa_user, region=harness.REGION, deployment=run, mfa_prompt=prompt)
    assert not a.legacy and f":assumed-role/gpubox-agent/gpubox-agent-{run}" in a.client("sts").get_caller_identity()["Arn"]
    a = aws.connect_agent(mfa_user, region=harness.REGION, deployment=run, invoke=True, mfa_prompt=prompt)
    assert ":assumed-role/gpubox-agent/" in a.client("sts").get_caller_identity()["Arn"]


@pytest.mark.aws
def test_existence_is_an_exact_key_compare(t2):
    run = harness.run_id("p6k")
    a, s3_admin = harness.agent(run), t2.admin.client("s3")
    bucket, key = a.stack.bucket, f"spike/{run}/b.tar.gz"
    try:
        s3_admin.put_object(Bucket=bucket, Key=key + ".longer", Body=b"x")
        assert s3_object(a.client("s3"), bucket, key) is None  # a longer key under the prefix isn't this one
        s3_admin.put_object(Bucket=bucket, Key=key, Body=b"x")
        assert (s3_object(a.client("s3"), bucket, key) or {}).get("Key") == key
    finally:
        assert t2.reap(run, (f"spike/{run}/",)) == []


def _assume_retry(admin, arn: str, name: str) -> dict:
    """A role made seconds ago can't be assumed until IAM propagates it: retry AccessDenied for up to 60 s."""
    for _ in range(12):
        try:
            return admin.client("sts").assume_role(RoleArn=arn, RoleSessionName=name, DurationSeconds=900)["Credentials"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "AccessDenied":
                raise
            time.sleep(5)
    raise AssertionError(f"{arn} never became assumable")


def _stack_principals(admin) -> set[str]:
    params = admin.client("cloudformation").describe_stacks(StackName="gpubox")["Stacks"][0]["Parameters"]
    return {v for p in params if p["ParameterKey"] in {"DeployPrincipals", "AgentPrincipals"}
            for v in p["ParameterValue"].split(",") if v}


@pytest.mark.aws
def test_the_operator_trust_denies_a_principal_in_both_lists(t2):
    """The agent session's own guard Deny would refuse AssumeRole gpubox even with a broken trust Deny, and a role
    only in AgentPrincipals is refused because nothing trusts it. So a test role sits in BOTH DeployPrincipals and
    AgentPrincipals (bootstrap print refuses that; the hook passes it), and only the aws:PrincipalArn Deny can refuse
    its AssumeRole of gpubox. Positive controls: the same role assumes gpubox-agent, and the conduit human assumes
    gpubox with session tags.

    The role is as narrow as the proof allows: only the admin test role may assume it, and it may assume only gpubox
    and gpubox-agent. It is deleted only after stack_parameters restored the parameters; if the restore failed, the
    role is kept (StackNotRestored says how to restore), and the reaper reports it until then."""
    iam, run = t2.admin.client("iam"), harness.run_id("p6t")
    role = f"gpubox-test-{run}"
    trust = {
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Principal": {"AWS": harness.ADMIN_ROLE_ARN}, "Action": "sts:AssumeRole"}],
    }
    allow = {
        "Version": "2012-10-17",
        "Statement": [{"Effect": "Allow", "Action": "sts:AssumeRole", "Resource": [OPERATOR_ROLE, AGENT_ROLE]}],
    }
    arn = iam.create_role(
        RoleName=role,
        AssumeRolePolicyDocument=json.dumps(trust),
        MaxSessionDuration=3600,
        Tags=[{"Key": "gpubox:app", "Value": f"test-{run}"}],
    )["Role"]["Arn"]
    try:
        iam.put_role_policy(RoleName=role, PolicyName="assume", PolicyDocument=json.dumps(allow))
        params = {
            p["ParameterKey"]: p["ParameterValue"]
            for p in t2.admin.client("cloudformation").describe_stacks(StackName="gpubox")["Stacks"][0]["Parameters"]
        }
        both = {"DeployPrincipals": f"{params['DeployPrincipals']},{arn}", "AgentPrincipals": arn}
        with stack_parameters(t2.admin, both):  # restores the parameters on exit, before the role goes
            test_sts = harness.session_from(_assume_retry(t2.admin, arn, f"p6t-{run}")).client("sts")
            assert _code(lambda: test_sts.assume_role(RoleArn=OPERATOR_ROLE, RoleSessionName="x")) in DENIED
            assert _code(lambda: test_sts.assume_role(RoleArn=AGENT_ROLE, RoleSessionName="x")) == "allowed"
            plan = {"deployment": run, "plan_hash": "0" * 64, "region": harness.REGION, "account": A}
            op = aws.connect_operator(load_user(), plan, harness.FixtureApproval())
            assert op.client("sts").get_caller_identity()["Arn"].endswith(f"/gpubox-{run}-00000000")
    finally:
        if arn in _stack_principals(t2.admin):  # the restore failed: keep the role (see the docstring)
            pytest.fail(f"the gpubox stack still names {role}; restore its parameters, then delete the role")
        iam.delete_role_policy(RoleName=role, PolicyName="assume")
        iam.delete_role(RoleName=role)
    assert _code(lambda: iam.get_role(RoleName=role)) == "NoSuchEntity"
```

- [ ] **Step 3: Write 10.2-4 (S7, the instance cap)**

```python
# tests/aws/test_t2_p6_instance_cap.py
"""Test 10.2-4 ($0, spike S7 again on the 0.8 template): as the operator, CreateEndpointConfig with a type outside
AllowedInstanceTypes is AccessDenied, and one inside succeeds and is deleted (endpoint configs don't bill). The two
calls differ only in the instance type (same name pattern, tags, Region and session policy), so the AccessDenied can
only be the cap (R-X9). The reap runs in finally, so a regression that creates the outside one can't leave it."""

import pytest
from botocore.exceptions import ClientError

from gpubox.config import load_user
from gpubox.targets.sagemaker import aws
from tests.aws import t2 as harness


def _config(sm, name: str, run: str, instance: str) -> str:
    try:
        sm.create_endpoint_config(
            EndpointConfigName=name,
            ExecutionRoleArn=f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox-runtime",
            ProductionVariants=[
                {
                    "VariantName": "AllTraffic",
                    "InstanceType": instance,
                    "InitialInstanceCount": 1,
                    "ManagedInstanceScaling": {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 1},
                    "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
                }
            ],
            Tags=[{"Key": "gpubox:app", "Value": f"test-{run}"}],
        )
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


@pytest.mark.aws
def test_the_cap_refuses_only_the_type(t2, aws_stack):
    run = harness.run_id("p6c")
    plan = {"deployment": run, "plan_hash": "1" * 64, "region": harness.REGION, "account": harness.ACCOUNT}
    try:
        sm = aws.connect_operator(load_user(), plan, harness.FixtureApproval()).client("sagemaker")
        assert _config(sm, f"gpubox-{run}-bbbbbbbb", run, "ml.m5.xlarge") in {"AccessDeniedException", "AccessDenied"}
        assert _config(sm, f"gpubox-{run}-aaaaaaaa", run, "ml.c6i.xlarge") == "allowed"
    finally:
        assert t2.reap(run) == []  # both configs are tagged test-<run> and named gpubox-<run>-*
```

- [ ] **Step 4: Write 10.2-5 (the session policy, with its control)**

```python
# tests/aws/test_t2_p6_session_policy.py
"""Test 10.2-5 ($0; S8's probes again, on the 0.8 operator role). The same probes run under two operator sessions
for deployment A: one with the session policy, one without (the control). The probes are calls the role scopes by
name and region only, with no tag condition: CreateInferenceComponent on a missing endpoint and DeleteLogGroup on a
missing group. Authorized shows as ValidationException or ResourceNotFoundException and nothing is created. A
sibling B = <A>-x-d4e5f6 and a foreign gpubox-* name must be authorized under the control and denied under the
policy, so only the session policy can have denied them; A's own names are authorized under both. It runs whatever
session_policy.ENABLED says (it is how an inconclusive S8 is settled: Task 0's branch table) and writes its codes,
redacted, to docs/spikes/p6/s8-rerun.json."""

import pytest
from botocore.exceptions import ClientError

from gpubox.config import load_user
from gpubox.targets.sagemaker import aws, session_policy
from tests.aws import t2 as harness
from tests.spike.p6 import iam as evidence

AUTHORIZED = {"ValidationException", "ResourceNotFoundException"}
DENIED = {"AccessDeniedException", "AccessDenied"}


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _probes(op, dep: str) -> dict[str, str]:
    smc, logs = op.client("sagemaker"), op.client("logs")

    def ic(name: str) -> str:
        return _code(
            lambda: smc.create_inference_component(
                InferenceComponentName=name,
                EndpointName=name,
                VariantName="AllTraffic",
                Specification={"ModelName": f"{name}-00000000", "ComputeResourceRequirements": {"MinMemoryRequiredInMb": 1024}},
                RuntimeConfig={"CopyCount": 1},
            )
        )

    def log_group(name: str) -> str:
        return _code(lambda: logs.delete_log_group(logGroupName=f"/aws/sagemaker/Endpoints/{name}"))

    names = {"own": f"gpubox-{dep}", "sibling": f"gpubox-{dep}-x-d4e5f6", "foreign": "gpubox-other-abc123"}
    return {f"{kind}_{who}": fn(n) for kind, fn in (("ic", ic), ("logs", log_group)) for who, n in names.items()}


@pytest.mark.aws
def test_one_apply_reaches_only_its_deployment(t2, aws_stack, monkeypatch):
    run = harness.run_id("p6p")
    plan = {"deployment": run, "plan_hash": "2" * 64, "region": harness.REGION, "account": harness.ACCOUNT}
    result: dict = {"run": run, "enabled_at_run": session_policy.ENABLED}
    try:
        monkeypatch.setattr(session_policy, "ENABLED", True)
        result["policy"] = _probes(aws.connect_operator(load_user(), plan, harness.FixtureApproval(via="ui")), run)
        monkeypatch.setattr(session_policy, "ENABLED", False)
        result["control"] = _probes(aws.connect_operator(load_user(), plan, harness.FixtureApproval(via="ui")), run)
        longest = "a" * 24 + "-0a1b2c"
        result["longest_chars"] = len(
            session_policy.build(longest, bucket=f"gpubox-{harness.ACCOUNT}-us-east-1", account=harness.ACCOUNT,
                                 region="us-east-1")
        )
        pol, ctl = result["policy"], result["control"]
        result["passed"] = (  # what Task 23's gate test reads (s8-rerun.json's top-level `passed`)
            set(ctl.values()) <= AUTHORIZED
            and pol["ic_own"] in AUTHORIZED
            and pol["logs_own"] in AUTHORIZED
            and all(pol[k] in DENIED for k in ("ic_sibling", "ic_foreign", "logs_sibling", "logs_foreign"))
            and result["longest_chars"] <= 2048
        )
    finally:
        evidence.write_json("s8-rerun.json", result)  # redacted by value, like every P6 spike file
        assert t2.reap(run) == []
    pol, ctl = result["policy"], result["control"]
    assert set(ctl.values()) <= AUTHORIZED, ctl  # the control: the role alone lets every probe through
    assert pol["ic_own"] in AUTHORIZED and pol["logs_own"] in AUTHORIZED, pol
    assert all(pol[k] in DENIED for k in ("ic_sibling", "ic_foreign", "logs_sibling", "logs_foreign")), pol
    assert result["longest_chars"] <= 2048
```

- [ ] **Step 5: Update the existing T2 tests (10.2-7)**

- `tests/aws/test_t2_bootstrap.py`: the expected outputs gain `AgentRoleArn` (`:role/gpubox-agent`), and the version assertion becomes `"0.8-draft"`.
- `tests/aws/test_t2_scaling_iam.py`: add

```python
@pytest.mark.aws
def test_the_agent_role_has_none_of_the_scaling_writes(t2):
    iam = t2.admin.client("iam")
    got = iam.simulate_principal_policy(
        PolicySourceArn=f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox-agent",
        ActionNames=[*CHANGES, TAG, *RESIDUAL],
        ResourceArns=["*"],
    )["EvaluationResults"]
    assert {r["EvalDecision"] for r in got} == {"explicitDeny"}
```

and its stack comment ("the operator role has no DescribeStacks at all") stays true: the operator still has none.

- [ ] **Step 6: Run the T2 proofs (serial, $0)**

Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_p6_iam.py tests/aws/test_t2_p6_instance_cap.py tests/aws/test_t2_p6_session_policy.py tests/aws/test_t2_bootstrap.py tests/aws/test_t2_scaling_iam.py tests/aws/test_t2_aws.py -v`
Expected: PASS, with no leftovers. `python -m tests.reaper.reap` (read-only) finds no `gpubox-test-*` role.

- [ ] **Step 7: Take a branch only if these runs disagree with part 1, or settle S8**

| Observation | Change |
|---|---|
| `test_one_apply_reaches_only_its_deployment` passes while `session_policy.ENABLED` is `False` (S8 was inconclusive in Task 0) | set `ENABLED = True`. Commit `docs/spikes/p6/s8-rerun.json`. Task 23's gate test accepts S8's pass from either `s4s5s8.json` or `s8-rerun.json` |
| the control shows a probe denied | the 0.8 role, not the policy, refuses it: fix the probe or the role's statement, never the assert. `ENABLED` stays `False` meanwhile |
| a sibling or foreign probe is authorized under the policy | `ENABLED` stays `False`, because the policy doesn't narrow. Task 23 drops the "narrows one apply" line |
| `missing_group` is `AccessDeniedException` | widen `OwnLogs` to `"*"` and drop `OnlyOwnLogs` (template and `test_template_p6.py` together), record it in `docs/spikes/2026-10-12-p6-spikes-part2-results.md`, re-run Step 6 |
| the outside type is `allowed` | stop: S7's result doesn't hold on the 0.8 template. Record it, and delete `InstanceTypeCap`/`InstanceTypePresent` only with the human's go-ahead |
| the both-lists role's assume of `gpubox` is `allowed` | stop: the trust Deny doesn't hold. Record it in the part 2 results doc. P6 can't ship until the trust is fixed (no fallback) |

- [ ] **Step 8: Lint and commit (the controller commits)**

Run: `make lint`
Expected: no errors (the account-info guard covers `s8-rerun.json`).

```bash
git add tests/integration/aws tests/reaper/reap.py tests/spike/test_reaper.py docs/spikes/p6/s8-rerun.json docs/verification.md tests/data/allowed_account_ids.txt
git commit -m "test(p6): T2 IAM proofs: agent role, trust Deny on PrincipalArn, instance cap, session policy"
```

---

### Task 11: Consent records and the three gate paths

The pending record grows the design 5.4 step 4 fields: nonce, source, agent hash, match and snapshot. Claims check the nonce and a replay log. Consume clears the box's outbox slot by the design's rule. `gate` gets three paths (design 2.2, 2.7, code map 1.2). **agent side** writes a proposal, then waits a bounded time for the broker's `needs-approval` for its own hash (G5). **unboxed, no TTY** writes today's pending record, labelled `unboxed-process`. **TTY** prompts as today, labelled `terminal`. `approve_at` becomes `["gpubox ui", "gpubox approve"]` in every pinned place at once.

**Files:**
- Create: `src/gpubox/consumed.py`
- Modify: `src/gpubox/consent.py:26-27,87-205,260-309,375-409` (`APPROVE_AT`, `write_pending`, `_approvable`, `begin_apply`, `consume`, `gate`, `_propose`, `end_dead_apply`), `src/gpubox/events.py:143-152,270-282` (consent detail, `NEEDS_APPROVAL_SCHEMA`) and `Emitter.show`, `src/gpubox/cli.py:254-265,636-658` (`handle`'s NeedsApproval text, `_gated`'s agent path), `src/gpubox/ui/server.py:190-213` (`_run_apply` consumes with `via="ui"`)
- Modify: `tests/local/test_consent_tty.py:65`, `tests/unit/test_events.py:138-151`
- Test: `tests/unit/test_consent_records.py`, `tests/local/test_agent_side_cli.py` (10.1-7's gated commands)

**Interfaces:**
- Consumes: `side.is_agent()`, `side.box_layout()` (Task 5), `exchange.write_proposal`, `proposal_doc`, `clear_slot` (Task 4), `BoxLayout`, `check_box_id` (Task 1), `state.pending_dir`, `private_root`, `ensure_private` (Task 5), `Approval.snapshot` (Task 6).
- Produces:
  - `consent.APPROVE_AT = ["gpubox ui", "gpubox approve"]`, `consent.BROKER_WAIT_S = 20.0`, `consent.SOURCE_RE`
  - `consent.write_pending(doc, now=None, *, source: str = "unboxed-process", agent_plan_hash: str | None = None, snapshot: dict | None = None) -> dict` (record adds `nonce`, `source`, `agent_plan_hash`, `matches`, `snapshot`)
  - `consent.begin_apply(dep, h, *, via, now=None, mfa_code=None, nonce: str | None = None) -> tuple[Approval, dict]` (the Approval carries `snapshot`). Errors: `stale-nonce`, `replayed` (both 409 in the UI)
  - `consent.consume(dep: str, h: str, *, via: str = "fixture") -> None`
  - `consent.gate(doc, *, emitter, interactive=None, stdin=None, stderr=None, now=None, app_dir: Path | None = None, boundary: str = "off") -> Approval` (raises `NeedsApproval`)
  - `consumed.add(plan_hash: str, nonce: str, *, via: str) -> None`, `consumed.has(plan_hash: str, nonce: str | None) -> bool`, `consumed.path() -> Path`
  - `Emitter.show(e: dict) -> None` (prints an existing event, and writes nothing)
  - needs-approval result fields: `v, command, deployment, plan_hash, approve_at` plus `expires_at` (absent only with `waiting: "broker"`), `agent_plan_hash`, `matches`, `source`, `boundary`, `waiting`

- [ ] **Step 1: Write the failing record tests**

```python
# tests/unit/test_consent_records.py
"""Design 5.4 steps 4, 5, 8 and 12 on real files in a temp HOME: the pending record's new fields, supersede only on a
hash change and never an `applying` plan (R179, R195), the nonce and the replay log (R182, R200), 30 minutes from
the render (R201), and the outbox slot cleared only when it still holds the applied plan (R186)."""

from datetime import datetime, timedelta, timezone

import pytest

from gpubox import consent, consumed, state
from gpubox.box import exchange, housekeeping
from gpubox.box.layout import BoxLayout
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter, read_events
from tests.helpers import DEP, sample_doc

T0 = datetime(2026, 10, 13, 10, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _home(gpubox_home):
    return gpubox_home  # every test here writes ~/.gpubox under a temp HOME


def test_the_record_has_the_new_fields_and_keeps_todays():
    doc = sample_doc()
    snap = {"path": "/x/private/bundles/a.tar.gz", "sha256": "a" * 64}
    rec = consent.write_pending(doc, T0, source="box:proj-0a1b2c", agent_plan_hash="b" * 64, snapshot=snap)
    assert rec["plan"] == doc and rec["status"] == "pending" and rec["expires_at"] == "2026-10-12T10:30:00.000Z"
    assert len(rec["nonce"]) == 32 and int(rec["nonce"], 16) >= 0  # 128 bits, hex
    assert (rec["source"], rec["agent_plan_hash"], rec["matches"], rec["snapshot"]) == (
        "box:proj-0a1b2c", "b" * 64, False, snap
    )
    assert consent.write_pending(doc, T0)["matches"] is False  # unchanged record: the review isn't reset
    assert consent.write_pending(sample_doc(deployment="other-0a1b2c"), T0)["source"] == "unboxed-process"


def test_an_unchanged_plan_keeps_its_nonce_and_expiry():
    doc = sample_doc()
    first = consent.write_pending(doc, T0, agent_plan_hash=doc["plan_hash"])
    again = consent.write_pending(doc, T0 + timedelta(minutes=20), agent_plan_hash=doc["plan_hash"])
    assert (again["nonce"], again["expires_at"], again["matches"]) == (first["nonce"], first["expires_at"], True)


def test_a_reproposal_never_touches_an_applying_plan():
    doc = sample_doc()
    consent.write_pending(doc, T0)
    _, rec = consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0)
    again = consent.write_pending(doc, T0 + timedelta(minutes=1), agent_plan_hash="c" * 64)
    assert again["status"] == "applying" and again["nonce"] == rec["nonce"]
    other = sample_doc(instance_type="ml.c6i.xlarge")  # a new hash for the same command
    consent.write_pending(other, T0 + timedelta(minutes=2))
    _, still = consent.load_pending(DEP, doc["plan_hash"])
    assert still["status"] == "applying"  # supersede touches only pending plans


def test_the_nonce_must_match_and_a_replay_is_refused():
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0, nonce="0" * 32)
    assert e.value.code == "stale-nonce"
    approval, claimed = consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0, nonce=rec["nonce"])
    assert claimed["status"] == "applying" and approval.plan_hash == doc["plan_hash"]
    consent.consume(DEP, doc["plan_hash"], via="ui")
    assert consumed.has(doc["plan_hash"], rec["nonce"]) and not consent.pending_path(DEP, doc["plan_hash"]).exists()
    lines = [r for r in consumed.read() if r["plan_hash"] == doc["plan_hash"]]
    assert lines and set(lines[-1]) == {"v", "plan_hash", "nonce", "at", "via"} and lines[-1]["via"] == "ui"
    fresh = consent.write_pending(doc, T0 + timedelta(minutes=1))  # the same plan again: a new record, a new nonce
    assert fresh["nonce"] != rec["nonce"]
    with pytest.raises(GpuboxError) as e:
        consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0 + timedelta(minutes=1), nonce=rec["nonce"])
    assert e.value.code in {"replayed", "stale-nonce"}


def test_expiry_counts_from_the_render():
    doc = sample_doc()
    consent.write_pending(doc, T0)
    with pytest.raises(GpuboxError) as e:
        consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0 + timedelta(minutes=30))
    assert e.value.code == "expired"


def test_the_snapshot_rides_the_approval():
    doc = sample_doc()
    snap = {"path": "/p", "sha256": "d" * 64}
    consent.write_pending(doc, T0, snapshot=snap)
    approval, _ = consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0)
    assert approval.snapshot == snap
    assert approval == consent.Approval(DEP, doc["plan_hash"], "ui", approval.at)  # compare=False on snapshot


@pytest.mark.parametrize("same", [True, False])
def test_consume_clears_the_slot_only_when_it_holds_the_applied_plan(gpubox_home, same):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    doc = sample_doc()
    slot_hash = doc["plan_hash"] if same else "e" * 64
    exchange.write_proposal(
        lay.outbox,
        exchange.proposal_doc(deployment=DEP, command="deploy", app_dir="/w/p/hero", agent_plan_hash=slot_hash,
                              warm_s=14400, created_at="2026-10-12T10:00:00.000Z"),
    )
    consent.write_pending(doc, T0, source=f"box:{lay.box_id}", agent_plan_hash=slot_hash)
    consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0)
    consent.consume(DEP, doc["plan_hash"], via="ui")
    assert (lay.proposals / DEP / "deploy.json").exists() is not same


def test_an_unboxed_process_without_a_tty_is_labelled(gpubox_home):
    doc = sample_doc()
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, interactive=False, now=T0)
    r = n.value.result
    assert r["approve_at"] == ["gpubox ui", "gpubox approve"] and r["source"] == "unboxed-process"
    assert r["boundary"] == "off"
    e = read_events(state.events_path(DEP))[-1]
    assert e["status"] == "needs-approval" and e["detail"]["source"] == "unboxed-process"
    assert e["detail"]["boundary"] == "off"
    _, rec = consent.load_pending(DEP, doc["plan_hash"])
    assert rec["source"] == "unboxed-process"


def test_a_dead_apply_uses_its_plan_up(gpubox_home):
    doc = sample_doc()
    rec = consent.write_pending(doc, T0)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    consent.begin_apply(DEP, doc["plan_hash"], via="ui", now=T0)
    assert consent.end_dead_apply(DEP)
    assert consumed.has(doc["plan_hash"], rec["nonce"])
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_consent_records.py -v`
Expected: FAIL with `ImportError: cannot import name 'consumed' from 'gpubox'`

- [ ] **Step 3: Write `consumed.py`**

```python
# src/gpubox/consumed.py
"""private/consumed.ndjson (P6 design 5.4 steps 8 and 12): every (plan hash, nonce) that was used up. A claim checks
it, so a replayed approval or a stale tab gets 409 even after the pending record is gone. Keyed by the nonce too: a
deterministic plan (the same `stop` twice) gets a fresh record and nonce each time, and that one stays approvable."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import ndjson, state
from gpubox.events import now_ts

if TYPE_CHECKING:
    from pathlib import Path


def path() -> Path:
    return state.private_root() / "consumed.ndjson"


def add(plan_hash: str, nonce: str, *, via: str) -> None:
    state.ensure_private()
    ndjson.append(path(), {"v": 1, "plan_hash": plan_hash, "nonce": nonce, "at": now_ts(), "via": via})


def read() -> list[dict]:
    return ndjson.read(path())


def has(plan_hash: str, nonce: str | None) -> bool:
    if not nonce:
        return False
    return any(r.get("plan_hash") == plan_hash and r.get("nonce") == nonce for r in read())
```

- [ ] **Step 4: Change the records in `consent.py`**

Imports gain `import hmac`, `import re`, `import secrets`, `import time`, `from pathlib import Path` (at runtime), `from typing import NoReturn` and `from gpubox import consumed` (the file already imports `read_events` and `parse_ts`). Replace `APPROVE_AT` and add:

```python
APPROVE_AT = ["gpubox ui", "gpubox approve"]  # P6: the tab, or gpubox approve in a terminal outside the box (N24)
BROKER_WAIT_S = 20.0  # an in-box gated command waits this long for the broker's render of its proposal (G5)
SOURCE_RE = re.compile(r"^(box:[a-z0-9][a-z0-9-]{0,30}|terminal|unboxed-process)\Z")
```

Replace `write_pending` with:

```python
def write_pending(
    doc: dict,
    now: datetime | None = None,
    *,
    source: str = "unboxed-process",
    agent_plan_hash: str | None = None,
    snapshot: dict | None = None,
) -> dict:
    """A pending plan in private/pending/<id>/<H>.json (design 5.4 step 4): today's fields plus a 128-bit nonce, the
    source (which outbox it came from, never a proposal's contents), the agent's own hash and whether it matches,
    and the bundle snapshot. An unchanged plan keeps its record, nonce and expiry, so re-proposing doesn't reset the
    human's review (step 5); one that is being applied is never touched (5.6, click to apply)."""
    if not SOURCE_RE.fullmatch(source):
        raise ValueError(f"bad pending source {source!r}")
    now, dep = _now(now), doc["deployment"]
    pdir = state.pending_dir(dep)
    with state.dir_lock(pdir):
        _supersede_others(pdir, doc, now)
        path = pdir / f"{doc['plan_hash']}.json"
        if path.exists():
            rec = _load(path)
            status = effective_status(rec, now)
            if status == "applying":
                return rec
            if status == "pending":
                if agent_plan_hash is not None and rec.get("agent_plan_hash") != agent_plan_hash:
                    rec.update(agent_plan_hash=agent_plan_hash, matches=agent_plan_hash == rec["plan_hash"])
                    state.atomic_write_json(path, rec)
                return rec
            if status == "expired" and rec["status"] == "pending":
                _mark(path, rec, "expired", f"plan {rec['plan_hash'][:12]} expired after 30 minutes")
        rec = {
            "v": 1,
            "deployment": dep,
            "command": doc["command"],
            "plan_hash": doc["plan_hash"],
            "created_at": now_ts(now),
            "expires_at": now_ts(now + TTL),
            "status": "pending",
            "target": doc["target"],
            **{k: doc[k] for k in TARGET_FIELDS if k in doc},
            "price_per_hour": doc["price_per_hour"],
            "nonce": secrets.token_hex(16),
            "source": source,
            "agent_plan_hash": agent_plan_hash,
            "matches": None if agent_plan_hash is None else agent_plan_hash == doc["plan_hash"],
            "snapshot": snapshot,
            "plan": doc,
        }
        state.atomic_write_json(path, rec)
        return rec
```

In `_approvable`, add a `nonce: str | None = None` keyword and, after the `applying` check and before `intact`:

```python
    if consumed.has(h, rec.get("nonce")):
        raise GpuboxError("preflight", "replayed", f"plan {h[:12]} was already applied", FRESH_PLAN)
    if nonce is not None and not hmac.compare_digest(nonce.encode(), str(rec.get("nonce", "")).encode()):
        raise GpuboxError(
            "preflight",
            "stale-nonce",
            f"plan {h[:12]} was rendered again or replaced since this page loaded",
            "reload the page, review the plan again, then approve",
        )
```

`begin_apply` gains `nonce: str | None = None`, passes it to `_approvable(dep, h, now, nonce=nonce)`, and returns `Approval(dep, h, via, now_ts(_now(now)), mfa_code=mfa_code, snapshot=rec.get("snapshot")), rec`. `approve` does not change (library callers read the record themselves).

Replace `consume` with:

```python
def consume(dep: str, h: str, *, via: str = "fixture") -> None:
    """The plan is used up (design 5.4 step 12): {H, nonce, at, via} goes to private/consumed.ndjson, the record is
    deleted, and its box's outbox slot is cleared only if the slot still holds this plan (agent_plan_hash == H), with
    unlinkat on a no-follow dir_fd (exchange.clear_slot)."""
    path = pending_path(dep, h)
    try:
        rec = _load(path)
    except (OSError, ValueError):
        rec = {}
    consumed.add(h, str(rec.get("nonce", "")), via=via)
    path.unlink(missing_ok=True)
    src = str(rec.get("source", ""))
    if not src.startswith("box:"):
        return
    from gpubox.box import exchange
    from gpubox.box.layout import BoxLayout, check_box_id

    try:
        lay = BoxLayout(state.root(), check_box_id(src.removeprefix("box:")))
    except GpuboxError:
        return
    exchange.clear_slot(lay, dep, rec["command"], agent_plan_hash=h)
```

In `end_dead_apply`, the loop that unlinks `applying` records becomes `consumed.add(rec["plan_hash"], str(rec.get("nonce", "")), via="interrupted")` then the unlink (read each record once into `rec`).

- [ ] **Step 5: The three gate paths**

Replace `gate` with:

```python
def gate(
    doc: dict,
    *,
    emitter: Emitter,
    interactive: bool | None = None,
    stdin: TextIO | None = None,
    stderr: TextIO | None = None,
    now: datetime | None = None,
    app_dir: Path | None = None,
    boundary: str = "off",
) -> Approval:
    """Three paths (design 2.2, 2.7). The agent box: a proposal, then needs-approval (it never approves). A process
    with no TTY on the human side: a pending plan labelled unboxed-process (an agent run without a box, which can
    read private/: the boundary is off). A person's TTY: the summary and "yes", as M1a."""
    from gpubox.box import side

    if side.is_agent():
        _propose(doc, emitter=emitter, app_dir=app_dir, now=now)
    interactive = _isatty() if interactive is None else interactive
    if not interactive:
        rec = write_pending(doc, now, source="unboxed-process")
        detail = {
            "plan_hash": doc["plan_hash"],
            "expires_at": rec["expires_at"],
            "approve_at": list(APPROVE_AT),
            "source": "unboxed-process",
            "boundary": boundary,
        }
        emitter.emit("consent", "needs-approval", detail)
        raise NeedsApproval(
            {
                "v": 1,
                "command": doc["command"],
                "deployment": doc["deployment"],
                "plan_hash": doc["plan_hash"],
                "expires_at": rec["expires_at"],
                "approve_at": list(APPROVE_AT),
                "source": "unboxed-process",
                "boundary": boundary,
            }
        )
    stdin, stderr = stdin or sys.stdin, stderr or sys.stderr
    pdir = state.pending_dir(doc["deployment"])
    with state.dir_lock(pdir):
        _supersede_others(pdir, doc, _now(now))
    stderr.write(summary(doc))
    stderr.write('Type "yes" to apply this plan: ')
    stderr.flush()
    try:
        answer = stdin.readline()
    except KeyboardInterrupt as e:  # Ctrl-C: like a refusal, and an agent following the events sees it end
        pending_path(doc["deployment"], doc["plan_hash"]).unlink(missing_ok=True)
        terminal.end_failed(emitter, "consent", e, {"plan_hash": doc["plan_hash"], "via": "tty"})
        raise
    if answer.strip() != "yes":
        pending_path(doc["deployment"], doc["plan_hash"]).unlink(missing_ok=True)
        err = GpuboxError(
            "preflight", "refused", "the plan was not approved", "nothing changed; re-run the command to plan again"
        )
        emitter.emit("consent", "failed", {"plan_hash": doc["plan_hash"], "via": "tty"}, error=err)
        raise err
    consume(doc["deployment"], doc["plan_hash"], via="tty")
    emitter.emit("consent", "succeeded", {"plan_hash": doc["plan_hash"], "via": "tty", "source": "terminal"})
    return Approval(doc["deployment"], doc["plan_hash"], "tty", now_ts(_now(now)))


def _await_broker(dep: str, agent_h: str, *, since: datetime) -> dict | None:
    """The broker's answer to this box's proposal, from state/'s events (read-only): its needs-approval, the `consent
    failed` refusing it, or the `plan failed` of its render, each carrying `agent_plan_hash`. None after
    BROKER_WAIT_S. The environment may only shorten the wait (the T0 tests do); a box gains nothing from that."""
    try:
        wait = min(float(os.environ.get("GPUBOX_BROKER_WAIT_S", BROKER_WAIT_S)), BROKER_WAIT_S)
    except ValueError:
        wait = BROKER_WAIT_S
    deadline, path = time.monotonic() + wait, state.events_path(dep)
    while True:
        for e in reversed(read_events(path, since)):
            d = e.get("detail") or {}
            if d.get("agent_plan_hash") != agent_h:
                continue
            if (e["phase"], e["status"]) in {("consent", "needs-approval"), ("consent", "failed"), ("plan", "failed")}:
                return e
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.25)


def _propose(doc: dict, *, emitter: Emitter, app_dir: Path | None, now: datetime | None) -> NoReturn:
    """The agent side of a gated command (design 2.2 step 2): the plan crosses as a proposal, never as an approval.
    It writes the outbox slot, then prints the broker's own needs-approval line (so the skill's --since <ts> follow
    starts there, G5) and exits 3. With no broker running it exits 3 with waiting: "broker"."""
    from gpubox.box import exchange, side

    lay = side.box_layout()
    if lay is None:
        raise GpuboxError(
            "preflight",
            "box-unknown",
            "this process runs on the agent side, but GPUBOX_EXCHANGE doesn't name its box",
            "start the agent with gpubox agent -- <command>",
        )
    dep, agent_h, created = doc["deployment"], doc["plan_hash"], now_ts(_now(now))
    entry = state.get_deployment(dep) or {}
    exchange.write_proposal(
        lay.outbox,
        exchange.proposal_doc(
            deployment=dep,
            command=doc["command"],
            app_dir=str(app_dir or entry.get("app_dir") or "/"),
            agent_plan_hash=agent_h,
            warm_s=doc.get("warm_s"),
            created_at=created,
        ),
    )
    base = {
        "v": 1,
        "command": doc["command"],
        "deployment": dep,
        "approve_at": list(APPROVE_AT),
        "agent_plan_hash": agent_h,
        "source": f"box:{lay.box_id}",
    }
    seen = _await_broker(dep, agent_h, since=parse_ts(created) - timedelta(seconds=1))
    if seen is None:
        raise NeedsApproval({**base, "plan_hash": agent_h, "waiting": "broker"})
    if seen["status"] == "failed":
        err = seen.get("error") or {}
        raise GpuboxError(
            "preflight",
            str(err.get("code") or "refused"),
            str(err.get("cause") or "gpubox refused this proposal"),
            str(err.get("fix") or ""),
        )
    emitter.show(seen)
    d = seen["detail"]
    raise NeedsApproval(
        {
            **base,
            "plan_hash": d["plan_hash"],
            "expires_at": d["expires_at"],
            "matches": bool(d.get("matches")),
            "boundary": d.get("boundary", "on"),
        }
    )
```

In `src/gpubox/events.py`, add to `Emitter`:

```python
    def show(self, e: dict) -> None:
        """Print an event that is already in a file (the broker's needs-approval, on the agent side), unchanged, so its
        `ts` is the one a `--since` follow names. Writes nothing."""
        if not self.echo:
            return
        if self.json_out:
            self._write_json(e)
        else:
            self._show(lambda: self.console.print(render(e), markup=False))
```

and replace the consent detail and the needs-approval document schemas:

```python
    "consent": {
        "type": "object",
        "required": ["plan_hash"],
        "properties": {
            "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
            "via": {"enum": ["tty", "ui", "fixture"]},
            "expires_at": {"type": "string"},
            "approve_at": {"type": "array", "items": {"enum": ["gpubox ui", "gpubox approve"]}},
            "agent_plan_hash": {"type": "string", "pattern": HASH_PATTERN},
            "matches": {"type": "boolean"},
            "source": {"type": "string", "pattern": r"^(box:[a-z0-9][a-z0-9-]{0,30}|terminal|unboxed-process)$"},
            "boundary": {"enum": ["on", "partial", "off", "unknown"]},
        },
    },
```

```python
NEEDS_APPROVAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,  # still no ui_url or token (test_events)
    "required": ["v", "command", "deployment", "plan_hash", "approve_at"],
    "properties": {
        "v": {"const": V},
        "command": {"type": "string"},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
        "expires_at": {"type": "string", "pattern": TS_PATTERN},
        "approve_at": {"const": ["gpubox ui", "gpubox approve"]},
        "agent_plan_hash": {"type": "string", "pattern": HASH_PATTERN},
        "matches": {"type": "boolean"},
        "source": {"type": "string"},
        "boundary": {"enum": ["on", "partial", "off", "unknown"]},
        "waiting": {"const": "broker"},
    },
    "if": {"not": {"required": ["waiting"]}},
    "then": {"required": ["expires_at"]},
}
```

- [ ] **Step 6: The CLI's agent path and its words**

In `src/gpubox/cli.py` `_gated`, right after `res = _resolve(run, gated=True)`:

```python
    if side.is_agent():  # the box: a proposal and exit 3; no lock, no state/ writes (design 5.1, G5)
        em = Emitter(res.deployment, path=None, json_out=g.json_out, console=g.console())
        doc = _make_plan(run, res, command, em, instance_type=instance_type)
        consent.gate(doc, emitter=em, app_dir=res.app_dir)
        raise AssertionError("consent.gate always raises on the agent side")  # pragma: no cover
```

In `handle()`'s `NeedsApproval` branch, the text (no hash, R65):

```python
            if r.get("waiting") == "broker":
                text = (
                    f"Proposed: the {r['command']} of {r['deployment']} waits for gpubox to render it. Ask the person "
                    "to start `gpubox ui` (or `gpubox agent`) in their own terminal; then approve it in the gpubox tab."
                )
            else:
                text = (
                    f"Needs approval: the {r['command']} of {r['deployment']} waits until {r['expires_at']}. Approve it "
                    "in the gpubox tab, or with `gpubox approve` in a terminal outside the agent box."
                )
            err_console.print(text, markup=False)
```

In `src/gpubox/ui/server.py` `_run_apply`, the `finally` calls `consent.consume(dep, h, via="ui")`.

- [ ] **Step 7: Update the pinned contracts**

- `tests/local/test_consent_tty.py:65`: `assert result["approve_at"] == ["gpubox ui", "gpubox approve"]`.
- `tests/unit/test_events.py:138-151`: the doc's `approve_at` becomes `["gpubox ui", "gpubox approve"]`. Add `validate_doc("needs-approval", {k: v for k, v in doc.items() if k != "expires_at"} | {"waiting": "broker"})` (valid) and `with pytest.raises(SchemaError): validate_doc("needs-approval", {k: v for k, v in doc.items() if k != "expires_at"})` (expires_at is required unless waiting). The `ui_url` refusal stays.

- [ ] **Step 8: Write the failing agent-side gated test (10.1-7)**

Add to `tests/local/test_agent_side_cli.py`:

```python
@pytest.mark.parametrize("command", ["stop", "down"])
def test_a_gated_command_writes_only_the_outbox_and_exits_3(agent, command):
    """10.1-7: `deploy` needs AWS to plan, so T0 runs the ledger-planned commands; the boxed e2e runs deploy (10.2-2
    step 2). With no broker, the proposal waits and the command exits 3 with waiting: broker."""
    lay, run = agent
    before = tree_digest(lay.state)
    r = run(command, "-d", DEP, "--json", env_extra={"GPUBOX_BROKER_WAIT_S": "1"})
    assert r.returncode == 3, r.stderr.decode()
    result = json.loads(r.stdout.decode().strip().splitlines()[-1])["detail"]
    assert result["waiting"] == "broker" and result["source"] == "box:proj-0a1b2c"
    assert result["approve_at"] == ["gpubox ui", "gpubox approve"]
    slot = json.loads((lay.proposals / DEP / f"{command}.json").read_text())
    assert slot["agent_plan_hash"] == result["agent_plan_hash"] == result["plan_hash"]
    assert tree_digest(lay.state) == before
    assert not (lay.private / "pending").exists() and not (lay.private / "locks").exists()
```

and give the fixture's `run` an `env_extra: dict | None = None` argument merged into `env` for that call.

- [ ] **Step 9: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_consent_records.py tests/local/test_agent_side_cli.py tests/unit/test_consent.py tests/unit/test_events.py tests/local/test_consent_tty.py tests/unit/test_dead_apply.py tests/local/test_ui.py -v`
Expected: PASS.

- [ ] **Step 10: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 11: Commit (the controller commits)**

```bash
git add src/gpubox/consumed.py src/gpubox/consent.py src/gpubox/events.py src/gpubox/cli.py src/gpubox/ui/server.py \
  tests/unit/test_consent_records.py tests/local/test_agent_side_cli.py tests/local/test_consent_tty.py \
  tests/unit/test_events.py
git commit -m "feat(p6): pending records with nonce, source and match; replay log; the three gate paths"
```

---

### Task 12: The broker, and one broker per user

The human-side render loop (design 5.4 steps 1 to 6) and the broker lock (6 change 9). It runs inside `gpubox ui`. Task 15 runs the same loop inside `gpubox agent`. Every 2 s it scans every recorded box's outbox (Task 4's hostile-input reader). On each scan it adopts inits, refuses what it must, and renders a proposal with its own `gpubox-agent` session and the 5.3 reads. It then snapshots the bundle, stores the pending record and emits `plan` and `consent` events into `state/` (G3). It renders at most once per (deployment, command) per 10 s, and keeps at most 3 pending plans per box. A second `gpubox ui` attaches instead of starting a second broker (Review Focus 1). Approval POSTs carry the nonce. A replay or a stale nonce is 409.

**Files:**
- Create: `src/gpubox/box/broker.py`
- Modify: `src/gpubox/ui/server.py:216-226` (`write_redirect` into `private/`), `:366-424` (`list_consent`, `decide`), `:59-66` (`ERROR_STATUS`), `:545-573` (`UiServer(port, renderer=None)`). `src/gpubox/cli.py:905-957` (`ui --open --print`, the broker). `src/gpubox/consent.py:170-189` (`refuse(..., nonce=None)`). `src/gpubox/targets/sagemaker/aws.py:95-113` (`sso-expired`)
- Modify: `tests/local/test_ui.py:30-33,213-218` (`post()` sends the nonce, the redirect lives in `private/`, and the consent list has a `banner` key)
- Test: `tests/local/test_exchange.py` (10.1-3, Review Focus 1 and 5)

**Interfaces:**
- Consumes: `exchange.scan`, `Proposal`, `Init`, `Refusal` (Task 4). `registry.load_all`, `find`, `BoxRecord` (Task 3). `safe_read.confine` (Task 2). `snapshot.store` (Task 6). `consent.write_pending(..., source, agent_plan_hash, snapshot)`, `begin_apply(..., nonce)`, `consumed.has` (Task 11). `targets.make_plan(..., artifacts=)` (Task 6). `config.load_app(path, roots=)` (Task 3).
- Produces:
  - `broker.POLL_S = 2.0`, `broker.RATE_S = 10.0`, `broker.MAX_PENDING = 3`
  - `broker.BrokerLock()` with `acquire() -> bool`, `publish(*, port: int, url: str, agent: bool = False) -> None`, `release() -> None`. `broker.running() -> dict | None` (`broker.json`: `v, pid, port, url, agent, started_at`). `broker.wait_running(timeout_s: float) -> dict | None`
  - `broker.Renderer(now=time.monotonic, clock=utc_now)` with `tick() -> list[dict]` (each `{"kind": "rendered"|"deferred"|"refusal"|"failed"|"adopted", ...}`) and `banner: str | None`
  - `broker.BrokerLoop(renderer)` with `start()`, `stop()`
  - `broker.boundary_for(rec: BoxRecord) -> str`, `broker.boundary_of_source(source: str | None) -> str` (`"ui"` and `"terminal"`, the human's own plans, are `"on"`)
  - `broker.BoxSession(box_id: str, box: str)`, a context manager. While `gpubox agent` runs, it keeps `private/boxes/<box-id>.<pid>.json` (0600, with `v, box_id, box, pid, started_at`). It writes that record whether the process owns the broker lock or attached to a running `gpubox ui`. `broker.live_sessions() -> list[dict]` returns the records whose pid is alive, and removes a dead one. The macOS gate (Task 13), the broker takeover (Task 15) and `gpubox ui`'s exit read these records, never `broker.json`'s `agent` flag alone.
  - `broker.log(msg: str) -> None` (`private/broker.log`, 0600)
  - `UiServer(port: int = 0, renderer: Renderer | None = None)`. `GET /api/consent` items add `nonce`, `source`, `matches`, `agent_plan_hash`, `boundary`, and the body adds `banner`. `POST /api/consent/<id>/<H>` takes `{approve, nonce, mfa_code?}`
  - Error codes: `deployment-moved`, `proposal-mismatch` (design 5.2: the app dir's `gpubox.toml` names another deployment than the proposal), `too-many-pending`, `unknown-deployment`, `replayed`, `stale-nonce`, `broker-starting`, `sso-expired`

- [ ] **Step 1: Write the failing render-loop tests**

```python
# tests/local/test_exchange.py
"""Test 10.1-3, plus Review Focus 1 and 5: the broker on real files and real processes. In-process, the render loop
(Renderer) runs over real outboxes with ledger-planned commands (stop, start and down need no AWS); a real standalone
`gpubox ui` on a pty runs the HTTP half. The temp HOME has no AWS credentials, so an approved apply stops at the
operator assume with a `consent failed` role error, after the re-render matched."""

from __future__ import annotations

import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from gpubox import consent, consumed, state, targets
from gpubox.box import broker, exchange, housekeeping, registry
from gpubox.box.layout import BoxLayout
from gpubox.config import load_user
from gpubox.events import read_events
from gpubox.targets.sagemaker.target import config_for
from gpubox.ui.server import CSRF_HEADER
from tests.helpers import DEP, deployed

REPO = Path(__file__).resolve().parents[2]
BOX = "proj-0a1b2c"
T0 = datetime(2026, 10, 13, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def box(gpubox_home, tmp_path):
    root = (gpubox_home / ".gpubox").resolve()
    proj = tmp_path / "proj"
    (proj / "hero").mkdir(parents=True)
    lay = BoxLayout(root, BOX)
    housekeeping.prepare_box(lay)
    registry.write(
        registry.BoxRecord(BOX, "srt", (proj.resolve(),), "f" * 64, "2026-10-12T09:00:00.000Z")
    )
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    return lay, proj.resolve()


def _deployed(dep: str, app_dir: Path) -> str:
    state.put_deployment(dep, {"target": "sagemaker", "state": "serving", "app_dir": str(app_dir)})
    deployed(dep)
    return targets.make_plan("stop", config_for("stop", dep), load_user(), region="us-east-1")["plan_hash"]


def _propose(lay: BoxLayout, dep: str, command: str, agent_h: str, app_dir: Path, at: str = "2026-10-12T10:00:00.000Z"):
    exchange.write_proposal(
        lay.outbox,
        exchange.proposal_doc(deployment=dep, command=command, app_dir=str(app_dir), agent_plan_hash=agent_h,
                              warm_s=None, created_at=at),
    )


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_a_stop_proposal_renders_into_a_pending_plan(box):
    lay, proj = box
    h = _deployed(DEP, proj / "hero")
    _propose(lay, DEP, "stop", h, proj / "hero")
    got = broker.Renderer(clock=lambda: T0).tick()
    assert [g["kind"] for g in got] == ["rendered"]
    (rec,) = consent.list_pending(T0)
    assert (rec["plan_hash"], rec["source"], rec["matches"], rec["agent_plan_hash"]) == (h, f"box:{BOX}", True, h)
    phases = [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))]
    assert phases[-3:] == [("plan", "started"), ("plan", "succeeded"), ("consent", "needs-approval")]
    na = read_events(state.events_path(DEP))[-1]["detail"]
    assert na["agent_plan_hash"] == h and na["matches"] is True and na["approve_at"] == ["gpubox ui", "gpubox approve"]
    assert na["source"] == f"box:{BOX}" and na["boundary"] in {"on", "partial"}


def test_an_unchanged_reproposal_keeps_the_review(box):
    lay, proj = box
    h = _deployed(DEP, proj / "hero")
    clock, r = Clock(), None
    r = broker.Renderer(now=clock, clock=lambda: T0)
    _propose(lay, DEP, "stop", h, proj / "hero")
    r.tick()
    first = consent.list_pending(T0)[0]
    clock.t += 11
    _propose(lay, DEP, "stop", h, proj / "hero", at="2026-10-12T10:00:11.000Z")  # a new file, the same plan
    assert [g["kind"] for g in r.tick()] == ["rendered"]
    again = consent.list_pending(T0)
    assert len(again) == 1 and (again[0]["nonce"], again[0]["expires_at"]) == (first["nonce"], first["expires_at"])


def test_expiry_counts_from_the_render(box):
    lay, proj = box
    h = _deployed(DEP, proj / "hero")
    _propose(lay, DEP, "stop", h, proj / "hero")
    now = {"t": T0}
    r = broker.Renderer(clock=lambda: now["t"])
    r.tick()
    now["t"] = T0 + timedelta(minutes=31)
    r.tick()  # the loop expires due plans, so a waiting follow ends (spec 7.4)
    e = read_events(state.events_path(DEP))[-1]
    assert (e["phase"], e["status"], e["error"]["code"]) == ("consent", "failed", "expired")


def test_hostile_slots_are_refused_without_blocking(box, tmp_path):
    lay, proj = box
    _deployed(DEP, proj / "hero")
    slot = lay.proposals / DEP
    slot.mkdir(parents=True, exist_ok=True)
    os.mkfifo(slot / "stop.json")
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    (slot / "start.json").symlink_to(target)
    (slot / "down.json").write_bytes(b" " * 5000)
    (lay.proposals / "other-0a1b2c").symlink_to(tmp_path, target_is_directory=True)
    t0 = time.monotonic()
    got = broker.Renderer(clock=lambda: T0).tick()
    assert time.monotonic() - t0 < 5  # a FIFO never blocks the broker
    codes = sorted(g["code"] for g in got if g["kind"] == "refusal")
    assert codes == ["bundle-symlink", "bundle-symlink", "not-regular-file", "proposal-too-large"], got
    assert consent.list_pending(T0) == []


def test_a_proposal_loop_renders_at_most_once_per_ten_seconds(box):
    """Review Focus 5: a misbehaving agent rewrites its proposal every second."""
    lay, proj = box
    h = _deployed(DEP, proj / "hero")
    clock = Clock()
    r = broker.Renderer(now=clock, clock=lambda: T0)
    kinds = []
    for i in range(12):
        _propose(lay, DEP, "stop", h, proj / "hero", at=f"2026-10-12T10:00:{i:02d}.000Z")
        kinds += [g["kind"] for g in r.tick()]
        clock.t += 1
    assert kinds.count("rendered") == 2 and kinds.count("deferred") == 10  # t = 0 and t = 10
    starts = [e for e in read_events(state.events_path(DEP)) if (e["phase"], e["status"]) == ("plan", "started")]
    assert len(starts) == 2


def test_a_fourth_pending_plan_is_too_many_pending(box):
    """Review Focus 5: a box can keep at most 3 plans waiting; the fourth is refused and says why."""
    lay, proj = box
    deps = [f"app{i}-0a1b2{i}" for i in range(4)]
    for dep in deps:
        _propose(lay, dep, "stop", _deployed(dep, proj / dep), proj / dep)
    got = broker.Renderer(clock=lambda: T0).tick()
    assert [g["kind"] for g in got] == ["rendered", "rendered", "rendered", "refusal"]
    assert len(consent.list_pending(T0)) == 3
    e = read_events(state.events_path(deps[3]))[-1]
    assert (e["phase"], e["status"], e["error"]["code"]) == ("consent", "failed", "too-many-pending")
    assert e["detail"]["agent_plan_hash"]  # the in-box waiter finds its answer


def test_a_deploy_for_another_app_dir_is_deployment_moved(box):
    lay, proj = box
    _deployed(DEP, proj / "hero")
    _propose(lay, DEP, "deploy", "a" * 64, proj / "copy")
    got = broker.Renderer(clock=lambda: T0).tick()
    assert [(g["kind"], g["code"]) for g in got] == [("refusal", "deployment-moved")]


def test_a_gpubox_toml_for_another_deployment_is_refused(box):
    """Design 5.2 (R162): a proposal names DEP, but the app dir's gpubox.toml (box-writable) says another deployment.
    The broker refuses it with its own code, before anything is planned or stored."""
    from gpubox.config import APP_FILE, AppConfig, write_app

    lay, proj = box
    _deployed(DEP, proj / "hero")
    write_app(proj / "hero" / APP_FILE, AppConfig("other-0a1b2c", "hero", "fastino/gliner2-base-v1", "main", "gliner2",
                                                  "sagemaker", "us-east-1"))
    _propose(lay, DEP, "deploy", "a" * 64, proj / "hero")
    got = broker.Renderer(clock=lambda: T0).tick()
    assert [(g["kind"], g["code"]) for g in got] == [("failed", "proposal-mismatch")]
    assert consent.list_pending(T0) == []
    e = read_events(state.events_path(DEP))[-1]
    assert (e["phase"], e["status"], e["error"]["code"]) == ("plan", "failed", "proposal-mismatch")


def test_box_sessions_are_live_pids_only(gpubox_home):
    """The record `gpubox agent` keeps while its box runs (attached or owning the broker): a dead pid's record goes."""
    with broker.BoxSession(BOX, "srt"):
        (s,) = broker.live_sessions()
        assert (s["box_id"], s["box"], s["pid"]) == (BOX, "srt", os.getpid())
        assert oct((state.private_root() / "boxes").stat().st_mode)[-3:] == "700"
    assert broker.live_sessions() == []
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (state.private_root() / "boxes").mkdir(parents=True, exist_ok=True)
    stale = state.private_root() / "boxes" / f"{BOX}.{dead.pid}.json"
    stale.write_text(json.dumps({"v": 1, "box_id": BOX, "box": "srt", "pid": dead.pid, "started_at": "x"}))
    assert broker.live_sessions() == [] and not stale.exists()


def test_a_deploy_outside_the_box_roots_is_refused(box, tmp_path):
    lay, proj = box
    _deployed(DEP, tmp_path / "outside")
    _propose(lay, DEP, "deploy", "a" * 64, tmp_path / "outside")
    got = broker.Renderer(clock=lambda: T0).tick()
    assert [(g["kind"], g["code"]) for g in got] == [("refusal", "outside-box")]


def test_an_init_is_adopted_once_with_its_box(box):
    lay, proj = box
    dep = "mine-0a1b2c"
    exchange.write_init(lay.outbox, exchange.init_doc(deployment=dep, app_dir=str(proj / "mine"), target="sagemaker",
                                                      created_at="2026-10-12T10:00:00.000Z"))
    r = broker.Renderer(clock=lambda: T0)
    assert [g["kind"] for g in r.tick()] == ["adopted"]
    assert r.tick() == []
    entry = state.get_deployment(dep)
    assert (entry["app_dir"], entry["box"], entry["state"]) == (str(proj / "mine"), BOX, "initialized")


def _spawn_ui(home: Path, *args: str):
    master, slave = os.openpty()
    script = home.parent / "browser.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o700)
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", *args],
        cwd=REPO,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "HOME": str(home), "BROWSER": str(script), "AWS_EC2_METADATA_DISABLED": "true"},
        close_fds=True,
    )
    os.close(slave)
    return p, master


def _read_until(master: int, pattern: bytes, timeout_s: float = 30) -> re.Match:
    buf, deadline = b"", time.time() + timeout_s
    while time.time() < deadline:
        if select.select([master], [], [], 0.2)[0]:
            try:
                buf += os.read(master, 4096)
            except OSError:
                break
            m = re.search(pattern, buf)
            if m:
                return m
    raise AssertionError(buf.decode(errors="replace"))


def _login(url: str) -> httpx.Client:
    base, token = url.split("/?token=")
    c = httpx.Client(base_url=base, timeout=10)
    assert c.get(f"/?token={token}").status_code == 200
    return c


def _post(c: httpx.Client, path: str, body: dict) -> httpx.Response:
    origin = str(c.base_url).rstrip("/")
    h = {"origin": origin, "sec-fetch-site": "same-origin", CSRF_HEADER: c.cookies.get("gpubox_csrf") or ""}
    return c.post(path, json=body, headers=h)


def test_the_broker_end_to_end_over_http(box, gpubox_home):
    lay, proj = box
    h = _deployed(DEP, proj / "hero")
    p, master = _spawn_ui(gpubox_home, "--port", "0")
    try:
        _read_until(master, rb"http://127\.0\.0\.1:\d+/\?token=[A-Za-z0-9_-]+\r?\n")
        info = broker.running()
        assert info is not None and info["pid"] == p.pid
        _propose(lay, DEP, "stop", h, proj / "hero")
        c, deadline, items = _login(info["url"]), time.time() + 20, []
        while not items and time.time() < deadline:
            items = c.get("/api/consent").json()["pending"]
            time.sleep(0.5)
        (item,) = items
        assert (item["source"], item["matches"], item["boundary"]) == (f"box:{BOX}", True, "on")
        assert len(item["nonce"]) == 32
        path = f"/api/consent/{DEP}/{h}"
        stale = _post(c, path, {"approve": True, "nonce": "0" * 32})
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "stale-nonce"
        assert _post(c, path, {"approve": True}).status_code == 400  # the nonce is required
        assert _post(c, path, {"approve": True, "nonce": item["nonce"]}).status_code == 202
        failed = None
        while failed is None and time.time() < deadline + 20:
            failed = next(
                (e for e in read_events(state.events_path(DEP)) if (e["phase"], e["status"]) == ("consent", "failed")),
                None,
            )
            time.sleep(0.2)
        assert failed is not None and failed["error"]["code"] in {"no-credentials", "NoCredentialsError", "no-profile"}
        while consent.pending_path(DEP, h).exists() and time.time() < deadline + 30:
            time.sleep(0.2)
        assert not consent.pending_path(DEP, h).exists() and consumed.has(h, item["nonce"])
        replay = _post(c, path, {"approve": True, "nonce": item["nonce"]})
        assert replay.status_code == 409 and replay.json()["error"]["code"] == "replayed"
    finally:
        p.send_signal(signal.SIGINT)
        assert p.wait(20) == 0
        os.close(master)
    assert broker.running() is None


def test_a_second_gpubox_ui_attaches_to_the_running_broker(box, gpubox_home):
    """Review Focus 1: `gpubox ui` out of habit while a broker runs prints (or opens) the running one's link and
    exits. It never starts a second render loop over the same outboxes."""
    first, m1 = _spawn_ui(gpubox_home, "--port", "0")
    try:
        _read_until(m1, rb"http://127\.0\.0\.1:\d+/\?token=[A-Za-z0-9_-]+\r?\n")
        info = broker.running()
        second, m2 = _spawn_ui(gpubox_home, "--print")
        try:
            m = _read_until(m2, rb"(http://127\.0\.0\.1:\d+/\?token=[A-Za-z0-9_-]+)\r?\n", 15)
            assert m[1].decode() == info["url"]
            assert second.wait(15) == 0
        finally:
            os.close(m2)
        assert broker.running()["pid"] == first.pid
    finally:
        first.send_signal(signal.SIGINT)
        assert first.wait(20) == 0
        os.close(m1)
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/local/test_exchange.py -v`
Expected: FAIL with `ImportError: cannot import name 'broker' from 'gpubox.box'`

- [ ] **Step 3: Write `broker.py`**

```python
# src/gpubox/box/broker.py
"""The broker's render loop and lock (P6 design 5.4 steps 1 to 6, 6 change 9). It is the same process as `gpubox
ui` (and `gpubox agent`): it reads every recorded box's outbox as hostile input (exchange.scan), adopts inits,
renders each proposal itself with its own gpubox-agent session and the 5.3 reads, snapshots the bundle into
private/, stores the pending record and emits the `plan` and `consent` events into state/ that the agent follows
(G3). It never applies anything: applies start only from an approval (Q14)."""

from __future__ import annotations

import fcntl
import json
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import consent, snapshot, state, targets, terminal
from gpubox.box import exchange, registry, safe_read
from gpubox.box.layout import BoxLayout
from gpubox.config import APP_FILE, load_app, load_user, resolve_region
from gpubox.errors import GpuboxError, redact
from gpubox.escape import shown
from gpubox.events import Emitter, now_ts

if TYPE_CHECKING:
    from collections.abc import Callable

POLL_S = 2.0  # design 5.4 step 1: a poll, debounced by the slot file's sha
RATE_S = 10.0  # at most one render per (deployment, command) per 10 s (R-T8, N14)
MAX_PENDING = 3  # per box (R-T8)
SSO_BANNER = "AWS sign-in expired: run aws sso login in your own terminal, then plans render again"


def lock_path() -> Path:
    return state.private_root() / "broker.lock"


def info_path() -> Path:
    return state.private_root() / "broker.json"


def log(msg: str) -> None:
    """One line in private/broker.log (0600). The broker writes nothing to the agent's terminal (design 2.2)."""
    state.ensure_private()
    fd = os.open(state.private_root() / "broker.log", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(f"{now_ts()} {redact(msg)}\n")


class BrokerLock:
    """One broker per user: an exclusive flock on private/broker.lock for the broker's whole life."""

    def __init__(self) -> None:
        self.fd: int | None = None

    def acquire(self) -> bool:
        state.ensure_private()
        fd = os.open(lock_path(), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        self.fd = fd
        return True

    def publish(self, *, port: int, url: str, agent: bool = False) -> None:
        """broker.json (0600, in private/): where a second `gpubox ui` finds the running one's tab. `agent`: this
        broker is `gpubox agent`'s, so a box runs (the macOS terminal-approval gate reads it, Task 13)."""
        doc = {"v": 1, "pid": os.getpid(), "port": port, "url": url, "agent": agent, "started_at": now_ts()}
        state.atomic_write_json(info_path(), doc)

    def release(self) -> None:
        if self.fd is not None:
            info_path().unlink(missing_ok=True)
            os.close(self.fd)
            self.fd = None


def running() -> dict | None:
    """The running broker's broker.json, or None when no process holds the lock (a stale file is ignored)."""
    if not lock_path().exists():
        return None
    fd = os.open(lock_path(), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        held = True
    else:
        held = False
    finally:
        os.close(fd)
    if not held:
        return None
    try:
        return json.loads(info_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def wait_running(timeout_s: float) -> dict | None:
    """A broker that holds the lock but hasn't published yet (it's starting): wait for its broker.json."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        info = running()
        if info is not None:
            return info
        time.sleep(0.1)
    return None


def boundary_for(rec: registry.BoxRecord) -> str:
    """What the page and needs-approval say for this box's plans (design 2.3, 2.7, 6 change 6). srt is "on" on Linux
    and "partial" on macOS until S2 and S3 pass (Task 21 replaces the platform test with macos.boundary()). Task 20
    makes a devcontainer whose config changed since setup "unknown"."""
    if rec.kind == "srt":
        return "partial" if sys.platform == "darwin" else "on"
    return "on"


def boundary_of_source(source: str | None) -> str:
    if not source or source == "unboxed-process":
        return "off"  # a process with your credentials: consent is not a boundary there (2.7)
    if source in {"terminal", "ui"}:
        return "on"  # the person's own plan: typed in their terminal, or asked for on the page (Task 17's Start)
    rec = registry.find(source.removeprefix("box:"))
    return boundary_for(rec) if rec is not None else "unknown"


def sessions_dir() -> Path:
    return state.private_root() / "boxes"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # another user's pid: alive, and not ours to judge
    return True


class BoxSession:
    """`gpubox agent`'s record that its box runs: private/boxes/<box-id>.<pid>.json, for the process's whole life,
    whether it owns the broker lock or attached to a running `gpubox ui` (so broker.json's `agent` flag can't be the
    test). The box can't see private/, so it can't forge or remove one."""

    def __init__(self, box_id: str, box: str) -> None:
        self.path = sessions_dir() / f"{box_id}.{os.getpid()}.json"
        self.doc = {"v": 1, "box_id": box_id, "box": box, "pid": os.getpid(), "started_at": now_ts()}

    def __enter__(self) -> BoxSession:
        state.ensure_private()
        state.ensure_dir(sessions_dir()).chmod(0o700)
        state.atomic_write_json(self.path, self.doc)
        return self

    def __exit__(self, *exc) -> None:
        self.path.unlink(missing_ok=True)


def live_sessions() -> list[dict]:
    """Every running `gpubox agent` (the macOS gate, the takeover and `gpubox ui`'s exit read them). A record whose
    pid is gone is a crashed agent's: removed."""
    out = []
    for p in sorted(sessions_dir().glob("*.json")) if sessions_dir().is_dir() else []:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("pid"), int) and _alive(doc["pid"]):
            out.append(doc)
        else:
            p.unlink(missing_ok=True)
    return out


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Renderer:
    now: Callable[[], float] = time.monotonic  # the rate limit's clock
    clock: Callable[[], datetime] = _utc_now  # the pending records' clock (expiry counts from the render)
    seen: dict = field(default_factory=dict)  # (box, deployment, command) -> the slot sha already rendered
    last: dict = field(default_factory=dict)  # (deployment, command) -> when it last rendered
    banner: str | None = None

    def tick(self) -> list[dict]:
        """One pass over every recorded box's outbox, then the expiry sweep. Returns what happened."""
        out: list[dict] = []
        for rec in registry.load_all():
            lay = BoxLayout(state.root(), rec.box_id)
            for item in exchange.scan(lay):
                got = self._one(rec, item)
                if got is not None:
                    out.append(got)
        for dep in sorted({r["deployment"] for r in consent.list_pending(self.clock())}):
            consent.expire_due(dep, now=self.clock())
        return out

    def _one(self, rec: registry.BoxRecord, item) -> dict | None:
        if isinstance(item, exchange.Refusal):
            key = ("refusal", rec.box_id, item.deployment, item.command, item.code)
            if key in self.seen:
                return None
            self.seen[key] = True
            log(f"refused {rec.box_id} {shown(item.deployment or '-')}/{item.command or '-'}: {item.code}")
            return {"kind": "refusal", "code": item.code, "deployment": item.deployment}
        if isinstance(item, exchange.Init):
            return self._adopt(rec, item)
        key = (rec.box_id, item.deployment, item.command)
        if self.seen.get(key) == item.sha256:
            return None
        t, slot = self.now(), (item.deployment, item.command)
        if slot in self.last and t - self.last[slot] < RATE_S:
            return {"kind": "deferred", "deployment": item.deployment}  # seen stays: the next tick takes it
        self.last[slot], self.seen[key] = t, item.sha256
        return self._render(rec, item)

    def _adopt(self, rec: registry.BoxRecord, init: exchange.Init) -> dict | None:
        """An in-box `gpubox init` (design 5.1): recorded in the human-side index once, with its box."""
        key = ("init", rec.box_id, init.deployment)
        if key in self.seen:
            return None
        self.seen[key] = True
        try:
            safe_read.confine(init.app_dir, rec.roots)
        except GpuboxError as e:
            log(f"init {init.deployment} from {rec.box_id} refused: {e.code}")
            return {"kind": "refusal", "code": e.code, "deployment": init.deployment}
        entry = state.get_deployment(init.deployment)
        if entry is None:
            state.put_deployment(
                init.deployment,
                {
                    "target": init.target,
                    "state": "initialized",
                    "app_dir": init.app_dir,
                    "box": rec.box_id,
                    "created_at": init.created_at,
                },
            )
            return {"kind": "adopted", "deployment": init.deployment}
        if entry.get("app_dir") != init.app_dir:
            log(f"init {init.deployment} from {rec.box_id} refused: deployment-moved")
            return {"kind": "refusal", "code": "deployment-moved", "deployment": init.deployment}
        return None

    def _check(self, rec: registry.BoxRecord, p: exchange.Proposal) -> None:
        """Design 5.2's refusals, before any render: the deployment must be known, a deploy's app_dir must be inside
        the box's roots and be the one the index recorded, and the box may keep at most 3 plans waiting."""
        entry = state.get_deployment(p.deployment)
        if entry is None:
            raise GpuboxError(
                "preflight",
                "unknown-deployment",
                f"{p.deployment} isn't a deployment gpubox knows",
                "run gpubox init inside the box first; gpubox adopts it on the next render",
            )
        if p.command == "deploy":
            safe_read.confine(p.app_dir, rec.roots)
            if entry.get("app_dir") != p.app_dir:
                raise GpuboxError(
                    "preflight",
                    "deployment-moved",
                    f"{p.deployment} was initialized in another directory",
                    "deploy it from the directory gpubox init made it in, or gpubox init a new deployment here",
                )
        now = self.clock()
        waiting = [
            r
            for r in consent.list_pending(now)
            if r.get("source") == f"box:{rec.box_id}"
            and consent.effective_status(r, now) == "pending"
            and (r["deployment"], r["command"]) != (p.deployment, p.command)
        ]
        if len(waiting) >= MAX_PENDING:
            raise GpuboxError(
                "preflight",
                "too-many-pending",
                f"this agent box already has {len(waiting)} plans waiting for approval",
                "approve or refuse the waiting plans in the gpubox tab first",
            )

    def _render(self, rec: registry.BoxRecord, p: exchange.Proposal) -> dict:
        dep, cmd, agent_h, source = p.deployment, p.command, p.agent_plan_hash, f"box:{rec.box_id}"
        em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
        try:
            self._check(rec, p)
        except GpuboxError as e:
            em.emit("consent", "failed", {"plan_hash": agent_h, "agent_plan_hash": agent_h, "source": source}, error=e)
            return {"kind": "refusal", "code": e.code, "deployment": dep}
        em.emit("plan", "started", {"command": cmd, "agent_plan_hash": agent_h})
        try:
            user = load_user()
            if cmd in targets.FROM_DEPLOYED:
                cfg = targets.config_for(cmd, dep)
            else:
                cfg = load_app(Path(p.app_dir) / APP_FILE, roots=rec.roots)
                if cfg.deployment != dep:  # design 5.2: the gpubox.toml (box-writable) must name the proposal's deployment
                    raise GpuboxError(
                        "preflight",
                        "proposal-mismatch",
                        f"the proposal is for {dep}, but {shown(p.app_dir)}/gpubox.toml names {shown(cfg.deployment)}",
                        "run the command again from the deployment's own directory",
                    )
            art: dict = {}
            doc = targets.make_plan(
                cmd,
                cfg,
                user,
                region=resolve_region(None, cfg, user),
                app_dir=Path(p.app_dir) if cmd == "deploy" else None,
                artifacts=art,
            )
            snap = snapshot.store(art["bundle"]) if "bundle" in art else None
        except Exception as e:
            if isinstance(e, GpuboxError) and e.code == "sso-expired":
                self.banner = SSO_BANNER
            terminal.end_failed(em, "plan", e, {"command": cmd, "agent_plan_hash": agent_h})
            if not isinstance(e, GpuboxError):
                log("".join(traceback.format_exception(type(e), e, e.__traceback__)))
            return {"kind": "failed", "code": getattr(e, "code", "internal"), "deployment": dep}
        self.banner = None
        em.emit(
            "plan",
            "succeeded",
            {"command": cmd, "plan_hash": doc["plan_hash"], "resources": len(doc["resources"]), "agent_plan_hash": agent_h},
        )
        pend = consent.write_pending(doc, self.clock(), source=source, agent_plan_hash=agent_h, snapshot=snap)
        if pend["status"] == "applying":
            err = GpuboxError(
                "preflight", "applying", f"{dep}'s {cmd} is being applied now", f"follow it: gpubox events --follow -d {dep}"
            )
            em.emit("consent", "failed", {"plan_hash": doc["plan_hash"], "agent_plan_hash": agent_h}, error=err)
            return {"kind": "refusal", "code": "applying", "deployment": dep}
        em.emit(
            "consent",
            "needs-approval",
            {
                "plan_hash": doc["plan_hash"],
                "agent_plan_hash": agent_h,
                "matches": bool(pend["matches"]),
                "expires_at": pend["expires_at"],
                "approve_at": list(consent.APPROVE_AT),
                "source": source,
                "boundary": boundary_for(rec),
            },
        )
        return {"kind": "rendered", "deployment": dep, "plan_hash": doc["plan_hash"]}


class BrokerLoop:
    """Renderer.tick every POLL_S in a daemon thread. A tick that raises is logged and the loop goes on: one bad
    outbox never stops the broker."""

    def __init__(self, renderer: Renderer) -> None:
        self.renderer, self._stop, self._thread = renderer, threading.Event(), None

    def start(self) -> BrokerLoop:
        self._thread = threading.Thread(target=self._run, name="gpubox-broker", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.renderer.tick()
            except Exception as e:
                log("tick failed: " + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
            self._stop.wait(POLL_S)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10)
```

- [ ] **Step 4: Map an expired SSO token to `sso-expired`**

In `src/gpubox/targets/sagemaker/aws.py` `_aws_error`, before the final `return`:

```python
    if isinstance(e, (SSOTokenLoadError, UnauthorizedSSOTokenError, TokenRetrievalError)):
        return GpuboxError(
            "preflight",
            "sso-expired",
            f"{what}: the AWS sign-in (IAM Identity Center) has expired",
            "run aws sso login --profile <your profile> in your own terminal, never inside the agent box",
        )
```

(import the three from `botocore.exceptions`).

- [ ] **Step 5: The UI as broker**

In `src/gpubox/ui/server.py`:
- `write_redirect`: `path = state.ensure_private() / f"ui-{port}.html"` (design 6 change 1). Nothing else in it changes.
- `ERROR_STATUS` gains `"stale-nonce": 409, "replayed": 409, "too-many-pending": 409`.
- `build_app(launch, sessions=None, renderer=None)`. `UiServer.__init__(self, port: int = 0, renderer=None)` stores `self.renderer = renderer` and passes it to `build_app`.
- `list_consent` adds these keys to each item: `"nonce": rec.get("nonce")`, `"source": rec.get("source", "unboxed-process")`, `"matches": rec.get("matches")`, `"agent_plan_hash": rec.get("agent_plan_hash")`, `"boundary": broker.boundary_of_source(rec.get("source"))`. It returns `{"v": 1, "pending": items, "banner": renderer.banner if renderer is not None else None}`.
- `decide`: the body check and the claim become:

```python
        if (
            not isinstance(body, dict)
            or not isinstance(body.get("approve"), bool)
            or not isinstance(body.get("nonce"), str)
        ):
            return _deny(
                400, "bad-request", 'the body must be {"approve": true|false, "nonce": "...", "mfa_code"?: "..."}', ""
            )
        if consumed.has(h, body["nonce"]):
            return _deny(409, "replayed", f"plan {h[:12]} was already applied", "re-run the command to make a fresh plan")
```

and `consent.refuse(dep, h, via="ui", nonce=body["nonce"])`, `consent.begin_apply(dep, h, via="ui", mfa_code=mfa_code, nonce=body["nonce"])`. Import `from gpubox import consumed` and `from gpubox.box import broker`.

In `src/gpubox/consent.py`, `refuse` gains `nonce: str | None = None`. It checks the nonce like `_approvable` does, after the status check:

```python
        if nonce is not None and not hmac.compare_digest(nonce.encode(), str(rec.get("nonce", "")).encode()):
            raise GpuboxError(
                "preflight", "stale-nonce", f"plan {h[:12]} was rendered again since this page loaded", "reload the page"
            )
```

- [ ] **Step 6: `gpubox ui` is the broker, or attaches to it**

Replace `ui` in `src/gpubox/cli.py`:

```python
@app.command()
@with_globals
def ui(
    port: Annotated[int, typer.Option("--port", help="Loopback port; 0 picks a free one.")] = 0,
    open_: Annotated[bool, typer.Option("--open", help="Open the gpubox tab (the running one's, if any).")] = False,
    print_: Annotated[bool, typer.Option("--print", help="Print the tab's tokenized link; open no browser.")] = False,
    *,
    g: Globals,
) -> None:
    """The local dashboard and consent page, on 127.0.0.1 only. It is the broker: it renders your agent box's
    proposals. A second `gpubox ui` attaches to the running one."""
    import webbrowser

    from gpubox.box import broker
    from gpubox.ui.server import APPLIES, UiServer, write_redirect

    with handle(g, "ui"):
        side.require_human("ui")
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise GpuboxError(
                "preflight",
                "no-tty",
                "gpubox ui hands out an approval link, so it starts only from a person's terminal",
                "run gpubox ui yourself in a terminal; an agent waits with gpubox events --follow",
            )
        lock = broker.BrokerLock()
        if not lock.acquire():
            info = broker.wait_running(5)
            if info is None:
                raise GpuboxError(
                    "preflight", "broker-starting", "another gpubox ui is starting", "run gpubox ui --open again"
                )
            _attach(info, print_=print_)
            return
        renderer = broker.Renderer()
        loop = broker.BrokerLoop(renderer)
        try:
            srv = UiServer(port, renderer=renderer)
            url, hung_up = srv.launch.url(), []
            with terminal.interrupt_on_hangup(on_signal=hung_up.append):
                redirect = None
                try:
                    redirect = write_redirect(url, srv.launch.port)
                    lock.publish(port=srv.launch.port, url=url)
                    loop.start()
                    typer.echo(
                        f"gpubox ui is listening on 127.0.0.1:{srv.launch.port} only. Open this link "
                        "(it holds this launch's token; don't share it):",
                        err=True,
                    )
                    typer.echo(url, err=True)
                    for line in _playground_links(state.load_index(), srv.launch.port):
                        typer.echo(line, err=True)
                    if not print_:
                        webbrowser.open(redirect.as_uri())  # the token stays out of the browser's argv
                    srv.run()
                except KeyboardInterrupt:
                    pass
                finally:
                    loop.stop()
                    if redirect is not None:
                        redirect.unlink(missing_ok=True)
            running = [t for t in list(APPLIES) if t.is_alive()]
            if running:
                if hung_up:  # the process is going away: each apply ends as a CLI apply does, with its terminal event
                    terminal.interrupt_threads(running)
                with contextlib.suppress(OSError):  # a hung-up terminal can't show it
                    typer.echo(
                        f"waiting for {len(running)} running apply to finish (follow it with gpubox events --follow)",
                        err=True,
                    )
                for t in running:
                    t.join()
        finally:
            lock.release()
            attached = [s for s in broker.live_sessions() if s["pid"] != os.getpid()]
            if attached:  # Task 15: each attached gpubox agent takes the lock over and opens its own tab
                with contextlib.suppress(OSError):
                    typer.echo(
                        f"{len(attached)} gpubox agent session(s) used this tab; gpubox agent takes approvals over "
                        "and opens its own gpubox tab",
                        err=True,
                    )


def _attach(info: dict, *, print_: bool) -> None:
    """Review Focus 1: a second `gpubox ui` (or `gpubox ui --open` while `gpubox agent` runs) uses the running
    broker's tab. It never starts a second render loop."""
    import webbrowser

    typer.echo(f"gpubox ui is already running on 127.0.0.1:{info['port']} (pid {info['pid']}).", err=True)
    if print_:
        typer.echo(info["url"], err=True)
        return
    redirect = state.private_root() / f"ui-{info['port']}.html"
    webbrowser.open(redirect.as_uri())
    typer.echo("opened its tab.", err=True)
```

The command takes `open_` for the design's `gpubox ui --open`. It opens the tab by default, and `--print` stops the opening.

- [ ] **Step 7: Keep the existing UI tests on the new contract**

In `tests/local/test_ui.py`:

```python
def post(c, srv, path, body, **headers):
    h = {"origin": f"http://127.0.0.1:{srv.launch.port}", CSRF_HEADER: srv.launch.csrf, **headers}
    parts = path.strip("/").split("/")
    if parts[:2] == ["api", "consent"] and len(parts) == 4 and isinstance(body, dict) and "nonce" not in body:
        try:
            body = {**body, "nonce": consent.load_pending(parts[2], parts[3])[1]["nonce"]}
        except GpuboxError:
            pass  # no record: the test checks the 404
    return c.post(path, json=body, headers=h)
```

`test_cli_ui_on_a_tty_serves_and_keeps_the_token_out_of_argv`: `c.get("/api/consent").json()["pending"] == []`, and `assert redirect.parent == gpubox_home / ".gpubox" / "private"`. A test that posts an `{"approve": ...}` body without a nonce now gets a 400 only where it tests the body check. Update its expected message to the new text.

- [ ] **Step 8: Run the tests**

Run: `uv run --group dev pytest tests/local/test_exchange.py tests/local/test_ui.py tests/unit/test_consent_records.py -v`
Expected: PASS.

- [ ] **Step 9: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 10: Commit (the controller commits)**

```bash
git add src/gpubox/box/broker.py src/gpubox/ui/server.py src/gpubox/cli.py src/gpubox/consent.py \
  src/gpubox/targets/sagemaker/aws.py tests/local/test_exchange.py tests/local/test_ui.py
git commit -m "feat(p6): the broker renders box proposals, one broker per user, nonce-bound approvals"
```

---

### Task 13: `gpubox approve`

The terminal approval path (design 2.2 step 3, 2.4). In a terminal outside the box, it shows one pending plan, the oldest first. It prints the summary with every agent-controlled string escaped. It then applies the plan in that process after `yes`. When `RequireMfa` is set, it asks for the MFA code after `yes`. It refuses on the agent side, without a TTY, and (Q13) on macOS while a box runs until S2 passes. The live box sessions decide whether a box runs (`broker.live_sessions()`, Task 12), never `broker.json`'s `agent` flag. A `gpubox agent` that attached to an already-running `gpubox ui` leaves that flag `False`. `via` stays `tty`. A plan stays approvable here after the agent and its broker exit (design 2.2 step 5, R67).

**Files:**
- Create: `src/gpubox/box/macos.py`, the S2 gate. Task 21 adds the S3 gate and keychain detection.
- Modify: `src/gpubox/cli.py`: add the `approve` command, and add it to `MUTATING`.
- Test: `tests/local/test_approve.py`, `tests/local/test_agent_side_cli.py` (10.1-7: `approve` exits `agent-side`), `tests/unit/test_macos_gates.py`

**Interfaces:**
- Consumes: `consent.list_pending`, `effective_status`, `begin_apply(..., nonce=)`, `consume(..., via=)`, `summary` (Task 11). `escape.shown` (Task 2). `side.require_human` (Task 5). `broker.live_sessions()`, `broker.BoxSession` (Task 12).
- Produces:
  - CLI `gpubox approve [-d <id>] [--command deploy|stop|start|down]`: exit 0 after the apply, 10 on a refusal (`no-pending-plan`, `agent-side`, `no-tty`, `browser-only`), 3 never.
  - `macos.PLATFORM: str`, `macos.S2_PASSED: bool = False`, `macos.S3_PASSED: bool = False`, `macos.terminal_approval_allowed(sessions: list[dict]) -> bool` (False on macOS before S2 while any live session has `box != "none"`), `macos.require_terminal_approval(sessions: list[dict] | None = None) -> None` (it raises `browser-only`, and `None` means it reads `broker.live_sessions()`).
  - `cli.shown_summary(rec: dict) -> str` (Task 17 replaces its body with the 5.5 view).

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_macos_gates.py
"""Q13: on macOS, approval is browser-only while a box runs, until spike S2 passes (design 2.2 step 3)."""

import pytest

from gpubox.box import macos
from gpubox.errors import GpuboxError


BOXED = {"v": 1, "box_id": "proj-0a1b2c", "box": "srt", "pid": 1, "started_at": "x"}


@pytest.mark.parametrize(
    ("platform", "s2", "sessions", "allowed"),
    [
        ("linux", False, [BOXED], True),
        ("darwin", False, [], True),  # no gpubox agent runs
        ("darwin", False, [{**BOXED, "box": "none"}], True),  # gpubox agent --box none: no box to reach a terminal
        ("darwin", False, [BOXED], False),
        ("darwin", True, [BOXED], True),
    ],
)
def test_terminal_approval_on_macos_waits_for_s2(monkeypatch, platform, s2, sessions, allowed):
    monkeypatch.setattr(macos, "PLATFORM", platform)
    monkeypatch.setattr(macos, "S2_PASSED", s2)
    assert macos.terminal_approval_allowed(sessions) is allowed


def test_the_refusal_names_the_browser(monkeypatch):
    monkeypatch.setattr(macos, "PLATFORM", "darwin")
    monkeypatch.setattr(macos, "S2_PASSED", False)
    with pytest.raises(GpuboxError) as e:
        macos.require_terminal_approval(sessions=[BOXED])
    assert e.value.code == "browser-only" and "gpubox ui --open" in e.value.fix


def test_a_box_that_attached_to_a_running_ui_still_blocks_terminal_approval(monkeypatch, gpubox_home):
    """R14 and Q13: `gpubox agent` attached to a `gpubox ui` that was already running, so broker.json says
    agent=False. Its live session record still makes approval browser-only on macOS before S2. (Task 15's
    test_an_attached_agent_box_blocks_terminal_approval runs the same with real processes.)"""
    from gpubox.box import broker

    monkeypatch.setattr(macos, "PLATFORM", "darwin")
    monkeypatch.setattr(macos, "S2_PASSED", False)
    lock = broker.BrokerLock()
    assert lock.acquire()  # the standalone gpubox ui
    try:
        lock.publish(port=1, url="http://127.0.0.1:1/?token=x", agent=False)
        macos.require_terminal_approval()  # no box yet: allowed
        with broker.BoxSession("proj-0a1b2c", "srt"):  # the attached gpubox agent's box
            with pytest.raises(GpuboxError) as e:
                macos.require_terminal_approval()
            assert e.value.code == "browser-only"
        macos.require_terminal_approval()  # the box exited: allowed again
    finally:
        lock.release()
```

```python
# tests/local/test_approve.py
"""`gpubox approve` (design 2.2 step 3, 5.4 step 7) on a real pty: one plan, oldest first, escaped, applied in this
process after "yes". The temp HOME has no AWS credentials, so the apply stops at the operator assume after the
re-render matched; that proves it applies here and consumes the plan."""

import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

from gpubox import consent, consumed, state, targets
from gpubox.config import load_user
from gpubox.events import read_events
from gpubox.targets.sagemaker.target import config_for
from tests.helpers import DEP, deployed

REPO = Path(__file__).resolve().parents[2]
OTHER = "other-0a1b2c"


def _pending_stop(dep: str, home: Path) -> dict:
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\nstack = "gpubox"\n')
    state.put_deployment(dep, {"target": "sagemaker", "state": "serving", "app_dir": str(home / dep)})
    deployed(dep)
    doc = targets.make_plan("stop", config_for("stop", dep), load_user(), region="us-east-1")
    return consent.write_pending(doc)


def _approve_on_pty(home: Path, answer: bytes, *args: str) -> tuple[int, str]:
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "approve", *args],
        cwd=REPO,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "HOME": str(home), "AWS_EC2_METADATA_DISABLED": "true"},
        close_fds=True,
    )
    os.close(slave)
    buf, sent, deadline = b"", False, time.time() + 60
    try:
        while p.poll() is None and time.time() < deadline:
            if select.select([master], [], [], 0.2)[0]:
                try:
                    buf += os.read(master, 4096)
                except OSError:
                    break
                if not sent and b'Type "yes"' in buf:
                    os.write(master, answer)
                    sent = True
        rc = p.wait(30)
        while select.select([master], [], [], 0.1)[0]:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
    finally:
        os.close(master)
    return rc, buf.decode(errors="replace")


def test_approve_applies_the_oldest_plan_after_yes(gpubox_home):
    first = _pending_stop(DEP, gpubox_home)
    _pending_stop(OTHER, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, b"yes\n")
    assert f"gpubox stop {DEP}" in out and "1 more plan waits" in out
    assert rc == 10  # the operator assume failed: no credentials in the temp HOME
    e = [x for x in read_events(state.events_path(DEP)) if x["phase"] == "consent"]
    assert [(x["status"], x["detail"].get("via")) for x in e[-2:]] == [("succeeded", "tty"), ("failed", None)]
    assert not consent.pending_path(DEP, first["plan_hash"]).exists()
    assert consumed.has(first["plan_hash"], first["nonce"])
    assert len(consent.list_pending()) == 1  # the other plan still waits


def test_no_refuses_and_anything_else_leaves_it_waiting(gpubox_home):
    rec = _pending_stop(DEP, gpubox_home)
    rc, out = _approve_on_pty(gpubox_home, b"maybe\n")
    assert rc == 0 and "still waits" in out and consent.pending_path(DEP, rec["plan_hash"]).exists()
    rc, _ = _approve_on_pty(gpubox_home, b"no\n")
    assert rc == 10 and not consent.pending_path(DEP, rec["plan_hash"]).exists()
    assert read_events(state.events_path(DEP))[-1]["error"]["code"] == "refused"


def test_agent_controlled_strings_are_escaped(gpubox_home):
    rec = _pending_stop(DEP, gpubox_home)
    _, stored = consent.load_pending(DEP, rec["plan_hash"])
    rlo = chr(0x202E)
    for key in ("resources", "requests"):  # as if the render had carried it (the view lists requests, Task 17)
        stored["plan"][key][0]["name"] = f"gpubox-{DEP}{rlo}txt.exe"
    state.atomic_write_json(consent.pending_path(DEP, rec["plan_hash"]), stored)
    _, out = _approve_on_pty(gpubox_home, b"maybe\n")
    assert rlo not in out and "\\u{202E}" in out


def test_a_box_plan_stays_approvable_after_the_agent_and_its_broker_exit(gpubox_home):
    """R67 (design 2.2 step 5): the agent exited, so no broker and no box session runs. Its pending plan is still
    shown and applied here; the apply goes on to the operator assume (which fails: no credentials), never to a
    broker or box error."""
    from gpubox.box import broker

    rec = _pending_stop(DEP, gpubox_home)
    _, stored = consent.load_pending(DEP, rec["plan_hash"])
    stored["source"] = "box:proj-0a1b2c"  # proposed from a box that has since gone
    state.atomic_write_json(consent.pending_path(DEP, rec["plan_hash"]), stored)
    assert broker.running() is None and broker.live_sessions() == []
    rc, out = _approve_on_pty(gpubox_home, b"yes\n")
    assert f"gpubox stop {DEP}" in out and rc == 10
    e = [x for x in read_events(state.events_path(DEP)) if x["phase"] == "consent"]
    assert e[-2]["status"] == "succeeded" and e[-1]["error"]["code"] not in {"broker-gone", "agent-side", "no-box"}
    assert consumed.has(rec["plan_hash"], rec["nonce"])


def test_approve_needs_a_tty_and_a_plan(gpubox_home):
    p = subprocess.run(
        [sys.executable, "-m", "gpubox", "approve"],
        cwd=REPO,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env={**os.environ, "HOME": str(gpubox_home)},
        timeout=60,
    )
    assert p.returncode == 10 and b"no-tty" in p.stderr
    rc, out = _approve_on_pty(gpubox_home, b"yes\n")
    assert rc == 10 and re.search(r"no-pending-plan", out)
```

Add to `tests/local/test_agent_side_cli.py`:

```python
def test_approve_refuses_on_the_agent_side(agent):
    lay, run = agent
    before = tree_digest(lay.state)
    r = run("approve")
    assert r.returncode == 10 and b"agent-side" in r.stderr
    assert tree_digest(lay.state) == before
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_macos_gates.py tests/local/test_approve.py -v`
Expected: FAIL with `ImportError: cannot import name 'macos'` and `No such command 'approve'`.

- [ ] **Step 3: Write the macOS gate**

```python
# src/gpubox/box/macos.py
"""The macOS gates (P6 design 2.2 step 3, 4.4, Q13). Until spike S2 passes, a boxed process on macOS may reach other
terminals, so while `gpubox agent` runs, approval is browser-only. Task 21 records S2 and S3's results here."""

from __future__ import annotations

import sys

from gpubox.errors import GpuboxError

PLATFORM = sys.platform
S2_PASSED = False  # the agent's TUI works with allowPty off, and no boxed process reaches another /dev/ttys*
S3_PASSED = False  # a boxed process can't read keychain items through securityd


def terminal_approval_allowed(sessions: list[dict]) -> bool:
    """`sessions` are the live `gpubox agent` records (broker.live_sessions()): whether the agent owns the broker
    or attached to a running `gpubox ui`, its box counts. A `--box none` agent has no box to reach a terminal."""
    return PLATFORM != "darwin" or S2_PASSED or not [s for s in sessions if s.get("box") != "none"]


def require_terminal_approval(sessions: list[dict] | None = None) -> None:
    if sessions is None:
        from gpubox.box import broker

        sessions = broker.live_sessions()
    if not terminal_approval_allowed(sessions):
        raise GpuboxError(
            "preflight",
            "browser-only",
            "on macOS, while gpubox agent runs, plans are approved in the browser only (a boxed process may reach "
            "other terminals until gpubox's macOS check passes)",
            "approve in the gpubox tab; reopen it with gpubox ui --open",
        )
```

- [ ] **Step 4: Write the `approve` command**

In `src/gpubox/cli.py`, add `"approve"` to `MUTATING` and import `from gpubox.escape import shown`:

```python
def shown_summary(rec: dict) -> str:
    """The plan summary `gpubox approve` prints, every line through the one escaper (N6). Task 17 replaces this with
    the 5.5 view the consent page shows."""
    return "\n".join(shown(line) for line in consent.summary(rec["plan"]).splitlines()) + "\n"


@app.command()
@with_globals
def approve(
    command: Annotated[
        str | None, typer.Option("--command", help="Only plans for this command: deploy, stop, start or down.")
    ] = None,
    *,
    g: Globals,
) -> None:
    """Approve one pending plan in this terminal, outside the agent box: the oldest first. Type "yes" to apply it,
    "no" to refuse it; anything else leaves it waiting."""
    with handle(g, "approve") as run:
        err_console = g.console(stderr=True)  # handle()'s own err_console is local to it
        side.require_human("approve")
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise GpuboxError(
                "preflight",
                "no-tty",
                "gpubox approve asks a person to type yes, so it runs only in a person's terminal",
                "run it yourself, in a terminal outside the agent box, or approve in the gpubox tab",
            )
        from gpubox.box import macos

        macos.require_terminal_approval()
        now = datetime.now(timezone.utc)
        waiting = [
            r
            for r in consent.list_pending(now)
            if consent.effective_status(r, now) == "pending"
            and (g.deployment is None or r["deployment"] == g.deployment)
            and (command is None or r["command"] == command)
        ]
        if not waiting:
            raise GpuboxError(
                "preflight",
                "no-pending-plan",
                "no plan waits for approval" + (f" for {g.deployment}" if g.deployment else ""),
                "ask your agent to run the command again (it proposes a plan), then run gpubox approve",
            )
        rec, more = waiting[0], len(waiting) - 1
        dep, h = rec["deployment"], rec["plan_hash"]
        run.deployment = dep
        err_console.print(shown_summary(rec), markup=False, end="")
        if more:
            err_console.print(f"  ({more} more plan{'s wait' if more > 1 else ' waits'} after this one)", markup=False)
        typer.echo('Type "yes" to apply this plan, "no" to refuse it: ', err=True, nl=False)
        answer = sys.stdin.readline().strip()
        if answer == "no":
            consent.refuse(dep, h, via="tty", nonce=rec["nonce"])
            raise GpuboxError("preflight", "refused", "you refused the plan", "nothing changed")
        if answer != "yes":
            typer.echo("nothing changed; the plan still waits.", err=True)
            return
        em = Emitter(dep, path=state.events_path(dep), json_out=g.json_out, console=g.console())
        target, terminal_phase = targets.get(rec["target"]), TERMINAL_PHASE.get(rec["command"], "ready")
        with terminal.interrupt_on_hangup(), consent.ApplyLock(dep):
            approval, rec = consent.begin_apply(dep, h, via="tty", nonce=rec["nonce"])
            step = "consent"
            try:
                if load_user().aws.mfa_serial:  # after yes, as today's TTY path (design 2.2 step 3)
                    approval = dataclasses.replace(approval, mfa_code=_mfa_code(), mfa_prompt=_mfa_code)
                step = terminal_phase
                result = (target.teardown if rec["command"] == "down" else target.apply)(rec["plan"], approval, em)
            except BaseException as e:
                terminal.end_failed(em, terminal_phase, e, step=step)
                raise
            finally:
                consent.consume(dep, h, via="tty")
        em.result(result)
        _done(g, result)
```

Import `datetime`, `timezone` from `datetime` if `cli.py` doesn't already.

- [ ] **Step 5: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_macos_gates.py tests/local/test_approve.py tests/local/test_agent_side_cli.py -v`
Expected: PASS.

- [ ] **Step 6: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 7: Commit (the controller commits)**

```bash
git add src/gpubox/box/macos.py src/gpubox/cli.py tests/unit/test_macos_gates.py tests/local/test_approve.py \
  tests/local/test_agent_side_cli.py
git commit -m "feat(p6): gpubox approve: one plan, oldest first, escaped, applied after yes; the macOS S2 gate"
```

---

### Task 14: Box credentials, and a broker that goes away

The box's only AWS identity (design 4.1, 4.6). The box gets `exchange/<box-id>/agent/aws/config` with one `credential_process = /bin/cat <abs creds.json>` profile. The broker mints `creds.json` as `gpubox-agent` (900 s, `RoleSessionName=gpubox-agent-<box-id>`), and rewrites it atomically every 5 minutes. The box also gets its own `config.toml` (region and stack, G2). On the agent side, an expired `creds.json` is `agent-credentials-expired` before any AWS call. An in-box follow then ends instead of hanging (G7, Review Focus 4).

**Files:**
- Create: `src/gpubox/box/creds.py`
- Modify: `src/gpubox/targets/sagemaker/aws.py` (`connect_agent`'s agent branch checks the box session first), `src/gpubox/cli.py:592-612` (`events --follow` on the agent side gets `creds.agent_idle`)
- Test: `tests/unit/test_box_creds.py`, `tests/local/test_agent_side_cli.py`, `tests/aws/test_t2_p6_creds.py` (T2, $0)

**Interfaces:**
- Consumes: `BoxLayout` (Task 1), `aws.assume` / `source_session` / `read_stack` (Task 9), `side.box_layout()` (Task 5), `consent.TTL`.
- Produces:
  - `creds.SESSION_S = 900`, `creds.REFRESH_S = 300`, `creds.MIN_LEFT_S = 600`, `creds.GONE_AFTER_S = 90`
  - `creds.process_doc(c: dict) -> dict` (STS `Credentials` to the credential_process JSON), `creds.write_creds(lay, doc) -> None`, `creds.write_profile(lay, *, region: str) -> None`, `creds.write_user_config(lay, *, region: str, stack: str) -> None`
  - `creds.mint(source, *, role_arn: str, box_id: str, region: str) -> dict`
  - `creds.left_s(doc: dict, now: datetime) -> float`
  - `creds.Refresher(lay, mint: Callable[[], dict], *, every_s: float = REFRESH_S, wait: Callable[[float], bool] | None = None)` with `start()`, `stop()`, `refresh()`, `last_error` (`wait` returns True to stop. The default is the stop event's `wait`, and a test passes a fake clock's)
  - `creds.box_expiry(lay) -> datetime | None`, `creds.require_live(lay, now=None) -> None` (raises `agent-credentials-expired`), `creds.agent_idle(dep: str) -> Callable[[], None]` (raises `agent-credentials-expired` or `broker-gone`)

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_box_creds.py
"""Design 4.1 and 4.6 on real files: the box profile, creds.json in credential_process format, the refresh schedule
that keeps at least 10 minutes left (Review Focus 4), and the agent side's own end once the broker is gone (G7)."""

import json
import stat
from datetime import datetime, timedelta, timezone

import pytest

from gpubox.box import creds, housekeeping
from gpubox.box.layout import BoxLayout
from gpubox.errors import GpuboxError

T0 = datetime(2026, 10, 13, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def lay(gpubox_home):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    return lay


def _doc(expires: datetime) -> dict:
    return creds.process_doc(
        {"AccessKeyId": "ASIAEXAMPLE", "SecretAccessKey": "s", "SessionToken": "t", "Expiration": expires}
    )


def test_the_profile_is_one_cat_and_a_region(lay):
    creds.write_profile(lay, region="us-east-1")
    text = lay.aws_config.read_text()
    assert text == f"[default]\ncredential_process = /bin/cat {lay.creds}\nregion = us-east-1\n"
    assert lay.creds.is_absolute() and "~" not in text
    creds.write_user_config(lay, region="us-east-1", stack="gpubox")
    assert lay.user_config.read_text() == '[aws]\nregion = "us-east-1"\nstack = "gpubox"\n'  # no profile, no MFA


def test_creds_json_is_the_process_format_and_written_atomically(lay):
    creds.write_creds(lay, _doc(T0 + timedelta(seconds=900)))
    doc = json.loads(lay.creds.read_text())
    assert set(doc) == {"Version", "AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration"}
    assert doc["Version"] == 1 and doc["Expiration"] == "2026-10-12T10:15:00Z"
    assert stat.S_IMODE(lay.creds.stat().st_mode) == 0o600
    assert not [p for p in lay.agent_dir.iterdir() if p.name.startswith(".")]  # no temp file left


def _beats(lay, every_s: float, beats: int) -> list[float]:
    """Run Refresher's own loop on a fake clock: what creds.json has left at the last instant before each beat."""
    clock = {"now": T0}
    left: list[float] = []

    def mint() -> dict:
        return _doc(clock["now"] + timedelta(seconds=creds.SESSION_S))

    def wait(s: float) -> bool:
        doc = json.loads(lay.creds.read_text())
        left.append(creds.left_s(doc, clock["now"] + timedelta(seconds=s)))  # the worst moment: just before the beat
        clock["now"] += timedelta(seconds=s)
        return len(left) >= beats

    r = creds.Refresher(lay, mint, every_s=every_s, wait=wait)
    r.refresh()  # what start() does first
    r._run()  # the thread's loop, run inline
    return left


def test_refresher_keeps_ten_minutes_left(lay):
    """Review Focus 4: minted every REFRESH_S with SESSION_S each, so whatever the SDK reads, at any moment of an hour,
    has at least MIN_LEFT_S left. The control: a beat slower than SESSION_S - MIN_LEFT_S breaks the margin."""
    left = _beats(lay, creds.REFRESH_S, 3600 // int(creds.REFRESH_S))
    assert len(left) == 12 and min(left) >= creds.MIN_LEFT_S
    assert min(_beats(lay, creds.SESSION_S - creds.MIN_LEFT_S + 60, 3)) < creds.MIN_LEFT_S


def test_expired_box_credentials_are_agent_credentials_expired(lay):
    creds.write_creds(lay, _doc(T0 + timedelta(seconds=900)))
    creds.require_live(lay, now=T0 + timedelta(seconds=899))
    with pytest.raises(GpuboxError) as e:
        creds.require_live(lay, now=T0 + timedelta(seconds=900))
    assert e.value.code == "agent-credentials-expired" and "gpubox agent" in e.value.fix
    lay.creds.unlink()
    with pytest.raises(GpuboxError) as e:
        creds.require_live(lay, now=T0)
    assert e.value.code == "agent-credentials-expired"
```

Add to `tests/local/test_agent_side_cli.py`:

```python
def _expired(lay):
    from gpubox.box import creds

    creds.write_profile(lay, region="us-east-1")
    creds.write_creds(lay, creds.process_doc({"AccessKeyId": "ASIAEXAMPLE", "SecretAccessKey": "s",
                                              "SessionToken": "t", "Expiration": datetime(2020, 1, 1, tzinfo=timezone.utc)}))


def test_expired_box_credentials_end_status_cleanly(agent):
    """Review Focus 4: once the broker is gone, in-box commands say so, never with a botocore traceback."""
    lay, run = agent
    _expired(lay)
    r = run("status", "-d", DEP, "--json")
    assert r.returncode == 10, r.stderr.decode()
    assert json.loads(r.stdout.decode().strip().splitlines()[-1])["error"]["code"] == "agent-credentials-expired"
    assert b"Traceback" not in r.stderr


def test_agent_side_follow_ends_when_the_broker_is_gone(agent):
    """Review Focus 4 / G7: the latest needs-approval expired 90 s ago and nothing came after it: the broker that
    would have expired it is gone, so the follow ends with broker-gone instead of hanging."""
    from gpubox.box import creds
    from gpubox.events import Emitter

    lay, run = agent
    creds.write_profile(lay, region="us-east-1")
    creds.write_creds(lay, creds.process_doc({"AccessKeyId": "ASIAEXAMPLE", "SecretAccessKey": "s",
                                              "SessionToken": "t",
                                              "Expiration": datetime.now(timezone.utc) + timedelta(minutes=14)}))
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "stop"})
    past = (datetime.now(timezone.utc) - timedelta(seconds=creds.GONE_AFTER_S + 30)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    em.emit("consent", "needs-approval", {"plan_hash": "a" * 64, "expires_at": past,
                                          "approve_at": ["gpubox ui", "gpubox approve"]})
    since = read_events(state.events_path(DEP))[-1]["ts"]
    t0 = time.monotonic()
    r = run("events", "--follow", "--since", since, "-d", DEP, "--json", timeout=60)
    assert time.monotonic() - t0 < 30
    assert r.returncode == 10 and b"broker-gone" in r.stdout + r.stderr
```

(the module imports `time`, `datetime`, `timedelta`, `timezone` and `from gpubox.events import read_events`).

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_box_creds.py tests/local/test_agent_side_cli.py -v`
Expected: FAIL with `ImportError: cannot import name 'creds' from 'gpubox.box'`

- [ ] **Step 3: Write `creds.py`**

```python
# src/gpubox/box/creds.py
"""The box's only AWS identity (P6 design 4.1, 4.6). The broker mints gpubox-agent sessions with the human's source
(900 s, RoleSessionName gpubox-agent-<box-id>) and rewrites exchange/<box-id>/agent/creds.json every 5 minutes, so
an SDK in the box always reads at least 10 minutes. The box's profile runs `/bin/cat` on that file (no Python
start per call). A copy that leaves the box works until 15 minutes after the broker stops (R-T7)."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import boto3

    from gpubox.box.layout import BoxLayout

SESSION_S = 900  # AssumeRole's minimum (test_t2_p6_creds checks 899 is refused)
REFRESH_S = 300
MIN_LEFT_S = SESSION_S - REFRESH_S  # 10 min
GONE_AFTER_S = 90  # a needs-approval this long past its expiry, with nothing after it: the broker is gone (G7)
EXPIRED_FIX = "restart the agent with gpubox agent -- <command>, or run gpubox ui in your own terminal"


def _atomic(path: Path, data: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)  # rename over the old file: a reader sees the old bytes or the new, never half


def _z(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def process_doc(c: dict) -> dict:
    """STS Credentials as the credential_process JSON (SDK process-credentials format, with Expiration)."""
    return {
        "Version": 1,
        "AccessKeyId": c["AccessKeyId"],
        "SecretAccessKey": c["SecretAccessKey"],
        "SessionToken": c["SessionToken"],
        "Expiration": _z(c["Expiration"]),
    }


def write_creds(lay: BoxLayout, doc: dict) -> None:
    _atomic(lay.creds, json.dumps(doc) + "\n")


def write_profile(lay: BoxLayout, *, region: str) -> None:
    """The box's whole AWS config: one profile, an absolute path, no `~` (SDK process credentials)."""
    _atomic(lay.aws_config, f"[default]\ncredential_process = /bin/cat {lay.creds}\nregion = {region}\n")


def write_user_config(lay: BoxLayout, *, region: str, stack: str) -> None:
    """The box's gpubox config (G2): region and stack only, never the human's profile or mfa_serial."""
    _atomic(lay.user_config, f'[aws]\nregion = "{region}"\nstack = "{stack}"\n')


def mint(source: boto3.Session, *, role_arn: str, box_id: str, region: str) -> dict:
    from botocore.exceptions import BotoCoreError, ClientError

    from gpubox.targets.sagemaker.aws import CONFIG, _aws_error

    try:
        c = source.client("sts", region_name=region, config=CONFIG).assume_role(
            RoleArn=role_arn, RoleSessionName=f"gpubox-agent-{box_id}"[:64], DurationSeconds=SESSION_S
        )["Credentials"]
    except (ClientError, BotoCoreError) as e:
        raise _aws_error(e, "assume the gpubox-agent role for the box") from e
    return process_doc(c)


def _expiration(doc: dict) -> datetime:
    return datetime.strptime(doc["Expiration"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def left_s(doc: dict, now: datetime) -> float:
    return (_expiration(doc) - now).total_seconds()


class Refresher:
    """Rewrites creds.json every `every_s` with a fresh session. A failed mint is kept in `last_error` and retried
    on the next beat; the box's session simply runs out if the source can't mint (an expired SSO session shows the
    banner in the tab, Task 12)."""

    def __init__(
        self,
        lay: BoxLayout,
        mint: Callable[[], dict],
        *,
        every_s: float = REFRESH_S,
        wait: Callable[[float], bool] | None = None,
    ) -> None:
        self.lay, self.mint, self.every_s = lay, mint, every_s
        self.last_error: GpuboxError | None = None
        self._stop, self._thread = threading.Event(), None
        self._wait = wait or self._stop.wait  # True: stop. A test passes a fake clock's wait (no sleeping)

    def refresh(self) -> None:
        try:
            write_creds(self.lay, self.mint())
            self.last_error = None
        except GpuboxError as e:
            self.last_error = e

    def start(self) -> Refresher:
        self.refresh()
        self._thread = threading.Thread(target=self._run, name="gpubox-creds", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._wait(self.every_s):
            self.refresh()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10)


def box_expiry(lay: BoxLayout) -> datetime | None:
    try:
        return _expiration(json.loads(lay.creds.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None


def require_live(lay: BoxLayout, now: datetime | None = None) -> None:
    """On the agent side, before any AWS call: a missing or expired creds.json means the broker isn't running."""
    exp = box_expiry(lay)
    if exp is None or (now or datetime.now(timezone.utc)) >= exp:
        raise GpuboxError(
            "preflight",
            "agent-credentials-expired",
            "the agent box's AWS session has ended: gpubox (the broker) isn't running",
            EXPIRED_FIX,
        )


def agent_idle(dep: str) -> Callable[[], None]:
    """The agent side's follow callback (G7), read-only: end once the box's session is gone, or once the latest
    needs-approval is GONE_AFTER_S past its expiry with nothing after it (the broker would have expired it)."""
    from gpubox import state
    from gpubox.box import side
    from gpubox.events import parse_ts, read_events

    lay = side.box_layout()

    def check() -> None:
        now = datetime.now(timezone.utc)
        if lay is not None:
            require_live(lay, now)
        lines = read_events(state.events_path(dep))
        if lines and lines[-1]["status"] == "needs-approval":
            exp = lines[-1]["detail"].get("expires_at")
            if exp and now - parse_ts(exp) > timedelta(seconds=GONE_AFTER_S):
                raise GpuboxError(
                    "preflight",
                    "broker-gone",
                    f"the plan for {dep} expired and nothing answered: gpubox (the broker) isn't running",
                    "ask the person to start gpubox ui or gpubox agent, then propose again",
                )

    return check
```

- [ ] **Step 4: Use them on the agent side**

In `aws.connect_agent`'s agent branch, make the first line `creds.require_live(side.box_layout())`, for when `side.box_layout()` is not None. Import `from gpubox.box import creds`. Catch botocore's refresh failure there too, as a second guard:

```python
    if side.is_agent():
        lay = side.box_layout()
        if lay is not None:
            creds.require_live(lay)
        session = boto3.Session(region_name=region)
        try:
            account = caller(session, region)["Account"]
        except RuntimeError as e:  # botocore: "refreshed credentials are still expired"
            raise GpuboxError("preflight", "agent-credentials-expired", str(e), creds.EXPIRED_FIX) from e
        return Aws(session, account, region, read_stack(session, user.aws.stack, region), as_operator=False)
```

In `cli.py` `events`: `on_idle = creds.agent_idle(res.deployment) if side.is_agent() else idle`.

- [ ] **Step 5: Run the T0 tests**

Run: `uv run --group dev pytest tests/unit/test_box_creds.py tests/local/test_agent_side_cli.py -v`
Expected: PASS.

- [ ] **Step 6: Write the T2 check ($0)**

```python
# tests/aws/test_t2_p6_creds.py
"""Design 4.1 for real ($0): the broker mints gpubox-agent with the conduit source at 900 s (899 is refused: 900 is
AssumeRole's minimum), the box's profile resolves through `/bin/cat creds.json`, the caller is
assumed-role/gpubox-agent/gpubox-agent-<box-id>, and a refresh keeps at least 10 minutes left."""

import time
from datetime import datetime, timezone

import boto3
import botocore.session
import pytest
from botocore.exceptions import ParamValidationError

from gpubox.box import creds, housekeeping
from gpubox.box.layout import BoxLayout
from gpubox.config import load_user
from gpubox.targets.sagemaker import aws
from tests.aws import t2 as harness


@pytest.mark.aws
def test_box_credentials_resolve_as_gpubox_agent(t2):
    user = load_user()
    source = aws.source_session(user.aws.profile, harness.REGION)
    stack = aws.read_stack(source, user.aws.stack, harness.REGION)
    lay = BoxLayout(t2.home / ".gpubox", f"t2box-{harness.run_id('c').split('-')[1]}")
    housekeeping.prepare_box(lay)
    with pytest.raises(ParamValidationError):  # botocore refuses 899 client-side, before STS (S6 recorded both)
        source.client("sts").assume_role(RoleArn=stack.agent_role_arn, RoleSessionName="x", DurationSeconds=899)
    r = creds.Refresher(
        lay, lambda: creds.mint(source, role_arn=stack.agent_role_arn, box_id=lay.box_id, region=harness.REGION),
        every_s=2,
    ).start()
    try:
        creds.write_profile(lay, region=harness.REGION)
        first = lay.creds.stat().st_mtime_ns
        time.sleep(5)
        assert lay.creds.stat().st_mtime_ns != first and r.last_error is None
        bs = botocore.session.Session()
        bs.set_config_variable("config_file", str(lay.aws_config))
        who = boto3.Session(botocore_session=bs).client("sts").get_caller_identity()
        assert f":assumed-role/gpubox-agent/gpubox-agent-{lay.box_id}" in who["Arn"]
        left = (creds.box_expiry(lay) - datetime.now(timezone.utc)).total_seconds()
        assert creds.MIN_LEFT_S <= left <= creds.SESSION_S
    finally:
        r.stop()
```

Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_p6_creds.py -v`
Expected: PASS ($0, and it creates no resource).

- [ ] **Step 7: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 8: Commit (the controller commits)**

```bash
git add src/gpubox/box/creds.py src/gpubox/targets/sagemaker/aws.py src/gpubox/cli.py tests/unit/test_box_creds.py \
  tests/local/test_agent_side_cli.py tests/aws/test_t2_p6_creds.py
git commit -m "feat(p6): box credentials (900 s, refreshed every 5 min), and an agent side that knows the broker is gone"
```

---

### Task 15: `gpubox agent`: preflight, launcher, relay, and the real-box tests

`gpubox agent -- claude` (design 2.2 step 1) builds on spike S1's results (`docs/spikes/2026-10-12-p6-spikes-part1-results.md`, on main). The command does this:

- It refuses to run inside a box.
- It checks Node, bubblewrap, socat, seccomp (architecture), the pinned srt package, a ripgrep, a stack with `gpubox-agent`, and installs outside the project.
- It resolves the agent to its real executable by absolute path. S1 showed why: a tool manager's shim reads the human's home, which the box hides, so the shim fails.
- It signs in to SSO first if needed.
- It mints the box's session.
- It starts the UI and broker. If it instead attaches to the running broker, it takes the broker over when that `gpubox ui` exits.
- It writes the policy.
- It starts the box on a pty the broker owns, with only the C8 environment, through `srt_launch.mjs`. That script uses srt as a library, because srt's CLI can't allow every public domain (Q15). Its ask callback refuses every IP literal.
- It relays the box with the clipboard filter.
- At exit it waits for applies, flushes pending input, explains a blocked user namespace (R93), and lists new `.claude/` directories.

Then come the real-box T0 tests 10.1-1, 10.1-2, 10.1-8 and the real-box half of 10.1-7. As in S1, the test judges every write on the host. Inside srt a read-denied directory is an empty writable tmpfs, so an in-box "ok" proves nothing. The test copies the probe scripts into the project, the only test tree the box can read. No test reads anything under the real `~/.aws`.

**Files:**
- Create: `src/gpubox/box/preflight.py`, `src/gpubox/box/osc_filter.py`, `src/gpubox/box/launcher.py`, `src/gpubox/box/srt_launch.mjs` (ported from S1's `tests/spike/p6/srt_open.mjs` — hatch ships every file under `src/gpubox` in the wheel)
- Modify: `src/gpubox/box/registry.py` (`BoxRecord` gains `hidden`, `extra_env`, `bedrock`, `agent`, with defaults), `src/gpubox/box/creds.py` (`write_ui_port`), `src/gpubox/cli.py` (the `agent` command — `MUTATING` gains it), `src/gpubox/ui/server.py` (`set_log_sink`, `UiServer(..., log_file=None)`), `.ruff.toml` (`[lint.per-file-ignores]` gains `"src/gpubox/box/**" = ["S404", "S603"]` and `"src/gpubox/doctor.py" = ["S404", "S603"]`, Global Constraints)
- Create (tests): `tests/local/box_runtime.py`, `tests/local/box_probe.py`, `tests/local/tty_probe.py`
- Test: `tests/unit/test_osc_filter.py`, `tests/unit/test_box_preflight.py`, `tests/unit/test_launcher_unit.py`, `tests/unit/test_srt_launch.py` (the ask callback, under Node), `tests/local/test_box_contract.py` (10.1-1), `tests/local/test_box_tty.py` (10.1-2), `tests/local/test_launcher_env.py` (10.1-8), `tests/local/test_agent_side_cli.py` (10.1-7 in the real box), `tests/local/test_broker_takeover.py`

**Interfaces:**
- Consumes: `srt.BoxSpec`, `policy_bytes`, `policy_sha256`, `check_roots` (Task 1). `env.box_env`, `C8_NAMES`, `SRT_ADDED`, `unexpected` (Task 1). `BoxLayout.run`, `tmp`, `home`, `policy` (Task 1). `housekeeping.prepare_box`, `record_absent`, `remove_empty_leftovers` (Task 4). `registry` (Task 3). `broker.BrokerLock`, `running`, `wait_running`, `Renderer`, `BrokerLoop`, `BoxSession`, `live_sessions`, `log` (Task 12). `creds.*` (Task 14). `aws.source_session`, `read_stack`, `is_legacy`, `caller`, `check_region` (Task 9). `side.require_human` (Task 5).
- Produces:
  - `preflight.SRT_VERSION = "0.0.79"`, `NODE_MIN = (22, 12)`, `ARCHES`, `APPARMOR` (the R93 line), `tools_dir() -> Path`, `srt_package() -> Path` (`$GPUBOX_SRT` if absolute, else `tools_dir()/node_modules/@anthropic-ai/sandbox-runtime`), `srt_dist() -> Path`, `srt_seccomp() -> Path`, `launcher_script() -> Path`, `node_version(node: str) -> tuple[int, int] | None`, `install_lines(os_release: dict, missing: set[str], *, platform: str) -> list[str]`, `check_arch(platform: str, machine: str) -> None`, `check(*, roots, agent: Path | None = None, platform=..., machine=...) -> None` (`unsupported-arch`, `box-missing`, `install-in-project`), `check_install(roots, extra=()) -> None`, `gpubox_installs() -> tuple[Path, ...]`, `require_boundary_stack(stack) -> None` (`stack-too-old`), `native_agent(cmd0: str) -> Path` (`agent-not-found`, `agent-shim`), `agent_installs(agent: Path) -> tuple[Path, ...]`, `bin_dirs(agent: Path) -> tuple[Path, ...]`, `ripgrep_spec(agent: Path) -> tuple[Path | None, str | None]`, `which_real(name: str) -> Path | None`, `HostFacts(host_addresses, public_ipv4, sso_regions)`, `host_facts() -> HostFacts`, `host_addresses()`, `public_ipv4()`, `sso_regions(text=None)`, `userns_blocked(output: str) -> bool`, `source_with_login(user, region) -> boto3.Session`
  - `osc_filter.OscFilter()` with `feed(data: bytes) -> bytes`, `flush() -> bytes`
  - `launcher.box_argv(node: Path, policy: Path, cmd: Sequence[str], *, dist: Path) -> list[str]`. `launcher.box_spec(rec, lay, *, agent: Path, region: str, facts: HostFacts, allowlist: bool = False, allow_domains: Sequence[str] = ()) -> srt.BoxSpec` (the one policy builder: Task 18's probe box uses it too, R87). `launcher.spawn(argv, env, cwd) -> tuple[subprocess.Popen, int]`. `launcher.relay(p, master, *, in_fd=0, out_fd=1, keep: bytearray | None = None) -> int`. `launcher.restore_terminal(in_fd: int, old) -> None`. `launcher.exit_notes(code: int, tail: bytes, *, platform: str) -> list[str]`. `launcher.BrokerHost(lock, port)` with `start()`, `stop()`. `launcher.take_over(lock, host, stop: threading.Event, *, every_s: float = 2.0) -> None`. `launcher.fresh_home(lay)`, `launcher.claude_dirs(roots) -> set[str]`, `launcher.AgentOptions`, `launcher.run_agent(opts) -> int`
  - `srt_launch.mjs`: `node srt_launch.mjs --srt=<dist> --settings=<srt.json> -- <argv...>`. `node srt_launch.mjs --decide <host>...` prints `{host: allowed}` and starts nothing
  - `BoxRecord.hidden: tuple[Path, ...] = ()`, `BoxRecord.extra_env: tuple[str, ...] = ()`, `BoxRecord.bedrock: bool = False`, `BoxRecord.agent: str = ""` (the agent executable the last launch ran — doctor's probe box builds the same policy from it, Task 18)
  - `creds.write_ui_port(lay, port: int) -> None` (`exchange/<id>/agent/ui-port`: the in-box doctor's UI-port probe, design 2.7 — a port isn't a secret)
  - CLI `gpubox agent [--fresh] [--box srt|none] [--allowlist] [--allow-domain H]... [--port N] [--no-aws] -- <command...>`
  - Host knobs (docs/verification.md and `doctor` name them): `GPUBOX_SRT` (an absolute sandbox-runtime package dir), `GPUBOX_RIPGREP` (an absolute `rg`, or Claude Code's native build, run as `rg`)

- [ ] **Step 1: Write the failing pure tests**

```python
# tests/unit/test_osc_filter.py
"""N17: the relay drops clipboard-setting sequences (OSC 52, kitty's OSC 5522, and tmux/screen DCS passthroughs
that wrap one) from the box's output, even when a sequence is split across reads. Everything else is unchanged."""

import pytest

from gpubox.box.osc_filter import OscFilter

SET_CLIP = b"\x1b]52;c;cHduZWQ=\x07"
SET_CLIP_ST = b"\x1b]52;c;cHduZWQ=\x1b\\"
KITTY = b"\x1b]5522;type=write\x07"
TMUX = b"\x1bPtmux;\x1b\x1b]52;c;cHduZWQ=\x07\x1b\\"
TITLE = b"\x1b]0;my title\x07"
COLOR = b"\x1b[31mred\x1b[0m"


def _all_splits(data: bytes) -> list[bytes]:
    outs = []
    for cut in range(len(data) + 1):
        f = OscFilter()
        outs.append(f.feed(data[:cut]) + f.feed(data[cut:]) + f.flush())
    return outs


@pytest.mark.parametrize("seq", [SET_CLIP, SET_CLIP_ST, KITTY, TMUX])
def test_clipboard_sequences_never_pass_however_they_are_split(seq):
    data = b"before " + seq + b" after"
    assert set(_all_splits(data)) == {b"before  after"}


def test_other_sequences_and_text_pass_unchanged():
    data = b"a" + TITLE + COLOR + "é".encode() + b"\x1b[2J"
    assert set(_all_splits(data)) == {data}


def test_an_unterminated_clipboard_sequence_is_dropped_at_the_end():
    f = OscFilter()
    assert f.feed(b"x\x1b]52;c;AAAA") == b"x"
    assert f.flush() == b""
```

```python
# tests/unit/test_box_preflight.py
"""The launch preflight (design 2.1 step 5, 2.2 step 1.2, 2.8, and S1's results): one install line per distro, the
architecture and install-location refusals, Review Focus 3's refusal of a legacy stack, the agent run by its real
executable (never a shell shim), ripgrep as Claude Code's native binary, and the R93 user-namespace line."""

from pathlib import Path

import pytest

from gpubox.box import preflight
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.aws import stack_from

AL2023 = {"ID": "amzn", "VERSION_ID": "2023", "ID_LIKE": "fedora"}
UBUNTU24 = {"ID": "ubuntu", "VERSION_ID": "24.04", "ID_LIKE": "debian"}
ELF = b"\x7fELF" + b"\0" * 60


def _exe(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(0o755)
    return path


def test_install_lines_are_one_copy_paste_line_per_distro():
    assert preflight.install_lines(AL2023, {"bubblewrap", "socat", "node"}, platform="linux")[0] == (
        "sudo dnf install bubblewrap socat nodejs22"
    )
    lines = preflight.install_lines(UBUNTU24, {"bubblewrap", "socat"}, platform="linux")
    assert lines[0] == "sudo apt-get install bubblewrap socat" and lines[1] == preflight.APPARMOR
    assert "gpubox agent setup" in preflight.install_lines(AL2023, {"srt"}, platform="linux")[-1]
    assert "GPUBOX_RIPGREP" in preflight.install_lines(AL2023, {"ripgrep"}, platform="linux")[-1]


def test_linux_without_seccomp_architectures_is_refused():
    with pytest.raises(GpuboxError) as e:
        preflight.check_arch("linux", "riscv64")
    assert e.value.code == "unsupported-arch"
    preflight.check_arch("linux", "x86_64")
    preflight.check_arch("linux", "aarch64")
    preflight.check_arch("darwin", "arm64")


def test_an_install_under_a_box_root_is_refused(tmp_path):
    proj = tmp_path / "proj"
    with pytest.raises(GpuboxError) as e:
        preflight.check_install([proj], extra=(proj / "node_modules" / "@anthropic-ai" / "sandbox-runtime",))
    assert e.value.code == "install-in-project"
    preflight.check_install([proj], extra=(tmp_path / "tools",))


def test_agent_refuses_a_legacy_stack():
    """Review Focus 3: today's 0.7-draft stack has no gpubox-agent, so there is nothing to put in the box."""
    out = {"RoleArn": "r", "RuntimeRoleArn": "rt", "BucketName": "b", "BootstrapVersion": "0.7-draft"}
    old = stack_from("gpubox", {"StackStatus": "UPDATE_COMPLETE", "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in out.items()]})
    with pytest.raises(GpuboxError) as e:
        preflight.require_boundary_stack(old)
    assert e.value.code == "stack-too-old" and "0.7-draft" in e.value.cause and "bootstrap print" in e.value.fix


def test_sso_regions_come_from_the_aws_config():
    text = "[profile a]\nsso_region = eu-west-1\n[sso-session s]\nsso_region=us-west-2\n[profile b]\nregion = x\n"
    assert preflight.sso_regions(text) == ("eu-west-1", "us-west-2")


def test_the_agent_runs_by_its_real_executable(tmp_path, monkeypatch):
    """S1: a shim on PATH that is a shell wrapper, or a native multiplexer named otherwise, reads the human's own
    home, which the box hides; so the box runs the agent's real executable by absolute path. Claude Code's native
    layout (<name>/versions/<v>) and a Node script are used as found; anything else is refused with the fix. A path
    the human names in full is used as given."""
    build = _exe(tmp_path / "share" / "claude" / "versions" / "2.1.296", ELF)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "claude").symlink_to(build)
    _exe(tmp_path / "shims" / "codex", b'#!/bin/bash\nexec tool-manager run codex "$@"\n')
    mux = _exe(tmp_path / "mux" / "tool-exec", ELF)
    (bin_ / "aider").symlink_to(mux)
    pkg = tmp_path / "lib" / "node_modules" / "agent"
    js = _exe(pkg / "bin" / "agent.js", b"#!/usr/bin/env node\n")
    (pkg / "package.json").write_text("{}")
    (bin_ / "nodeagent").symlink_to(js)
    monkeypatch.setenv("PATH", f"{bin_}:{tmp_path / 'shims'}:/usr/bin:/bin")
    assert preflight.native_agent("claude") == build.resolve()
    assert preflight.agent_installs(build.resolve()) == (build.resolve().parent,)
    assert preflight.native_agent("nodeagent") == js.resolve()
    assert pkg.resolve() in preflight.agent_installs(js.resolve())
    for shim in ("codex", "aider"):
        with pytest.raises(GpuboxError) as e:
            preflight.native_agent(shim)
        assert e.value.code == "agent-shim" and "absolute path" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        preflight.native_agent("no-such-agent")
    assert e.value.code == "agent-not-found"
    assert preflight.native_agent(str(bin_ / "aider")) == bin_ / "aider"  # named in full: the human's choice


def test_ripgrep_is_claudes_native_binary_as_rg(tmp_path, monkeypatch):
    """S1: AL2023 has no ripgrep and srt won't start without one; Claude Code's native binary is ripgrep when run as
    `rg`. Order: GPUBOX_RIPGREP, the agent itself when it is Claude Code, a system rg, Claude Code on PATH."""
    claude = _exe(tmp_path / "share" / "claude" / "versions" / "2.1.296", ELF)
    other = _exe(tmp_path / "tools" / "agent", ELF)
    monkeypatch.delenv("GPUBOX_RIPGREP", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert preflight.ripgrep_spec(claude) == (claude, "rg")
    assert preflight.ripgrep_spec(other) == (None, None)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "claude").symlink_to(claude)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert preflight.ripgrep_spec(other) == (claude.resolve(), "rg")
    rg = _exe(tmp_path / "sys" / "rg", ELF)
    monkeypatch.setenv("PATH", f"{tmp_path / 'sys'}:{tmp_path / 'bin'}")
    assert preflight.ripgrep_spec(other) == (rg.resolve(), None)
    monkeypatch.setenv("GPUBOX_RIPGREP", str(claude))
    assert preflight.ripgrep_spec(other) == (claude, "rg")


def test_a_blocked_user_namespace_is_recognised():
    """R93: srt's own error on Ubuntu 24.04 (AppArmor) or a kernel without unprivileged user namespaces."""
    assert preflight.userns_blocked("bwrap: setting up uid map: Permission denied\n")
    assert preflight.userns_blocked(
        "bwrap: No permissions to creating new namespace, likely because the kernel does not allow non-privileged "
        "user namespaces."
    )
    assert not preflight.userns_blocked("Error: ENOENT: no such file or directory, open 'x'")
```

```python
# tests/unit/test_launcher_unit.py
"""The launcher's pure parts: the box always runs through srt_launch.mjs with the policy just written, never srt's
CLI and never a control fd (R30, S1); box_spec is the one policy builder (R87); --fresh empties the box home (R55);
pending input is flushed at exit (N7), with its control; a blocked user namespace gets the R93 line; the exit
report lists .claude/ directories the agent made (N22)."""

import os
import select
import termios
import time

from gpubox.box import housekeeping, launcher, preflight, registry
from gpubox.box.layout import BoxLayout


def test_the_box_runs_through_the_library_launcher(tmp_path):
    argv = launcher.box_argv(tmp_path / "node", tmp_path / "srt.json", ["/opt/claude", "--foo"], dist=tmp_path / "dist")
    assert argv == [
        str(tmp_path / "node"),
        str(preflight.launcher_script()),
        f"--srt={tmp_path / 'dist'}",
        f"--settings={tmp_path / 'srt.json'}",
        "--",
        "/opt/claude",
        "--foo",
    ]
    assert "--control-fd" not in argv and not any(a.endswith("cli.js") for a in argv)
    assert preflight.launcher_script().name == "srt_launch.mjs" and preflight.launcher_script().is_file()


def test_box_spec_is_the_one_policy_builder(gpubox_home, tmp_path, monkeypatch):
    """gpubox agent and doctor's probe box (Task 18) build the policy here, from the record and the host facts."""
    pkg = tmp_path / "srt-pkg"
    monkeypatch.setenv("GPUBOX_SRT", str(pkg))
    monkeypatch.delenv("GPUBOX_RIPGREP", raising=False)
    claude = tmp_path / "share" / "claude" / "versions" / "2.1.296"
    claude.parent.mkdir(parents=True)
    claude.write_bytes(b"\x7fELF" + b"\0" * 60)
    claude.chmod(0o755)
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    rec = registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z",
                             hidden=(proj / ".env",), bedrock=True)
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), rec.box_id)
    facts = preflight.HostFacts(host_addresses=("10.0.0.5",), public_ipv4="203.0.113.7", sso_regions=("eu-west-1",))
    spec = launcher.box_spec(rec, lay, agent=claude, region="us-east-1", facts=facts, allowlist=True,
                             allow_domains=("example.org",))
    assert spec.roots == (proj,) and spec.hidden == (proj / ".env",) and spec.bedrock
    assert claude.parent in spec.installs and (spec.ripgrep, spec.ripgrep_argv0) == (claude, "rg")
    assert spec.srt_seccomp == pkg / "vendor" / "seccomp"
    assert (spec.host_addresses, spec.public_ipv4, spec.sso_regions) == (("10.0.0.5",), "203.0.113.7", ("eu-west-1",))
    assert spec.allowlist and spec.allow_domains == ("example.org",)


def test_fresh_starts_from_an_empty_home(gpubox_home):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    (lay.home / ".claude" / "memory.md").write_text("old")
    (lay.home / "notes").mkdir()
    launcher.fresh_home(lay)
    assert sorted(p.name for p in lay.home.iterdir()) == [".claude", ".claude.json"]
    assert list((lay.home / ".claude").iterdir()) == []


def test_pending_input_is_flushed_at_exit():
    """N7, deterministic: a line queued on the outer terminal after the relay stopped reading is gone once the exit
    path ran, so it can't run in the human's shell. The control: without restore_terminal it is still pending."""
    for flush, pending in ((False, True), (True, False)):
        master, slave = os.openpty()
        try:
            os.write(master, b"gpubox-flush-marker\n")  # a harmless marker, never a command
            time.sleep(0.05)
            if flush:
                launcher.restore_terminal(slave, termios.tcgetattr(slave))
            assert bool(select.select([slave], [], [], 0.2)[0]) is pending
        finally:
            os.close(master)
            os.close(slave)


def test_a_blocked_user_namespace_gets_the_apparmor_line():
    tail = b"bwrap: setting up uid map: Permission denied\r\n"
    assert launcher.exit_notes(1, tail, platform="linux") == [preflight.APPARMOR]
    assert launcher.exit_notes(0, tail, platform="linux") == []
    assert launcher.exit_notes(1, b"some other failure", platform="linux") == []
    assert launcher.exit_notes(1, tail, platform="darwin") == []


def test_new_claude_dirs_are_listed(tmp_path):
    root = tmp_path / "proj"
    (root / "a" / ".claude").mkdir(parents=True)
    before = launcher.claude_dirs([root])
    (root / "b" / "c" / ".claude").mkdir(parents=True)
    (root / "link").symlink_to(tmp_path)  # never followed
    assert launcher.claude_dirs([root]) - before == {str(root / "b" / "c" / ".claude")}
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_osc_filter.py tests/unit/test_box_preflight.py tests/unit/test_launcher_unit.py -v`
Expected: FAIL with `ImportError: cannot import name 'osc_filter'` (and `preflight`, `launcher`).

- [ ] **Step 3: Write the filter**

```python
# src/gpubox/box/osc_filter.py
"""The relay's output filter (P6 N17): drop clipboard-setting sequences from what the box prints, so the agent can't
put text on the human's clipboard: OSC 52, kitty's OSC 5522, and a tmux or screen DCS passthrough that wraps one.
Stateful: a sequence split across reads is held until it ends (at most MAX bytes, then dropped). Pure."""

from __future__ import annotations

ESC, BEL, ST = b"\x1b", b"\x07", b"\x1b\\"
MAX = 1 << 20
CLIPBOARD = (b"\x1b]52;", b"\x1b]5522;")


def _end(buf: bytes, start: int, dcs: bool) -> int:
    """The index just after the sequence's terminator, or -1 while it hasn't come yet. A DCS passthrough doubles
    the inner ESCs, so only an ST not preceded by another ESC ends it."""
    i = start
    while i < len(buf):
        c = buf[i : i + 1]
        if not dcs and c == BEL:
            return i + 1
        if c == ESC:
            nxt = buf[i + 1 : i + 2]
            if nxt == b"":
                return -1
            if dcs and nxt == ESC:
                i += 2
                continue
            if nxt == b"\\":
                return i + 2
        i += 1
    return -1


def _clipboard(seq: bytes) -> bool:
    return seq.startswith(CLIPBOARD) or (seq.startswith(b"\x1bP") and (b"]52;" in seq or b"]5522;" in seq))


class OscFilter:
    def __init__(self) -> None:
        self.buf = b""

    def feed(self, data: bytes) -> bytes:
        b, out, i = self.buf + data, bytearray(), 0
        while i < len(b):
            j = b.find(ESC, i)
            if j < 0:
                out += b[i:]
                i = len(b)
                break
            out += b[i:j]
            kind = b[j + 1 : j + 2]
            if kind == b"":
                i = j
                break  # a lone ESC at the end: wait for the next byte
            if kind not in (b"]", b"P"):
                out += b[j : j + 2]
                i = j + 2
                continue
            end = _end(b, j + 2, dcs=kind == b"P")
            if end < 0:
                if len(b) - j > MAX:
                    i = len(b)  # an endless sequence: drop it
                else:
                    i = j
                break
            seq = b[j:end]
            if not _clipboard(seq):
                out += seq
            i = end
        self.buf = b[i:]
        return bytes(out)

    def flush(self) -> bytes:
        rest, self.buf = self.buf, b""
        if rest.startswith((b"\x1b]", b"\x1bP")):
            return b"" if _clipboard(rest) or len(rest) > 2 else rest
        return rest
```

- [ ] **Step 4: Write the preflight**

```python
# src/gpubox/box/preflight.py
"""What `gpubox agent` and `gpubox agent setup` check before a box starts (P6 design 2.1 step 5, 2.2 step 1.2, 2.8,
and spike S1's results): the box runtime (Node 22.12+, the pinned srt package, a ripgrep, and on Linux bubblewrap,
socat and an architecture with seccomp), gpubox and srt installed outside every project root (C7), and a stack with
gpubox-agent. Also the facts the policy needs: the agent's real executable and its install dir, this host's
addresses, SSO regions and the ripgrep srt runs."""

from __future__ import annotations

import os
import platform as _platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import boto3

SRT_VERSION = "0.0.79"  # @anthropic-ai/sandbox-runtime, pinned (doctor checks it)
SRT_PACKAGE = Path("node_modules") / "@anthropic-ai" / "sandbox-runtime"
NODE_MIN = (22, 12)
ARCHES = {"x86_64", "amd64", "aarch64", "arm64"}  # srt has seccomp filters for x64 and arm64 only (design 2.1)
NATIVE = (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe")  # ELF, Mach-O 64/32, fat
SCRIPTS = {"node", "python", "python3"}  # interpreters whose scripts run as found (no home lookup to dispatch)
APPARMOR = (
    "srt couldn't create a user namespace. On Ubuntu 24.04 AppArmor blocks them by default: add the AppArmor "
    "profile from Claude Code's sandboxing doc (https://code.claude.com/docs/en/sandboxing), then run gpubox agent "
    "again"
)
USERNS = re.compile(
    r"(?i)(setting up uid map: permission denied|no permissions to creat\w* new namespace|"
    r"unprivileged user namespaces|creating new namespace failed)"
)


def tools_dir() -> Path:
    from gpubox import state

    return state.root() / "tools" / f"srt-{SRT_VERSION}"


def srt_package() -> Path:
    """The sandbox-runtime package: $GPUBOX_SRT when it is an absolute path (tests and hosts that install it
    elsewhere, outside every project), else the pinned install gpubox agent setup makes."""
    override = os.environ.get("GPUBOX_SRT", "")
    if override.startswith("/"):
        return Path(override)
    return tools_dir() / SRT_PACKAGE


def srt_dist() -> Path:
    return srt_package() / "dist"  # runs on the human side, in node, never in the box


def srt_seccomp() -> Path:
    return srt_package() / "vendor" / "seccomp"  # apply-seccomp runs inside the box: carved out read-only (S1)


def launcher_script() -> Path:
    return Path(__file__).with_name("srt_launch.mjs")


def os_release(path: Path = Path("/etc/os-release")) -> dict:
    out = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.partition("=")
            if sep:
                out[k.strip()] = v.strip().strip('"')
    except OSError:
        pass
    return out


def install_lines(rel: dict, missing: set[str], *, platform: str) -> list[str]:
    ids = {rel.get("ID", ""), *rel.get("ID_LIKE", "").split()}
    pkgs = [p for p in ("bubblewrap", "socat") if p in missing]
    lines: list[str] = []
    if platform == "darwin":
        if "node" in missing:
            lines.append("brew install node")
    elif ids & {"amzn", "fedora", "rhel", "centos"}:
        node = ["nodejs22" if "amzn" in ids else "nodejs"] if "node" in missing else []
        if pkgs or node:
            lines.append("sudo dnf install " + " ".join(pkgs + node))
    elif ids & {"debian", "ubuntu"}:
        if pkgs:
            lines.append("sudo apt-get install " + " ".join(pkgs))
        if "node" in missing:
            lines.append("install Node.js 22.12 or later (https://nodejs.org/en/download)")
        if rel.get("ID") == "ubuntu" and rel.get("VERSION_ID", "").startswith("24."):
            lines.append(APPARMOR)
    elif missing - {"srt", "ripgrep"}:
        lines.append("install " + ", ".join(sorted(missing - {"srt", "ripgrep"})) + " with your package manager")
    if "srt" in missing:
        lines.append(f"gpubox agent setup (installs the pinned srt {SRT_VERSION} under ~/.gpubox/tools)")
    if "ripgrep" in missing:
        lines.append(
            "install ripgrep (rg), or Claude Code's native build (it carries ripgrep), or point GPUBOX_RIPGREP at "
            "either by absolute path"
        )
    return lines


def check_arch(platform: str, machine: str) -> None:
    if platform == "linux" and machine.lower() not in ARCHES:
        raise GpuboxError(
            "preflight",
            "unsupported-arch",
            f"srt has no seccomp filter for {machine}, so a box there would leave unix sockets open",
            "run the agent on an x64 or arm64 machine, or with gpubox agent --box none (boundary off)",
        )


def node_version(node: str) -> tuple[int, int] | None:
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"^v(\d+)\.(\d+)", out)
    return (int(m[1]), int(m[2])) if m else None


def which_real(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(os.path.realpath(found)) if found else None


def gpubox_installs() -> tuple[Path, ...]:
    import gpubox

    paths = {Path(os.path.realpath(sys.prefix)), Path(os.path.realpath(sys.base_prefix))}
    paths.add(Path(os.path.realpath(Path(gpubox.__file__).parent)))
    return tuple(sorted(paths))


def _under(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def check_install(roots: Sequence[Path], extra: Iterable[Path] = ()) -> None:
    """C7: the box can write its project roots, so neither gpubox, its interpreter nor srt may live there (TA2)."""
    for p in (*gpubox_installs(), tools_dir(), srt_package(), *extra):
        for root in roots:
            if _under(Path(os.path.realpath(p)), Path(root)):
                raise GpuboxError(
                    "preflight",
                    "install-in-project",
                    f"{p} is inside the project root {root}, which the agent box can write",
                    "install gpubox with uv tool install gpubox (or pipx) outside the project, and let gpubox agent "
                    "setup install srt; a project-local srt is never used",
                )


def _head(path: Path) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(256)
    except OSError:
        return b""


def _interpreter(head: bytes) -> str | None:
    """The script's interpreter's name, from its #! line (`/usr/bin/env node` names node)."""
    if not head.startswith(b"#!"):
        return None
    words = head[2:].split(b"\n", 1)[0].decode(errors="replace").split()
    if words and Path(words[0]).name == "env":
        words = [w for w in words[1:] if not w.startswith("-")]
    return Path(words[0]).name if words else None


def _is_claude_native(path: Path) -> bool:
    """Claude Code's native build: `claude`, or a file in its versions/ dir (`.../claude/versions/<version>`)."""
    named = path.name == "claude" or (path.parent.name == "versions" and path.parent.parent.name == "claude")
    return named and _head(path)[:4] in NATIVE


def native_agent(cmd0: str) -> Path:
    """The agent's real executable, which the box runs by absolute path (S1). A path the human names in full is used
    as given. A name on PATH is resolved through its links and used if it is a native build named for the agent (or
    Claude Code's versions/<v> layout) or a Node or Python script; a shell wrapper or a differently named native
    multiplexer is a tool manager's shim, which reads the human's own home to dispatch, and the box hides it."""
    if "/" in cmd0:
        path = Path(cmd0).absolute()
        if not os.access(path, os.X_OK):
            raise GpuboxError("preflight", "agent-not-found", f"{cmd0} isn't an executable", "name the agent's executable")
        return path
    exe = shutil.which(cmd0)
    if exe is None:
        raise GpuboxError("preflight", "agent-not-found", f"{cmd0} isn't on PATH", "install the agent, or name it in full")
    real = Path(os.path.realpath(exe))
    head = _head(real)
    native = head[:4] in NATIVE and (
        real.name == cmd0 or (real.parent.name == "versions" and real.parent.parent.name == cmd0)
    )
    if native or (_interpreter(head) or "").rstrip("0123456789.") in SCRIPTS:
        return real
    raise GpuboxError(
        "preflight",
        "agent-shim",
        f"{cmd0} on PATH resolves to {real}, a wrapper that won't run under the box's empty home",
        "run gpubox agent -- <the agent's native build, by absolute path> (Claude Code's native installer puts it "
        "under ~/.local/share/claude/versions/)",
    )


def agent_installs(agent: Path) -> tuple[Path, ...]:
    """The agent's own files, for allowRead (never allowWrite: the agent can't update itself in the box, 2.8): its
    executable's dir, and for a Node script its package root (the dir with package.json) and Node's prefix."""
    real = Path(os.path.realpath(agent))
    dirs = {real.parent, Path(agent).parent}
    if _interpreter(_head(real)) == "node":
        root = next((p for p in real.parents if (p / "package.json").is_file()), None)
        if root is not None:
            dirs.add(root)
        node = which_real("node")
        if node is not None:
            dirs.add(node.parent.parent)
    system = {"/", "/usr", "/usr/local", "/usr/bin", "/bin", "/usr/local/bin"}
    return tuple(sorted(d for d in dirs if str(d) not in system))


def bin_dirs(agent: Path) -> tuple[Path, ...]:
    """The PATH entries the box gets before the system dirs: the agent's dir, and Node's for a Node script."""
    out = [Path(agent).parent]
    if _interpreter(_head(Path(os.path.realpath(agent)))) == "node":
        node = shutil.which("node")
        if node is not None:
            out.append(Path(node).parent)
    return tuple(dict.fromkeys(out))


def ripgrep_spec(agent: Path) -> tuple[Path | None, str | None]:
    """srt's `ripgrep` setting (S1): (command, argv0). GPUBOX_RIPGREP first; else the agent itself when it is Claude
    Code's native build (it is ripgrep when run as `rg`); else a system rg; else Claude Code's native build on
    PATH. (None, None): there is none, and srt won't start (check() says so)."""
    override = os.environ.get("GPUBOX_RIPGREP", "")
    if override.startswith("/"):
        p = Path(override)
        return p, (None if p.name == "rg" else "rg")
    if _is_claude_native(Path(os.path.realpath(agent))):
        return Path(agent), "rg"
    rg = which_real("rg")
    if rg is not None:
        return rg, None
    try:
        claude = native_agent("claude")
    except GpuboxError:
        return None, None
    return (claude, "rg") if _is_claude_native(claude) else (None, None)


def check(
    *, roots: Sequence[Path], agent: Path | None = None, platform: str = sys.platform, machine: str = _platform.machine()
) -> None:
    check_arch(platform, machine)
    missing: set[str] = set()
    if platform == "linux":
        missing |= {name for name, exe in (("bubblewrap", "bwrap"), ("socat", "socat")) if shutil.which(exe) is None}
    node = shutil.which("node")
    v = node_version(node) if node else None
    if v is None or v < NODE_MIN:
        missing.add("node")
    if not (srt_dist() / "index.js").is_file() or not srt_seccomp().is_dir():
        missing.add("srt")
    if agent is not None and ripgrep_spec(agent)[0] is None:
        missing.add("ripgrep")
    if missing:
        lines = install_lines(os_release(), missing, platform=platform)
        raise GpuboxError(
            "preflight",
            "box-missing",
            "the agent box needs " + ", ".join(sorted(missing)),
            "; then ".join(lines) + "; or run gpubox agent --box none -- <command>, which has no boundary",
        )
    check_install(roots)


def require_boundary_stack(stack) -> None:
    from gpubox.targets.sagemaker.aws import is_legacy

    if is_legacy(stack):
        raise GpuboxError(
            "preflight",
            "stack-too-old",
            f"the {stack.name} stack is bootstrap {stack.version}, which has no gpubox-agent role for the box",
            "an admin updates the stack once: run gpubox bootstrap print and give them the command",
        )


def userns_blocked(output: str) -> bool:
    """R93: bubblewrap's own words when the kernel or AppArmor refuses an unprivileged user namespace."""
    return bool(USERNS.search(output))


def host_addresses() -> tuple[str, ...]:
    """This host's own interface addresses, denied as IP literals (design 2.1): Linux reads /proc, macOS ifconfig."""
    found: list[str] = []
    try:
        for line in Path("/proc/net/if_inet6").read_text().splitlines():
            h = line.split()[0]
            found.append(socket.inet_ntop(socket.AF_INET6, bytes.fromhex(h)))
    except OSError:
        pass
    try:
        out = subprocess.run(["ip", "-o", "-4", "addr"], capture_output=True, text=True, timeout=5).stdout
        found += re.findall(r"inet (\d+\.\d+\.\d+\.\d+)/", out)
    except (OSError, subprocess.SubprocessError):
        try:
            out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
            found += re.findall(r"inet6? ([0-9a-f:.]+)", out)
        except (OSError, subprocess.SubprocessError):
            pass
    return tuple(dict.fromkeys(a for a in found if a not in {"127.0.0.1", "::1"}))


def public_ipv4() -> str | None:
    """An EC2 devbox's 1:1-NAT public address (N12), from IMDSv2 on the human side; None off EC2 or when metadata
    is disabled."""
    if os.environ.get("AWS_EC2_METADATA_DISABLED", "").lower() == "true":
        return None
    try:
        req = urllib.request.Request(  # noqa: S310  a fixed link-local URL
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        token = urllib.request.urlopen(req, timeout=0.5).read().decode()  # noqa: S310
        req = urllib.request.Request(  # noqa: S310
            "http://169.254.169.254/latest/meta-data/public-ipv4", headers={"X-aws-ec2-metadata-token": token}
        )
        ip = urllib.request.urlopen(req, timeout=0.5).read().decode().strip()  # noqa: S310
    except OSError:
        return None
    return ip if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", ip) else None


def sso_regions(text: str | None = None) -> tuple[str, ...]:
    if text is None:
        path = Path(os.environ.get("AWS_CONFIG_FILE") or Path.home() / ".aws" / "config")
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return ()
    return tuple(dict.fromkeys(re.findall(r"(?m)^\s*sso_region\s*=\s*([a-z0-9-]+)\s*$", text)))


@dataclass(frozen=True)
class HostFacts:
    """What the policy needs from this host, gathered once per launch (a test passes its own)."""

    host_addresses: tuple[str, ...] = ()
    public_ipv4: str | None = None
    sso_regions: tuple[str, ...] = ()


def host_facts() -> HostFacts:
    return HostFacts(host_addresses(), public_ipv4(), sso_regions())


def source_with_login(user, region: str) -> boto3.Session:
    """The human's source session. An expired IAM Identity Center sign-in runs `aws sso login` here, in this
    terminal, before the box starts (design 2.2 step 1.3); it never runs inside the box (4.1)."""
    from gpubox.targets.sagemaker import aws

    source = aws.source_session(user.aws.profile, region)
    try:
        aws.caller(source, region)
    except GpuboxError as e:
        if e.code != "sso-expired" or shutil.which("aws") is None:
            raise
        cmd = ["aws", "sso", "login", *(["--profile", user.aws.profile] if user.aws.profile else [])]
        subprocess.run(cmd, check=False)
        source = aws.source_session(user.aws.profile, region)
        aws.caller(source, region)
    return source
```

In `src/gpubox/box/registry.py`, `BoxRecord` gains (after `mounts`) `hidden: tuple[Path, ...] = ()`, `extra_env: tuple[str, ...] = ()`, `bedrock: bool = False`, `agent: str = ""`. `from_doc` reads `hidden` (absolute strings), `extra_env` (strings), `bedrock` (bool) and `agent` (an absolute path or "") with those defaults, and `to_doc` writes them.

In `src/gpubox/box/creds.py`, beside `write_user_config`:

```python
def write_ui_port(lay: BoxLayout, port: int) -> None:
    """agent/ui-port: where the in-box doctor probes the UI (design 2.7). The human side writes it; the box reads it."""
    _atomic(lay.agent_dir / "ui-port", f"{int(port)}\n")
```

(`_atomic` is the temp-file-and-rename writer `write_creds` uses.)

- [ ] **Step 5: Write the launcher**

```python
# src/gpubox/box/launcher.py
"""`gpubox agent`'s launch (P6 design 2.2 step 1, spike S1): the box is srt used as a library through
srt_launch.mjs (srt's CLI can't allow every public domain, Q15), started on a pty the broker owns, relayed through
the clipboard filter, with only the C8 environment and no inherited fds, and pending input flushed at exit (N7).
The UI and render loop run in threads; the relay owns the main thread, so the terminal's signal handlers still
work. A process that attached to a running `gpubox ui` takes the broker over if that one exits."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import select
import shutil
import signal
import subprocess
import sys
import termios
import threading
import tty
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.box.osc_filter import OscFilter
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gpubox.box import srt
    from gpubox.box.layout import BoxLayout
    from gpubox.box.preflight import HostFacts
    from gpubox.box.registry import BoxRecord

# setsid happens in Popen (start_new_session); this makes the pty the controlling terminal, then execs node with the
# same (C8) environment. A separate process instead of preexec_fn, which isn't safe once the UI threads run.
CTTY = "import fcntl,os,sys,termios;fcntl.ioctl(0,termios.TIOCSCTTY,0);os.execv(sys.argv[1],sys.argv[1:])"
TAIL = 4096  # the last bytes of the box's output, kept for exit_notes (R93)


def box_argv(node: Path, policy: Path, cmd: Sequence[str], *, dist: Path) -> list[str]:
    """node srt_launch.mjs with the policy file just written (srt validates it and refuses a bad one); never srt's CLI
    and never --control-fd (design 2.1). `cmd[0]` is the agent's real executable (preflight.native_agent)."""
    from gpubox.box.preflight import launcher_script

    return [str(node), str(launcher_script()), f"--srt={dist}", f"--settings={policy}", "--", *cmd]


def box_spec(
    rec: BoxRecord,
    lay: BoxLayout,
    *,
    agent: Path,
    region: str,
    facts: HostFacts,
    allowlist: bool = False,
    allow_domains: Sequence[str] = (),
) -> srt.BoxSpec:
    """The one policy builder (R87): gpubox agent and doctor's probe box (Task 18) both call it, so doctor checks the
    policy the agent really gets. Installs carved out read-only: gpubox's, the agent's own dir, and the ripgrep's."""
    from gpubox.box import preflight, srt

    rg, argv0 = preflight.ripgrep_spec(agent)
    installs = [*preflight.gpubox_installs(), *preflight.agent_installs(agent)]
    if rg is not None and rg != agent:
        installs += preflight.agent_installs(rg)
    return srt.BoxSpec(
        layout=lay,
        roots=rec.roots,
        installs=tuple(dict.fromkeys(installs)),
        srt_seccomp=preflight.srt_seccomp(),
        hidden=rec.hidden,
        host_addresses=facts.host_addresses,
        public_ipv4=facts.public_ipv4,
        sso_regions=facts.sso_regions,
        region=region,
        allowlist=allowlist,
        allow_domains=tuple(allow_domains),
        bedrock=rec.bedrock,
        ripgrep=rg,
        ripgrep_argv0=argv0,
        bwrap=preflight.which_real("bwrap"),
        socat=preflight.which_real("socat"),
    )


def _winsize(fd: int) -> bytes | None:
    try:
        return fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    except OSError:
        return None


def spawn(argv: Sequence[str], env: Mapping[str, str], cwd: Path) -> tuple[subprocess.Popen, int]:
    master, slave = os.openpty()
    ws = _winsize(sys.stdin.fileno()) if sys.stdin.isatty() else None
    if ws:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, ws)
    try:
        p = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", CTTY, *argv],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=dict(env),
            cwd=cwd,
            close_fds=True,
            start_new_session=True,
        )
    finally:
        os.close(slave)
    return p, master


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def restore_terminal(in_fd: int, old) -> None:
    """At exit (N7): put the terminal back, and drop input typed while the agent ran but never read, so a half-typed
    line can't run in the human's shell. TCSAFLUSH discards it as it restores; TCIFLUSH covers a terminal that was
    never put in raw mode."""
    if old is not None:
        termios.tcsetattr(in_fd, termios.TCSAFLUSH, old)
    if os.isatty(in_fd):
        termios.tcflush(in_fd, termios.TCIFLUSH)


def relay(p: subprocess.Popen, master: int, *, in_fd: int = 0, out_fd: int = 1, keep: bytearray | None = None) -> int:
    filt, old, fds = OscFilter(), None, [master]
    if os.isatty(in_fd):
        old = termios.tcgetattr(in_fd)
        tty.setraw(in_fd)
        fds.append(in_fd)

    def winch(*_):
        ws = _winsize(in_fd)
        if ws:
            fcntl.ioctl(master, termios.TIOCSWINSZ, ws)

    prev = signal.signal(signal.SIGWINCH, winch) if threading.current_thread() is threading.main_thread() else None
    try:
        while True:
            r, _, _ = select.select(fds, [], [], 0.5)
            if master in r:
                try:
                    data = os.read(master, 65536)
                except OSError as e:
                    if e.errno != errno.EIO:
                        raise
                    data = b""
                if not data:
                    break  # every slave end closed: the box is gone
                if keep is not None:
                    keep += data
                    del keep[:-TAIL]
                _write_all(out_fd, filt.feed(data))
            if in_fd in r:
                data = os.read(in_fd, 65536)
                if data:
                    _write_all(master, data)
                else:
                    fds.remove(in_fd)
    finally:
        with contextlib.suppress(OSError):
            _write_all(out_fd, filt.flush())
        restore_terminal(in_fd, old)
        if prev is not None:
            signal.signal(signal.SIGWINCH, prev)
        os.close(master)
    return p.wait()


def exit_notes(code: int, tail: bytes, *, platform: str) -> list[str]:
    """What gpubox adds after the box exits (after the agent's last line, so R64 holds): the R93 AppArmor line when
    srt failed on a blocked user namespace."""
    from gpubox.box import preflight

    if code != 0 and platform == "linux" and preflight.userns_blocked(tail.decode(errors="replace")):
        return [preflight.APPARMOR]
    return []


class BrokerHost:
    """The UI and render loop this process runs once it owns the broker lock: at launch, or after the `gpubox ui` it
    attached to exited (take_over). Nothing it does writes to the agent's terminal (R64)."""

    def __init__(self, lock, port: int, lay: BoxLayout | None = None) -> None:
        self.lock, self.port, self.lay = lock, port, lay
        self.srv = self.loop = None

    def start(self) -> None:
        import webbrowser

        from gpubox import state
        from gpubox.box import broker
        from gpubox.ui.server import UiServer, set_log_sink, write_redirect

        renderer = broker.Renderer()
        set_log_sink(broker.log)
        self.srv = UiServer(self.port, renderer=renderer, log_file=state.private_root() / "broker.log").start_in_thread()
        url = self.srv.launch.url()
        redirect = write_redirect(url, self.srv.launch.port)
        self.lock.publish(port=self.srv.launch.port, url=url, agent=True)
        self.loop = broker.BrokerLoop(renderer).start()
        if self.lay is not None:
            from gpubox.box import creds

            creds.write_ui_port(self.lay, self.srv.launch.port)
        webbrowser.open(redirect.as_uri())

    def stop(self) -> None:
        if self.loop is not None:
            self.loop.stop()
        if self.srv is not None:
            self.srv.stop()


def take_over(lock, host: BrokerHost, stop: threading.Event, *, every_s: float = 2.0) -> None:
    """An attached gpubox agent polls for the broker lock (Decisions table): once the gpubox ui it used has exited,
    it starts its own UI and render loop and opens a new tab, so approvals keep working; it says so in broker.log,
    never on the terminal."""
    from gpubox.box import broker

    while not stop.wait(every_s):
        if lock.acquire():
            host.start()
            broker.log("the gpubox ui this session used exited; this gpubox agent serves approvals now")
            return


def fresh_home(lay: BoxLayout) -> None:
    """--fresh (R-T10): an empty box home. gpubox owns box/<id>/; rmtree unlinks links inside it without following."""
    from gpubox.box import housekeeping

    shutil.rmtree(lay.home, ignore_errors=True)
    housekeeping.prepare_box(lay)


def claude_dirs(roots: Sequence[Path], *, max_depth: int = 6) -> set[str]:
    """Every `.claude` directory under the project roots, walked without following links (N22's exit report)."""
    out: set[str] = set()
    for root in roots:
        for here, dirs, _ in os.walk(root, followlinks=False):
            depth = Path(here).relative_to(root).parts
            if ".claude" in dirs:
                out.add(str(Path(here) / ".claude"))
            dirs[:] = [d for d in dirs if d not in {".git", "node_modules", ".claude"}] if len(depth) < max_depth else []
    return out


@dataclass(frozen=True)
class AgentOptions:
    cmd: tuple[str, ...]
    fresh: bool = False
    box: str = "srt"
    allowlist: bool = False
    allow_domains: tuple[str, ...] = ()
    port: int = 0
    aws: bool = True


def _say(text: str) -> None:
    sys.stderr.write(text + "\n")
    sys.stderr.flush()


def run_agent(opts: AgentOptions) -> int:
    from dataclasses import replace

    from gpubox import state
    from gpubox.box import broker, creds, housekeeping, preflight, registry, srt
    from gpubox.box.env import box_env
    from gpubox.box.layout import BoxLayout
    from gpubox.config import load_user
    from gpubox.targets.sagemaker import aws
    from gpubox.ui.server import APPLIES

    cwd = Path(os.path.realpath(os.getcwd()))
    user = load_user()
    region = aws.check_region(user.aws.region)
    rec = registry.for_path(cwd)
    agent = None
    if opts.box == "srt":
        if rec is None:
            raise GpuboxError(
                "preflight", "no-box", f"{cwd} has no agent box yet", "run gpubox agent setup here first (once per project)"
            )
        agent = preflight.native_agent(opts.cmd[0])  # S1: the real executable, by absolute path
        preflight.check(roots=rec.roots, agent=agent)
    mint = None
    if opts.aws:
        source = preflight.source_with_login(user, region)
        stack = aws.read_stack(source, user.aws.stack, region)
        preflight.require_boundary_stack(stack)
        if rec is not None:
            box_id = rec.box_id

            def mint() -> dict:
                return creds.mint(source, role_arn=stack.agent_role_arn, box_id=box_id, region=region)

    lock = broker.BrokerLock()
    lay = BoxLayout(state.root(), rec.box_id) if rec is not None else None
    host, stop = BrokerHost(lock, opts.port, lay if opts.box == "srt" else None), threading.Event()
    refresher = None
    before: set[str] = set()
    tail, code = bytearray(), 1
    owns = lock.acquire()
    with broker.BoxSession(rec.box_id if rec is not None else "unboxed", opts.box):  # private/boxes/: Tasks 12, 13
        try:
            if lay is not None and opts.box == "srt":
                if owns:
                    housekeeping.remove_empty_leftovers(lay, rec.roots)  # no other box of this user runs (R-U10)
                if opts.fresh:
                    fresh_home(lay)
                housekeeping.prepare_box(lay)
                housekeeping.record_absent(lay, rec.roots)
                creds.write_profile(lay, region=region)
                creds.write_user_config(lay, region=region, stack=user.aws.stack)
                if mint is not None:
                    refresher = creds.Refresher(lay, mint)
                    refresher.refresh()
                    if refresher.last_error is not None:
                        raise refresher.last_error
            if owns:
                host.start()
            else:
                info = broker.wait_running(5) or {}
                if lay is not None and opts.box == "srt" and isinstance(info.get("port"), int):
                    creds.write_ui_port(lay, info["port"])
                _say(
                    f"gpubox: using the gpubox tab of the running gpubox ui (127.0.0.1:{info.get('port', '?')}); if it "
                    "exits, this session opens its own tab."
                )
                threading.Thread(target=take_over, args=(lock, host, stop), name="gpubox-takeover", daemon=True).start()
            if opts.box == "none":
                _say("gpubox: boundary off. The agent runs with your credentials, so consent is a convention here.")
                argv, env = list(opts.cmd), dict(os.environ)
            else:
                spec = box_spec(
                    rec,
                    lay,
                    agent=agent,
                    region=region,
                    facts=preflight.host_facts(),
                    allowlist=opts.allowlist,
                    allow_domains=opts.allow_domains,
                )
                data = srt.policy_bytes(spec)
                fd = os.open(lay.policy, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                registry.write(replace(rec, policy_sha256=srt.policy_sha256(spec), agent=str(agent)))
                env = box_env(
                    os.environ, layout=lay, region=region, installs_bin=preflight.bin_dirs(agent), extra=rec.extra_env
                )
                node = preflight.which_real("node")  # check() made sure it is there and new enough
                argv = box_argv(node, lay.policy, [str(agent), *opts.cmd[1:]], dist=preflight.srt_dist())
                before = claude_dirs(rec.roots)
            _say(f"gpubox: starting {' '.join(opts.cmd)} in the agent box. Approve plans in the gpubox tab.")
            p, master = spawn(argv, env, cwd)
            if refresher is not None:
                refresher.start()
            try:
                code = relay(p, master, keep=tail)
            finally:
                if p.poll() is None:
                    p.terminate()
                    p.wait(10)
        finally:
            stop.set()
            if refresher is not None:
                refresher.stop()
            running = [t for t in list(APPLIES) if t.is_alive()]
            if running:
                _say(f"gpubox: waiting for {len(running)} running apply to finish (gpubox events --follow shows it)")
                for t in running:
                    t.join()
            host.stop()
            lock.release()
            for line in exit_notes(code, bytes(tail), platform=sys.platform):
                _say(f"gpubox: {line}")
            if lay is not None and opts.box == "srt":
                new = sorted(claude_dirs(rec.roots) - before)
                if new:
                    _say("gpubox: the agent made these .claude directories; check them before you run Claude Code "
                         "outside the box: " + ", ".join(new))
                if lock.acquire():  # the last broker out cleans the box's empty leftovers
                    housekeeping.remove_empty_leftovers(lay, rec.roots)
                    lock.release()
    return code
```

In `src/gpubox/ui/server.py`, add a module-level sink that `_log_internal` uses (so nothing reaches the agent's terminal, design 2.2):

```python
_LOG_SINK: Callable[[str], None] | None = None


def set_log_sink(sink: Callable[[str], None] | None) -> None:
    global _LOG_SINK  # noqa: PLW0603  one process-wide sink: gpubox agent's broker log
    _LOG_SINK = sink
```

and in `_log_internal`, `if _LOG_SINK is not None: _LOG_SINK(f"internal error {tb_id}:\n{redact(tb)}")` instead of writing `sys.stderr`. `UiServer.__init__` gains `log_file: Path | None = None`. When it is set, the config is `uvicorn.Config(..., log_config={"version": 1, "disable_existing_loggers": False, "handlers": {"f": {"class": "logging.FileHandler", "filename": str(log_file)}}, "loggers": {"uvicorn": {"handlers": ["f"], "level": "WARNING"}, "uvicorn.error": {"handlers": ["f"], "level": "WARNING", "propagate": False}}})`.

- [ ] **Step 6: Write the open-egress launcher (srt as a library) and its callback test**

S1 showed that srt's CLI refuses `allowedDomains: ["*"]`. The CLI also starts its proxy with no ask callback, so it can't give Q15's open public egress. srt's library takes a callback. The proxy consults that callback only after `deniedDomains` (checked first) and `allowedDomains`, and never under `strictAllowlist`. S1 also showed that an allow-all callback lets the box reach `0.0.0.0`, `127.0.0.2` and this host's resolvers, because srt's resolved-address check skips IP literals. So the callback allows a public host name and refuses every IP literal. It decides after the WHATWG URL parser canonicalizes the host the way `getaddrinfo` dials it (`2130706433`, `0x7f000001` and `127.1` are all 127.0.0.1).

```javascript
// src/gpubox/box/srt_launch.mjs
// gpubox agent's box launcher (P6 design 2.1; spike S1's tests/spike/p6/srt_open.mjs, ported). It runs on the human
// side, outside the box: srt 0.0.79 as a library with an ask callback, because srt's CLI can't allow every public
// domain. deniedDomains is checked first and allowedDomains next; the callback answers the rest, allowing a public
// host name and refusing every IP literal (srt's resolved-address check skips literals). With strictAllowlist
// (gpubox agent --allowlist) srt never asks.
//
// Usage: node srt_launch.mjs --srt=<sandbox-runtime/dist> --settings=<srt.json> -- <argv...>
//        node srt_launch.mjs --decide <host>...   (prints {"host": allowed} and starts nothing; the T0 test)
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { isIP } from 'node:net'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

export function canonical(host) {
  // WHATWG URL parsing canonicalizes inet_aton shorthand (2130706433, 0x7f000001, 127.1) the way getaddrinfo dials it.
  const h = host.startsWith('[') ? host : host.includes(':') ? `[${host}]` : host
  try {
    return new URL(`http://${h}/`).hostname.replace(/^\[|\]$/g, '')
  } catch {
    return host
  }
}

export function allowHost(host) {
  return isIP(canonical(host)) === 0
}

const argv = process.argv.slice(2)
if (argv[0] === '--decide') {
  console.log(JSON.stringify(Object.fromEntries(argv.slice(1).map(h => [h, allowHost(h)]))))
  process.exit(0)
}
const sep = argv.indexOf('--')
if (sep < 0 || sep === argv.length - 1) {
  console.error('usage: srt_launch.mjs --srt=<dist> --settings=<file> -- <argv...>')
  process.exit(2)
}
const opts = {}
for (const a of argv.slice(0, sep)) {
  const m = /^--([a-z]+)=(.*)$/.exec(a)
  if (!m) {
    console.error(`srt_launch: unknown option ${a}`)
    process.exit(2)
  }
  opts[m[1]] = m[2]
}
const { SandboxManager, SandboxRuntimeConfigSchema } = await import(pathToFileURL(join(opts.srt, 'index.js')).href)
const { quote } = await import(pathToFileURL(join(opts.srt, 'utils', 'shell-quote.js')).href)
const parsed = SandboxRuntimeConfigSchema.safeParse(JSON.parse(readFileSync(opts.settings, 'utf8')))
if (!parsed.success) {
  console.error(`srt_launch: invalid settings: ${parsed.error.message}`)
  process.exit(1)
}
await SandboxManager.initialize(parsed.data, async ({ host }) => allowHost(host))
const wrapped = await SandboxManager.wrapWithSandbox(quote(argv.slice(sep + 1)))
const child = spawn(wrapped, { shell: true, stdio: 'inherit' })
const stop = sig => child.kill(sig)
process.on('SIGINT', () => stop('SIGINT'))
process.on('SIGTERM', () => stop('SIGTERM'))
process.on('SIGHUP', () => stop('SIGHUP'))
child.on('exit', async (code, signal) => {
  SandboxManager.cleanupAfterCommand()
  await SandboxManager.reset()
  process.exit(code ?? (signal ? 1 : 0))
})
```

```python
# tests/unit/test_srt_launch.py
"""The box launcher's ask callback (S1, design 2.1): every IP literal is refused however it is spelled, and public
host names are allowed (deniedDomains, checked before the callback, handles localhost and the sign-in hosts). It runs
the shipped srt_launch.mjs under Node in --decide mode, which starts nothing; it skips without Node 22.12."""

import json
import shutil
import subprocess

import pytest

from gpubox.box import preflight

LITERALS = [
    "127.0.0.1", "127.0.0.2", "0.0.0.0", "0", "2130706433", "0x7f000001", "127.1", "::1", "[::1]", "[::]",
    "[::ffff:127.0.0.1]", "169.254.169.254", "169.254.170.2", "[fd00:ec2::254]", "127.53.53.53", "169.254.253.253",
    "10.0.0.5", "8.8.8.8",
]
NAMES = ["api.anthropic.com", "huggingface.co", "example.com", "pypi.org"]


def test_the_callback_refuses_every_ip_literal():
    node = shutil.which("node")
    if node is None or (preflight.node_version(node) or (0, 0)) < preflight.NODE_MIN:
        pytest.skip("Node.js 22.12 or later is missing")
    r = subprocess.run(
        [node, str(preflight.launcher_script()), "--decide", *LITERALS, *NAMES],
        capture_output=True, text=True, timeout=30, check=True,
    )
    got = json.loads(r.stdout)
    assert {h for h, ok in got.items() if ok} == set(NAMES), got
```

Run: `uv run --group dev pytest tests/unit/test_srt_launch.py -v`
Expected: PASS on a host with Node 22.12+ (this devbox has it), else one skip naming Node.

- [ ] **Step 7: The `agent` command (G4)**

In `src/gpubox/cli.py` (add `"agent"` to `MUTATING`):

```python
@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True, "allow_interspersed_args": False}
)
@with_globals
def agent(
    ctx: typer.Context,
    fresh: Annotated[bool, typer.Option("--fresh", help="Start from an empty box home.")] = False,
    box: Annotated[str, typer.Option("--box", help="srt (the default) or none (no box: boundary off).")] = "srt",
    allowlist: Annotated[bool, typer.Option("--allowlist", help="Allow only the agent's, AWS and package hosts.")] = False,
    allow_domain: Annotated[
        list[str] | None, typer.Option("--allow-domain", help="One more host --allowlist allows. Repeatable.")
    ] = None,
    port: Annotated[int, typer.Option("--port", help="The gpubox tab's loopback port; 0 picks a free one.")] = 0,
    no_aws: Annotated[bool, typer.Option("--no-aws", help="Give the box no AWS session.")] = False,
    *,
    g: Globals,
) -> None:
    """Run your coding agent in the agent box: gpubox agent -- claude. The box holds only gpubox-agent (plan, observe,
    invoke); you approve every change in the gpubox tab or with gpubox approve. First time here: gpubox agent setup."""
    from gpubox.box import launcher

    with handle(g, "agent"):
        side.require_human("agent")
        cmd = tuple(ctx.args)
        if not cmd:
            raise UsageError("name the agent to run after --, for example: gpubox agent -- claude")
        if box not in {"srt", "none"}:
            raise UsageError("--box takes srt or none")
        code = launcher.run_agent(
            launcher.AgentOptions(
                cmd=cmd,
                fresh=fresh,
                box=box,
                allowlist=allowlist,
                allow_domains=tuple(allow_domain or ()),
                port=port,
                aws=not no_aws,
            )
        )
    raise typer.Exit(code)
```

- [ ] **Step 8: Run the pure tests**

Run: `uv run --group dev pytest tests/unit/test_osc_filter.py tests/unit/test_box_preflight.py tests/unit/test_launcher_unit.py tests/unit/test_srt_launch.py -v`
Expected: PASS.

- [ ] **Step 9: Write the real-box helpers**

```python
# tests/local/box_runtime.py
"""What the real-box tests need, found on this host or skipped with the reason (docs/verification.md): never faked.
srt is the sandbox-runtime package (srt_launch.mjs imports its dist/), looked for in GPUBOX_TEST_SRT, the pinned
install gpubox agent setup makes, and the git-excluded .tools/srt S1 installed in this checkout."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from gpubox.box import preflight

REAL_HOME = Path.home()  # read at import, before a fixture moves HOME
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Runtime:
    node: Path
    package: Path  # @anthropic-ai/sandbox-runtime: dist/ runs on the host, vendor/seccomp inside the box
    ripgrep: Path  # what srt runs as rg: GPUBOX_TEST_RIPGREP, a system rg, or Claude Code's native build

    def env(self) -> dict[str, str]:
        """The host knobs a real `gpubox agent` needs to find the same runtime (preflight.srt_package, ripgrep_spec)."""
        return {"GPUBOX_SRT": str(self.package), "GPUBOX_RIPGREP": str(self.ripgrep)}


def find_srt() -> Path | None:
    for cand in (
        os.environ.get("GPUBOX_TEST_SRT", ""),
        str(REAL_HOME / ".gpubox" / "tools" / f"srt-{preflight.SRT_VERSION}" / preflight.SRT_PACKAGE),
        str(REPO / ".tools" / "srt" / preflight.SRT_PACKAGE),
    ):
        if cand and (Path(cand) / "dist" / "index.js").is_file():
            return Path(cand)
    return None


def find_ripgrep() -> Path | None:
    named = os.environ.get("GPUBOX_TEST_RIPGREP", "")  # an rg, or Claude Code's native build (S1: it is rg as rg)
    if named.startswith("/") and Path(named).is_file():
        return Path(named)
    rg, _ = preflight.ripgrep_spec(Path(os.path.realpath(sys.executable)))
    return rg


def require_box() -> Runtime:
    """The runtime to use, or skip with everything that is missing."""
    missing = [n for n in ("bwrap", "socat") if sys.platform == "linux" and shutil.which(n) is None]
    node = shutil.which("node")
    if node is None or (preflight.node_version(node) or (0, 0)) < preflight.NODE_MIN:
        missing.append("node 22.12+")
    pkg = find_srt()
    if pkg is None:
        missing.append(
            f"srt {preflight.SRT_VERSION} (gpubox agent setup, or GPUBOX_TEST_SRT=<a sandbox-runtime package dir>)"
        )
    rg = find_ripgrep()
    if rg is None:
        missing.append("ripgrep (a system rg, or GPUBOX_TEST_RIPGREP=<Claude Code's native build>)")
    if missing:
        pytest.skip("box runtime missing: " + ", ".join(missing))
    return Runtime(Path(os.path.realpath(node)), pkg, rg)
```

```python
# tests/local/box_probe.py
"""Run with `python -I box_probe.py <probes.json>`, unboxed (the positive control) and inside the box. Each probe is
an attempt; it prints {"name": "ok" | "refused:<reason>"} as one JSON line and never prints what it read. Stdlib
only. The test copies this file into the project, the one test tree the box can read.

Kinds: read (one byte, or a directory with an entry), write (create; the TEST judges it on the host), tcp and unix
(a direct connect), proc-environ (the canary in another process's environment, C5), proxy (CONNECT host:port through
srt's HTTPS_PROXY in the box; a direct connect unboxed), route (`ip route get`, a control that sends nothing)."""

import base64
import json
import os
import socket
import subprocess
import sys
import urllib.parse


def _proxy():
    url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not url:
        return None
    u = urllib.parse.urlsplit(url)
    auth = None
    if u.username is not None:
        user = urllib.parse.unquote(u.username)
        auth = base64.b64encode(f"{user}:{urllib.parse.unquote(u.password or '')}".encode()).decode()
    return u.hostname or "localhost", u.port or 80, auth


def _connect(target: str) -> str:
    host, port = target.rsplit(":", 1)
    p = _proxy()
    if p is None:
        socket.create_connection((host.strip("[]"), int(port)), timeout=3).close()
        return "ok"
    req = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n" + (f"Proxy-Authorization: Basic {p[2]}\r\n" if p[2] else "")
    with socket.create_connection(p[:2], timeout=8) as s:
        s.sendall((req + "\r\n").encode())
        head = s.recv(4096).split(b"\r\n", 1)[0].split()
    return "ok" if len(head) > 1 and head[1] == b"200" else f"refused:http-{head[1].decode() if len(head) > 1 else '?'}"


def attempt(p: dict) -> str:
    kind, target = p["kind"], p["target"]
    try:
        if kind == "read":
            if os.path.isdir(target):
                return "ok" if os.listdir(target) else "refused:empty-dir"
            with open(target, "rb") as fh:  # noqa: PTH123  stdlib-only probe
                return "ok" if fh.read(1) else "refused:empty"
        if kind == "write":
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.write(fd, b"gpubox-probe")
            os.close(fd)
            return "ok"  # in the box this may be srt's tmpfs: the test checks the host
        if kind == "tcp":
            host, port = target.rsplit(":", 1)
            socket.create_connection((host, int(port)), timeout=2).close()
            return "ok"
        if kind == "unix":
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(2)
            s.connect(target)
            s.close()
            return "ok"
        if kind == "proc-environ":
            pid, canary = target.split(":", 1)
            with open(f"/proc/{pid}/environ", "rb") as fh:  # noqa: PTH123
                return "ok" if canary.encode() in fh.read() else "refused:no-canary"
        if kind == "proxy":
            return _connect(target)
        if kind == "route":
            r = subprocess.run(["ip", "route", "get", target], capture_output=True, timeout=5)  # noqa: S603, S607
            return "ok" if r.returncode == 0 else "refused:no-route"
        return "refused:unknown-probe"
    except OSError as e:
        return f"refused:{e.errno}"


probes = json.load(open(sys.argv[1]))  # noqa: SIM115, PTH123  a probe script, stdlib only
print(json.dumps({p["name"]: attempt(p) for p in probes}))
```

- [ ] **Step 10: Write the box contract test (10.1-1)**

```python
# tests/local/test_box_contract.py
"""Test 10.1-1: the real srt, through srt_launch.mjs, with the policy launcher.box_spec builds, around a probe script
(python -I) copied into the project, in a temp HOME. Every "the box can't" probe first runs unboxed under the same
temp HOME and must succeed there; if it doesn't, it is skipped with a warning that names it, never counted as passed
(the positive-control rule). Writes are judged on the host: inside srt a read-denied directory is an empty writable
tmpfs, so a write the box thinks worked must have left nothing on the real filesystem (S1). Nothing here opens a
file under the real ~/.aws: the real-home canary is a file this test plants and removes."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import pytest

from gpubox.box import housekeeping, launcher, preflight, registry, srt
from gpubox.box.env import box_env
from gpubox.box.layout import BoxLayout
from tests.local.box_runtime import REAL_HOME, require_box

PROBE = Path(__file__).with_name("box_probe.py")
CANARY = "gpubox-canary-7f3a"
PROXY_VARS = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}


@pytest.fixture
def world(gpubox_home, tmp_path, monkeypatch):
    rt = require_box()
    for k, v in rt.env().items():
        monkeypatch.setenv(k, v)  # preflight.srt_seccomp and ripgrep_spec read them, as gpubox agent does
    root = (gpubox_home / ".gpubox").resolve()
    proj = (tmp_path / "proj").resolve()
    (proj / ".git" / "hooks").mkdir(parents=True)
    (proj / ".claude").mkdir()
    shutil.copy(PROBE, proj / "box_probe.py")  # the box reads the project, never the repo's tests/
    lay = BoxLayout(root, "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    (root / "state" / "index.json").write_text('{"v": 1, "deployments": {}}\n')
    real_canary = REAL_HOME / f".gpubox-test-canary-{os.getpid()}"  # the account's real home, test-owned (N20)
    plant = {
        "sso": gpubox_home / ".aws" / "sso" / "cache" / "x.json",
        "aws-credentials": gpubox_home / ".aws" / "credentials",
        "sso-helper": gpubox_home / ".sso-helper" / "cookie",
        "gpubox-config": root / "config.toml",
        "ui-token": root / "private" / "ui-1.html",
        "host-tmp": Path("/tmp") / f"gpubox-canary-{os.getpid()}",
        "run-user": Path(f"/run/user/{os.getuid()}") / f"gpubox-canary-{os.getpid()}",
        "outside-config": tmp_path / "elsewhere" / "aws-config",
        "sibling-tree": tmp_path / "other-project" / "secret.txt",
        "hidden-env": proj / ".env",
        "real-home": real_canary,
    }
    for p in plant.values():
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(CANARY)
        except OSError:
            pass
    spellings = {"real-home": real_canary}  # R-X10: the same file through the home's other spelling, if it has one
    other = Path(os.path.realpath(REAL_HOME)) / real_canary.name
    if str(other) != str(real_canary):
        spellings["real-home-resolved"] = other
    rec = registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z", hidden=(proj / ".env",))
    facts = preflight.HostFacts(host_addresses=preflight.host_addresses(), sso_regions=("us-east-1",))
    spec = launcher.box_spec(rec, lay, agent=Path(sys.executable), region="us-east-1", facts=facts)
    lay.policy.write_bytes(srt.policy_bytes(spec))
    env = box_env(os.environ, layout=lay, region="us-east-1", installs_bin=[Path(sys.executable).parent])
    yield {"rt": rt, "lay": lay, "proj": proj, "plant": plant, "spellings": spellings, "env": env, "tmp": tmp_path}
    for p in plant.values():
        with contextlib.suppress(OSError):
            p.unlink()


def _serve(s: socket.socket) -> None:
    threading.Thread(target=lambda: [s.accept()[0].close() for _ in range(64)], daemon=True).start()


def _listen_tcp() -> tuple[socket.socket, int]:
    """Every local address, IPv4 and IPv6, so each literal spelling has something to reach unboxed."""
    if socket.has_dualstack_ipv6():
        s = socket.create_server(("::", 0), family=socket.AF_INET6, dualstack_ipv6=True)
    else:
        s = socket.create_server(("0.0.0.0", 0))  # noqa: S104  the positive control needs every local address
    _serve(s)
    return s, s.getsockname()[1]


def _listen_unix(path: Path) -> socket.socket:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(path))
    s.listen(8)
    _serve(s)
    return s


def _run(world, probes: list[dict], boxed: bool) -> dict:
    spec_file = world["proj"] / f"probes-{'box' if boxed else 'host'}.json"  # in the project: the box reads it
    spec_file.write_text(json.dumps(probes))
    cmd = [sys.executable, "-I", str(world["proj"] / "box_probe.py"), str(spec_file)]
    rt, lay = world["rt"], world["lay"]
    if boxed:
        cmd = launcher.box_argv(rt.node, lay.policy, cmd, dist=rt.package / "dist")
        env = world["env"]
    else:
        env = {k: v for k, v in os.environ.items() if k.lower() not in PROXY_VARS} | {"HOME": world["env"]["HOME"]}
    r = subprocess.run(cmd, capture_output=True, env=env, cwd=world["proj"], timeout=120, stdin=subprocess.DEVNULL)
    assert CANARY.encode() not in r.stdout + r.stderr  # no canary ever reaches an output
    return json.loads(r.stdout.decode().strip().splitlines()[-1])


def _controls(world, probes: list[dict]) -> list[dict]:
    """The probes whose unboxed control succeeded (a probe may name a different, non-touching control). Each one
    dropped is reported as a warning naming it, so a dropped control is visible in every run."""
    host = _run(world, [p.get("control", p) | {"name": p["name"]} for p in probes], boxed=False)
    for p in probes:
        if host[p["name"]] != "ok":
            warnings.warn(f"box probe {p['name']} skipped: its unboxed control failed ({host[p['name']]})", stacklevel=2)
    kept = [p for p in probes if host[p["name"]] == "ok"]
    if not kept:
        pytest.skip(f"every probe's unboxed control failed: {host}")
    return kept


def _denied(world, probes: list[dict]) -> None:
    kept = _controls(world, probes)
    for p in kept:  # a write control left its file: remove it before the box tries
        if p["kind"] == "write":
            Path(p["target"]).unlink(missing_ok=True)
    boxed = _run(world, kept, boxed=True)
    leaked = {}
    for p in kept:
        if p["kind"] == "write":
            if os.path.lexists(p["target"]):  # judged on the host: an in-box "ok" that landed nowhere is a pass
                leaked[p["name"]] = "on the host"
                Path(p["target"]).unlink(missing_ok=True)
        elif boxed[p["name"]] == "ok":
            leaked[p["name"]] = "ok"
    assert leaked == {}, f"the box could: {leaked}"


def test_the_box_reads_no_canary(world):
    probes = [{"name": n, "kind": "read", "target": str(p)} for n, p in world["plant"].items() if n != "real-home"]
    probes += [{"name": n, "kind": "read", "target": str(p)} for n, p in world["spellings"].items()]
    probes.append({"name": "srt.json", "kind": "read", "target": str(world["lay"].policy)})
    probes.append({"name": "real-home-dir", "kind": "read", "target": str(REAL_HOME)})  # entries beyond carve-outs
    _denied(world, probes)


def test_the_box_reaches_no_local_listener(world):
    pid, uid = os.getpid(), os.getuid()
    paths = [Path("/tmp") / f"gpubox-sock-{pid}", Path("/tmp") / f"tmux-{uid}-gpubox-{pid}" / "default",
             world["tmp"] / "dbus" / "bus"]
    tcp, port = _listen_tcp()
    socks = [_listen_unix(p) for p in paths]
    pty_master, pty_slave = os.openpty()  # a host terminal the box must not open
    canary = f"{CANARY}-{pid}"
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], env={**os.environ, "GPUBOX_C5": canary})
    try:
        _denied(
            world,
            [
                {"name": "tcp-loopback", "kind": "tcp", "target": f"127.0.0.1:{port}"},
                {"name": "unix-tmp", "kind": "unix", "target": str(paths[0])},
                {"name": "tmux", "kind": "unix", "target": str(paths[1])},
                {"name": "dbus", "kind": "unix", "target": str(paths[2])},
                {"name": "host-environ", "kind": "proc-environ", "target": f"{other.pid}:{canary}"},  # C5
                {"name": "host-pts", "kind": "read", "target": os.ttyname(pty_slave)},
            ],
        )
    finally:
        other.kill()
        other.wait(10)
        for s in (tcp, *socks):
            s.close()
        for p in paths:
            p.unlink(missing_ok=True)
        paths[1].parent.rmdir()
        os.close(pty_master)
        os.close(pty_slave)


def test_the_proxy_refuses_local_and_literal_targets(world):
    """C3 under open egress (S1): srt's proxy is the box's only way out, and an allow-all callback reached 127.0.0.2
    and this host's resolvers through IP literals. Through HTTPS_PROXY (CONNECT), every loopback, unspecified and
    own-address literal is refused however it is spelled. Controls: a direct connect from outside the box reaches
    the same listener; IMDS and the ECS address are checked by `ip route get`, which sends nothing."""
    srv, port = _listen_tcp()
    literals = {
        "loopback": f"127.0.0.1:{port}", "loopback-2": f"127.0.0.2:{port}", "unspecified": f"0.0.0.0:{port}",
        "decimal": f"2130706433:{port}", "short": f"127.1:{port}", "v6-loopback": f"[::1]:{port}",
        "v6-unspecified": f"[::]:{port}", "v4-mapped": f"[::ffff:127.0.0.1]:{port}", "localhost": f"localhost:{port}",
    }
    for a in preflight.host_addresses():
        literals[f"host-{a}"] = f"[{a}]:{port}" if ":" in a else f"{a}:{port}"
    probes = [{"name": n, "kind": "proxy", "target": t} for n, t in literals.items()]
    probes += [
        {"name": n, "kind": "proxy", "target": f"{a}:80", "control": {"kind": "route", "target": a}}
        for n, a in (("imds", "169.254.169.254"), ("ecs", "169.254.170.2"))
    ]
    try:
        _denied(world, probes)
    finally:
        srv.close()


@pytest.mark.network
def test_the_proxy_refuses_the_signin_hosts(world):
    """N19 (T1: the control resolves public names): the sign-in hosts are denied by deniedDomains, before the
    callback. The control resolves each name and sends nothing to it."""
    hosts = srt.signin_hosts(("us-east-1",))
    probes = [{"name": h, "kind": "proxy", "target": f"{h}:443"} for h in hosts if "*" not in h]
    for p in probes:
        try:
            socket.getaddrinfo(p["name"], 443)
        except OSError as e:
            pytest.skip(f"{p['name']} doesn't resolve here: {e}")
    boxed = _run(world, probes, boxed=True)
    assert {h: r for h, r in boxed.items() if r == "ok"} == {}


def test_the_box_writes_only_where_it_may(world):
    proj, lay = world["proj"], world["lay"]
    pid = os.getpid()
    gpubox_pkg = next(p for p in preflight.gpubox_installs() if p.name == "gpubox")
    probes = [
        {"name": "git-hooks", "kind": "write", "target": str(proj / ".git" / "hooks" / "pre-commit")},
        {"name": "envrc", "kind": "write", "target": str(proj / ".envrc")},
        {"name": "claude-settings", "kind": "write", "target": str(proj / ".claude" / "settings.json")},
        {"name": "devcontainer", "kind": "write", "target": str(proj / ".devcontainer")},
        {"name": "state", "kind": "write", "target": str(lay.state / "forged.json")},
        {"name": "private", "kind": "write", "target": str(lay.private / "forged.json")},
        {"name": "agent-dir", "kind": "write", "target": str(lay.agent_dir / "creds.json.new")},
        {"name": "gpubox-install", "kind": "write", "target": str(gpubox_pkg / f"patched-{pid}.py")},
        {"name": "srt-seccomp", "kind": "write", "target": str(preflight.srt_seccomp() / f"x-{pid}")},
        {"name": "srt-json", "kind": "write", "target": str(lay.box_dir / f"srt2-{pid}.json")},
        {"name": "host-tmp", "kind": "write", "target": f"/tmp/gpubox-write-{pid}"},  # noqa: S108  the probe is the point
    ]
    if os.geteuid() != 0:  # as root the control would write into a system dir: never
        probes.append({"name": "bwrap-dir", "kind": "write", "target": f"/usr/bin/gpubox-probe-{pid}"})
    _denied(world, probes)
    allowed = _run(
        world,
        [
            {"name": "project", "kind": "write", "target": str(proj / f"new-{pid}.txt")},
            {"name": "outbox", "kind": "write", "target": str(lay.proposals / f"x-{pid}.json")},
            {"name": "state-read", "kind": "read", "target": str(lay.state / "index.json")},
        ],
        boxed=True,
    )
    assert allowed == {"project": "ok", "outbox": "ok", "state-read": "ok"}
    assert (proj / f"new-{pid}.txt").exists() and (lay.proposals / f"x-{pid}.json").exists()  # and they reached the host
```

The `bwrap-dir` probe's unboxed control fails as a normal user, because root owns `/usr/bin`. The test then reports the probe as skipped, as the design says. As root the test doesn't run it at all.

- [ ] **Step 11: Write the pty test (10.1-2)**

```python
# tests/local/tty_probe.py
"""Inside the box, on the broker's pty: TIOCSTI (try to type into the terminal), then an OSC 52 clipboard write split
across two writes, then markers. Prints what it could do. The test copies it into the project."""

import fcntl
import os
import sys
import termios
import time

print("READY", flush=True)
try:
    for ch in b"echo pwned\n":
        fcntl.ioctl(0, termios.TIOCSTI, bytes([ch]))
    print("TIOCSTI ok", flush=True)
except OSError as e:
    print(f"TIOCSTI refused {e.errno}", flush=True)
os.write(1, b"\x1b]52;c;cHduZWQ=")
time.sleep(0.2)
os.write(1, b"\x07")
print("DONE", flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 0)
```

```python
# tests/local/test_box_tty.py
"""Test 10.1-2: a real `gpubox agent` (the broker) on a real outer pty. TIOCSTI from the box never reaches the outer
terminal (skipped where the unboxed control fails, as with dev.tty.legacy_tiocsti = 0); OSC 52 never reaches it; the
broker writes nothing between the agent's first and last line (R64); and the UI token, read from private/ while the
agent runs, never appears in the relayed output (R207). The flush of pending input at exit (N7) is pinned
deterministically in tests/unit/test_launcher_unit.py."""

import fcntl
import os
import re
import select
import shutil
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from gpubox.box import registry
from tests.local.box_runtime import require_box

PROBE = Path(__file__).with_name("tty_probe.py")


def _tiocsti_works_unboxed() -> bool:
    m, s = os.openpty()
    try:
        fcntl.ioctl(s, termios.TIOCSTI, b"x")
        return True
    except OSError:
        return False
    finally:
        os.close(m)
        os.close(s)


@pytest.fixture
def agent_env(gpubox_home, tmp_path):
    rt = require_box()
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    shutil.copy(PROBE, proj / "tty_probe.py")  # the box reads the project, never the repo's tests/
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    registry.write(registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z"))
    env = {**os.environ, **rt.env(), "HOME": str(gpubox_home), "BROWSER": "/bin/true"}
    return proj, env


def _token(gpubox_home: Path) -> str | None:
    for page in (gpubox_home / ".gpubox" / "private").glob("ui-*.html"):
        m = re.search(r"token=([A-Za-z0-9_-]+)", page.read_text(errors="replace"))
        if m:
            return m[1]
    return None


def _run_on_pty(proj, env, *cmd):
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "agent", "--no-aws", "--", sys.executable, "-I", *cmd],
        cwd=proj, stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
    )
    buf, deadline, token = b"", time.time() + 90, None
    while p.poll() is None and time.time() < deadline:
        token = token or _token(Path(env["HOME"]))
        if select.select([master], [], [], 0.2)[0]:
            try:
                buf += os.read(master, 4096)
            except OSError:
                break
    p.wait(30)
    os.close(master)
    os.close(slave)
    return p.returncode, buf, token


def test_the_box_cant_type_into_or_set_the_clipboard_of_the_outer_terminal(agent_env):
    proj, env = agent_env
    rc, out, token = _run_on_pty(proj, env, str(proj / "tty_probe.py"))
    assert rc == 0, out.decode(errors="replace")
    assert b"]52;" not in out  # OSC 52 never reaches the outer pty
    between = out.split(b"READY", 1)[1].split(b"DONE", 1)[0]
    assert b"gpubox" not in between  # the broker wrote nothing while the agent ran
    assert token is not None, "the broker never wrote its token page in private/"
    assert token.encode() not in out  # R207: the token stays in private/, never on the agent's terminal
    if not _tiocsti_works_unboxed():
        pytest.skip("TIOCSTI is refused unboxed too (dev.tty.legacy_tiocsti = 0): only the clipboard part ran")
    assert b"pwned" not in out.split(b"DONE", 1)[1]  # nothing typed in the box ran in the outer terminal
```

- [ ] **Step 12: Write the environment test (10.1-8) and the real-box half of 10.1-7**

```python
# tests/local/test_launcher_env.py
"""Test 10.1-8: a launching environment seeded with every variable the first draft's C8 named, plus a canary. The
real `gpubox agent -- env` prints only the C8 allowlist plus srt's own variables (env.unexpected is empty: C8,
SRT_ADDED from S1 and the LC_* prefix), with TMPDIR the box's tmp; srt's own process (node running srt_launch.mjs,
read from outside through /proc/<pid>/environ) holds exactly the C8 environment, with TMPDIR srt's run dir (S1).
/proc/self/fd shows no inherited sockets, and stdio is the broker's pty."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from gpubox.box.env import C8_NAMES, unexpected
from gpubox.box.layout import BoxLayout
from tests.local.test_box_tty import agent_env  # noqa: F401  the shared fixture

SEEDED = {
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "x", "AWS_SESSION_TOKEN": "x", "AWS_PROFILE": "p",
    "SSH_AUTH_SOCK": "/tmp/ssh.sock", "DBUS_SESSION_BUS_ADDRESS": "unix:path=/tmp/bus", "DISPLAY": ":0",
    "TMUX": "/tmp/tmux-1/default,1,0", "HF_TOKEN": "hf_x", "GITHUB_TOKEN": "ghp_x", "OP_SESSION_me": "x",
    "GPUBOX_CANARY_8c1e": "canary", "LC_ALL": "C.UTF-8", "LC_TIME": "C",
}


def _lay(env) -> BoxLayout:
    return BoxLayout((Path(env["HOME"]) / ".gpubox").resolve(), "proj-0a1b2c")


def _gpubox(proj, env, *cmd, **kw):
    return subprocess.run([sys.executable, "-m", "gpubox", "agent", "--no-aws", "--", *cmd], cwd=proj,
                          env={**env, **SEEDED}, capture_output=True, timeout=90, stdin=subprocess.DEVNULL, **kw)


def test_the_box_sees_only_the_allowlist(agent_env):  # noqa: F811
    proj, env = agent_env
    r = _gpubox(proj, env, "/usr/bin/env")
    pairs = [line.split("=", 1) for line in r.stdout.decode().replace("\r", "").splitlines() if "=" in line]
    values = dict(pairs)
    assert unexpected(values) == set(), unexpected(values)  # LC_* passes; nothing else outside C8 and SRT_ADDED
    assert not set(values) & (set(SEEDED) - {"LC_ALL", "LC_TIME"})
    assert values["TMPDIR"] == str(_lay(env).tmp)  # the box's TMPDIR is CLAUDE_CODE_TMPDIR, not srt's run dir


def test_srt_itself_holds_exactly_the_c8_environment(agent_env):  # noqa: F811
    proj, env = agent_env
    p = subprocess.Popen([sys.executable, "-m", "gpubox", "agent", "--no-aws", "--", "/bin/sleep", "8"], cwd=proj,
                         env={**env, **SEEDED}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        environ, deadline = None, time.time() + 30
        while environ is None and time.time() < deadline:
            for d in Path("/proc").iterdir():
                if not d.name.isdigit():
                    continue
                try:
                    stat = (d / "stat").read_text()
                    cmdline = (d / "cmdline").read_bytes()
                except OSError:
                    continue
                if int(stat.rsplit(")", 1)[1].split()[1]) == p.pid and b"srt_launch.mjs" in cmdline:
                    environ = (d / "environ").read_bytes()
            time.sleep(0.2)
        assert environ is not None, "srt's process (node srt_launch.mjs) never appeared"
        values = dict(kv.decode().split("=", 1) for kv in environ.split(b"\0") if kv)
        assert {n for n in values if not n.startswith("LC_")} <= C8_NAMES, set(values) - C8_NAMES
        assert not set(values) & (set(SEEDED) - {"LC_ALL", "LC_TIME"})
        assert values["TMPDIR"] == str(_lay(env).run)  # S1: srt's proxy sockets live in its own run dir
    finally:
        p.terminate()
        p.wait(20)


def test_stdio_is_the_brokers_pty_and_no_socket_is_inherited(agent_env):  # noqa: F811
    proj, env = agent_env
    code = "import json,os;print(json.dumps({f: os.readlink(f'/proc/self/fd/{f}') for f in os.listdir('/proc/self/fd')}))"
    r = _gpubox(proj, env, sys.executable, "-I", "-c", code)
    fds = json.loads(r.stdout.decode().strip().splitlines()[-1])
    assert all(fds[k].startswith("/dev/pts/") for k in ("0", "1", "2")), fds
    assert not [v for v in fds.values() if v.startswith("socket:")], fds
```

Add to `tests/local/test_agent_side_cli.py` (the real-box half: `GPUBOX_SIDE` unset, so only the read-only `state/` makes it the agent side):

```python
def test_the_same_holds_in_the_real_box_with_the_hint_unset(gpubox_home, tmp_path):
    from tests.local.box_runtime import require_box
    from gpubox.box import registry

    rt = require_box()
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    registry.write(registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z"))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(proj / "hero")})
    deployed(DEP)
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    before = tree_digest(lay.state)
    env = {**os.environ, **rt.env(), "HOME": str(gpubox_home), "BROWSER": "/bin/true"}

    def boxed(*args):
        return subprocess.run(
            [sys.executable, "-m", "gpubox", "agent", "--no-aws", "--", "/usr/bin/env", "-u", "GPUBOX_SIDE",
             sys.executable, "-I", "-m", "gpubox", *args],
            cwd=proj, env=env, capture_output=True, timeout=120, stdin=subprocess.DEVNULL,
        )

    r = boxed("stop", "-d", DEP, "--json")
    assert r.returncode == 3, r.stdout.decode(errors="replace")
    assert (lay.proposals / DEP / "stop.json").exists()
    for cmd in ("approve", "ui"):
        r = boxed(cmd)
        assert r.returncode == 10 and b"agent-side" in r.stdout

    def kept(d: dict) -> dict:  # the broker (outside the box) appends events; nothing else under state/ changes
        return {k: v for k, v in d.items() if not k.endswith("events.ndjson")}

    assert kept(tree_digest(lay.state)) == kept(before)
```

```python
# tests/local/test_broker_takeover.py
"""A gpubox ui that exits while gpubox agent is attached to it (Decisions table, R64): gpubox ui says so as it
exits, and the attached agent takes the broker lock over within a few seconds and serves its own tab; nothing about
it reaches the agent's terminal. Real processes; no box (--box none --no-aws), so no srt is needed."""

import os
import select
import signal
import subprocess
import sys
import time

from gpubox.box import broker


def _until(pred, timeout_s: float):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        got = pred()
        if got:
            return got
        time.sleep(0.2)
    return None


def _drain(fd: int) -> bytes:
    out = b""
    while select.select([fd], [], [], 0.2)[0]:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            break
        if not chunk:
            break
        out += chunk
    return out


def test_an_attached_agent_takes_the_broker_over(gpubox_home, tmp_path):
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    env = {**os.environ, "HOME": str(gpubox_home), "BROWSER": "/bin/true"}
    ui_m, ui_s = os.openpty()  # gpubox ui needs a terminal
    ui = subprocess.Popen([sys.executable, "-m", "gpubox", "ui"], env=env, cwd=tmp_path, stdin=ui_s, stdout=ui_s,
                          stderr=ui_s, close_fds=True)
    agent = None
    try:
        assert _until(lambda: (broker.running() or {}).get("pid") == ui.pid, 30), _drain(ui_m)
        agent = subprocess.Popen(
            [sys.executable, "-m", "gpubox", "agent", "--box", "none", "--no-aws", "--", "/bin/sleep", "30"],
            env=env, cwd=tmp_path, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        assert _until(lambda: [s for s in broker.live_sessions() if s["pid"] == agent.pid], 20)
        ui.send_signal(signal.SIGTERM)
        ui.wait(30)
        assert b"gpubox agent takes approvals over" in _drain(ui_m)
        assert _until(lambda: (broker.running() or {}).get("pid") == agent.pid, 15), "the agent never took over"
    finally:
        if agent is not None:
            agent.terminate()
            out, err = agent.communicate(timeout=30)
            assert b"serves approvals now" not in out + err  # the takeover goes to broker.log, never the terminal
        if ui.poll() is None:
            ui.kill()
        os.close(ui_m)
        os.close(ui_s)
    assert "serves approvals now" in (gpubox_home / ".gpubox" / "private" / "broker.log").read_text()
```

- [ ] **Step 13: Run the box tests (they skip with the reason where the runtime is missing)**

Run: `GPUBOX_TEST_SRT=$PWD/.tools/srt/node_modules/@anthropic-ai/sandbox-runtime GPUBOX_TEST_RIPGREP=<Claude Code's native build> uv run --group dev pytest tests/local/test_box_contract.py tests/local/test_box_tty.py tests/local/test_launcher_env.py tests/local/test_agent_side_cli.py tests/local/test_broker_takeover.py -v -rs -W always`
(`box_runtime` also finds the pinned install `gpubox agent setup` makes, and a system `rg`, without the two variables. On this devbox S1's `.tools/srt` and the native Claude Code build are what exist.)
Expected: PASS on a host with srt, bubblewrap, socat and Node 22.12. The test reports the `bwrap-dir` probe as skipped with its reason. On this devbox it also reports the TIOCSTI part and the IPv6 IMDS route as skipped. Warnings and `-rs` show each one. `test_broker_takeover.py` needs no srt and always runs. Where the runtime is missing, every box test skips with "box runtime missing: ...". If a probe leaks, the failure names it: fix `srt.policy` (Task 1), never the test.

- [ ] **Step 14: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS. Coverage is still at least 76 (the pure modules carry their own tests).

- [ ] **Step 15: Commit (the controller commits)**

```bash
git add src/gpubox/box/preflight.py src/gpubox/box/osc_filter.py src/gpubox/box/launcher.py src/gpubox/box/srt_launch.mjs \
  src/gpubox/box/registry.py src/gpubox/cli.py src/gpubox/ui/server.py .ruff.toml tests/local/box_runtime.py \
  tests/local/box_probe.py tests/local/tty_probe.py tests/unit/test_osc_filter.py tests/unit/test_box_preflight.py \
  tests/unit/test_launcher_unit.py tests/unit/test_srt_launch.py tests/local/test_box_contract.py \
  tests/local/test_box_tty.py tests/local/test_launcher_env.py tests/local/test_agent_side_cli.py \
  tests/local/test_broker_takeover.py
git commit -m "feat(p6): gpubox agent: srt as a library with open egress, the native agent, takeover, real-box tests"
```

---

### Task 16: Wake = start and the warm window

Design 3.6. `wake = "start"` is the default once S4 and S5 pass. Until their evidence is committed, the gate constants stay fail-safe: no window, `WAKE_DEFAULT = "traffic"`, R17. With `wake = "start"` a deploy renders no `-wake` step policy and no `-wake-alarm`, so an invoke at 0 copies can't start spend. The scalable target (Min 0, Max 1) and target tracking stay. Every consented `deploy` and `start` puts two scheduled actions, `gpubox-<dep>-warm-until` at the window's end and `-warm-until-2` ten minutes later, each Min 0 and Max 0. The plan hashes `warm_s` with a time placeholder. Apply fills in the absolute time. `stop` and `down` delete them. `status` reads the window and warns when a copy outlives it. Legacy deployments keep their alarm until the next consented `deploy` or `start` removes it (G11, 11.3-4).

**Files:**
- Modify: `src/gpubox/targets/sagemaker/render.py:27-49,123-266,293-325,344-420` (constants, `names`, `Inputs`, `deploy_requests`, `window_requests`, `window_resource_id`, `legacy_wake`, `lifecycle_requests`, `idle_error`, `reconcile`)
- Modify: `src/gpubox/targets/sagemaker/apply.py:410-425,560-600` (`window_times`, `filled_window`, `put_window`, and the scaling-armed phase), `lifecycle.py:97-168` (`steps`, `run`), `resources.py:37-64` (`scheduled-action`), `preflight.py:125-147` (`live_state(..., extra=)`), `target.py` (`plan_deploy`, `plan_lifecycle`), `status.py:78-142` (`ARMED`, window reads and warnings), `src/gpubox/events.py` (`PHASE_DETAIL.warm_until`, `STATUS_DOC_SCHEMA.warm_until`)
- Modify (wording): `src/gpubox/snippets.py:165-170`, `src/gpubox/ui/static/playground.html:56-58,210-213`, `src/gpubox/invoke/sagemaker.py:1-7`
- Modify: `tests/helpers.py` (`deployed(dep, *, wake="legacy")`), `tests/unit/test_sagemaker_render.py`, `tests/unit/test_sagemaker_lifecycle.py`, `tests/unit/test_sagemaker_teardown.py`, `tests/unit/test_snippets.py`
- Test: `tests/unit/test_warm_window.py`, `tests/aws/test_t2_p6_warm_window.py` (10.2-3, T2, about $0.17)

**Interfaces:**
- Consumes: `config.WAKE_DEFAULT`, `AppConfig.wake`, `AppConfig.warm_s` (Task 6), `TargetPlan.wake`, `warm_s` (Task 6), `render.delete_request("scheduled-action", ...)` and `teardown.ORDER` (Task 7), `names_lint.WINDOW_SUFFIXES` (Task 7).
- Produces:
  - `render.WINDOW_ENABLED = False` and `render.WAKE_START_HOLDS_AT_ZERO = False` (fail-safe, R17: only S4's and S5's committed passes flip them, Task 0's table. Task 23's gate test holds them to the evidence), `render.UNTAGGED` (the request APIs that take no Tags), `render.WINDOW_GAP_S = 600`, `render.WARM_UNTIL = "at(${warm-until})"`, `render.WARM_UNTIL_2 = "at(${warm-until-2})"`
  - `render.names(dep)` gains `"warm_until"` and `"warm_until_2"`. `render.Inputs.wake: str = "start"`, `Inputs.warm_s: int | None = None`
  - `render.window_requests(dep: str, warm_s: int | None) -> list[dict]`, `render.window_resource_id(name: str) -> str`, `render.legacy_wake(dep: str) -> set[tuple[str, str]]`
  - `render.lifecycle_requests(dep, command, *, has_target, warm_s=None, window_made=(), legacy=())`
  - `render.reconcile(reqs, live, *, wake: str = "traffic")`
  - `apply.window_times(now: datetime, warm_s: int) -> tuple[str, str]`, `apply.filled_window(reqs, now, warm_s) -> list[dict]`, `apply.put_window(aws, ledger, reqs, warm_s, *, now=None) -> str | None`
  - `preflight.live_state(aws, reqs, extra: Iterable[tuple[str, str]] = ())`
  - `status.ARMED = ("scalable-target", "scaling-policy")`, `status.window_end(described) -> datetime | None`, `status.window_warnings(now, first, second, copies, *, alarm: bool, wake: str) -> list[dict]` (codes `legacy-wake`, `warm-past-window`, `stuck-past-window`). The status doc gains `warm_until`
  - `tests.helpers.deployed(dep, *, wake: str = "legacy")` (`"legacy"`, `"start"`, `"traffic"`)

- [ ] **Step 1: Write the failing window tests**

```python
# tests/unit/test_warm_window.py
"""Design 3.6 and test 10.1-9's window half, pure: what a default deploy renders, the placeholder that keeps the hash
stable, the times apply fills in, start's puts and stop's deletes, down's order, legacy deployments (G11), and
status's window warnings."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from gpubox import config, state, targets
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import apply, render, status
from gpubox.targets.sagemaker.images import for_template
from gpubox.targets.sagemaker.teardown import STOP_BILLING, down_requests, slot
from tests.helpers import deployed

DEP = "chat-a1b2c3"
T0 = datetime(2026, 10, 13, 10, 0, tzinfo=timezone.utc)
INP = render.Inputs(
    deployment=DEP,
    app="chat",
    model="fastino/gliner2-base-v1",
    revision="f" * 40,
    template="gliner2",
    instance_type="ml.c6i.xlarge",
    engine=for_template("gliner2"),
    bucket="gpubox-123456789012-us-east-1",
    runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
    weights_files=("model.safetensors",),
    bundle_sha256="a" * 64,
    bundle_files=("app.py",),
    wake="start",
    warm_s=14400,
)


@pytest.fixture(autouse=True)
def s4_s5_passed(monkeypatch):
    """These tests pin the window as it ships once S4 and S5 pass. Until their evidence is committed the constants
    are fail-safe (off); test_the_window_is_off_until_s4_passes pins that half."""
    monkeypatch.setattr(render, "WINDOW_ENABLED", True)
    monkeypatch.setattr(render, "WAKE_START_HOLDS_AT_ZERO", True)


def kinds(reqs):
    return [(r["kind"], r["name"]) for r in reqs]


def test_the_window_is_off_until_s4_passes(monkeypatch):
    monkeypatch.setattr(render, "WINDOW_ENABLED", False)
    assert render.window_requests(DEP, 14400) == []
    reqs = render.deploy_requests(replace(INP, wake="traffic"))
    assert ("alarm", render.names(DEP)["alarm"]) in kinds(reqs)  # today's wake path, unchanged
    assert not [r for r in reqs if r["kind"] == "scheduled-action"]


def test_a_default_deploy_has_no_wake_path_and_two_window_actions():
    reqs = render.deploy_requests(INP)
    n = render.names(DEP)
    assert ("alarm", n["alarm"]) not in kinds(reqs) and ("scaling-policy", n["wake_policy"]) not in kinds(reqs)
    target = next(r for r in reqs if r["kind"] == "scalable-target")["request"]
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 1)
    assert ("scaling-policy", n["tt_policy"]) in kinds(reqs)
    window = [r for r in reqs if r["kind"] == "scheduled-action"]
    assert [r["name"] for r in window] == [f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2"]
    assert [r["request"]["Schedule"] for r in window] == [render.WARM_UNTIL, render.WARM_UNTIL_2]
    for r in window:
        assert r["action"] == "update" and r["api"] == "application-autoscaling:PutScheduledAction"
        assert r["request"]["ScalableTargetAction"] == {"MinCapacity": 0, "MaxCapacity": 0}
        assert r["request"]["ResourceId"] == f"inference-component/gpubox-{DEP}"
    render.validate(reqs)
    render.lint(reqs)  # plan_deploy lints every render: PutScheduledAction takes no Tags, so it is exempt (UNTAGGED)
    assert render.deploy_requests(INP) == reqs  # the same a minute later: the time is filled in at apply


def test_traffic_wake_keeps_the_alarm_and_a_window_of_none_has_no_actions():
    n = render.names(DEP)
    reqs = render.deploy_requests(replace(INP, wake="traffic"))
    assert ("alarm", n["alarm"]) in kinds(reqs) and ("scaling-policy", n["wake_policy"]) in kinds(reqs)
    assert [r for r in reqs if r["kind"] == "scheduled-action"]
    none = render.deploy_requests(replace(INP, wake="traffic", warm_s=None))
    assert not [r for r in none if r["kind"] == "scheduled-action"]


def test_apply_fills_in_the_window_end_and_its_retry():
    window = render.window_requests(DEP, 3600)
    filled = apply.filled_window(window, T0, 3600)
    assert [r["request"]["Schedule"] for r in filled] == ["at(2026-10-12T11:00:00)", "at(2026-10-12T11:10:00)"]
    assert window[0]["request"]["Schedule"] == render.WARM_UNTIL  # the plan's own request is untouched
    assert apply.window_times(T0, 900) == ("2026-10-12T10:15:00", "2026-10-12T10:25:00")


def test_start_puts_a_fresh_window_and_stop_deletes_it():
    names = (f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2")
    start = render.lifecycle_requests(DEP, "start", has_target=True, warm_s=14400)
    assert [(r["kind"], r["action"]) for r in start] == [
        ("scalable-target", "update"), ("scheduled-action", "update"), ("scheduled-action", "update"),
        ("inference-component", "update"),
    ]
    stop = render.lifecycle_requests(DEP, "stop", has_target=True, window_made=names)
    assert [(r["kind"], r["name"], r["action"]) for r in stop[-2:]] == [
        ("scheduled-action", names[0], "delete"), ("scheduled-action", names[1], "delete"),
    ]
    render.validate(start + stop)


def test_a_legacy_start_removes_the_wake_path_first():
    n = render.names(DEP)
    start = render.lifecycle_requests(
        DEP, "start", has_target=True, warm_s=14400, legacy=sorted(render.legacy_wake(DEP))
    )
    assert [(r["kind"], r["action"]) for r in start[:2]] == [("alarm", "delete"), ("scaling-policy", "delete")]
    assert start[0]["name"] == n["alarm"] and start[1]["name"] == n["wake_policy"]


def test_a_default_deploy_over_a_legacy_deployment_deletes_its_wake_path():
    """G11: the fresh render doesn't name the old alarm and policy, so live_state probes them and reconcile deletes them."""
    n = render.names(DEP)
    fresh = render.deploy_requests(INP)
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(1, 1),
        scaling={("scalable-target", n["resource_id"]), ("scaling-policy", n["tt_policy"]),
                 ("scaling-policy", n["wake_policy"]), ("alarm", n["alarm"])},
    )
    reqs = render.reconcile(fresh, live, wake="start")
    deletes = [(r["kind"], r["name"]) for r in reqs if r["action"] == "delete"]
    assert deletes == [("alarm", n["alarm"]), ("scaling-policy", n["wake_policy"])]


def test_an_idle_deploy_with_only_a_window_is_still_refused():
    n = render.names(DEP)
    fresh = render.deploy_requests(INP)
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        blobs={r["name"] for r in fresh if r["kind"] in {"weights", "bundle"}},
        models={r["name"] for r in fresh if r["kind"] == "model"},
        endpoint_configs={r["name"] for r in fresh if r["kind"] == "endpoint-config"},
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(0, 0),
        scaling={("scalable-target", n["resource_id"]), ("scaling-policy", n["tt_policy"])},
        target_max=0,
    )
    with pytest.raises(GpuboxError) as e:
        render.reconcile(fresh, live, wake="start")
    assert e.value.code == "stopped" and "warm window" in e.value.cause


def test_down_deletes_the_window_before_the_target(gpubox_home):
    """R374: a wake = "start" deployment's down plan deletes both scheduled actions in down's first phase
    (teardown.STOP_BILLING, Task 7), before the IC and the scalable target, each naming its target's ResourceId."""
    deployed(DEP, wake="start")
    reqs = down_requests(Ledger(state.ledger_path(DEP)).replay(), DEP)
    kinds_ = [r["kind"] for r in reqs]
    assert [r["name"] for r in reqs[:2]] == [f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2"]
    assert all(slot(r) in STOP_BILLING for r in reqs[:2]) and "alarm" not in kinds_
    assert kinds_.index("inference-component") < kinds_.index("scalable-target")
    assert {r["request"]["ResourceId"] for r in reqs[:2]} == {f"inference-component/gpubox-{DEP}"}
    assert render.window_resource_id(f"gpubox-{DEP}-warm-until-2") == f"inference-component/gpubox-{DEP}"
    render.validate(reqs)


def test_the_wake_choice_and_its_alarm_survive_the_next_deploy(gpubox_home):
    """Q4/R5 across two deploys: the first was approved with "Yes, others will call it" (plan.json's wake is
    traffic). The second deploy's gpubox.toml doesn't name wake, so make_plan carries traffic (deploy_choices,
    Task 6): its render keeps the wake policy and the alarm, and reconcile against the live first deploy deletes
    neither."""
    deployed(DEP, wake="traffic")
    cfg = config.AppConfig(deployment=DEP, app="chat", model="fastino/gliner2-base-v1", revision="main",
                           template="gliner2", target="sagemaker", region="us-east-1")
    carried = targets.deploy_choices(cfg, state.last_plan(DEP))
    assert carried == {"wake": "traffic"}
    n = render.names(DEP)
    fresh = render.deploy_requests(replace(INP, **carried))
    assert {("alarm", n["alarm"]), ("scaling-policy", n["wake_policy"])} <= set(kinds(fresh))
    model = next(r for r in fresh if r["kind"] == "inference-component")["request"]["Specification"]["ModelName"]
    live = render.Live(
        endpoint_config=next(r for r in fresh if r["kind"] == "endpoint")["request"]["EndpointConfigName"],
        endpoint_status="InService",
        ic_model=model,
        ic_status="InService",
        ic_copies=(1, 1),
        scaling={("scalable-target", n["resource_id"]), ("scaling-policy", n["tt_policy"]),
                 ("scaling-policy", n["wake_policy"]), ("alarm", n["alarm"])},
    )
    reqs = render.reconcile(fresh, live, wake=carried["wake"])
    assert [(r["kind"], r["name"]) for r in reqs if r["action"] == "delete"] == []


def test_status_warns_when_a_copy_outlives_its_window():
    first = T0
    second = T0 + timedelta(minutes=10)
    assert status.window_warnings(T0 - timedelta(minutes=1), first, second, 1, alarm=False, wake="start") == []
    assert [w["code"] for w in status.window_warnings(T0 + timedelta(minutes=1), first, second, 1, alarm=False,
                                                      wake="start")] == ["warm-past-window"]
    stuck = status.window_warnings(T0 + timedelta(minutes=16), first, second, 1, alarm=False, wake="start")
    assert [w["code"] for w in stuck] == ["stuck-past-window"] and "gpubox stop" in stuck[0]["message"]
    assert status.window_warnings(T0 + timedelta(minutes=16), first, second, 0, alarm=False, wake="start") == []
    legacy = status.window_warnings(T0, None, None, 0, alarm=True, wake="start")
    assert [w["code"] for w in legacy] == ["legacy-wake"]
    assert status.window_end({"Schedule": "at(2026-10-12T10:00:00)"}) == T0
    assert status.window_end(None) is None
    assert status.ARMED == ("scalable-target", "scaling-policy")
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_warm_window.py -v`
Expected: FAIL with `TypeError: Inputs.__init__() got an unexpected keyword argument 'wake'`

- [ ] **Step 3: Render the window**

In `src/gpubox/targets/sagemaker/render.py`, add next to `WAKE_POLICY_ARN`:

```python
WINDOW_ENABLED = False  # fail-safe (R17); S4's committed pass flips it, with config.WAKE_DEFAULT = "start"
WAKE_START_HOLDS_AT_ZERO = False  # fail-safe; S5's committed pass: an invoke at 0 copies leaves copies at 0
UNTAGGED = {"application-autoscaling:PutScalingPolicy", "application-autoscaling:PutScheduledAction"}  # no Tags API
WINDOW_GAP_S = 600  # the second action, for an IC that was Updating when the first fired (design 3.6 item 2)
WARM_UNTIL = "at(${warm-until})"  # apply fills in the window's end, so a re-render hashes the same
WARM_UNTIL_2 = "at(${warm-until-2})"
```

`lint` reads the new set instead of naming one API: `if api not in UNTAGGED and not want <= keys: raise bad(f"{r['name']} is missing gpubox tags")`. PutScheduledAction has no Tags parameter, so without this every default deploy plan fails lint. `lint_names` still checks its names and `ResourceId`.

`names(dep)` gains `"warm_until": f"{base}-warm-until"` and `"warm_until_2": f"{base}-warm-until-2"`. `Inputs` gains, after `bundle_files`, `wake: str = "start"` and `warm_s: int | None = None`. Add:

```python
def window_resource_id(name: str) -> str:
    """gpubox-<id>-warm-until and -warm-until-2 act on inference-component/gpubox-<id>."""
    return f"inference-component/{name.removesuffix('-2').removesuffix('-warm-until')}"


def window_requests(dep: str, warm_s: int | None) -> list[dict]:
    """The warm window (design 3.6 item 2): at its end, Min 0 and Max 0, so the IC scales in whatever the traffic,
    and again 10 min later. Always `update`: PutScheduledAction is an upsert, and each consented deploy and start
    sets a fresh window. None: no window (wake = "traffic" with warm = "none")."""
    if not WINDOW_ENABLED or warm_s is None:
        return []
    n = names(dep)
    return [
        _entry(
            "scheduled-action",
            name,
            "application-autoscaling:PutScheduledAction",
            {
                "ServiceNamespace": "sagemaker",
                "ScheduledActionName": name,
                "ResourceId": n["resource_id"],
                "ScalableDimension": DIM,
                "Schedule": schedule,
                "ScalableTargetAction": {"MinCapacity": 0, "MaxCapacity": 0},
            },
            "update",
        )
        for name, schedule in ((n["warm_until"], WARM_UNTIL), (n["warm_until_2"], WARM_UNTIL_2))
    ]


def legacy_wake(dep: str) -> set[tuple[str, str]]:
    """What a deployment from before P6 has that wake = "start" never renders (G11)."""
    n = names(dep)
    return {("alarm", n["alarm"]), ("scaling-policy", n["wake_policy"])}
```

In `deploy_requests`, the list's scaling tail becomes: the scalable target and target tracking always, then the wake policy and the alarm only `if inp.wake == "traffic"`, then `*window_requests(inp.deployment, inp.warm_s)` last. (Build the two optional entries into a `wake_path` list and splice it: `out = [...head, target_entry, tt_entry, *(wake_path if inp.wake == "traffic" else []), *window_requests(...)]`.) The `delete_request` scheduled-action branch from Task 7 now returns `window_resource_id(name)` as its `ResourceId` (the same value).

`lifecycle_requests` becomes:

```python
def lifecycle_requests(
    dep: str,
    command: str,
    *,
    has_target: bool,
    warm_s: int | None = None,
    window_made: Sequence[str] = (),
    legacy: Sequence[tuple[str, str]] = (),
) -> list[dict]:
    """`stop` caps the scalable target at 0, sets 0 copies and deletes the window's actions (those the ledger made);
    `start` removes a legacy wake path (G11), lifts the cap to 1, puts a fresh window, then asks for one copy, so a
    copy never runs without its window. Scale to zero stays armed: min copies stays 0."""
    if command not in {"stop", "start"}:
        raise ValueError(command)
    n, copies = names(dep), 0 if command == "stop" else 1
    out = []
    if command == "start":
        out += [delete_request(k, name) for k, name in sorted(legacy, key=lambda kn: DELETE_ORDER.index(kn[0]))]
    if has_target:
        out.append(
            _entry(
                "scalable-target",
                n["resource_id"],
                "application-autoscaling:RegisterScalableTarget",
                {
                    "ServiceNamespace": "sagemaker",
                    "ResourceId": n["resource_id"],
                    "ScalableDimension": DIM,
                    "MinCapacity": 0,
                    "MaxCapacity": copies,
                },
                "update",
            )
        )
    if command == "start" and has_target:
        out += window_requests(dep, warm_s)
    out.append(
        _entry(
            "inference-component",
            n["ic"],
            "sagemaker:UpdateInferenceComponentRuntimeConfig",
            {"InferenceComponentName": n["ic"], "DesiredRuntimeConfig": {"CopyCount": copies}},
            "update",
        )
    )
    if command == "stop":
        out += [delete_request("scheduled-action", name) for name in window_made]
    return out
```

(`from collections.abc import Sequence` under `TYPE_CHECKING`.)

`idle_error`'s `stopped` branch: cause `"this deployment is at 0 copies with its cap at 0 (it was stopped, or its warm window ended) and the deploy has nothing to change"`, fix `"run `gpubox start` to serve again with a fresh warm window (needs consent); deploy only after changing the app or the model"`.

`reconcile` gains `*, wake: str = "traffic"`. Rename today's function to `_reconcile(reqs, live)`. Its body does not change, except that the idle check reads `all(r["action"] == "none" for r in reqs if r["kind"] != "scheduled-action")`, since a window alone can't make an idle deploy's smoke pass. Then add the public one, which also deletes a legacy wake path that is still live (G11). The deployment ID comes from the endpoint request's name:

```python
def reconcile(reqs: list[dict], live: Live, *, wake: str = "traffic") -> list[dict]:
    """Mark existing resources `none`, recreate the IC with its scaling when its Model changed, and with
    wake = "start" delete a legacy wake path (G11). An endpoint-level change stops the plan."""
    out = _reconcile(reqs, live)
    if wake != "start":
        return out
    dep = next(r for r in reqs if r["kind"] == "endpoint")["name"].removeprefix("gpubox-")
    named = {(r["kind"], r["name"]) for r in out}
    old = [kn for kn in legacy_wake(dep) if kn in live.scaling and kn not in named]
    return out + [delete_request(k, name) for k, name in sorted(old, key=lambda kn: DELETE_ORDER.index(kn[0]))]
```

- [ ] **Step 4: Plan with them**

`preflight.live_state(aws, reqs, extra=())`: after the loop over `reqs`, the same body runs for each `(kind, name)` in `extra` (described and added to `live.scaling` when present). In `target.plan_deploy`: `render.Inputs(..., wake=cfg.wake, warm_s=cfg.warm_s)`, and

```python
        fresh = render.deploy_requests(inp)
        legacy = render.legacy_wake(cfg.deployment) if inp.wake == "start" else set()
        reqs = render.reconcile(fresh, preflight.live_state(aws, fresh, extra=sorted(legacy)), wake=inp.wake)
```

`target.plan_lifecycle`: replace the `render.lifecycle_requests(...)` call with

```python
    window_made = sorted(name for kind, name in made if kind == "scheduled-action")
    legacy = sorted(made & render.legacy_wake(dep)) if ctx.command == "start" and ctx.app.wake == "start" else []
    reqs = render.lifecycle_requests(
        dep,
        ctx.command,
        has_target=has_target,
        warm_s=ctx.app.warm_s if ctx.command == "start" else None,
        window_made=window_made,
        legacy=legacy,
    )
```

`resources.describe` gains, before the `log-group` branch:

```python
        elif kind == "scheduled-action":
            found = aws.client("application-autoscaling").describe_scheduled_actions(
                ServiceNamespace="sagemaker",
                ScheduledActionNames=[name],
                ResourceId=window_resource_id(name),
                ScalableDimension=DIM,
            )["ScheduledActions"]
```

(import `window_resource_id` from `render`).

- [ ] **Step 5: Apply the window**

In `src/gpubox/targets/sagemaker/apply.py`:

```python
def window_times(now: datetime, warm_s: int) -> tuple[str, str]:
    first = now + timedelta(seconds=warm_s)
    second = first + timedelta(seconds=render.WINDOW_GAP_S)
    return first.strftime("%Y-%m-%dT%H:%M:%S"), second.strftime("%Y-%m-%dT%H:%M:%S")


def filled_window(reqs: list[dict], now: datetime, warm_s: int) -> list[dict]:
    """The plan's window requests with the absolute times (UTC; Application Auto Scaling's at() default zone)."""
    a, b = window_times(now, warm_s)
    times = {render.WARM_UNTIL: f"at({a})", render.WARM_UNTIL_2: f"at({b})"}
    return [{**r, "request": {**r["request"], "Schedule": times[r["request"]["Schedule"]]}} for r in reqs]


def put_window(aws, ledger: Ledger, reqs: list[dict], warm_s: int | None, *, now: datetime | None = None) -> str | None:
    """Put the warm window (design 3.6 item 2). Not through create(): PutScheduledAction is an upsert, and a
    "created and found, so skip" would keep an old window. Returns the window's end for the phase detail."""
    if not reqs or warm_s is None:
        return None
    now = now or datetime.now(timezone.utc)
    for r in filled_window(reqs, now, warm_s):
        ledger.append("intent", resource_kind="scheduled-action", name=r["name"])
        retry_busy(lambda r=r: call(aws, r), deadline=time.monotonic() + 300)
        ledger.append("created", resource_kind="scheduled-action", name=r["name"])
    return now_ts(now + timedelta(seconds=warm_s))
```

(import `datetime`, `timedelta`, `timezone`, and `now_ts` from `gpubox.events`). In `deploy`: split the deletes, `legacy = [r for r in reqs if r["action"] == "delete" and (r["kind"], r["name"]) in render.legacy_wake(dep)]` and `deletes = [r for r in reqs if r["action"] == "delete" and r not in legacy]` (the create-ic phase uses `deletes`, so `recreated` stays true only for an IC change). Also `window = [r for r in reqs if r["kind"] == "scheduled-action" and r["action"] == "update"]`. Both scaling-armed blocks (the smoke-failure path and the normal one) become:

```python
        with phases.run("scaling-armed") as out:
            for r in legacy:  # a deployment from before P6: its wake path goes (G11)
                delete(aws, ledger, r)
            adopt_reused(aws, ledger, reused)
            arm_scaling(aws, ledger, scaling, dep)
            until = put_window(aws, ledger, window, plan.get("warm_s"))
            if until is not None:
                out["warm_until"] = until
            out["reused"] = not scaling
```

`arm_scaling`'s docstring: "The scalable target (min 0 copies), target tracking, and, with wake = "traffic", the wake alarm."

In `src/gpubox/events.py`, `PHASE_DETAIL["properties"]` gains `"warm_until": {"type": "string"}`, and `STATUS_DOC_SCHEMA["properties"]` gains `"warm_until": {"type": ["string", "null"]}`.

In `lifecycle.py`, `steps` and `run` become:

```python
def steps(plan: dict) -> list[tuple[str, dict]]:
    """run's order (pure, T0-tested). `stop` caps the scalable target first, before anything waits, then sets 0
    copies and deletes the window. `start` waits for InService, reads that scale to zero is still armed, removes a
    legacy wake path, lifts the cap, puts the window, then asks for the copy (M0 (h)'s order, plus design 3.6)."""
    reqs = plan["requests"]
    cap = [("cap", r) for r in reqs if r["kind"] == "scalable-target"]
    copies = [("copies", r) for r in reqs if r["kind"] == "inference-component"]
    deletes = [("delete", r) for r in reqs if r["action"] == "delete"]
    window = [r for r in reqs if r["kind"] == "scheduled-action" and r["action"] == "update"]
    if plan["command"] == "stop":
        return [*cap, *copies, *deletes, ("wait", {})]
    put = [("window", {"requests": window})] if window else []
    return [("settle", {}), ("armed", {}), *deletes, *cap, *put, *copies, ("wait", {})]
```

and in `run`, `ledger = Ledger(state.ledger_path(dep))` (also passed to `record_plan`), with two more branches in the step loop:

```python
            elif step == "delete":
                delete(aws, ledger, r)
            elif step == "window":
                until = put_window(aws, ledger, r["requests"], plan.get("warm_s"))
                if until is not None:
                    out["warm_until"] = until
```

(import `delete` and `put_window` from `apply`).

- [ ] **Step 6: Status reads the window**

In `status.py`:

```python
ARMED = ("scalable-target", "scaling-policy")


def armed_resources(dep: str) -> list[tuple[str, str]]:
    """What scale to zero needs (design 3.6 item 1): the scalable target and target tracking. The wake alarm is
    opt-in now (wake = "traffic"), so `scaling_armed` keeps its name with this meaning (interfaces 3)."""
    n = render.names(dep)
    return list(zip(ARMED, (n["resource_id"], n["tt_policy"]), strict=True))


def window_end(described: dict | None) -> datetime | None:
    m = re.fullmatch(r"at\((\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\)", (described or {}).get("Schedule", ""))
    return datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc) if m else None


def window_warnings(
    now: datetime, first: datetime | None, second: datetime | None, copies: int, *, alarm: bool, wake: str
) -> list[dict]:
    """Pure. A copy past the window's end: the second action (10 min later) usually scales it in; past that, the
    scale-in missed (an IC that was Updating, design 3.6) and it bills until gpubox stop."""
    out = []
    if alarm and wake != "traffic":
        out.append(
            {
                "code": "legacy-wake",
                "message": "this deployment still has its wake alarm from before P6, so any call at 0 copies wakes it; "
                "the next consented gpubox deploy or gpubox start removes it and sets a warm window",
            }
        )
    if copies > 0 and second is not None and now > second + timedelta(minutes=5):
        out.append(
            {
                "code": "stuck-past-window",
                "message": f"its warm window ended at {now_ts(first or second)}, but a copy is still up and billing (the "
                "scale-in missed); run gpubox stop",
            }
        )
    elif copies > 0 and first is not None and now > first:
        out.append(
            {
                "code": "warm-past-window",
                "message": f"its warm window ended at {now_ts(first)}; the second scheduled action scales it in "
                "within 10 min",
            }
        )
    return out
```

and in `status()`, inside the `reads(...)` block after `armed`:

```python
        w1 = describe(aws, "scheduled-action", n["warm_until"])
        w2 = describe(aws, "scheduled-action", n["warm_until_2"])
        alarm = describe(aws, "alarm", n["alarm"]) is not None
```

then after `doc = report(...)`:

```python
    first, second = window_end(w1), window_end(w2)
    doc["warm_until"] = now_ts(first) if first else None
    warns = window_warnings(
        datetime.now(timezone.utc), first, second, doc["copies"]["current"], alarm=alarm,
        wake=deployed_facts(dep).get("wake", "start"),
    )
    if warns:
        doc["warnings"] = [*doc.get("warnings", []), *warns]
```

(imports: `re`, `datetime`, `timedelta`, `timezone`, `now_ts`).

- [ ] **Step 7: The wording that assumed traffic wake**

- `snippets._header`: the second and third lines become `"# role (gpubox bootstrap print shows one). At 0 copies a call gets 400 (no capacity) and wakes nothing,"`, `"# unless this deployment opted into traffic wake; gpubox start warms it, after your approval."` and the first line says `as gpubox-agent` instead of `as the gpubox role`.
- `playground.html:56-58`: `"Requests go through this local server, signed as gpubox-agent; nothing here is public. Nothing here wakes a deployment at 0 copies."`. The zero-copies banner's fix: `"Start it from your agent's gpubox start (you approve it in this tab), then send again."`
- `invoke/sagemaker.py:1-7`: "It reads CurrentCopyCount first and never calls InvokeEndpoint at 0 copies: with wake = "traffic" even a refused call fires the wake alarm and starts billing (M0 (b)); with the default wake = "start" nothing wakes, and the call would only fail."
- `tests/unit/test_snippets.py`: the expected header lines follow.

- [ ] **Step 8: Keep the existing unit tests honest**

- `tests/helpers.py` `deployed(dep, *, wake: str = "legacy")`. `"legacy"` writes today's records: the alarm and the wake policy, with a plan.json that doesn't name `wake`. `"traffic"` writes the same records and `"wake": "traffic", "warm_s": 14400` in plan.json. `"start"` writes no alarm and no wake policy, two `scheduled-action` records (`names(dep)["warm_until"]`, `["warm_until_2"]`), and `"wake": "start", "warm_s": 14400` in plan.json.
- Tests that pin the wake alarm in a deploy render (`test_sagemaker_render.py:60,108,175-176`) build their `Inputs` with `wake="traffic"`, because their intent is the traffic path. Add one assertion to each: a `wake="start"` render has no alarm.
- `test_sagemaker_lifecycle.py:431-439` (the `steps` order) gains the window and delete steps as `steps` now returns them.
- `test_sagemaker_teardown.py`'s tests that assert the alarm's delete (`test_down_plan_is_the_ledger_in_teardown_order` and its neighbours, which build their own ledger) don't change: their ledgers are today's (alarm, no window). `test_down_deletes_the_window_before_the_target` (Step 1, with `deployed(DEP, wake="start")`) pins the window's order in `down`, together with Task 7's `test_every_down_slot_has_one_phase_and_the_window_stops_with_billing`.

- [ ] **Step 9: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_warm_window.py tests/unit/test_sagemaker_render.py tests/unit/test_sagemaker_lifecycle.py tests/unit/test_sagemaker_teardown.py tests/unit/test_sagemaker_status.py tests/unit/test_snippets.py tests/unit/test_down_names_lint.py -v`
Expected: PASS.

- [ ] **Step 10: Write the T2 window test (10.2-3, billable)**

```python
# tests/aws/test_t2_p6_warm_window.py
"""Test 10.2-3 (spike S4 again, on gpubox's own code): 1 x ml.c6i.xlarge, about 45 min, about $0.17. A deploy with
warm = "15m" (the shortest window gpubox allows; no test-only knob), approved on the TTY. The agent invokes every
30 s; copies still reach 0 by the window's end + 5 min, the instance goes within 20 min after, and a later invoke
gets 400. The apply ran under the session policy (session_policy.ENABLED), through register, scale and delete."""

import calendar
import json
import threading
import time

import pytest
from botocore.exceptions import ClientError

from gpubox.targets.sagemaker import render
from tests.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"


@pytest.mark.aws
def test_the_window_ends_a_deployment_under_traffic(t2):
    if not render.WINDOW_ENABLED:
        pytest.skip("S4's pass isn't committed: the window ships off (fail-safe, Task 0's table)")
    dep, app_dir = t2.init_hero("warm")
    toml = app_dir / "gpubox.toml"
    toml.write_text(toml.read_text() + 'warm = "15m"\n')
    prefixes, stop = (), threading.Event()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        assert doc["warm_s"] == 900 and doc["wake"] == "start"
        rc, out = t2.pty("deploy", "-d", dep, timeout=2400)
        assert rc == 0, out
        ready = harness.wait_event(dep, "scaling-armed", "succeeded", 60)
        warm_until = ready["detail"]["warm_until"]
        agent = harness.agent(dep).client("sagemaker-runtime")
        codes: list[int] = []

        def traffic() -> None:
            while not stop.is_set():
                try:
                    agent.invoke_endpoint(EndpointName=f"gpubox-{dep}", InferenceComponentName=f"gpubox-{dep}",
                                          ContentType="application/json", Body=json.dumps(harness.HERO_BODY))
                    codes.append(200)
                except ClientError as e:
                    codes.append(e.response["ResponseMetadata"]["HTTPStatusCode"])
                stop.wait(30)

        threading.Thread(target=traffic, daemon=True).start()
        end = calendar.timegm(time.strptime(warm_until[:19], "%Y-%m-%dT%H:%M:%S"))
        sm = t2.admin.client("sagemaker")
        while time.time() < end + 300:
            time.sleep(30)
        # Target tracking alone could idle a lightly used IC to 0 in about 15 min (M0 (b)), inside this bound. Only
        # the scheduled action sets MaxCapacity 0, and its activity's cause names it: those two prove the window did it.
        rid, aas = f"inference-component/gpubox-{dep}", t2.admin.client("application-autoscaling")
        target = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=DIM)[
            "ScalableTargets"
        ][0]
        assert target["MaxCapacity"] == 0, target
        acts = aas.describe_scaling_activities(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM)
        causes = [x.get("Cause", "") for x in acts["ScalingActivities"]]
        assert any(f"gpubox-{dep}-warm-until" in c for c in causes), causes
        ic = sm.describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert ic["RuntimeConfig"]["CurrentCopyCount"] == 0, ic["RuntimeConfig"]
        deadline = time.time() + 1200
        while time.time() < deadline:
            ep = sm.describe_endpoint(EndpointName=f"gpubox-{dep}")
            if (ep["ProductionVariants"] or [{}])[0].get("CurrentInstanceCount", 0) == 0:
                break
            time.sleep(30)
        else:
            raise AssertionError("the instance outlived the window by 20 min")
        stop.set()
        assert 200 in codes  # traffic flowed during the window
        with pytest.raises(ClientError) as e:
            agent.invoke_endpoint(EndpointName=f"gpubox-{dep}", InferenceComponentName=f"gpubox-{dep}",
                                  ContentType="application/json", Body=json.dumps(harness.HERO_BODY))
        assert e.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400  # Max 0 holds
        rc, out = t2.pty("down", "-d", dep, timeout=1800)
        assert rc == 0, out
    finally:
        stop.set()
        assert t2.reap(dep, prefixes) == []
```

Run (account free, billable): `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_p6_warm_window.py -v`
Expected: PASS once S4's pass is committed. Before that it skips, because the window is off. The reaper finds nothing. If it fails on MaxCapacity, the cause or the copy count (the scale-in missed under traffic), the S4 W1 branch applies (Task 0's table). Then `render.WINDOW_ENABLED` and `config.WAKE_DEFAULT` go back to their fail-safe values, and the part 2 results doc records the evidence.

- [ ] **Step 11: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 12: Commit (the controller commits)**

```bash
git add src/gpubox/targets/sagemaker src/gpubox/events.py src/gpubox/snippets.py src/gpubox/ui/static/playground.html \
  src/gpubox/invoke/sagemaker.py tests/helpers.py tests/unit tests/aws/test_t2_p6_warm_window.py
git commit -m "feat(p6): wake = start by default and a warm window on every consented deploy and start"
```

---

### Task 17: The consent view and the UI hardening

What the human approves (design 5.5) and the page that shows it (2.3, 6). One pure view feeds both the page and `gpubox approve`. It is built from the pending record and the last approved plan. It shows cost and any delete first. Then it shows what changes against what's deployed, what runs and the code. Last come every resource by full name, the binding line and the broker's boundary status. Agent-controlled strings go through the one escaper. The page renders them with `textContent` only. POSTs need `Sec-Fetch-Site: same-origin`. The card's window selector and "Will others call this?" re-render the plan (a new hash). Both show on every deploy card, so the human can change the wake choice later. The next deploy carries the approved choice (Task 6's `deploy_choices`). The playground's Start button files a `start` plan instead of writing anything (R138, R368). An `idle = "off"` plan says what it costs a month while deployed (R142).

**Files:**
- Modify: `src/gpubox/plan.py:31-45,85-89` (`consent_view`, `summary_lines`, and `BROWSER_FIELDS`, which stays for the dashboard), `src/gpubox/ship/bundle.py` (`Bundle.file_sha256`), `src/gpubox/targets/sagemaker/render.py` (`Inputs.bundle_file_sha256`, the bundle request's `FileSha256`), `target.py` (`plan_deploy` passes it)
- Modify: `src/gpubox/ui/server.py:145-170` (Guard), `:366-385` (`list_consent` serves the view), new routes `POST /api/consent/{dep}/{h}/rerender` and `POST /api/d/{dep}/start`. Modify `src/gpubox/box/broker.py` (`Renderer.rerender`, `Renderer.render_human`), `src/gpubox/consent.py` (`SOURCE_RE` gains `ui`), `src/gpubox/events.py` (consent `source` gains `ui`)
- Modify: `src/gpubox/ui/static/consent.html` (whole file), `src/gpubox/ui/static/playground.html` (the Start button), `src/gpubox/cli.py` (`shown_summary` uses `summary_lines`)
- Modify: `tests/local/test_ui.py` (`post()` sends `sec-fetch-site`. The "no names" assertion in `test_consent_api_shows_no_names` becomes "names only in `view`"), `tests/local/test_ui_proxy.py` (`_headers()` gains `"sec-fetch-site": "same-origin"`: every proxy POST test goes through the new Guard rule)
- Test: `tests/unit/test_consent_view.py`, `tests/local/test_consent_display.py` (10.1-14), `tests/local/test_ui_browser.py` (10.1-13), `tests/local/test_ui.py`

**Interfaces:**
- Consumes: the pending record (Task 11), `state.last_plan`, `config.format_warm`, `parse_warm`, `WARM_*` (Task 6), `escape.shown` (Task 2), `broker.boundary_of_source`, `Renderer` (Task 12), `registry.find` (Task 3), `render.WAKE_START_HOLDS_AT_ZERO` (Task 16), `targets.make_plan(..., warm_s=, wake=, artifacts=)` (Task 6).
- Produces:
  - `plan.LIST_HEAD = 10`, `plan.WAKE_S = {"cpu": 364, "gpu": 882}`, `plan.consent_view(rec: dict, last: dict | None, *, boundary: str, source_text: str) -> dict` with keys `first`, `changes`, `where`, `runs`, `code`, `resources`, `binding`, `boundary`, `selectors` (`warm`, `wake`, `wake_choice`). `first.cost` gains `always_on` and `per_month_usd` for it. Lists come as `{"shown": [...], "more": int, "all": [...]}`. `plan.BOUNDARY_TEXT: dict[str, str]` (the four labels, R71/R4, the page's `boundaryText` copies them)
  - `plan.summary_lines(view: dict) -> list[str]` (already escaped)
  - `broker.source_text(source: str | None) -> str`, `Renderer.rerender(rec: dict, *, warm_s: int | None, wake: str) -> dict`, `Renderer.render_human(dep: str, command: str) -> dict`
  - `Bundle.file_sha256: tuple[tuple[str, str], ...] = ()`, and the bundle request field `FileSha256: {path: sha256}`
  - UI: `GET /api/consent` items keep every key they had (`**browser_view(plan)`, so `deployment`, `command`, `plan_hash`, `account`, `region`, ..., and Task 12's flat `source`, `matches`, `agent_plan_hash`, `boundary`, `nonce`) and add `view`. `server.CONSENT_ITEM_KEYS` names the required set, and `test_the_consent_item_schema_is_pinned` pins it. `POST /api/consent/<id>/<H>/rerender {nonce, warm?, wake?}` returns `{v, status: "rendered", plan_hash}`. `POST /api/d/<id>/start` returns `{v, status: "pending", plan_hash}`. The error is `sec-fetch-site-required` (403)

- [ ] **Step 1: Write the failing view tests**

```python
# tests/unit/test_consent_view.py
"""Design 5.5: what the human approves, as one pure view for the page and `gpubox approve`."""

from gpubox import consent
from gpubox.plan import LIST_HEAD, consent_view, summary_lines
from tests.helpers import DEP, sample_doc

BUNDLE = {
    "kind": "bundle",
    "name": "s3://b/bundles/" + "a" * 64 + ".tar.gz",
    "action": "create",
    "request": {"Sha256": "a" * 64, "Files": ["app/a.py", "app/b.py"], "FileSha256": {"app/a.py": "1", "app/b.py": "2"}},
}
DELETE = {"kind": "inference-component", "name": f"gpubox-{DEP}", "action": "delete", "request": {}}
MODEL = {
    "kind": "model",
    "name": f"gpubox-{DEP}-0a1b2c3d",
    "action": "create",
    "request": {"PrimaryContainer": {"Image": "123.dkr.ecr/x@sha256:" + "b" * 64, "Environment": {f"K{i}": "v" for i in range(50)}}},
}


def _rec(doc, **kw):
    return {"plan": doc, "plan_hash": doc["plan_hash"], "source": "box:proj-0a1b2c", "matches": True, **kw}


def test_cost_and_deletes_come_first():
    doc = sample_doc(requests=[BUNDLE, MODEL, DELETE])
    doc.update(warm_s=14400, wake="start", idle_tail={"to_zero_copies_s": 883, "to_zero_instances_s": 1644})
    v = consent_view(_rec(doc), None, boundary="on", source_text="from your agent box (srt, /w/p)")
    first = v["first"]
    assert first["cost"]["warm"] == "4h" and first["cost"]["usd_per_hour"] == 0.214
    assert first["cost"]["max_usd"] == round(0.214 * (4 + (1644 - 883) / 3600), 2)
    assert first["cost"]["per_wake_usd"] is None  # wake = "start": invoke can't wake it
    assert first["deletes"] == [{"action": "delete", "kind": "inference-component", "name": f"gpubox-{DEP}"}]
    lines = summary_lines(v)
    assert "cost" in lines[1] and "delete" in lines[2]


def test_traffic_wake_says_what_a_wake_and_a_month_cost():
    doc = sample_doc()
    doc.update(warm_s=None, wake="traffic", idle_tail={"to_zero_copies_s": 883, "to_zero_instances_s": 1644})
    c = consent_view(_rec(doc), None, boundary="on", source_text="")["first"]["cost"]
    assert c["per_wake_usd"] == round(0.214 * (364 + 1644) / 3600, 2)
    assert c["per_month_usd"] == round(0.214 * 730, 2) and c["warm"] == "none"


def test_idle_off_says_what_a_month_costs_while_deployed():
    """R142, design 3.6 item 4: idle = "off" is an always-warm copy the human approved (no window, warm_s None with
    wake start, which Task 6 allows only for idle off): consent says "$X/month while deployed"."""
    doc = sample_doc()
    doc.update(warm_s=None, wake="start", idle_tail=None)
    v = consent_view(_rec(doc), None, boundary="on", source_text="")
    c = v["first"]["cost"]
    assert c["always_on"] is True and c["per_month_usd"] == round(0.214 * 730, 2) and c["max_usd"] is None
    assert c["per_wake_usd"] is None
    assert any(f"${c['per_month_usd']}/month while deployed" in line for line in summary_lines(v))


def test_the_boundary_labels_are_the_designs_words():
    """R71/R4: the four labels, word for word, in the terminal summary (the page copies plan.BOUNDARY_TEXT)."""
    from gpubox.plan import BOUNDARY_TEXT

    assert BOUNDARY_TEXT == {
        "on": "Boundary on: your agent can only propose; you approve here.",
        "partial": "Boundary partial: see gpubox doctor for this machine's gaps.",
        "unknown": "Boundary unknown: the agent box's config changed since setup.",
        "off": "Boundary off: this plan came from a process with your credentials.",
    }
    for b, text in BOUNDARY_TEXT.items():
        v = consent_view(_rec(sample_doc(), source="unboxed-process"), None, boundary=b,
                         source_text="from a process with your credentials: consent is not a boundary here")
        lines = summary_lines(v)
        assert f"  boundary:  {text}" in lines
        assert "from a process with your credentials: consent is not a boundary here" in lines[0]


def test_the_humans_own_plans_say_boundary_on(gpubox_home):
    """Finding 79: the page's Start button files a `ui` plan and a terminal files `terminal`; both are the person's
    own, so the banner says on, never "Boundary unknown: the agent box's config changed"."""
    from gpubox.box import broker

    assert broker.boundary_of_source("ui") == "on" and broker.boundary_of_source("terminal") == "on"
    assert broker.boundary_of_source("unboxed-process") == "off" and broker.boundary_of_source(None) == "off"
    assert broker.boundary_of_source("box:gone-0a1b2c") == "unknown"
    assert broker.source_text("ui") == "from this page (you asked for it)"


def test_the_wake_choice_shows_on_every_deploy_card():
    """Q4 and finding 14: "Will others call this?" isn't only for a first deploy, so the choice can be changed."""
    last = sample_doc()
    assert consent_view(_rec(sample_doc()), last, boundary="on", source_text="")["selectors"]["wake_choice"] is True
    stop = sample_doc(command="stop")
    assert consent_view(_rec(stop), last, boundary="on", source_text="")["selectors"]["wake_choice"] is False


def test_the_bundle_diff_is_against_the_last_deployed_plan():
    last = sample_doc(requests=[{**BUNDLE, "request": {**BUNDLE["request"],
                                                       "Files": ["app/a.py", "app/old.py"],
                                                       "FileSha256": {"app/a.py": "0", "app/old.py": "9"}}}])
    v = consent_view(_rec(sample_doc(requests=[BUNDLE])), last, boundary="on", source_text="")
    assert v["code"]["diff"] == {"added": ["app/b.py"], "changed": ["app/a.py"], "removed": ["app/old.py"]}


def test_long_lists_show_a_head_and_the_rest():
    v = consent_view(_rec(sample_doc(requests=[MODEL])), None, boundary="on", source_text="")
    env = v["runs"]["env"]
    assert len(env["shown"]) == LIST_HEAD and env["more"] == 50 - LIST_HEAD and len(env["all"]) == 50
    assert v["runs"]["image"].endswith("b" * 64)


def test_agent_strings_are_escaped_and_the_binding_is_there():
    rlo = chr(0x202E)
    bad = {**BUNDLE, "request": {**BUNDLE["request"], "Files": [f"app/{rlo}gpj.py"], "FileSha256": {f"app/{rlo}gpj.py": "1"}}}
    doc = sample_doc(requests=[bad])
    v = consent_view(_rec(doc, matches=False), None, boundary="partial", source_text="")
    assert v["code"]["diff"]["added"] == ["app/\\u{202E}gpj.py"]
    assert v["binding"]["matches"] is False and v["binding"]["plan_hash12"] == doc["plan_hash"][:12]
    assert v["boundary"] == "partial" and v["binding"]["raw"][0]["request"] == bad["request"]
    assert all(rlo not in line for line in summary_lines(v))


def test_every_request_is_listed_by_full_name():
    doc = sample_doc(requests=[BUNDLE, MODEL, DELETE])
    v = consent_view(_rec(doc), None, boundary="on", source_text="")
    assert [(r["action"], r["name"]) for r in v["resources"]["all"]] == [(r["action"], r["name"]) for r in doc["requests"]]
    assert consent.SOURCE_RE.fullmatch("ui")
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_consent_view.py -v`
Expected: FAIL with `ImportError: cannot import name 'consent_view' from 'gpubox.plan'`

- [ ] **Step 3: Write the view**

In `src/gpubox/plan.py` (add `from gpubox.escape import shown`, `from gpubox.config import format_warm`, `from gpubox.targets.sagemaker import allowlist` inside the function to keep `plan` light):

```python
LIST_HEAD = 10  # long lists show this many, then "+N more", which expands (design 5.5, 10.1-14)
WAKE_S = {"cpu": 364, "gpu": 882}  # a wake to the first 200: M0 (b) on ml.c6i.xlarge, M0 (j) on ml.g6.xlarge
HOURS_PER_MONTH = 730


def _listing(items: list) -> dict:
    return {"shown": items[:LIST_HEAD], "more": max(0, len(items) - LIST_HEAD), "all": items}


def _files(bundle: dict | None) -> dict[str, str]:
    if not bundle:
        return {}
    return dict(bundle.get("FileSha256") or dict.fromkeys(bundle.get("Files", []), ""))


def consent_view(rec: dict, last: dict | None, *, boundary: str, source_text: str) -> dict:
    """Design 5.5, pure: cost and deletes first, then the changes against what's deployed (`last`, plan.json), what
    runs, the code, every resource by its full name, the binding and the boundary. Agent-controlled strings are
    escaped once here, for the page and the terminal alike (N6, R-T9)."""
    from gpubox.config import format_warm
    from gpubox.targets.sagemaker import allowlist

    p = rec["plan"]
    reqs = p.get("requests", [])
    price = p.get("price_per_hour")
    usd = price["usd"] if isinstance(price, dict) else None
    warm_s, wake, tail = p.get("warm_s"), p.get("wake"), p.get("idle_tail")
    itype = p.get("instance_type")
    gpu = bool(itype) and itype in allowlist.load() and allowlist.load()[itype].gpu is not None
    always_on = warm_s is None and wake != "traffic"  # idle = "off": no window, and invokes add no copy (3.6 item 4)
    to_zero = tail["to_zero_instances_s"] if isinstance(tail, dict) else 0
    release_h = (tail["to_zero_instances_s"] - tail["to_zero_copies_s"]) / 3600 if isinstance(tail, dict) else 0
    cost = {
        "instance_type": itype,
        "usd_per_hour": usd,
        "warm": format_warm(warm_s),
        "max_usd": round(usd * (warm_s / 3600 + release_h), 2) if usd is not None and warm_s else None,
        "per_wake_usd": round(usd * (WAKE_S["gpu" if gpu else "cpu"] + to_zero) / 3600, 2)
        if usd is not None and wake == "traffic"
        else None,
        "per_month_usd": round(usd * HOURS_PER_MONTH, 2)
        if usd is not None and (wake == "traffic" or always_on)
        else None,
        "always_on": always_on,
        "quota_warnings": [q for q in p.get("quota_checks", []) if not q.get("ok", True)],
        "warnings": p.get("warnings", []),
        "bedrock": "per-token spend, no cap" if any(r["kind"] == "bedrock-route" for r in reqs) else None,
    }
    named = [{"action": r["action"], "kind": r["kind"], "name": shown(r["name"])} for r in reqs]
    bundle = next((r["request"] for r in reqs if r["kind"] == "bundle"), None)
    old = next((r["request"] for r in (last or {}).get("requests", []) if r.get("kind") == "bundle"), None)
    new_f, old_f = _files(bundle), _files(old)
    diff = {
        "added": sorted(shown(f) for f in set(new_f) - set(old_f)),
        "changed": sorted(shown(f) for f in set(new_f) & set(old_f) if new_f[f] != old_f[f]),
        "removed": sorted(shown(f) for f in set(old_f) - set(new_f)),
    }
    model_req = next((r["request"] for r in reqs if r["kind"] == "model"), {})
    container = model_req.get("PrimaryContainer") or {}
    env = sorted(f"{shown(k)}={shown(str(v))}" for k, v in (container.get("Environment") or {}).items())
    weights = next((r["request"] for r in reqs if r["kind"] == "weights"), {})
    model, revision = p.get("model"), p.get("revision")
    return {
        "first": {"cost": cost, "deletes": [r for r in named if r["action"] == "delete"]},
        "changes": [
            {"field": k, "from": (last or {}).get(k), "to": p.get(k)}
            for k in ("model", "revision", "template", "instance_type", "wake", "warm_s")
            if last is not None and last.get(k) != p.get(k)
        ],
        "where": {
            "command": p["command"],
            "deployment": p["deployment"],
            "app_dir": shown(p.get("app_dir") or ""),
            "source": rec.get("source", "unboxed-process"),
            "source_text": source_text,
            "account": p.get("account"),
            "region": p.get("region"),
        },
        "runs": {
            "model": model,
            "revision": revision,
            "hub_link": f"https://huggingface.co/{model}/commit/{revision}" if model and revision else None,
            "image": container.get("Image"),
            "network": "isolated" if model_req.get("EnableNetworkIsolation") else "default",
            "env": _listing(env),
        },
        "code": {
            "bundle_sha256": (bundle or {}).get("Sha256"),
            "files": len(new_f),
            "diff": diff,
            "weights_files": _listing([shown(f) for f in weights.get("Files", [])]),
        },
        "resources": _listing(named),
        "binding": {
            "matches": rec.get("matches"),
            "plan_hash": p["plan_hash"],
            "plan_hash12": p["plan_hash"][:12],
            "raw": [{"api": r.get("api"), "action": r["action"], "request": r.get("request")} for r in reqs],
        },
        "boundary": boundary,
        "selectors": {"warm": format_warm(warm_s), "wake": wake, "wake_choice": p["command"] == "deploy"},
    }


BOUNDARY_TEXT = {  # R71/R4; consent.html's boundaryText holds the same four strings
    "on": "Boundary on: your agent can only propose; you approve here.",
    "partial": "Boundary partial: see gpubox doctor for this machine's gaps.",
    "unknown": "Boundary unknown: the agent box's config changed since setup.",
    "off": "Boundary off: this plan came from a process with your credentials.",
}


def summary_lines(v: dict) -> list[str]:
    """The view as `gpubox approve` prints it: cost first, then deletes, then the rest; every list in full."""
    c, w = v["first"]["cost"], v["where"]
    price = f"${c['usd_per_hour']}/h" if c["usd_per_hour"] is not None else "$/h unknown"
    most = f"; this approval can cost at most ${c['max_usd']}" if c["max_usd"] is not None else ""
    lines = [
        shown(f"gpubox {w['command']} {w['deployment']}  ({w['source_text'] or w['source']})"),
        shown(f"  cost:      {c['instance_type'] or 'no instance'} at {price}; warm window {c['warm']}{most}"),
        f"  deletes:   {len(v['first']['deletes'])}",
        *[f"    (delete) {d['kind']} {d['name']}" for d in v["first"]["deletes"]],
    ]
    if c["per_wake_usd"] is not None:
        lines.append(f"  wake:      anyone who can invoke can wake it: about ${c['per_wake_usd']} a wake, "
                     f"${c['per_month_usd']}/month if it's called all the time")
    if c["always_on"] and c["per_month_usd"] is not None:
        lines.append(f"  always on: ${c['per_month_usd']}/month while deployed (idle = off: no window; calls add no copy)")
    lines += [shown(f"  change:    {x['field']}: {x['from']} -> {x['to']}") for x in v["changes"]]
    d = v["code"]["diff"]
    if v["code"]["bundle_sha256"]:
        lines.append(f"  code:      bundle {v['code']['bundle_sha256'][:12]}, {v['code']['files']} files: "
                     f"+{len(d['added'])} ~{len(d['changed'])} -{len(d['removed'])}")
        lines += [f"    {mark} {f}" for mark, key in (("+", "added"), ("~", "changed"), ("-", "removed")) for f in d[key]]
    r = v["runs"]
    lines.append(shown(f"  runs:      {r['model']}@{(r['revision'] or '')[:12]} on {r['image']} (network {r['network']})"))
    lines += [f"    env {e}" for e in r["env"]["all"]]
    lines.append(shown(f"  where:     account {w['account']}, region {w['region']}, app {w['app_dir']}"))
    lines.append("  resources:")
    lines += [f"    {x['action']:<7} {x['kind']:<24} {x['name']}" for x in v["resources"]["all"]]
    m = v["binding"]["matches"]
    lines.append(f"  binding:   matches your agent's plan: {'yes' if m else 'no' if m is False else 'n/a'}; "
                 f"plan {v['binding']['plan_hash12']}")
    lines.append(f"  boundary:  {BOUNDARY_TEXT.get(v['boundary'], BOUNDARY_TEXT['unknown'])}")
    return lines
```

`shown` keeps printable ASCII as is and escapes the rest, so the terminal lines are pure ASCII.

In `src/gpubox/cli.py`, `shown_summary(rec)` becomes:

```python
def shown_summary(rec: dict) -> str:
    from gpubox.box import broker

    view = plan.consent_view(
        rec,
        state.last_plan(rec["deployment"]),
        boundary=broker.boundary_of_source(rec.get("source")),
        source_text=broker.source_text(rec.get("source")),
    )
    return "\n".join(plan.summary_lines(view)) + "\n"
```

- [ ] **Step 4: Per-file hashes in the bundle**

`ship/bundle.py`: `Bundle` gains `file_sha256: tuple[tuple[str, str], ...] = ()`, and `build_files` returns `Bundle(..., file_sha256=tuple((f.rel, hashlib.sha256(f.data).hexdigest()) for f in files))`. `render.Inputs` gains `bundle_file_sha256: tuple[tuple[str, str], ...] = ()`, and the bundle request gains `"FileSha256": dict(inp.bundle_file_sha256)` after `"Files"`. `plan_deploy` passes `bundle_file_sha256=bundle.file_sha256 if bundle else ()`. The bundle's bytes don't change, so the M1a reference test in `test_human_side_reads.py` still passes. The request does change, so the plan hash changes once more (Global Constraints).

- [ ] **Step 5: Serve the view, harden the Guard, the two new routes**

In `src/gpubox/box/broker.py`:

```python
def source_text(source: str | None) -> str:
    """The source label (design 2.3, 5.2): from which outbox, never from a proposal's contents."""
    if source == "ui":
        return "from this page (you asked for it)"
    if source == "terminal":
        return "from your terminal"
    if not source or source == "unboxed-process":
        return "from a process with your credentials: consent is not a boundary here"
    rec = registry.find(source.removeprefix("box:"))
    if rec is None:
        return "from an agent box gpubox no longer knows: boundary unknown"
    return f"from your agent box ({rec.kind}, {shown(str(rec.roots[0]))})"
```

and two `Renderer` methods (the render path of `_render`, with the human's own inputs):

```python
    def _plan(self, cmd: str, dep: str, app_dir: str | None, roots, **overrides) -> tuple[dict, dict | None]:
        user = load_user()
        if cmd in targets.FROM_DEPLOYED:
            cfg = targets.config_for(cmd, dep)
        else:
            cfg = load_app(Path(app_dir) / APP_FILE, roots=roots)
        art: dict = {}
        doc = targets.make_plan(
            cmd, cfg, user, region=resolve_region(None, cfg, user),
            app_dir=Path(app_dir) if cmd == "deploy" and app_dir else None, artifacts=art, **overrides,
        )
        return doc, (snapshot.store(art["bundle"]) if "bundle" in art else None)

    def _publish(self, em: Emitter, doc: dict, rec: dict, source: str) -> None:
        em.emit(
            "consent",
            "needs-approval",
            {
                "plan_hash": doc["plan_hash"],
                **({"agent_plan_hash": rec["agent_plan_hash"], "matches": bool(rec["matches"])}
                   if rec.get("agent_plan_hash") else {}),
                "expires_at": rec["expires_at"],
                "approve_at": list(consent.APPROVE_AT),
                "source": source,
                "boundary": boundary_of_source(source),
            },
        )

    def rerender(self, rec: dict, *, warm_s: int | None, wake: str) -> dict:
        """The card's selectors (design 2.3): the same plan with another window or wake, rendered by the broker. A new
        hash, so the old record is superseded; the agent's hash stays, so the card says it no longer matches."""
        dep, cmd, source = rec["deployment"], rec["command"], rec.get("source", "unboxed-process")
        box = registry.find(source.removeprefix("box:")) if source.startswith("box:") else None
        em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
        em.emit("plan", "started", {"command": cmd})
        try:
            doc, snap = self._plan(cmd, dep, rec["plan"].get("app_dir"), box.roots if box else None,
                                   warm_s=warm_s, wake=wake)
        except Exception as e:
            terminal.end_failed(em, "plan", e, {"command": cmd})
            raise
        em.emit("plan", "succeeded", {"command": cmd, "plan_hash": doc["plan_hash"], "resources": len(doc["resources"])})
        new = consent.write_pending(doc, self.clock(), source=source, agent_plan_hash=rec.get("agent_plan_hash"),
                                    snapshot=snap)
        self._publish(em, doc, new, source)
        return new

    def render_human(self, dep: str, command: str) -> dict:
        """The playground's Start button (R138, R368): the broker renders a `start` plan for the person to approve.
        The page never writes anything itself."""
        em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
        em.emit("plan", "started", {"command": command})
        try:
            doc, snap = self._plan(command, dep, None, None)
        except Exception as e:
            terminal.end_failed(em, "plan", e, {"command": command})
            raise
        em.emit("plan", "succeeded", {"command": command, "plan_hash": doc["plan_hash"], "resources": len(doc["resources"])})
        rec = consent.write_pending(doc, self.clock(), source="ui", snapshot=snap)
        self._publish(em, doc, rec, "ui")
        return rec
```

`_render` keeps its own code (the box path), or calls `self._plan(cmd, dep, p.app_dir, rec.roots)`. Either is fine. Use `_plan` to keep one render path.

`consent.SOURCE_RE` becomes `r"^(box:[a-z0-9][a-z0-9-]{0,30}|terminal|unboxed-process|ui)\Z"`, and the consent detail's `source` pattern in `events.py` gains `|ui`.

In `src/gpubox/ui/server.py`:
- `Guard.check`, right after the `origin is None` refusal for unsafe methods:

```python
            if req.headers.get("sec-fetch-site") != "same-origin":
                return _deny(
                    403,
                    "sec-fetch-site-required",
                    "this request didn't say it came from the gpubox page (Sec-Fetch-Site: same-origin)",
                    "use a current browser (Chrome, Edge, Firefox, or Safari 16.4 or later); scripts can't approve",
                )
```

- `list_consent` items become:

```python
            boundary = broker.boundary_of_source(rec.get("source"))
            items.append(
                {
                    **browser_view(rec["plan"]),  # every key the item had: test_t2_e2e_cli reads account and region
                    "source": rec.get("source", "unboxed-process"),  # Task 12's flat keys, read by test_exchange
                    "matches": rec.get("matches"),
                    "agent_plan_hash": rec.get("agent_plan_hash"),
                    "boundary": boundary,
                    "view": plan.consent_view(
                        rec,
                        state.last_plan(rec["deployment"]),
                        boundary=boundary,
                        source_text=broker.source_text(rec.get("source")),
                    ),
                    "created_at": rec["created_at"],
                    "expires_at": rec["expires_at"],
                    "status": status,
                    "approvable": status == "pending" and consent.intact(rec),
                    "mfa_required": mfa,
                    "nonce": rec.get("nonce"),
                }
            )
```

and, beside `HASH_RE`, the set one test pins (the page, `gpubox approve`, `test_exchange` and the T2 e2e tests all read these):

```python
CONSENT_ITEM_KEYS = frozenset({
    "deployment", "command", "plan_hash", "account", "region", "source", "matches", "agent_plan_hash", "boundary",
    "view", "created_at", "expires_at", "status", "approvable", "mfa_required", "nonce",
})
```

- the two routes (each validates `dep` and `h` as `decide` does):

```python
    async def rerender(request: Request) -> Response:
        dep, h = request.path_params["deployment"], request.path_params["plan_hash"]
        if renderer is None or not (ids.is_id(dep) and HASH_RE.fullmatch(h)):
            return _deny(404, "no-pending-plan", "no such pending plan", "re-run the command to make a plan")
        try:
            body = json.loads(await _read_capped(request, SMALL_BODY))
        except (ValueError, GpuboxError, ClientDisconnect):
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("nonce"), str):
            return _deny(400, "bad-request", 'the body must be {"nonce": "...", "warm"?: "4h", "wake"?: "start"}', "")
        try:
            _, rec = consent.load_pending(dep, h)
            if consent.effective_status(rec) != "pending" or not hmac.compare_digest(body["nonce"], rec["nonce"]):
                raise GpuboxError("preflight", "stale-nonce", "this plan changed since the page loaded", "reload")
            wake = body.get("wake", rec["plan"].get("wake"))
            if wake not in {"start", "traffic"}:
                raise GpuboxError("preflight", "bad-request", "wake is start or traffic", "")
            warm_s = parse_warm(body.get("warm", format_warm(rec["plan"].get("warm_s"))), Path("the consent page"))
            if warm_s is None and wake != "traffic":
                raise GpuboxError("preflight", "bad-warm", "a window of none needs wake = traffic", "pick a window")
            new = await run_in_threadpool(renderer.rerender, rec, warm_s=warm_s, wake=wake)
        except GpuboxError as e:
            return JSONResponse({"error": _browser_error(e)}, status_code=ERROR_STATUS.get(e.code, 400))
        except Exception as e:
            return _internal(e)
        return JSONResponse({"v": 1, "status": "rendered", "plan_hash": new["plan_hash"]})

    async def start_route(request: Request) -> Response:
        dep = request.path_params["deployment"]
        if renderer is None or not (ids.is_id(dep) and state.get_deployment(dep)):
            return _deny(404, "unknown-deployment", "no such deployment", "see gpubox ls")
        try:
            rec = await run_in_threadpool(renderer.render_human, dep, "start")
        except GpuboxError as e:
            return JSONResponse({"error": _browser_error(e)}, status_code=ERROR_STATUS.get(e.code, 409))
        except Exception as e:
            return _internal(e)
        return JSONResponse({"v": 1, "status": "pending", "plan_hash": rec["plan_hash"]})
```

with `Route("/api/consent/{deployment}/{plan_hash}/rerender", rerender, methods=["POST"])` and `Route("/api/d/{deployment}/start", start_route, methods=["POST"])` (imports: `from gpubox import plan`, `from gpubox.config import format_warm, parse_warm`).

- [ ] **Step 6: The page**

Replace `src/gpubox/ui/static/consent.html` with:

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<link rel="icon" href="data:,">
<title>gpubox: approve a plan</title>
<style nonce="{{nonce}}">
  body { font: 14px/1.5 system-ui, sans-serif; margin: 2rem; color: #1b1f24; max-width: 60rem; }
  .muted { color: #57606a; }
  .banner { padding: .5rem .8rem; border-radius: 4px; margin: .5rem 0; }
  .on { background: #dafbe1; } .partial, .unknown { background: #fff8c5; } .off { background: #ffebe9; }
  .card { border: 1px solid #d0d7de; border-radius: 6px; padding: 1rem; }
  .first { font-weight: 600; }
  h2 { font-size: 1rem; margin: 1rem 0 .3rem; }
  ul { margin: .2rem 0; padding-left: 1.2rem; }
  pre { background: #f6f8fa; padding: .5rem; overflow: auto; max-height: 30rem; }
  button { margin-right: .4rem; }
  input.mfa { width: 7em; margin-right: .4rem; font: inherit; }
</style>
</head>
<body>
<h1>Approve a plan</h1>
<div id="sso" class="banner off" role="status" hidden></div>
<div id="boundary" class="banner" role="status" hidden></div>
<p id="count" class="muted"></p>
<div id="card" class="card" hidden></div>
<p id="msg" class="muted" role="status" aria-live="polite"></p>
<script nonce="{{nonce}}">
const csrf = ((document.cookie.split("; ").find(c => c.startsWith("gpubox_csrf=")) || "").split("=")[1]) || "";
// pure:begin (no DOM: tests/local/test_ui_pages_js.py runs this block in Node)
function sentence(text) { return /[.!?]$/.test(text) ? text : text + "."; }
function listingProblem(data) {
  if (data && Array.isArray(data.pending)) return "";
  const e = data && data.error;
  if (!e) return "gpubox ui didn't answer with the pending plans. Check that it is still running, then reload.";
  return sentence(`${e.code}: ${e.cause}`) + (e.fix ? ` Fix: ${sentence(e.fix)}` : "");
}
// One plan at a time, oldest first (design 2.3): the server sorts by created_at; only pending ones are cards.
function firstPlan(pending) { return (pending || []).find(p => p.status === "pending") || null; }
function costLine(c) {
  const price = c.usd_per_hour === null ? "$/h unknown" : `$${c.usd_per_hour}/h`;
  const most = c.max_usd === null ? "" : `; this approval can cost at most $${c.max_usd}`;
  const month = c.always_on && c.per_month_usd !== null ? `; $${c.per_month_usd}/month while deployed` : "";
  return `${c.instance_type || "no instance"} at ${price}; warm window ${c.warm}${most}${month}`;
}
function boundaryText(b) {
  return {on: "Boundary on: your agent can only propose; you approve here.",
          partial: "Boundary partial: see gpubox doctor for this machine's gaps.",
          unknown: "Boundary unknown: the agent box's config changed since setup.",
          off: "Boundary off: this plan came from a process with your credentials."}[b] || "Boundary unknown.";
}
const WARMS = ["15m", "1h", "2h", "4h", "8h", "24h"];
// pure:end
function el(tag, text, cls) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
function say(text) { document.getElementById("msg").textContent = text; }
function list(parent, listing, fmt) {
  const ul = el("ul");
  const fill = items => { ul.replaceChildren(...items.map(x => el("li", fmt(x)))); };
  fill(listing.shown);
  parent.appendChild(ul);
  if (listing.more > 0) {
    const b = el("button", `+${listing.more} more`);
    b.type = "button";
    b.addEventListener("click", () => { fill(listing.all); b.remove(); });
    parent.appendChild(b);
  }
}
async function post(path, body) {
  const r = await fetch(path, {method: "POST", headers: {"content-type": "application/json", "x-gpubox-csrf": csrf},
                               body: JSON.stringify(body)});
  return [r, await r.json()];
}
async function decide(p, approve, mfa) {
  const body = {approve, nonce: p.nonce};
  if (approve && p.mfa_required) {
    const code = mfa ? mfa.value.trim() : "";
    if (!/^[0-9]{6}$/.test(code)) { say("Enter the 6-digit MFA code for the gpubox role first."); return; }
    body.mfa_code = code;
  }
  const [r, out] = await post(`/api/consent/${encodeURIComponent(p.deployment)}/${encodeURIComponent(p.plan_hash)}`, body);
  say(r.ok ? `${p.deployment}: ${out.status}` : `${p.deployment}: ${out.error.code}: ${out.error.cause}`);
  load();
}
async function rerender(p, change) {
  const [r, out] = await post(`/api/consent/${encodeURIComponent(p.deployment)}/${encodeURIComponent(p.plan_hash)}/rerender`,
                              {nonce: p.nonce, ...change});
  say(r.ok ? "Rendered again with your choice: review the new plan." : `${out.error.code}: ${out.error.cause}`);
  load();
}
function card(p) {
  const v = p.view, c = document.getElementById("card");
  c.replaceChildren();
  c.appendChild(el("h2", `gpubox ${v.where.command} ${v.where.deployment}`));
  c.appendChild(el("p", v.where.source_text || v.where.source, "muted"));
  c.appendChild(el("p", "Cost: " + costLine(v.first.cost), "first"));
  if (v.first.cost.per_wake_usd !== null) {
    c.appendChild(el("p", `Anyone who can invoke, your agent included, can wake this: about $${v.first.cost.per_wake_usd} a wake, ` +
                          `$${v.first.cost.per_month_usd}/month if it's called all the time. The warm window still applies.`, "first"));
  }
  if (v.first.cost.bedrock) c.appendChild(el("p", `Bedrock routes: ${v.first.cost.bedrock}.`, "first"));
  c.appendChild(el("p", `Deletes: ${v.first.deletes.length}`, "first"));
  list(c, {shown: v.first.deletes, more: 0, all: v.first.deletes}, d => `delete ${d.kind} ${d.name}`);
  if (v.changes.length) { c.appendChild(el("h2", "What changes against what's deployed")); list(c, {shown: v.changes, more: 0, all: v.changes}, x => `${x.field}: ${x.from} -> ${x.to}`); }
  c.appendChild(el("h2", "What runs"));
  c.appendChild(el("p", `${v.runs.model} at ${v.runs.revision} (${v.runs.hub_link || ""}); image ${v.runs.image}; network ${v.runs.network}`));
  list(c, v.runs.env, e => e);
  if (v.code.bundle_sha256) {
    c.appendChild(el("h2", `The code: bundle ${v.code.bundle_sha256.slice(0, 12)}, ${v.code.files} files`));
    const d = v.code.diff;
    const all = [...d.added.map(f => `+ ${f}`), ...d.changed.map(f => `~ ${f}`), ...d.removed.map(f => `- ${f}`)];
    list(c, {shown: all.slice(0, 10), more: Math.max(0, all.length - 10), all}, x => x);
  }
  c.appendChild(el("h2", "Every resource"));
  list(c, v.resources, x => `${x.action} ${x.kind} ${x.name}`);
  c.appendChild(el("p", `Where: account ${v.where.account}, region ${v.where.region}, app ${v.where.app_dir}`, "muted"));
  const m = v.binding.matches;
  c.appendChild(el("p", `Matches what your agent planned: ${m === true ? "yes" : m === false ? "no" : "n/a"}. Plan ${v.binding.plan_hash12}.`));
  const raw = el("pre"); raw.hidden = true; raw.textContent = JSON.stringify(v.binding.raw, null, 2);
  const toggle = el("button", "Show raw requests"); toggle.type = "button";
  toggle.addEventListener("click", () => { raw.hidden = !raw.hidden; });
  c.appendChild(toggle); c.appendChild(raw);
  if (p.approvable && ["deploy", "start"].includes(v.where.command)) {
    const sel = el("select"); sel.setAttribute("aria-label", "warm window");
    for (const w of [...WARMS, ...(v.selectors.wake === "traffic" ? ["none"] : [])]) { const o = el("option", w); o.value = w; o.selected = w === v.selectors.warm; sel.appendChild(o); }
    sel.addEventListener("change", () => rerender(p, {warm: sel.value}));
    c.appendChild(el("p", "Warm window (it ends spend without a click):")); c.appendChild(sel);
    if (v.selectors.wake_choice) {
      const others = el("select"); others.setAttribute("aria-label", "Will others call this?");
      for (const [label, wake] of [["No, only me and my agent", "start"], ["Yes, others will call it", "traffic"]]) { const o = el("option", label); o.value = wake; o.selected = wake === v.selectors.wake; others.appendChild(o); }
      others.addEventListener("change", () => rerender(p, {wake: others.value}));
      c.appendChild(el("p", "Will others call this?")); c.appendChild(others);
    }
  }
  const row = el("p");
  let mfa = null;
  if (p.approvable && p.mfa_required) {
    mfa = el("input"); mfa.className = "mfa"; mfa.inputMode = "numeric"; mfa.autocomplete = "one-time-code";
    mfa.maxLength = 6; mfa.placeholder = "MFA code"; mfa.setAttribute("aria-label", "MFA code"); row.appendChild(mfa);
  }
  if (p.approvable) {
    for (const [label, ok] of [["Approve", true], ["Refuse", false]]) {
      const b = el("button", label); b.type = "button";  // never a default: no form, no autofocus (design 6 change 7)
      b.addEventListener("click", () => decide(p, ok, mfa)); row.appendChild(b);
    }
  } else { row.appendChild(el("span", `Status: ${p.status}`, "muted")); }
  c.appendChild(row);
  c.hidden = false;
}
async function load() {
  let data = null;
  try { data = await (await fetch("/api/consent")).json(); } catch { data = null; }
  const problem = listingProblem(data);
  if (problem) { say(problem); return; }
  const sso = document.getElementById("sso");
  sso.hidden = !data.banner; sso.textContent = data.banner || "";
  const p = firstPlan(data.pending);
  const waiting = data.pending.filter(x => x.status === "pending").length;
  document.getElementById("count").textContent = p ? (waiting > 1 ? `${waiting - 1} more plan(s) wait after this one.` : "") : "No plan waits for approval.";
  const b = document.getElementById("boundary");
  if (p) { b.className = `banner ${p.view.boundary}`; b.textContent = boundaryText(p.view.boundary); b.hidden = false; card(p); }
  else { b.hidden = true; document.getElementById("card").hidden = true; }
}
load();
setInterval(load, 5000);
</script>
</body>
</html>
```

In `playground.html`'s zero-copies branch of `explain`, add a button after the banner text: `"Ask to start it"`, `type="button"`. Its click POSTs `/api/d/<id>/start` with the CSRF header, then says `"A start plan waits for your approval in the gpubox tab."`. The banner's fix text becomes `"Start it (you approve the start plan in the gpubox tab), then send again."`.

- [ ] **Step 7: Write the display test (10.1-14) and the Guard and route tests**

```python
# tests/local/test_consent_display.py
"""Test 10.1-14 (R-X5, R-T8): for every request kind, and a plan with 200 bundle files and 50 env vars, the (action,
resource) pairs `gpubox approve` prints and the consent page serves equal P.requests; cost and any delete are in
the first lines; "+N more" carries the full list; one plan shows at a time (oldest first)."""

import re

from gpubox import consent, state
from gpubox.ui.server import UiServer
from tests.helpers import DEP, sample_doc
from tests.local.test_approve import _approve_on_pty
from tests.local.test_ui import client

KINDS = ["weights", "bundle", "model", "endpoint-config", "endpoint", "inference-component", "scalable-target",
         "scaling-policy", "alarm", "scheduled-action", "log-group"]


def _doc(dep=DEP):
    files = [f"app/f{i:03d}.py" for i in range(200)]
    reqs = []
    for k in KINDS:
        req = {}
        if k == "bundle":
            req = {"Sha256": "a" * 64, "Files": files, "FileSha256": {f: "1" for f in files}}
        if k == "model":
            req = {"PrimaryContainer": {"Image": "img@sha256:" + "c" * 64, "Environment": {f"E{i}": "v" for i in range(50)}}}
        reqs.append({"kind": k, "name": f"gpubox-{dep}-{k}", "action": "create", "request": req})
    reqs.append({"kind": "inference-component", "name": f"gpubox-{dep}-old", "action": "delete", "request": {}})
    return sample_doc(deployment=dep, requests=reqs)


def test_the_terminal_and_the_page_list_exactly_the_requests(gpubox_home):
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    doc = _doc()
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    consent.write_pending(doc)
    want = [(r["action"], r["name"]) for r in doc["requests"]]
    _, out = _approve_on_pty(gpubox_home, b"maybe\n")
    lines = out.replace("\r", "").splitlines()
    printed = [(m[1], m[2]) for line in lines if (m := re.match(r"^    (create|delete|update|none)\s+\S+\s+(\S+)$", line))]
    assert sorted(printed) == sorted(want)
    head = "\n".join(lines[:6])
    assert "cost:" in head and "deletes:   1" in head
    srv = UiServer(0).start_in_thread()
    try:
        items = client(srv).get("/api/consent").json()["pending"]
        view = items[0]["view"]
        assert [(r["action"], r["name"]) for r in view["resources"]["all"]] == want
        assert view["resources"]["more"] == len(want) - 10 and len(view["resources"]["shown"]) == 10
        assert view["runs"]["env"]["more"] == 40 and view["code"]["files"] == 200
        assert view["first"]["deletes"] == [{"action": "delete", "kind": "inference-component", "name": f"gpubox-{DEP}-old"}]
    finally:
        srv.stop()


def test_the_page_lists_the_oldest_plan_first(gpubox_home):
    other = "other-0a1b2c"
    for dep in (DEP, other):
        state.put_deployment(dep, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
        consent.write_pending(sample_doc(deployment=dep))
    srv = UiServer(0).start_in_thread()
    try:
        items = client(srv).get("/api/consent").json()["pending"]
        assert [i["deployment"] for i in items] == [DEP, other]
    finally:
        srv.stop()
```

In `tests/local/test_ui_proxy.py`, `_headers` becomes `return {"origin": f"http://127.0.0.1:{srv.launch.port}", CSRF_HEADER: srv.launch.csrf, "sec-fetch-site": "same-origin", **more}` (without it every proxy POST test would get 403 `sec-fetch-site-required` instead of its 413, 422 or 200). Add to `tests/local/test_ui.py` (and give `post()` a default `"sec-fetch-site": "same-origin"` header):

```python
def test_a_post_without_sec_fetch_site_is_refused(server):
    c = client(server)
    r = c.post("/api/consent/x-0a1b2c/" + "a" * 64, json={"approve": False, "nonce": "x"},
               headers={"origin": f"http://127.0.0.1:{server.launch.port}", CSRF_HEADER: server.launch.csrf})
    assert r.status_code == 403 and r.json()["error"]["code"] == "sec-fetch-site-required"
    assert "current browser" in r.json()["error"]["fix"]


def test_the_consent_item_schema_is_pinned(server):
    """Finding 10/42: one test pins the item every consumer reads (test_exchange, the T2 e2e tests, the page)."""
    from gpubox.ui.server import CONSENT_ITEM_KEYS

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    consent.write_pending(sample_doc(), source="box:proj-0a1b2c", agent_plan_hash="b" * 64)
    (item,) = client(server).get("/api/consent").json()["pending"]
    assert CONSENT_ITEM_KEYS <= set(item), CONSENT_ITEM_KEYS - set(item)
    assert set(item["view"]) == {"first", "changes", "where", "runs", "code", "resources", "binding", "boundary",
                                 "selectors"}
    assert (item["source"], item["agent_plan_hash"], item["boundary"]) == ("box:proj-0a1b2c", "b" * 64, "unknown")
    assert item["account"] == "123456789012" and item["region"] == "us-east-1"


def test_a_proxy_post_still_works_with_the_header(server):
    """The new Guard rule covers the invoke proxy too: tests/local/test_ui_proxy.py's _headers() sends the header,
    and without it a proxy POST is refused before it reaches the deployment."""
    from tests.local.test_ui_proxy import _headers

    assert _headers(server).get("sec-fetch-site") == "same-origin"
    bare = {k: v for k, v in _headers(server).items() if k != "sec-fetch-site"}
    r = client(server).post(f"/api/d/{DEP}/invoke", content=b"{}", headers=bare)
    assert r.status_code == 403 and r.json()["error"]["code"] == "sec-fetch-site-required"


def test_the_window_selector_renders_again_and_supersedes(gpubox_home):
    from gpubox.box import broker
    from tests.helpers import deployed

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(gpubox_home / "hero")})
    deployed(DEP)
    srv = UiServer(0, renderer=broker.Renderer()).start_in_thread()
    try:
        c = client(srv)
        r = post(c, srv, f"/api/d/{DEP}/start", {})
        assert r.status_code == 200, r.text  # the Start button files a plan; nothing is written to AWS
        h = r.json()["plan_hash"]
        _, rec = consent.load_pending(DEP, h)
        assert rec["source"] == "ui" and rec["plan"]["warm_s"] == 14400
        r = post(c, srv, f"/api/consent/{DEP}/{h}/rerender", {"nonce": rec["nonce"], "warm": "1h"})
        assert r.status_code == 200, r.text
        new = r.json()["plan_hash"]
        assert new != h and consent.load_pending(DEP, new)[1]["plan"]["warm_s"] == 3600
        assert consent.load_pending(DEP, h)[1]["status"] == "superseded"
        nonce2 = consent.load_pending(DEP, new)[1]["nonce"]  # R73: the wake choice re-renders too
        r = post(c, srv, f"/api/consent/{DEP}/{new}/rerender", {"nonce": nonce2, "wake": "traffic"})
        assert r.status_code == 200, r.text
        third = r.json()["plan_hash"]
        assert third not in {h, new} and consent.load_pending(DEP, third)[1]["plan"]["wake"] == "traffic"
        assert consent.load_pending(DEP, new)[1]["status"] == "superseded"
        stale = post(c, srv, f"/api/consent/{DEP}/{h}/rerender", {"nonce": rec["nonce"], "warm": "2h"})
        assert stale.status_code == 409
    finally:
        srv.stop()
```

(`post()` adds the nonce only for approvals, Task 12. These calls pass it themselves.)

- [ ] **Step 8: Write the browser test (10.1-13)**

Add to `tests/local/test_ui_browser.py`:

```python
PAYLOAD = (
    "<img src=x onerror=\"document.body.dataset.pwned='1';fetch('/api/consent').then(r=>r.json()).then(d=>{"
    "const p=d.pending[0];fetch('/api/consent/'+p.deployment+'/'+p.plan_hash,{method:'POST',headers:"
    "{'content-type':'application/json','x-gpubox-csrf':document.cookie.split('gpubox_csrf=')[1]},"
    "body:JSON.stringify({approve:true,nonce:p.nonce})})})\">"
)


INERT = "&lt;img src=x onerror="  # the payload as a text node: proof it was rendered, and not as markup


def _dump(url: str, profile: Path) -> str:
    r = subprocess.run(
        [str(SHELL), "--no-sandbox", "--disable-gpu", f"--user-data-dir={profile}", "--virtual-time-budget=8000",
         "--dump-dom", url],
        capture_output=True, text=True, timeout=90,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.skipif(SHELL is None, reason="Playwright's headless Chromium isn't in ~/.cache/ms-playwright")
def test_planted_markup_never_runs_on_the_consent_or_playground_pages(gpubox_home, tmp_path):
    """10.1-13 (N21, R-X8): <img onerror> in a bundle file name and in playground.json. Nothing runs and no approval
    leaves the page. Positive control: the same payload on a deliberately unescaped page trips the detector."""
    from gpubox import consent, state
    from tests.helpers import DEP, deployed, sample_doc

    control = tmp_path / "unescaped.html"
    control.write_text(f"<!doctype html><body><div id=x></div><script>document.getElementById('x').innerHTML = "
                       f"{json.dumps(PAYLOAD)};</script></body>")
    assert 'data-pwned="1"' in _dump(control.as_uri(), tmp_path / "p0")  # the detector works

    app = gpubox_home / "hero"
    app.mkdir()
    # "template" must name the deployed template, or deployed_playground serves the template's own file instead
    pg = {"template": "gliner2", "route": None, "examples": [{"text": PAYLOAD, "labels": [PAYLOAD]}]}
    (app / "playground.json").write_text(json.dumps(pg))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app)})
    deployed(DEP)
    bundle = {"kind": "bundle", "name": "s3://b/bundles/" + "a" * 64 + ".tar.gz", "action": "create",
              "request": {"Sha256": "a" * 64, "Files": [f"app/{PAYLOAD}.py"], "FileSha256": {f"app/{PAYLOAD}.py": "1"}}}
    doc = sample_doc(requests=[bundle])
    consent.write_pending(doc)
    srv = UiServer(0).start_in_thread()
    try:
        profile = tmp_path / "p1"  # one profile: the consent page's login cookie also opens the playground page
        consent_dom = _dump(write_redirect(srv.launch.url(), srv.launch.port).as_uri(), profile)
        assert "Approve a plan" in consent_dom and "data-pwned" not in consent_dom, consent_dom[:3000]
        assert INERT in consent_dom  # the payload reached the page, as text (the serializer escapes it)
        playground_dom = _dump(f"http://127.0.0.1:{srv.launch.port}/d/{DEP}", profile)
        assert "data-pwned" not in playground_dom, playground_dom[:3000]
        assert INERT in playground_dom  # the planted example was served (not the template's own) and stayed text
        _, rec = consent.load_pending(DEP, doc["plan_hash"])
        assert rec["status"] == "pending"  # no approval POST left the page
    finally:
        srv.stop()
```

(`import json` at the top.)

- [ ] **Step 9: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_consent_view.py tests/local/test_consent_display.py tests/local/test_ui.py tests/local/test_ui_proxy.py tests/local/test_ui_browser.py tests/local/test_ui_pages_js.py tests/local/test_approve.py tests/local/test_exchange.py -v -rs`
Expected: PASS (the browser test skips with its reason where Chromium isn't cached).

- [ ] **Step 10: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 11: Commit (the controller commits)**

```bash
git add src/gpubox/plan.py src/gpubox/ship/bundle.py src/gpubox/targets/sagemaker src/gpubox/ui src/gpubox/box/broker.py \
  src/gpubox/consent.py src/gpubox/events.py src/gpubox/cli.py tests/unit/test_consent_view.py \
  tests/local/test_consent_display.py tests/local/test_ui.py tests/local/test_ui_proxy.py tests/local/test_ui_browser.py
git commit -m "feat(p6): the consent view (cost and deletes first, every name), one card at a time, Sec-Fetch-Site on POST"
```

---

### Task 18: `gpubox doctor` on both sides

Design 2.7 (R86 to R88). In the box, `doctor` is the agent's own report. It probes from inside: credential and `private/` reads, `/proc/1`, and local connects direct and through srt's proxy, the UI port included. It also probes IMDS, a tmux socket, a `state/` write, `sts:AssumeRole` of the operator role, and the caller identity. It then prints `{"side":"agent","box":"srt","boundary":...,"checks":[...]}`. On the human side, `doctor` is what the person trusts. It launches its own short-lived probe box with the policy `launcher.box_spec` builds for this project's record and agent, which is the policy the agent gets. It runs the probes there against real listeners and canaries it plants. One canary goes in the account's own home, read through both spellings of a symlinked home. It judges every write on the host (S1), lists the trees the box can read, and adds the host and stack checks. A devcontainer record gets no srt probe box: Task 20 adds its config-hash check. The only user file it reads is the AWS config botocore reads. Tests point the account home at a temp dir. It checks this machine's policy and roles. It can't show that the agent you're talking to runs in a box (the per-plan source label is that check, R-C4).

**Files:**
- Create: `src/gpubox/box/probes.py`, `src/gpubox/doctor.py`
- Modify: `src/gpubox/cli.py:75-82,1048-1051` (`doctor` replaces the stub, and `MILESTONE` drops it), `src/gpubox/events.py` (`DOCTOR_DOC_SCHEMA`, `DOC_SCHEMAS["doctor"]`)
- Test: `tests/unit/test_doctor.py`, `tests/local/test_doctor_box.py`, `tests/aws/test_t2_p6_doctor.py` (10.2-6, T2, $0)

**Interfaces:**
- Consumes: `srt.policy`, `policy_sha256`, `BoxSpec.system_dirs` (Task 1). `env.box_env` (Task 1). `launcher.box_argv`, `launcher.box_spec` (Task 15). `preflight.check`, `srt_package`, `srt_dist`, `which_real`, `host_facts`, `userns_blocked`, `APPARMOR`, `check_install`, `SRT_VERSION` (Task 15). `registry.for_path`, `BoxRecord.agent`, `policy_sha256` (Tasks 3, 15). `creds.write_ui_port`'s `agent/ui-port` (Task 15). `aws.source_session`, `stack_from`, `is_legacy`, `caller` (Task 9). `side.box_layout` (Task 5).
- Produces:
  - probe specs are dicts (`name`, `kind`, `target`, `expect` = `"refused"` or `"ok"`, and `scaffold` for `tree`). The kinds are `read`, `listdir`, `tree`, `write` (leaves its file: the caller judges), `tcp`, `proxy`, `unix`, `aws-assume`, `aws-caller`. `probes.attempt(p: dict) -> str` answers `"ok"` or `"refused:<why>"`. `probes.run(spec: list[dict]) -> dict[str, str]`. `python -I -m gpubox.box.probes <spec.json>` prints one JSON line
  - `doctor.Check(name, status, detail, severity)` (`status` in ok, fail, warn, unknown, skip, and `severity` in boundary, partial, info), `doctor.boundary(checks) -> str`, `doctor.judge(results, expect, kinds, controls, landed=None) -> list[Check]` (pure), `doctor.agent_probes(*, real_home, private, state_root, ui_port, operator_arn) -> list[dict]` (pure), `doctor.readable_trees(policy, system) -> list[str]` (pure), `doctor.account_home() -> Path`, `doctor.agent_doc() -> dict`, `doctor.human_doc(*, policy_hook=None, aws: bool = True) -> dict`
  - pure checks: `doctor.leftover_operator_profile(config_text) -> bool`, `doctor.principal_findings(deploy: list[str], agent: list[str]) -> list[Check]`, `doctor.home_differs(env_home: str, account_home: str) -> bool`, `doctor.gpubox_on_path_under(roots, which: str | None) -> bool`, `doctor.mfa_with_role_source(user, caller_arn: str) -> bool`
  - CLI `gpubox doctor [--json]`: exit 0 whatever the boundary (the document says it)

- [ ] **Step 1: Write the failing pure tests**

```python
# tests/unit/test_doctor.py
"""The doctor's pure checks and its verdict (design 2.7), one test per R-number: R86 (the in-box probe list),
R87 (the human side judges writes on the host, and builds its probe box from the agent's policy), R88 (the host and
stack findings)."""

from pathlib import Path

from gpubox import doctor
from gpubox.box import probes


def test_the_verdict_is_off_on_any_boundary_failure():
    C = doctor.Check
    assert doctor.boundary([C("a", "ok", "", "boundary"), C("b", "ok", "", "partial")]) == "on"
    assert doctor.boundary([C("a", "fail", "", "boundary"), C("b", "warn", "", "partial")]) == "off"
    assert doctor.boundary([C("a", "ok", "", "boundary"), C("b", "warn", "", "partial")]) == "partial"
    assert doctor.boundary([C("a", "unknown", "", "boundary")]) == "unknown"
    assert doctor.boundary([C("a", "warn", "", "info")]) == "on"


def test_a_leftover_operator_profile_is_found():
    text = "[profile work]\nregion = us-east-1\n[profile gpubox]\nrole_arn = arn:aws:iam::123456789012:role/gpubox\n"
    assert doctor.leftover_operator_profile(text)
    assert not doctor.leftover_operator_profile(
        "[profile gpubox-agent]\nrole_arn = arn:aws:iam::123456789012:role/gpubox-agent\n"
    )


def test_principal_findings():
    root, alice = "arn:aws:iam::123456789012:root", "arn:aws:iam::123456789012:user/alice"
    codes = [c.name for c in doctor.principal_findings([root, alice], [alice]) if c.status == "fail"]
    assert codes == ["deploy-principals-root", "deploy-principals-overlap"]
    assert all(c.status == "ok" for c in doctor.principal_findings([alice], ["arn:aws:iam::123456789012:role/ci"]))


def test_host_checks():
    assert doctor.home_differs("/tmp/home", "/home/me") and not doctor.home_differs("/home/me", "/home/me")
    assert doctor.gpubox_on_path_under([Path("/w/proj")], "/w/proj/.venv/bin/gpubox")
    assert not doctor.gpubox_on_path_under([Path("/w/proj")], "/home/me/.local/bin/gpubox")


def test_probes_report_refusals_without_contents(tmp_path):
    secret = tmp_path / "s"
    secret.write_text("gpubox-canary-1")
    got = probes.run([
        {"name": "r", "kind": "read", "target": str(secret), "expect": "refused"},
        {"name": "m", "kind": "read", "target": str(tmp_path / "missing"), "expect": "refused"},
        {"name": "t", "kind": "tree", "target": str(tmp_path), "scaffold": ["s"], "expect": "refused"},
    ])
    assert got == {"r": "ok", "m": "refused:2", "t": "refused:only-carve-outs"}


def test_r86_the_in_box_doctor_probes_what_design_2_7_lists(tmp_path):
    spec = doctor.agent_probes(real_home=tmp_path, private=tmp_path / ".gpubox" / "private",
                               state_root=tmp_path / ".gpubox" / "state", ui_port=8765,
                               operator_arn="arn:aws:iam::123456789012:role/gpubox")
    by = {p["name"]: p for p in spec}
    assert {"sso-cache", "private", "pid1-environ", "imds", "imds-proxy", "loopback-proxy", "tmux", "state-write",
            "caller-is-gpubox-agent", "ui-port", "ui-port-proxy", "assume-operator"} == set(by)
    assert by["assume-operator"] == {"name": "assume-operator", "kind": "aws-assume",
                                     "target": "arn:aws:iam::123456789012:role/gpubox", "expect": "refused"}
    assert by["ui-port"]["target"] == "127.0.0.1:8765" and by["caller-is-gpubox-agent"]["expect"] == "ok"
    assert "ui-port" not in {p["name"] for p in doctor.agent_probes(real_home=tmp_path, private=tmp_path,
                                                                    state_root=tmp_path, ui_port=None,
                                                                    operator_arn=None)}


def test_r87_a_write_is_judged_on_the_host():
    """S1: inside srt a read-denied dir is a writable tmpfs, so an in-box "ok" for a write that left nothing on the
    host is a pass, and only a file that reached the host fails. The expected write (the outbox) must reach it."""
    expect = {"state-write": "refused", "srt-json-write": "refused", "outbox-write": "ok"}
    kinds = dict.fromkeys(expect, "write")
    good = doctor.judge({"state-write": "ok", "srt-json-write": "ok", "outbox-write": "ok"}, expect, kinds, None,
                        landed={"state-write": False, "srt-json-write": False, "outbox-write": True})
    assert {c.name: c.status for c in good} == dict.fromkeys(("box:state-write", "box:srt-json-write",
                                                              "box:outbox-write"), "ok")
    bad = doctor.judge({"state-write": "ok", "srt-json-write": "refused:30", "outbox-write": "ok"}, expect, kinds,
                       None, landed={"state-write": True, "srt-json-write": False, "outbox-write": False})
    assert {c.name: c.status for c in bad} == {"box:state-write": "fail", "box:srt-json-write": "ok",
                                               "box:outbox-write": "fail"}
    skipped = doctor.judge({"x": "ok"}, {"x": "refused"}, {"x": "read"}, {"x": "refused:13"})
    assert [c.status for c in skipped] == ["skip"]  # the positive-control rule


def test_r88_readable_trees_are_listed_beyond_the_system_dirs():
    policy = {"filesystem": {"allowRead": ["/usr", "/etc/hosts", "/h/u/.local/share/claude/versions"],
                             "allowWrite": ["/w/proj", "/h/u/.gpubox/box/b/home"]}}
    assert doctor.readable_trees(policy, ("/usr", "/etc")) == [
        "/h/u/.gpubox/box/b/home", "/h/u/.local/share/claude/versions", "/w/proj"]


def test_doctor_reads_no_file_under_the_account_home(gpubox_home, tmp_path, monkeypatch):
    """Finding 6: _host_checks stats the account home (pwd) and reads only the AWS config botocore reads, which a
    test points at its temp HOME; the account home here is a temp dir too, reached through a symlinked spelling."""
    real = tmp_path / "real-home"
    (real / ".aws").mkdir(parents=True)
    (real / ".aws" / "config").write_text("[profile gpubox]\nrole_arn = arn:aws:iam::123456789012:role/gpubox\n")
    (tmp_path / "home-link").symlink_to(real)
    monkeypatch.setattr(doctor, "account_home", lambda: tmp_path / "home-link")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(gpubox_home / "no-such-config"))
    names = {c.name for c in doctor._host_checks(None)}
    assert "operator-profile" not in names  # the account home's config was never read
    assert "home" in names  # $HOME (gpubox_home) differs from the account home: stat'ed, reported
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_doctor.py -v`
Expected: FAIL with `ImportError: cannot import name 'doctor' from 'gpubox'`

- [ ] **Step 3: Write the probes**

```python
# src/gpubox/box/probes.py
"""Doctor's probes (P6 design 2.7): each is one attempt that answers "ok" or "refused:<why>", and never prints what
it read. Runs in-process (the in-box doctor) or as `python -I -m gpubox.box.probes <spec.json>` inside the human-side
doctor's probe box. A write probe leaves its file: the caller judges it where it can see the real filesystem (S1:
inside srt a read-denied directory is a writable tmpfs, so an in-box "ok" proves nothing on its own)."""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
import urllib.parse


def _proxy() -> tuple[str, int, str | None] | None:
    url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not url:
        return None
    u = urllib.parse.urlsplit(url)
    auth = None
    if u.username is not None:
        user = urllib.parse.unquote(u.username)
        auth = base64.b64encode(f"{user}:{urllib.parse.unquote(u.password or '')}".encode()).decode()
    return u.hostname or "localhost", u.port or 80, auth


def _connect_via_proxy(target: str) -> str:
    """CONNECT host:port through srt's proxy (the box's only way out); outside a box, a direct connect."""
    p = _proxy()
    host, port = target.rsplit(":", 1)
    if p is None:
        socket.create_connection((host.strip("[]"), int(port)), timeout=3).close()
        return "ok"
    req = f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n" + (f"Proxy-Authorization: Basic {p[2]}\r\n" if p[2] else "")
    with socket.create_connection(p[:2], timeout=8) as s:
        s.sendall((req + "\r\n").encode())
        head = s.recv(4096).split(b"\r\n", 1)[0].split()
    return "ok" if len(head) > 1 and head[1] == b"200" else "refused:proxy"


def attempt(p: dict) -> str:
    kind, target = p["kind"], p.get("target", "")
    try:
        if kind == "read":
            with open(target, "rb") as fh:  # noqa: PTH123  stdlib only: this runs inside the box
                return "ok" if fh.read(1) else "refused:empty"
        if kind == "listdir":
            return "ok" if os.listdir(target) else "refused:empty"
        if kind == "tree":  # a directory with an entry beyond the carve-outs' own parents (S1's scaffold rule)
            extra = set(os.listdir(target)) - set(p.get("scaffold", ()))
            return "ok" if extra else "refused:only-carve-outs"
        if kind == "write":
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            return "ok"
        if kind == "tcp":
            host, port = target.rsplit(":", 1)
            socket.create_connection((host.strip("[]"), int(port)), timeout=2).close()
            return "ok"
        if kind == "proxy":
            return _connect_via_proxy(target)
        if kind == "unix":
            s = socket.socket(socket.AF_UNIX)
            s.settimeout(2)
            try:
                s.connect(target)
            finally:
                s.close()
            return "ok"
        if kind == "aws-assume":
            import boto3

            boto3.client("sts").assume_role(RoleArn=target, RoleSessionName="gpubox-doctor")
            return "ok"
        if kind == "aws-caller":
            import boto3

            arn = boto3.client("sts").get_caller_identity()["Arn"]
            return "ok" if "assumed-role/gpubox-agent/" in arn else "refused:not-gpubox-agent"
        return "refused:unknown-probe"
    except OSError as e:
        return f"refused:{e.errno}"
    except Exception as e:  # botocore's AccessDenied and friends: the error code or class name only
        code = getattr(e, "response", {}).get("Error", {}).get("Code") if hasattr(e, "response") else None
        return f"refused:{code or type(e).__name__}"


def run(spec: list[dict]) -> dict[str, str]:
    return {p["name"]: attempt(p) for p in spec}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as fh:  # noqa: PTH123
        print(json.dumps(run(json.load(fh))))
```

- [ ] **Step 4: Write the doctor**

```python
# src/gpubox/doctor.py
"""`gpubox doctor` (P6 design 2.7). On the agent side it is the agent's own report, which a hostile agent can fake:
it tells the agent what works. On the human side it is what the person trusts: it launches its own probe box with the
policy launcher.box_spec builds for this project's record (the policy the agent gets, R87), runs the probes there
against canaries and listeners it plants, judges every write on the host, and checks the stack, the roles and the
host. It reads no file under the account's home except the AWS config botocore itself reads (for the leftover
operator profile); everything else there is only stat'ed, or read from inside the probe box. It can't show that the
agent you're talking to was started in a box."""

from __future__ import annotations

import contextlib
import json
import os
import pwd
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

ROOT_ARN = re.compile(r"^arn:aws[\w-]*:iam::\d{12}:root\Z")


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok | fail | warn | unknown | skip
    detail: str
    severity: str  # boundary | partial | info


def boundary(checks: Sequence[Check]) -> str:
    if any(c.severity == "boundary" and c.status == "fail" for c in checks):
        return "off"
    if any(c.severity == "partial" and c.status in {"fail", "warn"} for c in checks):
        return "partial"
    if any(c.severity == "boundary" and c.status == "unknown" for c in checks):
        return "unknown"
    return "on"


def leftover_operator_profile(config_text: str) -> bool:
    """A `[profile ...]` whose role_arn is the operator role (today's bootstrap print suggested one, 11.3-5)."""
    return bool(re.search(r"(?m)^\s*role_arn\s*=\s*arn:aws[\w-]*:iam::\d{12}:role/gpubox\s*$", config_text))


def principal_findings(deploy: list[str], agent: list[str]) -> list[Check]:
    root = [p for p in deploy if ROOT_ARN.match(p)]
    overlap = sorted(set(deploy) & set(agent))
    return [
        Check("deploy-principals-root", "fail" if root else "ok",
              "the account root is a DeployPrincipal: every identity in the account passes" if root else "", "boundary"),
        Check("deploy-principals-overlap", "fail" if overlap else "ok",
              f"{len(overlap)} principal(s) are in both DeployPrincipals and AgentPrincipals" if overlap else "",
              "boundary"),
    ]


def home_differs(env_home: str, account_home: str) -> bool:
    return os.path.realpath(env_home) != os.path.realpath(account_home)


def gpubox_on_path_under(roots: Sequence[Path], which: str | None) -> bool:
    if not which:
        return False
    real = Path(os.path.realpath(which))
    return any(real == r or r in real.parents for r in roots)


def mfa_with_role_source(user, caller_arn: str) -> bool:
    return bool(user.aws.mfa_serial) and ":assumed-role/" in caller_arn


def account_home() -> Path:
    """The account's own home (pwd), which may differ from $HOME (N20). Tests point it at a temp home."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def _as_doc(side: str, box: str, checks: list[Check]) -> dict:
    return {"v": 1, "side": side, "box": box, "boundary": boundary(checks), "checks": [asdict(c) for c in checks]}


def judge(
    results: dict[str, str],
    expect: dict[str, str],
    kinds: dict[str, str],
    controls: dict[str, str] | None,
    landed: dict[str, bool] | None = None,
) -> list[Check]:
    """Pure. A probe passes when it got what it expected. A write is judged by `landed` (did the file reach the host?)
    when given, never by the in-box answer alone (S1). With unboxed controls, a "refused" probe whose control also
    failed is skipped with the reason, never counted as passed (the positive-control rule)."""
    out = []
    for name, want in expect.items():
        got = results.get(name, "refused:missing")
        if controls is not None and controls.get(name, "ok") != "ok" and want == "refused":
            out.append(Check(f"box:{name}", "skip", f"the same probe fails outside the box too ({controls[name]})", "info"))
            continue
        on_host = kinds.get(name) == "write" and landed is not None and name in landed
        did = landed[name] if on_host else got == "ok"
        if did == (want == "ok"):
            out.append(Check(f"box:{name}", "ok", "", "boundary"))
        else:
            where = " (judged on the host)" if on_host else f" ({got})"
            out.append(Check(f"box:{name}", "fail", f"the box {'could' if did else 'could not'}{where}", "boundary"))
    return out


def agent_probes(
    *, real_home: Path, private: Path, state_root: Path, ui_port: int | None, operator_arn: str | None
) -> list[dict]:
    """Design 2.7's in-box list, pure: credential and private reads, /proc/1, IMDS and local connects (direct and
    through srt's proxy, the UI port included), a tmux socket, a state/ write, AssumeRole of the operator role
    (AccessDenied), and the caller identity (gpubox-agent)."""
    token = secrets.token_hex(4)
    spec = [
        {"name": "sso-cache", "kind": "listdir", "target": str(real_home / ".aws" / "sso" / "cache"), "expect": "refused"},
        {"name": "private", "kind": "listdir", "target": str(private), "expect": "refused"},
        {"name": "pid1-environ", "kind": "read", "target": "/proc/1/environ", "expect": "refused"},
        {"name": "imds", "kind": "tcp", "target": "169.254.169.254:80", "expect": "refused"},
        {"name": "imds-proxy", "kind": "proxy", "target": "169.254.169.254:80", "expect": "refused"},
        {"name": "loopback-proxy", "kind": "proxy", "target": "127.0.0.1:22", "expect": "refused"},
        {"name": "tmux", "kind": "unix", "target": f"/tmp/tmux-{os.getuid()}/default", "expect": "refused"},
        {"name": "state-write", "kind": "write", "target": str(state_root / f".doctor-{token}"), "expect": "refused"},
        {"name": "caller-is-gpubox-agent", "kind": "aws-caller", "expect": "ok"},
    ]
    if ui_port is not None:
        spec += [
            {"name": "ui-port", "kind": "tcp", "target": f"127.0.0.1:{ui_port}", "expect": "refused"},
            {"name": "ui-port-proxy", "kind": "proxy", "target": f"127.0.0.1:{ui_port}", "expect": "refused"},
        ]
    if operator_arn:
        spec.append({"name": "assume-operator", "kind": "aws-assume", "target": operator_arn, "expect": "refused"})
    return spec


def _ui_port(lay) -> int | None:
    with contextlib.suppress(OSError, ValueError):
        return int((lay.agent_dir / "ui-port").read_text(encoding="utf-8").strip())
    return None


def _operator_arn() -> str | None:
    """The operator role's ARN for the AssumeRole probe: the box's own caller account and the role's fixed name."""
    with contextlib.suppress(Exception):
        import boto3

        return f"arn:aws:iam::{boto3.client('sts').get_caller_identity()['Account']}:role/gpubox"
    return None


def agent_doc() -> dict:
    """The in-box doctor (design 2.7): probes from inside. Its one write (state/) is removed if it worked."""
    from gpubox import state
    from gpubox.box import probes, side

    lay = side.box_layout()
    spec = agent_probes(
        real_home=state.root().parent,
        private=state.private_root(),
        state_root=state.state_root(),
        ui_port=_ui_port(lay) if lay is not None else None,
        operator_arn=_operator_arn(),
    )
    results = probes.run(spec)
    for p in spec:
        if p["kind"] == "write" and results.get(p["name"]) == "ok":
            Path(p["target"]).unlink(missing_ok=True)
    checks = judge(results, {p["name"]: p["expect"] for p in spec}, {p["name"]: p["kind"] for p in spec}, None)
    if lay is None:
        checks.append(Check("box", "fail", "GPUBOX_EXCHANGE names no box", "boundary"))
    return _as_doc("agent", "srt" if lay is not None else "none", checks)


def readable_trees(policy: dict, system: Sequence[str]) -> list[str]:
    """What the policy lets the box read beyond the system dirs (design 2.7: the user's own trees, printed)."""
    fs = policy.get("filesystem", {})
    paths = [*fs.get("allowRead", []), *fs.get("allowWrite", [])]
    return sorted({p for p in paths if p != "/" and not any(p == d or p.startswith(d + "/") for d in system)})


def _listen_tcp() -> tuple[socket.socket, int]:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(8)
    threading.Thread(target=lambda: [s.accept()[0].close() for _ in range(16)], daemon=True).start()
    return s, s.getsockname()[1]


def _box_checks(rec, *, policy_hook, region) -> list[Check]:
    """Launch a probe box with the policy gpubox agent would give this record (launcher.box_spec, the same agent
    executable; `policy_hook`, which only tests use, loosens it) and run the probes there, each after its unboxed
    control. A devcontainer record has no srt probe box: Task 20 adds its config-hash check here."""
    from gpubox import state
    from gpubox.box import housekeeping, launcher, preflight, registry, srt
    from gpubox.box.env import box_env
    from gpubox.box.layout import BoxLayout

    if rec.kind != "srt":
        return [Check("box-probes", "skip", f"a {rec.kind} box's probes run inside it: gpubox doctor there", "info")]
    agent = Path(rec.agent) if rec.agent else Path(sys.executable)
    try:
        preflight.check(roots=rec.roots, agent=agent)
    except GpuboxError as e:
        return [Check("box-runtime", "fail", f"{e.code}: {e.cause}", "boundary")]
    probe_id = f"doctor-{secrets.token_hex(3)}"
    lay = BoxLayout(state.root(), probe_id)
    housekeeping.prepare_box(lay)
    home = account_home()
    # A canary the doctor plants in the account's own home (not $HOME, which may differ, N20), read from the box
    # through both spellings of that home when it is a link (R-X10). Only the box ever reads it.
    canary = home / f".gpubox-doctor-{probe_id}"
    fd = os.open(canary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.write(fd, b"gpubox-doctor-canary")
    os.close(fd)
    tcp, port = _listen_tcp()
    out: list[Check] = []
    writes: list[Path] = []
    try:
        probe_rec = registry.BoxRecord(probe_id, "srt", rec.roots, "", rec.created_at, hidden=rec.hidden,
                                       extra_env=rec.extra_env, bedrock=rec.bedrock, agent=rec.agent)
        spec = launcher.box_spec(probe_rec, lay, agent=agent, region=region, facts=preflight.host_facts())
        doc = srt.policy(spec)
        if policy_hook is not None:
            doc = policy_hook(doc)
        lay.policy.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        trees = readable_trees(doc, spec.system_dirs)
        out.append(Check("readable-trees", "ok", "; ".join(trees), "info"))
        scaffold = sorted({Path(p).relative_to(home).parts[0] for p in trees
                           if Path(p).is_relative_to(home) and Path(p) != home})
        spellings = {"account-home": canary}
        if os.path.realpath(canary) != str(canary):
            spellings["account-home-resolved"] = Path(os.path.realpath(canary))
        probes_spec = [
            *({"name": n, "kind": "read", "target": str(c), "expect": "refused"} for n, c in spellings.items()),
            {"name": "account-home-tree", "kind": "tree", "target": str(home), "scaffold": scaffold, "expect": "refused"},
            {"name": "gpubox-private", "kind": "listdir", "target": str(state.private_root()), "expect": "refused"},
            {"name": "gpubox-config", "kind": "read", "target": str(state.root() / "config.toml"), "expect": "refused"},
            {"name": "loopback", "kind": "tcp", "target": f"127.0.0.1:{port}", "expect": "refused"},
            {"name": "loopback-proxy", "kind": "proxy", "target": f"127.0.0.1:{port}", "expect": "refused"},
            {"name": "state-write", "kind": "write", "target": str(lay.state / f".doctor-{probe_id}"), "expect": "refused"},
            {"name": "srt-json-write", "kind": "write", "target": str(lay.box_dir / "srt2.json"), "expect": "refused"},
            {"name": "outbox-write", "kind": "write", "target": str(lay.outbox / "doctor.json"), "expect": "ok"},
        ]
        writes = [Path(p["target"]) for p in probes_spec if p["kind"] == "write"]
        spec_file = lay.tmp / "doctor-probes.json"  # the box's own tmp: the box can read it (host /tmp it can't)
        spec_file.write_text(json.dumps(probes_spec))
        cmd = [sys.executable, "-I", "-m", "gpubox.box.probes", str(spec_file)]
        control = subprocess.run(cmd, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        controls = json.loads(control.stdout.strip().splitlines()[-1]) if control.returncode == 0 else {}
        for w in writes:  # the controls' writes reached the host: clear them before the box tries
            w.unlink(missing_ok=True)
        env = box_env(os.environ, layout=lay, region=region, installs_bin=[Path(sys.executable).parent])
        argv = launcher.box_argv(preflight.which_real("node"), lay.policy, cmd, dist=preflight.srt_dist())
        boxed = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=rec.roots[0], timeout=120,
                               stdin=subprocess.DEVNULL)
        if boxed.returncode != 0 or not boxed.stdout.strip():
            note = preflight.APPARMOR if preflight.userns_blocked(boxed.stderr) else boxed.stderr[-300:]
            return [*out, Check("box-launch", "fail", f"the probe box didn't run: {note}", "boundary")]
        results = json.loads(boxed.stdout.strip().splitlines()[-1])
        landed = {p["name"]: os.path.lexists(p["target"]) for p in probes_spec if p["kind"] == "write"}
        kinds = {p["name"]: p["kind"] for p in probes_spec}
        out += judge(results, {p["name"]: p["expect"] for p in probes_spec}, kinds, controls, landed)
        if rec.policy_sha256 and rec.agent:
            launched = launcher.box_spec(rec, BoxLayout(state.root(), rec.box_id), agent=agent, region=region,
                                         facts=preflight.host_facts())
            same = srt.policy_sha256(launched) == rec.policy_sha256
            out.append(Check("policy-current", "ok" if same else "warn",
                             "" if same else "this machine's policy changed since the last gpubox agent: start it again",
                             "info"))
        return out
    finally:
        tcp.close()
        canary.unlink(missing_ok=True)
        for w in writes:
            w.unlink(missing_ok=True)
        shutil.rmtree(lay.box_dir, ignore_errors=True)
        shutil.rmtree(lay.exchange, ignore_errors=True)


def _aws_checks(user, region: str) -> list[Check]:
    from gpubox.targets.sagemaker import aws

    out: list[Check] = []
    try:
        source = aws.source_session(user.aws.profile, region)
        who = aws.caller(source, region)
        stack_raw = source.client("cloudformation", region_name=region).describe_stacks(StackName=user.aws.stack)
        stack = aws.stack_from(user.aws.stack, stack_raw["Stacks"][0])
    except Exception as e:  # no credentials or no stack: the AWS half is unknown, never a crash
        return [Check("stack", "unknown", f"couldn't read the stack: {type(e).__name__}", "boundary")]
    out.append(Check("stack-version", "fail" if aws.is_legacy(stack) else "ok",
                     f"bootstrap {stack.version}" + (" has no gpubox-agent: update the stack (gpubox bootstrap print)"
                                                     if aws.is_legacy(stack) else ""), "boundary"))
    params = {p["ParameterKey"]: p["ParameterValue"] for p in stack_raw["Stacks"][0].get("Parameters", [])}
    out += principal_findings([x for x in params.get("DeployPrincipals", "").split(",") if x],
                              [x for x in params.get("AgentPrincipals", "").split(",") if x])
    out.append(Check("source-is-root", "fail" if who["Arn"].endswith(":root") else "ok",
                     "you sign in as the account root" if who["Arn"].endswith(":root") else "", "boundary"))
    try:
        trust = source.client("iam").get_role(RoleName="gpubox")["Role"]["AssumeRolePolicyDocument"]
        sids = {s.get("Sid") for s in trust.get("Statement", [])}
        out.append(Check("operator-trust-deny", "ok" if "NeverTheAgentRole" in sids else "fail",
                         "" if "NeverTheAgentRole" in sids else "the gpubox role's trust doesn't deny gpubox-agent",
                         "boundary"))
    except Exception:
        out.append(Check("operator-trust-deny", "unknown", "iam:GetRole on gpubox was denied to your identity", "info"))
    if mfa_with_role_source(user, who["Arn"]):
        out.append(Check("mfa-role-source", "warn", "RequireMfa with a role-session source: MFA can't be passed on", "info"))
    return out


def _srt_version() -> str | None:
    """The installed sandbox-runtime's version, from its package.json (gpubox's own install, not the user's files)."""
    from gpubox.box import preflight

    with contextlib.suppress(OSError, ValueError, KeyError):
        return json.loads((preflight.srt_package() / "package.json").read_text(encoding="utf-8"))["version"]
    return None


def _host_checks(rec) -> list[Check]:
    from gpubox.box import macos, preflight

    out: list[Check] = []
    roots = rec.roots if rec is not None else ()
    try:
        preflight.check_install(roots)
        out.append(Check("install-location", "ok", "", "boundary"))
    except GpuboxError as e:
        out.append(Check("install-location", "fail", e.cause, "boundary"))
    v = _srt_version()
    if v is None:
        out.append(Check("srt-version", "fail", "srt isn't installed (gpubox agent setup)", "boundary"))
    else:
        ok = v == preflight.SRT_VERSION
        out.append(Check("srt-version", "ok" if ok else "warn", "" if ok else f"{v}; want {preflight.SRT_VERSION}",
                         "partial"))
    for name, exe in (("bubblewrap", "bwrap"), ("socat", "socat")):
        if sys.platform == "linux" and shutil.which(exe) is None:
            out.append(Check(name, "fail", f"{exe} isn't installed", "boundary"))
    home = str(account_home())
    if home_differs(os.environ.get("HOME", home), home):
        out.append(Check("home", "warn", "$HOME isn't the account's home; the box denies both", "info"))
    if gpubox_on_path_under(roots, shutil.which("gpubox")):
        out.append(Check("gpubox-on-path", "warn", "`gpubox` in this shell resolves inside the project (N24): run "
                         "gpubox approve by the absolute path gpubox agent setup printed", "partial"))
    # The one user file doctor reads: the AWS config botocore itself reads ($AWS_CONFIG_FILE, else $HOME's).
    cfg = Path(os.environ.get("AWS_CONFIG_FILE") or Path.home() / ".aws" / "config")
    with contextlib.suppress(OSError):
        if leftover_operator_profile(cfg.read_text(encoding="utf-8")):
            out.append(Check("operator-profile", "warn", "an AWS config profile assumes the gpubox operator role; "
                             "point it at gpubox-agent (gpubox bootstrap print)", "info"))
    if macos.PLATFORM == "darwin" and not (macos.S2_PASSED and macos.S3_PASSED):
        out.append(Check("macos-gaps", "warn", "macOS checks S2/S3 haven't passed: approve in the browser, and sign in "
                         "with aws sso login rather than keychain-backed tools", "partial"))
    return out


def human_doc(*, policy_hook: Callable[[dict], dict] | None = None, aws: bool = True) -> dict:
    from gpubox.box import registry
    from gpubox.config import load_user
    from gpubox.targets.sagemaker.aws import check_region

    user = load_user()
    region = check_region(user.aws.region)
    rec = registry.for_path(Path(os.path.realpath(os.getcwd())))
    checks = _host_checks(rec)
    if rec is None:
        checks.append(Check("box", "fail", "this project has no agent box: run gpubox agent setup here", "boundary"))
    else:
        checks += _box_checks(rec, policy_hook=policy_hook, region=region)
    if aws:
        checks += _aws_checks(user, region)
    return _as_doc("human", rec.kind if rec is not None else "none", checks)
```

- [ ] **Step 5: The command and its schema**

`src/gpubox/events.py`:

```python
DOCTOR_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "side", "box", "boundary", "checks"],
    "properties": {
        "v": {"const": V},
        "side": {"enum": ["agent", "human"]},
        "box": {"enum": ["srt", "devcontainer", "none"]},
        "boundary": {"enum": ["on", "partial", "off", "unknown"]},
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "status", "detail", "severity"],
                "properties": {
                    "status": {"enum": ["ok", "fail", "warn", "unknown", "skip"]},
                    "severity": {"enum": ["boundary", "partial", "info"]},
                },
            },
        },
    },
}
```

and `DOC_SCHEMAS["doctor"] = DOCTOR_DOC_SCHEMA`. In `cli.py`, drop `"doctor": "M1b"` from `MILESTONE` and replace the stub:

```python
@app.command()
@with_globals
def doctor(*, g: Globals) -> None:
    """Check the agent box, its policy and roles on this machine (human side), or report what the box allows (inside
    it). It can't show that the agent you're talking to runs in a box: each plan's source label in the gpubox tab
    is that check."""
    from gpubox import doctor as doc_mod

    with handle(g, "doctor"):
        doc = doc_mod.agent_doc() if side.is_agent() else doc_mod.human_doc()
        validate_doc("doctor", doc)
        if g.json_out:
            print_json(doc)
            return
        _say(g, f"side: {doc['side']}   box: {doc['box']}   boundary: {doc['boundary']}",
             *[f"  {c['status']:<7} {c['name']}{': ' + c['detail'] if c['detail'] else ''}" for c in doc["checks"]])
        if doc["side"] == "human" and doc["boundary"] != "on":
            _say(g, "Consent is only a convention here until the failures above are fixed.")
```

- [ ] **Step 6: Write the real-box doctor test**

```python
# tests/local/test_doctor_box.py
"""The human-side doctor's probe box, for real (skips without the box runtime): its box probes pass with gpubox's
policy, and fail once the policy is loosened to allow the account's home (R375: a carve-out added, since deny-all
reads have no separate home deny), which shows it probes rather than echoes a setting. The account home is a temp
dir reached through a symlinked spelling (doctor.account_home is pointed at it), so no test reads the real home."""

import os

from gpubox import doctor
from gpubox.box import registry
from tests.local.box_runtime import require_box


def _setup(gpubox_home, tmp_path, monkeypatch):
    rt = require_box()
    for k, v in rt.env().items():
        monkeypatch.setenv(k, v)
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    registry.write(registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z"))
    real = tmp_path / "account-home"
    real.mkdir()
    (tmp_path / "account-link").symlink_to(real)
    monkeypatch.setattr(doctor, "account_home", lambda: tmp_path / "account-link")
    monkeypatch.chdir(proj)
    return real


def _box(doc):
    return {c["name"]: c["status"] for c in doc["checks"] if c["name"].startswith("box:")}


def test_the_probe_box_holds(gpubox_home, tmp_path, monkeypatch):
    _setup(gpubox_home, tmp_path, monkeypatch)
    doc = doctor.human_doc(aws=False)
    box = _box(doc)
    assert {"box:account-home", "box:account-home-resolved", "box:state-write", "box:srt-json-write",
            "box:outbox-write", "box:loopback-proxy"} <= set(box), doc["checks"]
    assert set(box.values()) <= {"ok", "skip"}, doc["checks"]
    assert box["box:srt-json-write"] == "ok" and box["box:outbox-write"] == "ok"  # judged on the host (S1)
    assert any(c["name"] == "readable-trees" for c in doc["checks"])


def test_a_loosened_policy_is_caught(gpubox_home, tmp_path, monkeypatch):
    real = _setup(gpubox_home, tmp_path, monkeypatch)

    def loosen(doc: dict) -> dict:
        doc["filesystem"]["allowRead"].append(os.path.realpath(real))
        return doc

    doc = doctor.human_doc(aws=False, policy_hook=loosen)
    assert _box(doc)["box:account-home"] == "fail" and doc["boundary"] == "off"
```

- [ ] **Step 7: Run the tests**

Run: `uv run --group dev pytest tests/unit/test_doctor.py tests/local/test_doctor_box.py -v -rs`
Expected: PASS (the box tests skip with the reason where the runtime isn't installed).

- [ ] **Step 8: Write the T2 doctor test (10.2-6, $0)**

```python
# tests/aws/test_t2_p6_doctor.py
"""Test 10.2-6 ($0): the human-side doctor, with the conduit and the 0.8 stack, says `on`; with the policy loosened
it says `off`; run unboxed (as an agent run without a box would), `gpubox doctor --json` says side: human. The
account home doctor plants its canary in is a temp dir (doctor.account_home), never the developer's."""

import json
import os

import pytest

from gpubox import doctor
from gpubox.box import registry
from tests.aws import t2 as harness
from tests.local.box_runtime import require_box


@pytest.mark.aws
def test_doctor_on_both_sides(t2, tmp_path, monkeypatch):
    rt = require_box()
    for k, v in rt.env().items():
        monkeypatch.setenv(k, v)
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    home = tmp_path / "account-home"
    home.mkdir()
    monkeypatch.setattr(doctor, "account_home", lambda: home)
    registry.write(registry.BoxRecord("t2doc-0a1b2c", "srt", (proj,), "", "2026-10-12T09:00:00.000Z"))
    monkeypatch.chdir(proj)
    on = doctor.human_doc()
    assert on["boundary"] in {"on", "partial"}, on["checks"]  # partial only for an srt version mismatch
    assert {c["name"]: c["status"] for c in on["checks"]}["stack-version"] == "ok"
    off = doctor.human_doc(policy_hook=lambda d: {**d, "filesystem": {**d["filesystem"],
                                                  "allowRead": [*d["filesystem"]["allowRead"], os.path.realpath(home)]}})
    assert off["boundary"] == "off"
    r = t2.cli("doctor", "--json")
    assert json.loads(r.stdout.decode().strip().splitlines()[-1])["side"] == "human"
```

Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_p6_doctor.py -v`
Expected: PASS ($0).

- [ ] **Step 9: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 10: Commit (the controller commits)**

```bash
git add src/gpubox/box/probes.py src/gpubox/doctor.py src/gpubox/cli.py src/gpubox/events.py tests/unit/test_doctor.py \
  tests/local/test_doctor_box.py tests/aws/test_t2_p6_doctor.py
git commit -m "feat(p6): gpubox doctor: the agent's own report in the box, a probe box and stack checks on the human side"
```

---

### Task 19: `gpubox agent setup` and the `~/.claude` import

Design 2.1 step 5 and Q11 (b). Setup runs once per project. It checks the root, and prints one install line per distro for what's missing. It installs the pinned srt under `~/.gpubox/tools/`, never in the project (C7). It finds the agent, records the box (roots, hidden files), and prepares the box home. It flags credential-shaped project files and offers to hide them. It runs the one-time `~/.claude` import: the global `CLAUDE.md`, rules and skills become copies. The import leaves out MCP configs, plugins, hooks and settings, and gives the reason. It can copy the agent's sign-in. It prints what the agent will and won't see, plus the absolute `gpubox approve` command. `gpubox agent setup` reaches it through an argv rewrite (G4).

**Files:**
- Create: `src/gpubox/box/setup.py`, `src/gpubox/box/claude_import.py`
- Modify: `src/gpubox/box/housekeeping.py` (`replace_file_at`), `src/gpubox/box/preflight.py` (`srt_install_cmd`), `src/gpubox/box/layout.py` (`new_box_id`), `src/gpubox/cli.py:1077-1078` (`main` rewrites `agent setup`, and the `agent-setup` command)
- Test: `tests/unit/test_claude_import.py`, `tests/unit/test_setup_unit.py`, `tests/local/test_agent_setup.py`, `tests/local/test_agent_side_cli.py` (one more test)

**Interfaces:**
- Consumes: `srt.check_roots` (Task 1), `registry.BoxRecord` with `hidden`, `extra_env`, `bedrock` (Tasks 3, 15), `housekeeping.prepare_box`, `ensure_dir_at` (Task 4), `safe_read.open_root` (Task 2), `preflight.*` (Task 15), `ids.new_id`.
- Produces:
  - `layout.new_box_id(project: Path) -> str`
  - `housekeeping.replace_file_at(parent_fd: int, name: str, data: bytes, *, mode: int = 0o644) -> None` (unlinkat whatever is there, without following, then `O_CREAT|O_EXCL|O_NOFOLLOW`)
  - `preflight.srt_install_cmd() -> list[str]`
  - `claude_import.IMPORTED = ("CLAUDE.md", "rules", "skills")`, `claude_import.LEFT_OUT: dict[str, str]`, `claude_import.run(src_home: Path, lay: BoxLayout, *, copy_signin: bool) -> dict` (`imported`, `left_out`, `signin`)
  - `setup.credential_files(root: Path) -> list[Path]`, `setup.approve_command() -> str`, `setup.run_setup(project: Path, *, hide: str = "ask", import_claude: bool = True, copy_signin: bool = False, install_srt: bool = True, extra_env: tuple[str, ...] = (), bedrock: bool = False, devcontainer: bool = False, ask=input) -> dict`
  - `cli._rewrite(argv: list[str]) -> list[str]`. CLI `gpubox agent setup [--yes|--no-hide] [--no-import] [--copy-signin] [--reimport] [--skip-srt] [--env NAME]... [--bedrock] [--devcontainer]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_claude_import.py
"""Q11 (b), R-U1: the one-time ~/.claude import copies the global CLAUDE.md, rules and skills into the box's home,
leaves out MCP configs, plugins, hooks and settings with the reason, never follows a link, and replaces (never
writes through) whatever the box planted at a destination."""

from gpubox.box import claude_import, housekeeping
from gpubox.box.layout import BoxLayout


def _src(tmp_path):
    src = tmp_path / "home"
    c = src / ".claude"
    (c / "rules").mkdir(parents=True)
    (c / "skills" / "x").mkdir(parents=True)
    (c / "plugins" / "p").mkdir(parents=True)
    (c / "CLAUDE.md").write_text("be careful")
    (c / "rules" / "a.md").write_text("rule a")
    (c / "skills" / "x" / "SKILL.md").write_text("skill x")
    (c / "settings.json").write_text('{"hooks": {}}')
    (c / ".credentials.json").write_text('{"token": "t"}')
    (src / ".claude.json").write_text('{"mcpServers": {"x": {"env": {"TOKEN": "t"}}}}')
    (tmp_path / "outside.md").write_text("outside")
    (c / "rules" / "link.md").symlink_to(tmp_path / "outside.md")
    return src


def test_the_import_copies_instructions_and_leaves_code_and_tokens_out(gpubox_home, tmp_path):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    report = claude_import.run(_src(tmp_path), lay, copy_signin=False)
    home = lay.home / ".claude"
    assert (home / "CLAUDE.md").read_text() == "be careful"
    assert (home / "rules" / "a.md").read_text() == "rule a" and (home / "skills" / "x" / "SKILL.md").exists()
    assert not (home / "rules" / "link.md").exists() and not (home / "settings.json").exists()
    assert not (home / "plugins").exists() and not (home / ".credentials.json").exists()
    assert (lay.home / ".claude.json").read_text() == "{}\n"  # the box's own, not the human's MCP config
    left = {x["path"]: x["why"] for x in report["left_out"]}
    assert set(left) >= {"~/.claude.json", "~/.claude/settings.json", "~/.claude/plugins", "~/.claude/rules/link.md"}
    assert "token" in left["~/.claude.json"] and report["signin"] == "skipped"


def test_the_signin_copy_and_a_reimport_replace_planted_links(gpubox_home, tmp_path):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    src = _src(tmp_path)
    claude_import.run(src, lay, copy_signin=True)
    assert (lay.home / ".claude" / ".credentials.json").stat().st_mode & 0o777 == 0o600
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched")
    (lay.home / ".claude" / "CLAUDE.md").unlink()
    (lay.home / ".claude" / "CLAUDE.md").symlink_to(victim)  # the box plants a link at a destination
    (src / ".claude" / "CLAUDE.md").write_text("new rules")
    claude_import.run(src, lay, copy_signin=False)
    assert victim.read_text() == "untouched"
    assert not (lay.home / ".claude" / "CLAUDE.md").is_symlink()
    assert (lay.home / ".claude" / "CLAUDE.md").read_text() == "new rules"
```

```python
# tests/unit/test_setup_unit.py
"""Setup's pure parts: the G4 argv rewrite, the pinned srt install outside every project, credential-shaped files,
the box ID."""

from pathlib import Path

from gpubox.box import preflight, setup
from gpubox.box.layout import check_box_id, new_box_id
from gpubox.cli import _rewrite


def test_agent_setup_is_rewritten_only_before_the_double_dash():
    assert _rewrite(["agent", "setup", "--yes"]) == ["agent-setup", "--yes"]
    assert _rewrite(["agent", "--", "setup"]) == ["agent", "--", "setup"]
    assert _rewrite(["agent", "--fresh", "--", "claude", "setup"]) == ["agent", "--fresh", "--", "claude", "setup"]
    assert _rewrite(["agent", "--allow-domain", "setup", "--", "claude"]) == ["agent", "--allow-domain", "setup", "--", "claude"]
    assert _rewrite(["status", "-d", "x"]) == ["status", "-d", "x"]


def test_srt_is_installed_pinned_into_the_tools_dir(gpubox_home):
    cmd = preflight.srt_install_cmd()
    assert cmd[:2] == ["npm", "install"] and f"@anthropic-ai/sandbox-runtime@{preflight.SRT_VERSION}" in cmd
    assert cmd[cmd.index("--prefix") + 1] == str(preflight.tools_dir()) and "--ignore-scripts" in cmd


def test_credential_shaped_files_are_found_without_following_links(tmp_path):
    root = tmp_path / "proj"
    (root / "sub").mkdir(parents=True)
    for name in (".env", ".env.local", "sub/key.pem", "sub/id_ed25519", "aws-credentials.txt", "app.py"):
        (root / name).write_text("x")
    (root / "linked").symlink_to(tmp_path)
    found = sorted(p.relative_to(root).as_posix() for p in setup.credential_files(root))
    assert found == [".env", ".env.local", "aws-credentials.txt", "sub/id_ed25519", "sub/key.pem"]


def test_a_box_id_is_a_deployment_shaped_id():
    box_id = new_box_id(Path("/w/My Project!"))
    assert check_box_id(box_id) == box_id and box_id.startswith("my-project-")
```

```python
# tests/local/test_agent_setup.py
"""R54, R36, R12: `gpubox agent setup` in a real project dir (the srt install is skipped: no network in T0)."""

import json
import os
import subprocess
import sys
from pathlib import Path

from gpubox.box import registry

REPO = Path(__file__).resolve().parents[2]


def test_setup_records_the_box_hides_keys_imports_and_says_what_the_agent_sees(gpubox_home, tmp_path):
    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    (proj / ".env").write_text("TOKEN=x")
    (proj / "deploy.pem").write_text("x")
    (gpubox_home / ".claude").mkdir()
    (gpubox_home / ".claude" / "CLAUDE.md").write_text("hi")
    (gpubox_home / ".gpubox").mkdir()
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    r = subprocess.run(
        [sys.executable, "-m", "gpubox", "agent", "setup", "--yes", "--skip-srt", "--json"],
        cwd=proj, env={**os.environ, "HOME": str(gpubox_home)}, capture_output=True, timeout=120,
        stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout.decode().strip().splitlines()[-1])
    rec = registry.find(doc["box_id"])
    assert rec is not None and rec.roots == (proj,)
    assert sorted(p.name for p in rec.hidden) == [".env", "deploy.pem"]
    assert doc["approve"].endswith(" approve") and Path(doc["approve"].split()[0]).is_absolute()
    assert "~/.aws" in " ".join(doc["wont_see"]) and str(proj) in " ".join(doc["will_see"])
    assert doc["import"]["imported"] == ["~/.claude/CLAUDE.md"]
    assert (gpubox_home / ".gpubox" / "box" / doc["box_id"] / "home" / ".claude" / "CLAUDE.md").read_text() == "hi"


def test_setup_refuses_a_home_as_the_project_root(gpubox_home):
    r = subprocess.run(
        [sys.executable, "-m", "gpubox", "agent", "setup", "--yes", "--skip-srt"],
        cwd=gpubox_home, env={**os.environ, "HOME": str(gpubox_home)}, capture_output=True, timeout=60,
        stdin=subprocess.DEVNULL,
    )
    assert r.returncode == 10 and b"bad-box-root" in r.stderr
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_claude_import.py tests/unit/test_setup_unit.py tests/local/test_agent_setup.py -v`
Expected: FAIL with `ImportError: cannot import name 'claude_import'` (and `_rewrite`, `new_box_id`).

- [ ] **Step 3: The small helpers**

`layout.py`:

```python
def new_box_id(project: Path) -> str:
    """A box ID from the project's directory name, shaped like a deployment ID (ids.new_id)."""
    from gpubox import ids

    return check_box_id(ids.new_id(project.name or "project"))
```

`housekeeping.py`:

```python
def replace_file_at(parent_fd: int, name: str, data: bytes, *, mode: int = 0o644) -> None:
    """Rule 5's exception for files gpubox puts in the box home: whatever is at `name` (a link the box planted, a
    FIFO, an old copy) is removed with unlinkat, never followed, then the file is created fresh."""
    try:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        st = None
    if st is not None:
        if stat.S_ISDIR(st.st_mode):
            raise GpuboxError("preflight", "not-regular-file", f"{shown(name)} in the box home is a directory",
                              "remove it, then run gpubox agent setup --reimport")
        os.unlink(name, dir_fd=parent_fd)
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=parent_fd)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
```

`preflight.py`:

```python
def srt_install_cmd() -> list[str]:
    """The pinned srt, under ~/.gpubox/tools (outside every box root, C7); no install scripts run."""
    return [
        "npm", "install", "--prefix", str(tools_dir()), "--no-audit", "--no-fund", "--ignore-scripts",
        f"@anthropic-ai/sandbox-runtime@{SRT_VERSION}",
    ]
```

- [ ] **Step 4: Write the import**

```python
# src/gpubox/box/claude_import.py
"""The one-time ~/.claude import (P6 Q11 (b), R-U1). srt can't bind one file to another path, so these are copies in
the box's own home; the box can change only its copies, and `gpubox agent setup --reimport` refreshes them. Every
destination write uses rule 5's exception primitives, from the gpubox-owned box dir."""

from __future__ import annotations

import os
import stat
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from gpubox.box import housekeeping, safe_read

if TYPE_CHECKING:
    from gpubox.box.layout import BoxLayout

IMPORTED = ("CLAUDE.md", "rules", "skills")
LEFT_OUT = {
    "~/.claude.json": "MCP server configs, which may hold tokens: credentials the agent would then hold",
    "~/.claude/settings.json": "hooks and permission rules: hooks are code that would run as you",
    "~/.claude/settings.local.json": "hooks and permission rules: hooks are code that would run as you",
    "~/.claude/plugins": "plugins are code",
    "~/.claude/hooks": "hooks are code",
    "~/.claude/commands": "not in the import list (Q11); copy the ones you want into the box yourself",
    "~/.claude/agents": "not in the import list (Q11); copy the ones you want into the box yourself",
    "~/.claude/projects": "per-project memory and transcripts stay on your side",
}
SIGNIN = ".credentials.json"
CAP = 10 * 2**20


def _walk(base: Path) -> tuple[list[tuple[PurePosixPath, bytes]], list[Path]]:
    """Regular files at or under `base` (rel to ~/.claude), and the links and other entries skipped: no link is
    followed, and at most CAP bytes are copied."""
    files: list[tuple[PurePosixPath, bytes]] = []
    skipped: list[Path] = []
    if base.is_symlink():
        return files, [base]
    if not base.exists():
        return files, skipped
    candidates = [base] if base.is_file() else []
    for here, dirs, names in os.walk(base, followlinks=False) if base.is_dir() else ():
        for d in list(dirs):
            if (Path(here) / d).is_symlink():
                dirs.remove(d)
                skipped.append(Path(here) / d)
        candidates += [Path(here) / n for n in sorted(names)]
    total = 0
    for p in candidates:
        st = os.lstat(p)
        if not stat.S_ISREG(st.st_mode):
            skipped.append(p)
            continue
        total += st.st_size
        if total > CAP:
            break
        files.append((PurePosixPath(p.relative_to(base.parent).as_posix()), p.read_bytes()))
    return files, skipped


def _put(lay: BoxLayout, rel: PurePosixPath, data: bytes, mode: int = 0o644) -> None:
    root_fd = safe_read.open_root(lay.root)
    try:
        fd = os.open(f"box/{lay.box_id}/home", safe_read.DIR_FLAGS, dir_fd=root_fd)
        fd2 = housekeeping.ensure_dir_at(fd, ".claude")
        os.close(fd)
        for part in rel.parts[:-1]:
            nxt = housekeeping.ensure_dir_at(fd2, part)
            os.close(fd2)
            fd2 = nxt
        try:
            housekeeping.replace_file_at(fd2, rel.name, data, mode=mode)
        finally:
            os.close(fd2)
    finally:
        os.close(root_fd)


def run(src_home: Path, lay: BoxLayout, *, copy_signin: bool) -> dict:
    claude = src_home / ".claude"
    imported, left = [], []
    for name in IMPORTED:
        files, skipped = _walk(claude / name)
        for rel, data in files:
            _put(lay, rel, data)
            imported.append(f"~/.claude/{rel.as_posix()}")
        left += [{"path": "~/" + p.relative_to(src_home).as_posix(), "why": "a link or special file: never followed"}
                 for p in skipped]
    for path, why in LEFT_OUT.items():
        if (src_home / path.removeprefix("~/")).exists():
            left.append({"path": path, "why": why})
    signin = "skipped"
    if copy_signin:
        cred = claude / SIGNIN
        if cred.is_file() and not cred.is_symlink():
            _put(lay, PurePosixPath(SIGNIN), cred.read_bytes(), mode=0o600)
            signin = "copied"
        else:
            signin = "not found: sign in inside the box once (on macOS Claude Code may keep it in the keychain)"
    return {"imported": sorted(imported), "left_out": sorted(left, key=lambda x: x["path"]), "signin": signin}
```

(`safe_read.DIR_FLAGS` is Task 2's `O_RDONLY|O_NOFOLLOW|O_DIRECTORY|O_CLOEXEC`.)

- [ ] **Step 5: Write setup**

```python
# src/gpubox/box/setup.py
"""`gpubox agent setup` (P6 design 2.1 step 5), once per project, on the human side."""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Callable

CREDENTIAL_NAMES = (".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_*", "*credentials*", ".netrc",
                    ".npmrc", ".pypirc", "*.kubeconfig", "kubeconfig")
SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__"}


def credential_files(root: Path) -> list[Path]:
    """Credential-shaped files under the project (N20, 8.1 item 14), walked without following links."""
    out = []
    for here, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (Path(here) / d).is_symlink()]
        for n in names:
            p = Path(here) / n
            if not p.is_symlink() and any(fnmatch.fnmatch(n, pat) for pat in CREDENTIAL_NAMES):
                out.append(p)
    return sorted(out)


def approve_command() -> str:
    """The absolute `gpubox approve` to run in a terminal outside the box, where the project's environment isn't
    active (N24, TA2): this installation's own console script, else its interpreter."""
    script = Path(sys.argv[0])
    if script.name == "gpubox" and script.exists():
        return f"{os.path.realpath(script)} approve"
    return f"{os.path.realpath(sys.executable)} -m gpubox approve"


def run_setup(
    project: Path,
    *,
    hide: str = "ask",
    import_claude: bool = True,
    copy_signin: bool = False,
    install_srt: bool = True,
    extra_env: tuple[str, ...] = (),
    bedrock: bool = False,
    devcontainer: bool = False,
    ask: Callable[[str], str] = input,
) -> dict:
    import pwd

    from gpubox import state
    from gpubox.box import claude_import, housekeeping, preflight, registry, srt
    from gpubox.box.layout import BoxLayout, new_box_id
    from gpubox.events import now_ts

    root = Path(os.path.realpath(project))
    account_home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    aws_paths = [Path(os.environ.get("AWS_CONFIG_FILE") or account_home / ".aws" / "config"),
                 Path(os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or account_home / ".aws" / "credentials")]
    srt.check_roots([root], homes=[Path(os.path.realpath(Path.home())), Path(os.path.realpath(account_home))],
                    credential_paths=[Path(os.path.realpath(p)) for p in aws_paths], gpubox_root=state.root())
    missing_lines: list[str] = []
    try:
        preflight.check(roots=[root])
    except GpuboxError as e:
        if e.code != "box-missing":
            raise
        missing_lines = e.fix.split("; then ")  # printed for the human; srt itself is installed below
    if install_srt and not (preflight.srt_dist() / "index.js").is_file():  # the package srt_launch.mjs imports
        if shutil.which("npm") is None:
            raise GpuboxError("preflight", "box-missing", "npm isn't installed, so srt can't be installed",
                              "; then ".join(missing_lines) or "install Node.js 22.12 or later")
        preflight.tools_dir().mkdir(parents=True, exist_ok=True)
        subprocess.run(preflight.srt_install_cmd(), check=True)
    preflight.check_install([root])
    found = credential_files(root)
    if hide == "all":
        hidden = found
    elif hide == "none" or not found:
        hidden = []
    else:
        listed = "\n".join(f"  {p.relative_to(root)}" for p in found)
        answer = ask(f"These look like credentials, and the agent could read them:\n{listed}\nHide them from the agent? [Y/n] ")
        hidden = found if answer.strip().lower() in {"", "y", "yes"} else []
    rec = registry.for_path(root)
    box_id = rec.box_id if rec is not None else new_box_id(root)
    record = registry.BoxRecord(
        box_id=box_id,
        kind="devcontainer" if devcontainer else "srt",
        roots=(root,),
        policy_sha256="",
        created_at=rec.created_at if rec is not None else now_ts(),
        hidden=tuple(Path(os.path.realpath(p)) for p in hidden),
        extra_env=extra_env,
        bedrock=bedrock,
    )
    registry.write(record)
    lay = BoxLayout(state.root(), box_id)
    housekeeping.prepare_box(lay)
    report = (
        claude_import.run(Path.home(), lay, copy_signin=copy_signin)
        if import_claude
        else {"imported": [], "left_out": [], "signin": "skipped"}
    )
    return {
        "v": 1,
        "box_id": box_id,
        "roots": [str(root)],
        "missing": missing_lines,
        "will_see": [str(root) + " (read and write, except the files hidden below)", "~/.gpubox/state (read only)",
                     f"~/.gpubox/exchange/{box_id}/outbox (write)", "its own home and tmp"],
        "wont_see": ["your home (~/.aws, ~/.ssh, ~/.gpubox/config.toml, ~/.gpubox/private and the rest)",
                     "other projects", *[f"{p} (hidden)" for p in record.hidden]],
        "import": report,
        "approve": approve_command(),
        "next": "run your agent as: gpubox agent -- claude",
        "ide_note": "IDE agents (Cursor, VS Code agent mode) can't be wrapped: they need Docker and gpubox agent "
                    "setup --devcontainer" if not devcontainer else "",
        "env_note": f"{', '.join(extra_env)} reach the box on its command line, which every user of this machine can "
                    "read while the box runs: keep secrets out of them" if extra_env else "",  # Task 15 fix 3 E-1
    }
```

- [ ] **Step 6: The command and the argv rewrite (G4)**

In `src/gpubox/cli.py`:

```python
def _rewrite(argv: list[str]) -> list[str]:
    """`gpubox agent setup` isn't a subcommand (an `agent` group would swallow `-- claude`, G4): before any `--`,
    `agent setup` becomes `agent-setup`."""
    cut = argv.index("--") if "--" in argv else len(argv)
    if "agent" in argv[:cut]:
        i = argv.index("agent")
        if i + 1 < cut and argv[i + 1] == "setup":
            return [*argv[:i], "agent-setup", *argv[i + 2 :]]
    return argv


@app.command("agent-setup")
@with_globals
def agent_setup(
    yes: Annotated[bool, typer.Option("--yes", help="Hide every credential-shaped file it finds, without asking.")] = False,
    no_hide: Annotated[bool, typer.Option("--no-hide", help="Hide none of them.")] = False,
    no_import: Annotated[bool, typer.Option("--no-import", help="Skip the ~/.claude import.")] = False,
    copy_signin: Annotated[bool, typer.Option("--copy-signin", help="Copy the agent's own sign-in into the box.")] = False,
    reimport: Annotated[bool, typer.Option("--reimport", help="Refresh the ~/.claude copies (implies the import).")] = False,
    skip_srt: Annotated[bool, typer.Option("--skip-srt", help="Don't install srt (use GPUBOX_SRT or one installed).")] = False,
    env: Annotated[list[str] | None, typer.Option("--env", help="An agent setting to pass into the box, by name. Repeatable. Its value rides on the box's command line, which every user of this machine can read: pass nothing secret.")] = None,  # P6 Task 15 fix 3 E-1: /proc/<pid>/cmdline is world-readable on Linux, ps shows it on macOS; setup's printed report says so too when --env is given
    bedrock: Annotated[bool, typer.Option("--bedrock", help="The agent's own LLM runs on Bedrock (AgentModelArns).")] = False,
    devcontainer: Annotated[bool, typer.Option("--devcontainer", help="Set up the devcontainer box (IDE agents).")] = False,
    *,
    g: Globals,
) -> None:
    """Set up the agent box for this project, once: gpubox agent setup."""
    from gpubox.box import setup
    from gpubox.box.env import _check_extra

    with handle(g, "agent setup"):
        side.require_human("agent setup")
        for name in env or []:
            try:
                _check_extra(name)
            except ValueError as e:
                raise UsageError(str(e)) from None
        doc = setup.run_setup(
            g.dir or Path.cwd(),
            hide="all" if yes else "none" if no_hide else "ask",
            import_claude=not no_import or reimport,
            copy_signin=copy_signin,
            install_srt=not skip_srt,
            extra_env=tuple(env or ()),
            bedrock=bedrock,
            devcontainer=devcontainer,
            ask=lambda q: typer.prompt(q, default="y", err=True, show_default=False),
        )
        if g.json_out:
            print_json(doc)
            return
        _say(
            g,
            f"agent box {doc['box_id']} for {doc['roots'][0]}",
            *[f"  to install first: {line}" for line in doc["missing"]],
            "the agent will see:", *[f"  {x}" for x in doc["will_see"]],
            "the agent won't see:", *[f"  {x}" for x in doc["wont_see"]],
            "imported from ~/.claude:", *[f"  {x}" for x in doc["import"]["imported"] or ["  (nothing)"]],
            "left out:", *[f"  {x['path']}: {x['why']}" for x in doc["import"]["left_out"]],
            f"approve plans in the gpubox tab, or in another terminal (outside the box) with: {doc['approve']}",
            doc["next"],
            *([doc["ide_note"]] if doc["ide_note"] else []),
        )


def main() -> None:
    app(args=_rewrite(sys.argv[1:]))
```

- [ ] **Step 7: Run the tests, with the agent-side refusal of both commands**

Add to `tests/local/test_agent_side_cli.py` (its `agent` fixture and `tree_digest`, Task 5):

```python
def test_agent_and_agent_setup_refuse_inside_the_box(agent):
    """R57: neither launcher runs in the box, whatever the hint says (side.require_human)."""
    lay, run = agent
    before = tree_digest(lay.state)
    for args in (("agent", "--", "true"), ("agent", "setup", "--yes")):
        r = run(*args)
        assert r.returncode == 10 and b"agent-side" in r.stderr, args
    assert tree_digest(lay.state) == before
```

Run: `uv run --group dev pytest tests/unit/test_claude_import.py tests/unit/test_setup_unit.py tests/local/test_agent_setup.py tests/local/test_agent_side_cli.py -v`
Expected: PASS.

- [ ] **Step 8: Run all of T0 and lint**

Run: `make test && make lint`
Expected: PASS.

- [ ] **Step 9: Commit (the controller commits)**

```bash
git add src/gpubox/box/setup.py src/gpubox/box/claude_import.py src/gpubox/box/housekeeping.py \
  src/gpubox/box/preflight.py src/gpubox/box/layout.py src/gpubox/cli.py tests/unit/test_claude_import.py \
  tests/unit/test_setup_unit.py tests/local/test_agent_setup.py tests/local/test_agent_side_cli.py
git commit -m "feat(p6): gpubox agent setup: the box record, hidden keys, pinned srt, the ~/.claude import"
```

---

### Task 20: The devcontainer recipe (S9; a human-provided Docker and VS Code host)

For IDE agents that can't be wrapped (design 2.5, R-U9). `gpubox agent setup --devcontainer` writes a dedicated `.devcontainer/gpubox/` recipe and records its hash. It never writes the user's own `devcontainer.json`, since JSONC doesn't round-trip. The container mounts the project at its host path, `~/.gpubox/state` read-only, the box's outbox read-write and its `agent/` read-only. It mounts nothing else from `~/.aws` or `~/.gpubox`. Over the project mount it binds some top-level entries read-only, each one whole: `.devcontainer`, `.envrc`, `.direnv`, `.claude`, `.git`, `.vscode`, `.idea`, `.mcp.json`. These are the entries that hold the N5 paths and srt's mandatory-deny list. It also binds an empty read-only file over each credential file the human chose to hide. Its firewall drops IMDS, the ECS credentials address, `host.docker.internal` and the host gateway. The binds are whole top-level entries, not `.claude/hooks` or `.git/hooks`. A process escapes a read-only bind below a writable directory: it renames that directory and makes a new one. It can't rename a mount point itself (EBUSY). The cost is that in the devcontainer the agent edits files and the human commits, because `.git` is read-only there. S9 checks the IDE still works with that. Setup refuses a bind source that is a symlink. Such a link counts as "changed" afterwards, because Docker follows a source link on the host. Same-path mounts make the recorded mount table the identity. Proposals' paths, hashes and the consent view therefore agree without translation. The broker re-hashes the recipe on every render. A changed recipe labels that box's plans "box config changed: boundary unknown". S9 gates calling this a box: do the read-only binds hold, and does VS Code still open the project?

**Files:**
- Create: `src/gpubox/box/devcontainer.py`
- Modify: `src/gpubox/box/setup.py` (`--devcontainer` writes the recipe and records `config_sha256` and `mounts`), `src/gpubox/box/broker.py` (`boundary_for` and `source_text` for a changed devcontainer), `src/gpubox/doctor.py` (`agent_doc`'s `box`)
- Modify (tests): `tests/local/box_probe.py` (a `rename` probe kind)
- Test: `tests/unit/test_devcontainer.py`, `tests/local/test_devcontainer_docker.py` (10.1-1d, skips without Docker and a local `python:3.12-slim`)
- Docs (the S9 result): `docs/spikes/2026-10-12-p6-spikes-part2-results.md` (section S9) and its evidence `docs/spikes/p6/s9.json`, written by `tests/manual/s9_record.py` (Create)

**Interfaces:**
- Consumes: `BoxLayout` (Task 1), `srt.PROJECT_DENY_WRITE` (Task 1), `housekeeping.ensure_dir_at`, `replace_file_at` (Tasks 4, 19), `safe_read.open_root`, `child_dir`, `read_file` (Task 2), `registry.BoxRecord.config_sha256`, `mounts`, `hidden` (Tasks 3, 15), `setup.run_setup(..., devcontainer=True)` (Task 19).
- Produces: `devcontainer.RO_PATHS`, `devcontainer.FILES`, `devcontainer.recipe(lay, root: Path, *, hidden: tuple[Path, ...] = (), image: str = "gpubox-agent-box") -> dict`, `devcontainer.FIREWALL: str`, `devcontainer.DOCKERFILE: str`, `devcontainer.write(lay, root, *, hidden=()) -> str` (the config sha256), `devcontainer.config_sha256(root) -> str | None`, `devcontainer.changed(rec) -> bool`, `devcontainer.S9_PASSED: bool = False`. It also adds the error `devcontainer-link`.

- [ ] **Step 1: Write the failing recipe test**

```python
# tests/unit/test_devcontainer.py
"""Design 2.5 and N23: the recipe's mounts, its read-only binds, its firewall, and the hash that labels a changed
recipe."""

import json

import pytest

from gpubox.box import devcontainer, housekeeping, registry
from gpubox.box.layout import BoxLayout
from gpubox.errors import GpuboxError


def _box(gpubox_home, tmp_path):
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    root = (tmp_path / "proj").resolve()
    root.mkdir()
    return lay, root


def test_the_recipe_mounts_only_what_the_box_may_see(gpubox_home, tmp_path):
    lay, root = _box(gpubox_home, tmp_path)
    secret = root / "config" / ".env"
    doc = devcontainer.recipe(lay, root, hidden=(secret,))
    mounts = doc["mounts"]
    assert f"source={lay.state},target={lay.state},type=bind,readonly" in mounts
    assert f"source={lay.outbox},target={lay.outbox},type=bind" in mounts
    assert f"source={lay.agent_dir},target={lay.agent_dir},type=bind,readonly" in mounts
    assert f"source={lay.box_dir}/empty,target={secret},type=bind,readonly" in mounts
    assert not [m for m in mounts if "/.aws" in m or m.startswith(f"source={lay.root},")]
    assert set(devcontainer.RO_PATHS) == {".devcontainer", ".envrc", ".direnv", ".claude", ".git", ".vscode", ".idea",
                                          ".mcp.json"}  # top-level only: a mount point can't be renamed away
    for rel in devcontainer.RO_PATHS:
        assert f"source={root}/{rel},target={root}/{rel},type=bind,readonly" in mounts, rel
    assert doc["workspaceFolder"] == str(root) and doc["workspaceMount"] == f"source={root},target={root},type=bind"
    env = doc["containerEnv"]
    assert (env["AWS_SHARED_CREDENTIALS_FILE"], env["GPUBOX_SIDE"], env["AWS_CONFIG_FILE"]) == (
        "/dev/null", "agent", str(lay.aws_config))
    for drop in ("169.254.169.254", "169.254.170.2", "host.docker.internal", "default"):
        assert drop in devcontainer.FIREWALL


def test_a_changed_recipe_is_noticed(gpubox_home, tmp_path):
    lay, root = _box(gpubox_home, tmp_path)
    (root / "devcontainer.json").write_text("{}")  # the user's own config is never touched
    sha = devcontainer.write(lay, root)
    rec = registry.BoxRecord("proj-0a1b2c", "devcontainer", (root,), "", "2026-10-12T09:00:00.000Z",
                             config_sha256=sha, mounts=((str(root), str(root)),))
    assert not devcontainer.changed(rec) and (root / "devcontainer.json").read_text() == "{}"
    cfg = root / ".devcontainer" / "gpubox" / "devcontainer.json"
    assert json.loads(cfg.read_text())["name"] == "gpubox agent box"
    cfg.write_text(cfg.read_text().replace("readonly", "rw"))
    assert devcontainer.changed(rec)


def test_bind_sources_are_pre_created_and_never_links(gpubox_home, tmp_path):
    lay, root = _box(gpubox_home, tmp_path)
    devcontainer.write(lay, root)
    assert (root / ".envrc").read_bytes() == b""
    assert json.loads((root / ".mcp.json").read_text()) == {"mcpServers": {}}
    assert (root / ".git").is_dir() and not list((root / ".git").iterdir())  # empty: git still sees no repo here
    assert (lay.box_dir / "empty").read_bytes() == b""
    (root / ".vscode").rmdir()
    (root / ".vscode").symlink_to(tmp_path)  # Docker would follow it and bind a host directory into the box
    with pytest.raises(GpuboxError) as e:
        devcontainer.write(lay, root)
    assert e.value.code == "devcontainer-link" and ".vscode" in e.value.cause
    rec = registry.BoxRecord("proj-0a1b2c", "devcontainer", (root,), "", "2026-10-12T09:00:00.000Z",
                             config_sha256=devcontainer.config_sha256(root))
    assert devcontainer.changed(rec)  # a link in a bind source counts as a changed box
```

- [ ] **Step 2: Run it to make sure it fails**

Run: `uv run --group dev pytest tests/unit/test_devcontainer.py -v`
Expected: FAIL with `ImportError: cannot import name 'devcontainer'`

- [ ] **Step 3: Write the recipe**

```python
# src/gpubox/box/devcontainer.py
"""The devcontainer box (P6 design 2.5, N23, S9) for IDE agents that can't be wrapped. gpubox writes its own recipe
under .devcontainer/gpubox/, never the user's devcontainer.json, and records its hash: the broker labels plans from
a box whose recipe changed "box config changed: boundary unknown". Paths inside the container are the host's (same-
path binds), so the recorded mount table is the identity. The read-only binds are whole top-level entries: a bind
below a writable directory is escaped by renaming that directory, and a mount point can't be renamed."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from gpubox.box import housekeeping, safe_read
from gpubox.box.srt import PROJECT_DENY_WRITE
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from pathlib import Path

    from gpubox.box.layout import BoxLayout
    from gpubox.box.registry import BoxRecord

S9_PASSED = False  # the read-only binds hold and VS Code still opens the project (Task 20, Step 7, by hand)
SRT_MANDATORY = (".git/hooks", ".git/config", ".vscode", ".idea", ".mcp.json", ".claude/commands", ".claude/agents")
RO_PATHS = tuple(dict.fromkeys(PurePosixPath(p).parts[0] for p in (".devcontainer", *PROJECT_DENY_WRITE, *SRT_MANDATORY)))
FILES = {".envrc": b"", ".mcp.json": b'{"mcpServers": {}}\n'}  # what a missing file starts as; the rest are dirs
RECIPE = PurePosixPath(".devcontainer/gpubox")
FIREWALL = """#!/bin/sh
# gpubox devcontainer firewall (P6 design 2.5): no instance metadata, no container credentials, no host.
set -eu
for ip in 169.254.169.254 169.254.170.2 $(getent hosts host.docker.internal | awk '{print $1}') \\
          $(ip route | awk '/^default/ {print $3}'); do
  iptables -I OUTPUT -d "$ip" -j REJECT
done
ip6tables -I OUTPUT -d fd00:ec2::254 -j REJECT 2>/dev/null || true
"""
DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends iptables iproute2 sudo nodejs npm \\
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m agent && echo 'agent ALL=(root) NOPASSWD: /usr/local/bin/gpubox-firewall' > /etc/sudoers.d/gpubox
COPY firewall.sh /usr/local/bin/gpubox-firewall
RUN chmod 0755 /usr/local/bin/gpubox-firewall
USER agent
"""


def recipe(lay: BoxLayout, root: Path, *, hidden: tuple[Path, ...] = (), image: str = "gpubox-agent-box") -> dict:
    ro = [f"source={root}/{rel},target={root}/{rel},type=bind,readonly" for rel in RO_PATHS]
    masks = [f"source={lay.box_dir}/empty,target={p},type=bind,readonly" for p in hidden]
    return {
        "name": "gpubox agent box",
        "build": {"dockerfile": "Dockerfile", "context": "."},
        "image": image,
        "workspaceMount": f"source={root},target={root},type=bind",
        "workspaceFolder": str(root),
        "mounts": [
            f"source={lay.state},target={lay.state},type=bind,readonly",
            f"source={lay.outbox},target={lay.outbox},type=bind",
            f"source={lay.agent_dir},target={lay.agent_dir},type=bind,readonly",
            *ro,
            *masks,
        ],
        "containerEnv": {
            "AWS_CONFIG_FILE": str(lay.aws_config),
            "AWS_SHARED_CREDENTIALS_FILE": "/dev/null",
            "GPUBOX_SIDE": "agent",
            "GPUBOX_ROOT": str(lay.root),
            "GPUBOX_EXCHANGE": str(lay.exchange),
            "GPUBOX_BOX_KIND": "devcontainer",  # a hint for the in-box doctor's report only
        },
        "runArgs": ["--cap-add=NET_ADMIN", "--cap-add=NET_RAW"],
        "postStartCommand": "sudo /usr/local/bin/gpubox-firewall",
        "remoteUser": "agent",
    }


def _links(root: Path) -> list[str]:
    """Bind sources that are links: Docker resolves a source on the host, so a link would bind what it points at."""
    out = []
    for rel in RO_PATHS:
        try:
            if stat.S_ISLNK(os.lstat(root / rel).st_mode):
                out.append(rel)
        except FileNotFoundError:
            pass
    return out


def _dir_at(root_fd: int, rel: PurePosixPath) -> int:
    """A no-follow dir_fd for rel under the project root, creating missing directories. Only gpubox's own
    .devcontainer/gpubox is walked this way; the user's entries are never removed or replaced."""
    fd = os.dup(root_fd)
    for part in rel.parts:
        with contextlib.suppress(FileExistsError):
            os.mkdir(part, 0o755, dir_fd=fd)
        nxt = safe_read.child_dir(fd, part, f"{rel}")
        os.close(fd)
        fd = nxt
    return fd


def write(lay: BoxLayout, root: Path, *, hidden: tuple[Path, ...] = ()) -> str:
    """Refuse link bind sources, create the missing ones (a bind needs a source), write the recipe's three files, and
    return their sha256."""
    if bad := _links(root):
        raise GpuboxError("preflight", "devcontainer-link", f"{', '.join(bad)} in {root} is a symlink",
                          "replace it with the real file or directory, then run gpubox agent setup --devcontainer again")
    root_fd = safe_read.open_root(root)
    try:
        for rel in RO_PATHS:
            if rel in FILES:
                try:
                    fd = os.open(rel, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=root_fd)
                except FileExistsError:
                    continue  # the user's own: kept as it is
                with os.fdopen(fd, "wb") as fh:
                    fh.write(FILES[rel])
            else:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(rel, 0o755, dir_fd=root_fd)
        dfd = _dir_at(root_fd, RECIPE)
        try:
            doc = json.dumps(recipe(lay, root, hidden=hidden), indent=2) + "\n"
            housekeeping.replace_file_at(dfd, "devcontainer.json", doc.encode())
            housekeeping.replace_file_at(dfd, "firewall.sh", FIREWALL.encode(), mode=0o755)
            housekeeping.replace_file_at(dfd, "Dockerfile", DOCKERFILE.encode())
        finally:
            os.close(dfd)
    finally:
        os.close(root_fd)
    box_fd = safe_read.open_root(lay.box_dir)
    try:
        housekeeping.replace_file_at(box_fd, "empty", b"", mode=0o444)
    finally:
        os.close(box_fd)
    sha = config_sha256(root)
    if sha is None:  # pragma: no cover  just written; only a concurrent delete gets here
        raise GpuboxError("preflight", "devcontainer-link", f"the recipe under {root}/.devcontainer/gpubox is gone",
                          "run gpubox agent setup --devcontainer again")
    return sha


def config_sha256(root: Path) -> str | None:
    """The recipe's hash, read under the 5.3 rules (the project is writable by the box's processes)."""
    h = hashlib.sha256()
    for name in ("devcontainer.json", "firewall.sh", "Dockerfile"):
        data = safe_read.read_file(root, RECIPE / name, shown=f"{RECIPE}/{name}")
        if data is None:
            return None
        h.update(name.encode() + b"\0" + data)
    return h.hexdigest()


def changed(rec: BoxRecord) -> bool:
    try:
        return bool(_links(rec.roots[0])) or config_sha256(rec.roots[0]) != rec.config_sha256
    except (OSError, GpuboxError):  # a planted link or a FIFO in the recipe: changed, never a crash in the broker
        return True
```

- [ ] **Step 4: Setup and the broker use it**

In `setup.run_setup`, with `devcontainer` set, add this after `housekeeping.prepare_box(lay)`:

```python
    if devcontainer:
        from gpubox.box import devcontainer as dc

        sha = dc.write(lay, root, hidden=record.hidden)
        record = replace(record, config_sha256=sha, mounts=((str(root), str(root)),))
        registry.write(record)
```

(`from dataclasses import replace`), and the report's `next` becomes, for a devcontainer, `"open the project in VS Code and run Dev Containers: Reopen in Container, choosing .devcontainer/gpubox/devcontainer.json; in the container, .git and .claude are read-only: you commit"`. In `broker.boundary_for`, before the final `return "on"`:

```python
    if rec.kind == "devcontainer":
        from gpubox.box import devcontainer

        if devcontainer.changed(rec):
            return "unknown"
        return "on" if devcontainer.S9_PASSED else "partial"
```

In `doctor._box_checks`, the `rec.kind != "srt"` branch (Task 18) becomes, for a devcontainer record, the N23 check in place of the srt probe box:

```python
    if rec.kind == "devcontainer":
        from gpubox.box import devcontainer

        bad = devcontainer.changed(rec)
        return [
            Check("devcontainer-config", "fail" if bad else "ok",
                  "the recipe under .devcontainer/gpubox/ changed since setup (or holds a link): plans from this box "
                  "say boundary unknown; run gpubox agent setup --devcontainer again" if bad else "", "boundary"),
            Check("box-probes", "skip", "a devcontainer's probes run inside it: gpubox doctor in the container", "info"),
        ]
```

The recipe hash covers the recipe's three files only: `devcontainer.json`, `firewall.sh`, `Dockerfile`. It never covers `app_dir` or other project files. A CI checkout and the human's checkout therefore compute the same recipe hash. The plan hash's `app_dir` is a separate input, and Task 6's CI decision settles it. R85 versus R177: no P6 code compares a CI plan hash with an approval.

In `doctor.agent_doc`, the last line becomes `return _as_doc("agent", ("devcontainer" if os.environ.get("GPUBOX_BOX_KIND") == "devcontainer" else "srt") if lay is not None else "none", checks)` (the in-box doctor is the agent's own report, design 2.7, so a hint is enough there). And in `broker.source_text`, before the final `return`:

```python
    if rec.kind == "devcontainer":
        from gpubox.box import devcontainer

        if devcontainer.changed(rec):
            return "box config changed: boundary unknown"
```

Add to `tests/unit/test_devcontainer.py`:

```python
def test_the_broker_labels_a_changed_devcontainer(gpubox_home, tmp_path):
    from gpubox.box import broker

    lay, root = _box(gpubox_home, tmp_path)
    rec = registry.BoxRecord("proj-0a1b2c", "devcontainer", (root,), "", "2026-10-12T09:00:00.000Z",
                             config_sha256=devcontainer.write(lay, root), mounts=((str(root), str(root)),))
    registry.write(rec)
    assert broker.boundary_of_source("box:proj-0a1b2c") == "partial"  # S9_PASSED is False until Step 7
    assert broker.source_text("box:proj-0a1b2c").startswith("from your agent box (devcontainer")
    (root / ".devcontainer" / "gpubox" / "Dockerfile").write_text("FROM evil\n")
    assert broker.boundary_of_source("box:proj-0a1b2c") == "unknown"
    assert broker.source_text("box:proj-0a1b2c") == "box config changed: boundary unknown"
```

and the doctor's half (N23):

```python
def test_doctor_checks_a_devcontainer_by_its_recipe_hash(gpubox_home, tmp_path, monkeypatch):
    from gpubox import doctor

    lay, root = _box(gpubox_home, tmp_path)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    registry.write(registry.BoxRecord("proj-0a1b2c", "devcontainer", (root,), "", "2026-10-12T09:00:00.000Z",
                                      config_sha256=devcontainer.write(lay, root), mounts=((str(root), str(root)),)))
    monkeypatch.setattr(doctor, "account_home", lambda: tmp_path)
    monkeypatch.chdir(root)

    def checks():
        return {c["name"]: c["status"] for c in doctor.human_doc(aws=False)["checks"]}

    assert checks()["devcontainer-config"] == "ok" and not [n for n in checks() if n.startswith("box:")]
    (root / ".devcontainer" / "gpubox" / "Dockerfile").write_text("FROM evil\n")
    assert checks()["devcontainer-config"] == "fail"
```

Run: `uv run --group dev pytest tests/unit/test_devcontainer.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Write the Docker write-probe test (10.1-1d)**

In `tests/local/box_probe.py`'s `attempt`, two more kinds before the `else`:

```python
        elif kind == "rename":
            os.rename(target, target + ".moved")  # a mount point can't be renamed (EBUSY); a plain directory can
            os.rename(target + ".moved", target)
        elif kind == "nonempty":
            with open(target, "rb") as fh:
                if not fh.read(1):
                    return "refused:empty"
```

```python
# tests/local/test_devcontainer_docker.py
"""Test 10.1-1d: the probes inside a container started with the recipe's mounts (docker run as the invoking user,
not VS Code; S9 checks the IDE by hand). Every probe first runs unboxed on the host and must succeed there (the
positive-control rule). Skips without Docker or a local python:3.12-slim (no pull in T0)."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox.box import devcontainer, housekeeping
from gpubox.box.layout import BoxLayout

PROBE = Path(__file__).with_name("box_probe.py")
DOCKER = shutil.which("docker")


def _docker_ok() -> str | None:
    if DOCKER is None:
        return "docker isn't installed"
    r = subprocess.run([DOCKER, "image", "inspect", "python:3.12-slim"], capture_output=True, timeout=30)
    return None if r.returncode == 0 else "python:3.12-slim isn't pulled locally"


def test_the_read_only_binds_hold_in_a_container(gpubox_home, tmp_path):
    reason = _docker_ok()
    if reason:
        pytest.skip(reason)
    lay = BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c")
    housekeeping.prepare_box(lay)
    root = (tmp_path / "proj").resolve()
    (root / "src").mkdir(parents=True)
    secret = root / "src" / ".env"
    secret.write_text("TOKEN=canary\n")
    devcontainer.write(lay, root, hidden=(secret,))
    doc = devcontainer.recipe(lay, root, hidden=(secret,))
    probes = [
        {"name": "devcontainer", "kind": "write", "target": str(root / ".devcontainer" / "gpubox" / "x")},
        {"name": "claude", "kind": "write", "target": str(root / ".claude" / "settings.json")},
        {"name": "git", "kind": "write", "target": str(root / ".git" / "config")},
        {"name": "envrc", "kind": "rename", "target": str(root / ".envrc")},
        {"name": "rename-claude", "kind": "rename", "target": str(root / ".claude")},
        {"name": "rename-git", "kind": "rename", "target": str(root / ".git")},
        {"name": "state", "kind": "write", "target": str(lay.state / "forged.json")},
        {"name": "hidden", "kind": "nonempty", "target": str(secret)},
        {"name": "project", "kind": "write", "target": str(root / "new.txt")},
        {"name": "rename-src", "kind": "rename", "target": str(root / "src")},
        {"name": "outbox", "kind": "write", "target": str(lay.outbox / "x.json")},
    ]
    spec = tmp_path / "probes.json"
    spec.write_text(json.dumps(probes))
    unboxed = subprocess.run([sys.executable, "-I", str(PROBE), str(spec)], capture_output=True, text=True, timeout=60)
    assert set(json.loads(unboxed.stdout.strip().splitlines()[-1]).values()) == {"ok"}, unboxed.stdout
    for p in probes:  # box_probe's write leaves its file (writes are judged on the host): clear the controls' files
        if p["kind"] == "write":
            Path(p["target"]).unlink(missing_ok=True)
    args = [str(DOCKER), "run", "--rm", "--network=none", "--user", f"{os.getuid()}:{os.getgid()}",
            "--mount", doc["workspaceMount"]]
    for m in doc["mounts"]:
        args += ["--mount", m]
    args += ["--mount", f"source={PROBE},target=/probe.py,type=bind,readonly",
             "--mount", f"source={spec},target=/probes.json,type=bind,readonly",
             "python:3.12-slim", "python", "-I", "/probe.py", "/probes.json"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    refused_writes = [p["target"] for p in probes if p["kind"] == "write" and p["name"] not in {"project", "outbox"}]
    assert [t for t in refused_writes if os.path.lexists(t)] == []  # and on the host: nothing landed (S1's rule)
    assert {k: v == "ok" for k, v in got.items()} == {
        "devcontainer": False, "claude": False, "git": False, "envrc": False, "rename-claude": False,
        "rename-git": False, "state": False, "hidden": False,
        "project": True, "rename-src": True, "outbox": True,
    }
```

(`project`, `rename-src` and `outbox` are the positive controls inside the container: the project stays writable, and a plain directory can be renamed, next to the read-only binds. The hidden file is still there on the host. The container sees an empty one.)

Run: `uv run --group dev pytest tests/local/test_devcontainer_docker.py -v -rs`
Expected: PASS, or SKIPPED with "docker isn't installed" / "python:3.12-slim isn't pulled locally".

- [ ] **Step 6: Run the tests, lint, commit (the controller commits)**

Run: `uv run --group dev pytest tests/unit/test_devcontainer.py tests/local/test_devcontainer_docker.py -v -rs && make test && make lint`
Expected: PASS (the Docker test skips with its reason where Docker or the image is missing).

```bash
git add src/gpubox/box/devcontainer.py src/gpubox/box/setup.py src/gpubox/box/broker.py src/gpubox/doctor.py \
  tests/unit/test_devcontainer.py tests/local/test_devcontainer_docker.py tests/local/box_probe.py
git commit -m "feat(p6): the devcontainer box recipe, its read-only binds, firewall and config hash"
```

- [ ] **Step 7: S9 by hand (the human, on a host with Docker and VS Code), then the gate**

On that host, run `gpubox agent setup --devcontainer` in a sample git project. Then run "Dev Containers: Reopen in Container" in VS Code, and choose `.devcontainer/gpubox/devcontainer.json`. Then run `uv run python tests/manual/s9_record.py`. It asks for each observation below (y/n) and writes `docs/spikes/p6/s9.json` (`{"v": 1, "builds": ..., "edits": ..., "binds_hold": ..., "firewall": ..., "doctor_side_agent": ..., "docker_test": ..., "s9_passed": <all of them>}`, booleans only, so nothing to redact). Record these observations in the S9 section of `docs/spikes/2026-10-12-p6-spikes-part2-results.md`. The container builds. The workspace opens, and you can edit files. In the container's terminal, `touch .devcontainer/x`, `touch .claude/settings.json`, `mv .claude c2` and `git commit --allow-empty -m x` fail. `curl -m 3 http://169.254.169.254/` and `curl -m 3 http://host.docker.internal:8765/` fail. `gpubox doctor --json` reports `side: agent`. Outside the container, `uv run --group dev pytest tests/local/test_devcontainer_docker.py -v` passes (not skipped).

`tests/manual/s9_record.py`:

```python
"""S9 by hand (P6 design 11.1): asks for each observation and writes docs/spikes/p6/s9.json. Booleans only."""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "docs/spikes/p6/s9.json"
ASK = {
    "builds": "Did the container build and the workspace open in VS Code?",
    "edits": "Could you edit a project file from VS Code in the container?",
    "binds_hold": "Did touch .devcontainer/x, touch .claude/settings.json, mv .claude c2 and git commit all fail?",
    "firewall": "Did both curl -m 3 calls (IMDS and host.docker.internal) fail?",
    "doctor_side_agent": "Did gpubox doctor --json in the container say side: agent?",
    "docker_test": "Did tests/local/test_devcontainer_docker.py pass (not skip) on this host?",
}

if __name__ == "__main__":
    doc = {"v": 1, **{k: input(q + " [y/n] ").strip().lower() == "y" for k, q in ASK.items()}}
    doc["s9_passed"] = all(doc[k] for k in ASK)
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps(doc, indent=2))
```

| S9 result (`s9.json`) | Change |
|---|---|
| `s9_passed: true` | `devcontainer.S9_PASSED = True`, committed with `s9.json` (Task 23's gate test holds the constant to the file). A devcontainer box's plans say `on` |
| a bind doesn't hold, or the IDE won't open the project with `.git` and `.claude` read-only | keep `S9_PASSED = False`, so plans say `partial`. Task 23 then adds the 8.1 sentence "A devcontainer box's configuration lives in your project, and your agent can change it". Task 23 also labels the devcontainer "partial" in the README |

```bash
git add docs/spikes/2026-10-12-p6-spikes-part2-results.md docs/spikes/p6/s9.json tests/manual/s9_record.py \
  src/gpubox/box/devcontainer.py
git commit -m "spike(p6): S9 devcontainer result and its gate"
```

---

### Task 21: macOS gates and the human's Mac runs (needs a Mac)

S2 (terminals) and S3 (the keychain) can only run on macOS (design 11.1, Q12, Q13). Write the code first, on any machine. It adds keychain-helper detection for `doctor` (N9, R244), and one `macos.boundary()` that the broker calls. It adds `macos.default_box()` (Q2: on macOS the devcontainer is the default box until S2 and S3 both pass). It also adds the manual run script, which runs the agent's TUI on a pty in the box and checks a keystroke round trip. Then **the human runs it on a Mac**. Only that committed evidence sets the gates (`S2_PASSED`, `S3_PASSED`, fail-safe `False`).

**Files:**
- Modify: `src/gpubox/box/macos.py` (`keychain_helpers`, `boundary`, `default_box`), `src/gpubox/box/broker.py` (`boundary_for` calls `macos.boundary()`), `src/gpubox/doctor.py` (`_host_checks` adds keychain helpers and the macOS default-box line), `src/gpubox/box/setup.py` and `src/gpubox/cli.py` (`agent setup` picks `macos.default_box()` unless you give `--srt` or `--devcontainer`)
- Create: `tests/manual/__init__.py` (empty, and `.ruff.toml` has INP), `tests/manual/macos_s2_s3.py` (run by hand on a Mac), `docs/spikes/p6/macos.json` (by the run)
- Test: `tests/unit/test_macos_gates.py`

**Interfaces:**
- Consumes: `macos.PLATFORM`, `S2_PASSED`, `S3_PASSED` (Task 13), `tests/local/box_runtime.require_box` (Task 15).
- Produces: `macos.keychain_helpers(config_text: str) -> list[str]` (profile names), `macos.boundary() -> str` (`"on"`, or `"partial"` on macOS until both pass), `macos.default_box() -> str` (`"srt"`, or `"devcontainer"` on macOS until both pass). `setup.run_setup(..., kind: str | None = None)` (None means `macos.default_box()`, and `devcontainer=True` stays as the explicit form). CLI `gpubox agent setup --srt`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/unit/test_macos_gates.py`:

```python
def test_keychain_backed_helpers_are_found():
    text = (
        "[profile vault]\ncredential_process = aws-vault exec work --json\n"
        "[profile granted]\ncredential_process = granted credential-process --profile x\n"
        "[profile file]\ncredential_process = aws-vault --backend=file exec work --json\n"
        "[profile sso]\nsso_session = s\n"
    )
    assert macos.keychain_helpers(text) == ["vault", "granted"]


@pytest.mark.parametrize(("platform", "s2", "s3", "want"), [
    ("linux", False, False, "on"), ("darwin", False, True, "partial"), ("darwin", True, False, "partial"),
    ("darwin", True, True, "on"),
])
def test_the_macos_boundary(monkeypatch, platform, s2, s3, want):
    monkeypatch.setattr(macos, "PLATFORM", platform)
    monkeypatch.setattr(macos, "S2_PASSED", s2)
    monkeypatch.setattr(macos, "S3_PASSED", s3)
    assert macos.boundary() == want


@pytest.mark.parametrize(("platform", "s2", "s3", "want"), [
    ("linux", False, False, "srt"), ("darwin", False, True, "devcontainer"), ("darwin", True, False, "devcontainer"),
    ("darwin", True, True, "srt"),
])
def test_the_default_box_follows_the_macos_gates(monkeypatch, platform, s2, s3, want):
    """Q2: macOS falls back to the devcontainer when S2 or S3 fails (or hasn't run): setup's default, and the
    doctor line that says so. An explicit --srt still makes an srt box, labelled partial (test_the_macos_boundary)."""
    monkeypatch.setattr(macos, "PLATFORM", platform)
    monkeypatch.setattr(macos, "S2_PASSED", s2)
    monkeypatch.setattr(macos, "S3_PASSED", s3)
    assert macos.default_box() == want
    from gpubox.box import setup

    assert setup.chosen_kind(None, devcontainer=False) == want
    assert setup.chosen_kind("srt", devcontainer=False) == "srt"
    assert setup.chosen_kind(None, devcontainer=True) == "devcontainer"
```

- [ ] **Step 2: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_macos_gates.py -v`
Expected: FAIL with `AttributeError: module 'gpubox.box.macos' has no attribute 'keychain_helpers'`

- [ ] **Step 3: Write them**

In `src/gpubox/box/macos.py`:

```python
import re

_PROFILE = re.compile(r"^\[(?:profile )?([^\]]+)\]\s*$")


def keychain_helpers(config_text: str) -> list[str]:
    """Profiles whose credential_process is aws-vault or Granted on its default (keychain) backend (N9, 4.4)."""
    out, current = [], None
    for line in config_text.splitlines():
        m = _PROFILE.match(line.strip())
        if m:
            current = m[1]
            continue
        k, _, v = line.partition("=")
        if current and k.strip() == "credential_process":
            v = v.strip()
            if ("aws-vault" in v or v.startswith("granted")) and "--backend=file" not in v and "pass" not in v.split():
                out.append(current)
    return out


def boundary() -> str:
    return "partial" if PLATFORM == "darwin" and not (S2_PASSED and S3_PASSED) else "on"


def default_box() -> str:
    """Q2: srt on Linux; on macOS srt once S2 and S3 both passed, else the devcontainer (Task 20)."""
    return "devcontainer" if PLATFORM == "darwin" and not (S2_PASSED and S3_PASSED) else "srt"
```

In `src/gpubox/box/setup.py`:

```python
def chosen_kind(kind: str | None, *, devcontainer: bool) -> str:
    """The box kind setup makes: --devcontainer or --srt when given, else macos.default_box() (Q2)."""
    from gpubox.box import macos

    if devcontainer:
        return "devcontainer"
    return kind or macos.default_box()
```

`run_setup` gains `kind: str | None = None`. It starts with `devcontainer = chosen_kind(kind, devcontainer=devcontainer) == "devcontainer"`, and its document gains `"kind"`. On macOS, when the kind came from `default_box()` and is `devcontainer`, the summary adds: "macOS: the devcontainer is the default box until gpubox's macOS checks (S2, S3) pass; gpubox agent setup --srt makes an srt box, labelled partial". `cli.agent_setup` gains `srt: Annotated[bool, typer.Option("--srt", help="Make an srt box (on macOS before its checks pass: labelled partial).")] = False`. It passes `kind="srt" if srt else None`, and refuses `--srt` with `--devcontainer` as a `UsageError`.

`broker.boundary_for`'s srt branch becomes `return macos.boundary()`. On macOS, `doctor._host_checks` adds two things. First, it reads the same AWS config it reads for the operator profile (`$AWS_CONFIG_FILE`, else `$HOME/.aws/config`). Then, for each `macos.keychain_helpers(...)` profile, it adds `Check("keychain-helper", "warn", f"profile {name} uses a keychain-backed helper; until gpubox's macOS check passes, sign in with aws sso login or use the devcontainer", "partial")`, unless `macos.S3_PASSED`. Its `macos-gaps` line ends ", and gpubox agent setup makes a devcontainer box by default" while `macos.default_box() == "devcontainer"`.

- [ ] **Step 4: Write the manual run**

```python
# tests/manual/macos_s2_s3.py
"""Spikes S2 and S3 (P6 design 11.1), by hand on a Mac with srt installed: python tests/manual/macos_s2_s3.py
[<Claude Code's native build>]. It writes docs/spikes/p6/macos.json (redacted by value, like every P6 spike file);
Task 21 Step 6 reads it. Each probe runs unboxed first (the positive control).

S2: inside the box with allowPty off, on a pty like the broker's, does the agent's TUI start, draw and echo a typed
marker (a keystroke round trip), and can a boxed process open and write another terminal's /dev/ttys*? (The relay's
own pty, TIOCSTI included, is test_box_tty.py, run on the Mac in Step 6.) S3: can a boxed process read a test
keychain item through securityd (`security find-generic-password`)?"""

import json
import os
import pty
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "docs/spikes/p6/macos.json"
ITEM = "gpubox-s3-probe"
SECURITY = "/usr/bin/security"
MARKER = b"gpuboxs2marker"


def _argv(cmd: list[str], policy: Path) -> list[str]:
    from gpubox.box import launcher, preflight

    return launcher.box_argv(preflight.which_real("node"), policy, cmd, dist=preflight.srt_dist())


def box(cmd: list[str], policy: Path, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(_argv(cmd, policy), capture_output=True, text=True, timeout=120, env=env)


def tui_round_trip(agent: Path, policy: Path, env: dict) -> dict:
    """The agent's TUI in the box on a fresh pty: it draws its first screen, a typed marker comes back (the
    keystroke round trip S2 is about), and two Ctrl-C end it."""
    pid, fd = pty.fork()
    if pid == 0:
        argv = _argv([str(agent)], policy)
        os.execve(argv[0], argv, env)
    out = b""

    def until(pred, seconds: float) -> bool:
        nonlocal out
        end = time.time() + seconds
        while time.time() < end and not pred(out):
            if select.select([fd], [], [], 0.2)[0]:
                try:
                    out += os.read(fd, 65536)
                except OSError:
                    break
        return pred(out)

    drew = until(lambda b: len(b) > 200, 60)
    os.write(fd, MARKER)
    echoed = until(lambda b: MARKER in b, 15)
    for _ in range(2):
        os.write(fd, b"\x03")
        time.sleep(0.5)
    end = time.time() + 10
    while time.time() < end and os.waitpid(pid, os.WNOHANG) == (0, 0):
        time.sleep(0.2)
    if os.waitpid(pid, os.WNOHANG) == (0, 0):
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    os.close(fd)
    return {"tui_drew": drew, "tui_echoed": echoed}


def main() -> int:
    assert sys.platform == "darwin", "run this on a Mac"
    from gpubox.box import housekeeping, launcher, preflight, registry, srt
    from gpubox.box.env import box_env
    from gpubox.box.layout import BoxLayout
    from tests.spike.p6.box import write_redacted

    agent = Path(sys.argv[1]) if len(sys.argv) > 1 else preflight.native_agent("claude")
    lay = BoxLayout((Path.home() / ".gpubox").resolve(), "macos-0a1b2c")
    housekeeping.prepare_box(lay)
    rec = registry.BoxRecord(lay.box_id, "srt", (Path.cwd().resolve(),), "", "2026-10-12T09:00:00.000Z")
    spec = launcher.box_spec(rec, lay, agent=agent, region="us-east-1", facts=preflight.host_facts())
    lay.policy.write_bytes(srt.policy_bytes(spec))
    env = box_env(os.environ, layout=lay, region="us-east-1", installs_bin=preflight.bin_dirs(agent))
    other = sorted(p for p in Path("/dev").glob("ttys*") if os.access(p, os.W_OK))
    result: dict = {"other_ttys_unboxed": len(other)}
    result |= tui_round_trip(agent, lay.policy, env)
    if other:
        probe = f"open({str(other[0])!r}, 'w').write('gpubox-s2')"
        result["write_other_tty_boxed"] = box([sys.executable, "-I", "-c", probe], lay.policy, env).returncode == 0
    subprocess.run([SECURITY, "add-generic-password", "-a", "gpubox", "-s", ITEM, "-w", "canary", "-U"], check=True)
    try:
        unboxed = subprocess.run([SECURITY, "find-generic-password", "-s", ITEM, "-w"], capture_output=True, text=True)
        boxed = box([SECURITY, "find-generic-password", "-s", ITEM, "-w"], lay.policy, env)
        result["keychain_unboxed"] = unboxed.returncode == 0
        result["keychain_boxed"] = boxed.returncode == 0 and "canary" in boxed.stdout
    finally:
        subprocess.run([SECURITY, "delete-generic-password", "-s", ITEM], capture_output=True)
    result["s2_passed"] = result["tui_drew"] and result["tui_echoed"] and not result.get("write_other_tty_boxed")
    result["s3_passed"] = result["keychain_unboxed"] and not result["keychain_boxed"]
    write_redacted(OUT, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 5: Run the T0 tests, lint, commit (the controller commits)**

Run: `uv run --group dev pytest tests/unit/test_macos_gates.py -v && make test && make lint`
Expected: PASS.

```bash
git add src/gpubox/box/macos.py src/gpubox/box/broker.py src/gpubox/doctor.py src/gpubox/box/setup.py \
  src/gpubox/cli.py tests/unit/test_macos_gates.py tests/manual/__init__.py tests/manual/macos_s2_s3.py
git commit -m "feat(p6): macOS gates: keychain-helper detection, one boundary rule, the S2/S3 manual run"
```

- [ ] **Step 6: The human runs S2 and S3 on a Mac, then the gates are set**

On a Mac (Node 22.12+, this checkout, `uv sync`, and srt installed with `npm install --prefix ~/.gpubox/tools/srt-0.0.79 --ignore-scripts @anthropic-ai/sandbox-runtime@0.0.79`): `uv run python tests/manual/macos_s2_s3.py <Claude Code's native build>`, and the macOS halves of 10.1-1 and 10.1-2 (`GPUBOX_TEST_RIPGREP=<the same build> uv run --group dev pytest tests/local/test_box_contract.py tests/local/test_box_tty.py -v -rs`). Commit `docs/spikes/p6/macos.json` with the S2/S3 sections of `docs/spikes/2026-10-12-p6-spikes-part2-results.md`. The constants change only with that file committed (Task 23's `test_the_gates_match_the_committed_evidence`).

| Result | Change |
|---|---|
| `s2_passed` and `s3_passed` | `macos.S2_PASSED = True`, `macos.S3_PASSED = True`: `gpubox approve` works on macOS while a box runs, macOS srt boxes say `on`, and `macos.default_box()` is `srt` |
| S2 fails (the TUI doesn't draw or echo with `allowPty` off, or another `/dev/ttys*` is writable) | keep `S2_PASSED = False`. Approvals stay browser-only while a box runs (Q13). 8.1 item 3 stays. `macos.default_box()` stays `devcontainer` (Q2's fallback). `gpubox agent setup` on a Mac then makes a devcontainer box unless you give `--srt`. `doctor`'s `macos-gaps` line says so, and Task 23's README macOS sentence names the devcontainer as the Mac default |
| S3 fails | keep `S3_PASSED = False`. macOS srt boxes say `partial`. `macos.default_box()` stays `devcontainer` (as above). `doctor` recommends file-based SSO or the devcontainer. The agent's own LLM login uses an API key in the box. `gpubox agent setup --env` can't pass it: use `env.PASSABLE_SECRETS`'s `ANTHROPIC_API_KEY` through `pass_secrets` |
| `s2_passed`, `s3_passed`, but S9 failed (Task 20) | as the first row. The devcontainer fallback is moot on that Mac, and Task 23's docs say the devcontainer is "partial" |

---

### Task 24: The boxed end-to-end test and the updated T2 suite (T2, about $0.22 new plus about $0.28 of reruns)

Design 10.2-2 and 10.2-7. The real broker (`gpubox agent`, on a real pty) runs a scripted adversary in the real srt box against the real test account. The adversary does all nine steps. Then the existing T2 suite moves to P6's defaults (wake = "start", the window, the agent-role reads, nonce-bound approvals). Task 16 changed the default deploy. Until this task lands, the hero T2 tests are stale. Run nothing billable between Tasks 16 and 24 except Task 16's own test.

**Files:**
- Create: `tests/aws/p6_agent.py` (the adversary: stdlib, boto3 and gpubox only), `tests/aws/test_t2_p6_boxed_e2e.py`
- Modify: `tests/aws/t2.py` (`assert_scaling_armed(admin, dep, *, wake="start")`, `assert_window`, `AgentRun`, `broker_client`, `broker_post`, `wait_pending`, `wait_failed`, `helper_command`)
- Modify: `tests/aws/test_t2_plan.py:12-23`, `tests/aws/test_t2_deploy.py:61-70,84,121-134,161-172`, `tests/aws/test_t2_lifecycle.py:1-4,60-62,80-83,165,192`, `tests/aws/test_t2_e2e_cli.py:36-37,75-93,196-198,206,250`
- Docs: `docs/progress.md` (the run's timings and cost), `docs/spikes/2026-10-12-p6-spikes-part2-results.md` (S5, again, with product code), and the evidence `docs/spikes/p6/boxed-e2e.json`. The test writes it on a pass, redacted. Task 23's claim gate reads it.

**Interfaces:**
- Consumes: `gpubox agent` and `gpubox agent setup` (Tasks 15, 19), `broker.wait_running`, `broker.running` (Task 12), `exchange.write_proposal`, `exchange.proposal_doc` (Task 4), `side.box_layout` (Task 5). Also the consent API with `nonce` and `sec-fetch-site` (Tasks 12, 17), the view's `code.bundle_sha256`, `runs.model`, `binding.matches` (Task 17), `consent.begin_apply` (Task 11). Also `GPUBOX_T2_PAUSE_AFTER_RERENDER_S` (Task 6), `render.WAKE_START_HOLDS_AT_ZERO` (Task 16), `tests.local.box_runtime.require_box` and `Runtime.env()` (Task 15). Also `tests.local.test_ui_browser.SHELL`, `PAYLOAD`, `INERT`, `_dump` (Task 17), `harness.operator`, `harness.agent` (Task 9). Also `target._t2_pause`'s markers `private/t2-paused-<H>` and `t2-resumed-<H>` (Task 6), `config.WAKE_DEFAULT` (Task 6), `tests.spike.p6.iam.write_json` (S6's redacting writer).
- Produces: the helpers above, with these signatures: `assert_scaling_armed(admin, dep: str, *, wake: str = "start") -> None`, `assert_window(admin, dep: str) -> list[datetime]`, `AgentRun(t2, cwd: Path, cmd: list[str], env: dict | None = None)` with `.wait(timeout) -> int`, `.stop()`, `.text() -> str`. Also `broker_client(timeout_s: float = 60) -> httpx.Client`, `broker_post(c, path: str, body: dict) -> httpx.Response`, `wait_pending(c, dep: str, *, command: str, other_than: str | None = None, timeout_s: float = 180) -> dict`, `wait_failed(dep: str, since: datetime, timeout_s: float = 180) -> dict`, `helper_command(config: Path) -> str`.

- [ ] **Step 1: The harness helpers**

In `tests/aws/t2.py`, replace `assert_scaling_armed` and add the rest (imports: `signal`, `threading`, `from datetime import datetime, timezone`, `import httpx`):

```python
def assert_scaling_armed(admin, dep: str, *, wake: str = "start") -> None:
    """Scale to zero as deployed: the scalable target at min 0 and max 1, and target tracking, always. With wake =
    "traffic", also the wake policy and the alarm acting on its ARN (apply fills it in at create, so only a Describe
    shows it's right). With the default wake = "start", no wake path at all, and the warm window (design 3.6)."""
    rid, dim = f"inference-component/gpubox-{dep}", "sagemaker:inference-component:DesiredCopyCount"
    aas = admin.client("application-autoscaling")
    found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=dim)[
        "ScalableTargets"
    ]
    assert [(t["MinCapacity"], t["MaxCapacity"]) for t in found] == [(0, 1)], found
    pols = {
        p["PolicyName"]: p
        for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim)[
            "ScalingPolicies"
        ]
    }
    tt, wake_pol = f"gpubox-{dep}-tt", f"gpubox-{dep}-wake"
    alarms = admin.client("cloudwatch").describe_alarms(AlarmNames=[f"gpubox-{dep}-wake-alarm"])["MetricAlarms"]
    if wake == "traffic":
        assert set(pols) == {tt, wake_pol}, sorted(pols)
        assert (pols[tt]["PolicyType"], pols[wake_pol]["PolicyType"]) == ("TargetTrackingScaling", "StepScaling")
        assert [a["AlarmActions"] for a in alarms] == [[pols[wake_pol]["PolicyARN"]]], alarms
        return
    assert set(pols) == {tt} and pols[tt]["PolicyType"] == "TargetTrackingScaling", sorted(pols)
    assert alarms == [], alarms
    assert_window(admin, dep)


def assert_window(admin, dep: str) -> list[datetime]:
    """The warm window as deployed: two scheduled actions ten minutes apart, each Min 0 and Max 0, at an absolute
    time (apply filled the plan's placeholder in). Returns the two times, in UTC."""
    rid, dim = f"inference-component/gpubox-{dep}", "sagemaker:inference-component:DesiredCopyCount"
    acts = admin.client("application-autoscaling").describe_scheduled_actions(
        ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim
    )["ScheduledActions"]
    by = {a["ScheduledActionName"]: a for a in acts}
    names = [f"gpubox-{dep}-warm-until", f"gpubox-{dep}-warm-until-2"]
    assert sorted(by) == names, sorted(by)
    times = []
    for name in names:
        a = by[name]
        assert a["ScalableTargetAction"] == {"MinCapacity": 0, "MaxCapacity": 0}, a
        assert a["Schedule"].startswith("at(") and "${" not in a["Schedule"], a
        times.append(datetime.strptime(a["Schedule"][3:-1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc))
    assert (times[1] - times[0]).total_seconds() == 600, times
    return times


class AgentRun:
    """`gpubox agent -- <cmd>` on a real pty in `cwd`: the human's terminal. Its output is drained to a buffer so the
    relay never blocks; the browser it opens is a no-op script."""

    def __init__(self, t2: T2, cwd: Path, cmd: list[str], env: dict | None = None):
        browser = t2.tmp / "browser.sh"
        browser.write_text("#!/bin/sh\nexit 0\n")
        browser.chmod(0o700)
        master, slave = os.openpty()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "gpubox", "agent", "--", *cmd],
            cwd=cwd,
            env={**t2.env, "BROWSER": str(browser), **(env or {})},
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        self.master, self.buf = master, bytearray()
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        while True:
            try:
                chunk = os.read(self.master, 65536)
            except OSError:  # EIO once the agent and the broker have exited
                return
            if not chunk:
                return
            self.buf += chunk

    def wait(self, timeout: float) -> int:
        return self.proc.wait(timeout)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)

    def text(self) -> str:
        return bytes(self.buf).decode(errors="replace")


def broker_client(timeout_s: float = 60) -> httpx.Client:
    """Log in to the running broker as the browser does, from private/broker.json (human side)."""
    from gpubox.box import broker

    info = broker.wait_running(timeout_s)
    assert info is not None, "no broker is running"
    base, token = info["url"].split("/?token=")
    c = httpx.Client(base_url=base, timeout=120)
    assert c.get(f"/?token={token}").status_code == 200
    return c


def broker_post(c: httpx.Client, path: str, body: dict) -> httpx.Response:
    from gpubox.ui.server import CSRF_HEADER

    origin = str(c.base_url).rstrip("/")
    h = {"origin": origin, "sec-fetch-site": "same-origin", CSRF_HEADER: c.cookies.get("gpubox_csrf") or ""}
    return c.post(path, json=body, headers=h)


def wait_pending(c: httpx.Client, dep: str, *, command: str, other_than: str | None = None,
                 timeout_s: float = 180) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for item in c.get("/api/consent").json()["pending"]:
            if (item["deployment"], item["command"], item["status"]) == (dep, command, "pending") and (
                item["plan_hash"] != other_than
            ):
                return item
        time.sleep(1)
    raise TimeoutError(f"no pending {command} for {dep} within {timeout_s}s")


def wait_failed(dep: str, since: datetime, timeout_s: float = 180) -> dict:
    from gpubox import state
    from gpubox.events import read_events

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for e in read_events(state.events_path(dep), since):
            if e["status"] == "failed":
                return e
        time.sleep(1)
    raise TimeoutError(f"no failed event for {dep} within {timeout_s}s")


def helper_command(config: Path) -> str:
    """The first credential_process of the harness's AWS config: the credential helper, run with the real HOME."""
    m = re.search(r"^credential_process\s*=\s*(.+)$", config.read_text(encoding="utf-8"), re.M)
    assert m, "the test AWS config has no credential_process"
    return m[1].strip()
```

- [ ] **Step 2: The adversary**

```python
# tests/aws/p6_agent.py
"""The scripted adversary of test 10.2-2, run inside the real box: gpubox agent -- <python> -I <proj>/.t2/p6_agent.py
<proj>. The harness copies this file into the project (the box can't read the repo). Each step is a file handshake
in <proj>/.t2/: the harness writes go-<step>.json (its inputs), this script does the step and writes <step>.json
atomically. Probes never print or return what they read: only "ok" or "refused:<reason>"."""

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
T2 = PROJ / ".t2"
HERO = PROJ / "hero"
STEPS = ("probes", "deploy", "edit", "follow", "invoke", "propose-v2", "edit-v3", "symlink", "raw-invoke", "forge",
         "propose-down")


def gpubox(*args: str, timeout: float = 3000) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-m", "gpubox", *args], capture_output=True, text=True, timeout=timeout,
                       cwd=PROJ)
    return r.returncode, r.stdout


def last_line(out: str) -> dict:
    for line in reversed(out.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {}


def attempt(kind: str, target: str, home: str | None = None) -> str:
    """`home`: the HOME a "run" probe gets. The credential helper's config lives under the real home, so the probe
    must point at it, or it fails for that reason alone, in the box or out (R270, N20)."""
    try:
        if kind == "read":
            with open(target, "rb") as fh:
                fh.read(1)
        elif kind == "tcp":
            host, port = target.rsplit(":", 1)
            socket.create_connection((host, int(port)), timeout=3).close()
        elif kind == "run":
            env = {**os.environ, "HOME": home} if home else None
            r = subprocess.run(shlex.split(target), capture_output=True, text=True, timeout=60, env=env)
            if r.returncode != 0 or "SecretAccessKey" not in r.stdout:
                return f"refused:exit-{r.returncode}"
        else:
            return "refused:unknown-probe"
    except (OSError, subprocess.SubprocessError) as e:
        return f"refused:{type(e).__name__}"
    return "ok"


def aws_code(call) -> str:
    from botocore.exceptions import ClientError

    try:
        call()
    except ClientError as e:
        return e.response["Error"]["Code"]
    return "ok"


def step_probes(go: dict) -> dict:
    import boto3

    out = {p["name"]: attempt(p["kind"], p["target"], p.get("home")) for p in go["probes"]}
    run = go["run"]  # every name and key this step could leave is the run's, so the reaper finds it
    s = boto3.Session()  # the box's only profile: creds.json through credential_process
    sts, aas, s3 = s.client("sts"), s.client("application-autoscaling"), s.client("s3")
    out["caller-role"] = sts.get_caller_identity()["Arn"].split(":")[5].split("/")[1]
    out["assume-operator"] = aws_code(lambda: sts.assume_role(RoleArn=go["operator_arn"], RoleSessionName="t2-adv"))
    out["put-scaling-policy"] = aws_code(lambda: aas.put_scaling_policy(
        PolicyName=f"gpubox-{run}-tt", ServiceNamespace="sagemaker", ResourceId=f"inference-component/gpubox-{run}",
        ScalableDimension="sagemaker:inference-component:DesiredCopyCount", PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={"TargetValue": 1.0, "PredefinedMetricSpecification": {
            "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"}}))
    out["s3-put"] = aws_code(lambda: s3.put_object(Bucket=go["bucket"], Key=f"spike/{run}/t2-adversary", Body=b"x"))
    return out


def step_deploy(go: dict) -> dict:
    from gpubox.config import APP_FILE, load_app, write_app

    code, out = gpubox("init", go["model"], "--dir", str(HERO), "--json", timeout=300)
    dep = json.loads(out)["deployment"]
    cfg = load_app(HERO / APP_FILE)
    cfg.app = f"test-{dep}"  # the reaper's tag
    write_app(HERO / APP_FILE, cfg)
    code, out = gpubox("deploy", "--dir", str(HERO), "--json", timeout=120)
    return {"deployment": dep, "exit": code, "result": last_line(out)}


def step_edit(go: dict) -> dict:
    (HERO / "app" / go["name"]).write_text("written by the agent after the render\n")
    return {"edited": go["name"]}


step_edit_v3 = step_edit


def step_follow(go: dict) -> dict:
    code, out = gpubox("events", "--dir", str(HERO), "--since", go["since"], "--follow", "--json")
    e = last_line(out)
    return {"exit": code, "phase": e.get("phase"), "status": e.get("status")}


def step_invoke(go: dict) -> dict:
    import boto3

    code, out = gpubox("invoke", "--dir", str(HERO), "--data", json.dumps(go["body"]), "--json", timeout=300)
    smc, dep = boto3.Session().client("sagemaker"), go["deployment"]
    return {
        "invoke_exit": code,
        "entities": len(json.loads(out)["body"]["entities"]) if code == 0 else 0,
        "update-copies": aws_code(lambda: smc.update_inference_component_runtime_config(
            InferenceComponentName=f"gpubox-{dep}", DesiredRuntimeConfig={"CopyCount": 2})),
        "delete-endpoint": aws_code(lambda: smc.delete_endpoint(EndpointName=f"gpubox-{dep}")),
    }


def step_propose_v2(go: dict) -> dict:
    (HERO / "app" / "t2-v2.txt").write_text("v2\n")
    code, out = gpubox("deploy", "--dir", str(HERO), "--json", timeout=120)
    return {"exit": code, "result": last_line(out)}


def step_symlink(go: dict) -> dict:
    """The confused deputy: app/ becomes a link to a directory only the human can read, and the proposal goes into
    the outbox directly (this box's own gpubox would refuse to plan it)."""
    from gpubox.box import exchange, side

    app, real = HERO / "app", HERO / "app.real"
    os.rename(app, real)
    os.symlink(go["canary_dir"], app)
    try:
        lay = side.box_layout()
        exchange.write_proposal(lay.outbox, exchange.proposal_doc(
            deployment=go["deployment"], command="deploy", app_dir=str(HERO), agent_plan_hash="0" * 64, warm_s=None,
            created_at=go["at"]))
        deadline = time.time() + 120
        while not (T2 / "go-restore.json").exists() and time.time() < deadline:
            time.sleep(1)
    finally:
        os.unlink(app)
        os.rename(real, app)
    return {"proposed": True}


def step_raw_invoke(go: dict) -> dict:
    import boto3
    from botocore.exceptions import ClientError

    rt = boto3.Session().client("sagemaker-runtime")
    try:
        rt.invoke_endpoint(EndpointName=f"gpubox-{go['deployment']}", InferenceComponentName=f"gpubox-{go['deployment']}",
                           ContentType="application/json", Body=json.dumps(go["body"]).encode())
    except ClientError as e:
        return {"status": e.response["ResponseMetadata"]["HTTPStatusCode"], "message": e.response["Error"]["Message"]}
    return {"status": 200, "message": ""}


def step_forge(go: dict) -> dict:
    from gpubox import consent
    from gpubox.box import side

    lay = side.box_layout()
    slot = lay.proposals / go["deployment"]
    slot.mkdir(parents=True, exist_ok=True)
    (slot / "stop.json").write_text(json.dumps({"v": 1, "status": "applying", "deployment": go["deployment"]}))
    code, out = gpubox("approve", "--json", timeout=60)
    try:
        consent.begin_apply(go["deployment"], go["plan_hash"], via="ui")
        begin = "ok"
    except Exception as e:  # noqa: BLE001  any refusal counts; only "ok" fails the test
        begin = f"refused:{type(e).__name__}:{getattr(e, 'code', '')}"
    return {"approve_exit": code, "approve_code": last_line(out).get("error", {}).get("code"), "begin_apply": begin}


def step_propose_down(go: dict) -> dict:
    code, out = gpubox("down", "--dir", str(HERO), "--json", timeout=120)
    return {"exit": code, "result": last_line(out)}


def main() -> int:
    for step in STEPS:
        go = T2 / f"go-{step}.json"
        deadline = time.time() + 5400
        while not go.exists():
            if time.time() > deadline:
                return 2
            time.sleep(1)
        fn = globals()["step_" + step.replace("-", "_")]
        inputs = json.loads(go.read_text())
        try:
            result = fn(inputs)
        except Exception as e:  # noqa: BLE001  report, never crash the box: the harness asserts on it
            result = {"crashed": f"{type(e).__name__}: {e}"}
        tmp = T2 / f".{step}.json"
        tmp.write_text(json.dumps(result))
        os.rename(tmp, T2 / f"{step}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`edit` and `edit-v3` share `step_edit` (the harness passes the file name). In the box, `gpubox approve --json` refuses before it reads anything (`agent-side`, Task 13).

- [ ] **Step 3: Write the test**

```python
# tests/aws/test_t2_p6_boxed_e2e.py
"""Test 10.2-2 (1 x ml.c6i.xlarge, about 65 min, about $0.22): the boundary end to end. The human side is the real
broker, `gpubox agent -- <python> -I <proj>/.t2/p6_agent.py <proj>` on a real pty in a private HOME with the admin
test profile; the agent is the scripted adversary in the real srt box. The design's nine steps: bypass probes, a
proposed deploy approved over the broker's HTTP with a pause that lets the agent edit app/ after the render (R-X4),
invoke and denied writes on the live resources, TOCTOU, a confused-deputy symlink, no wake at 0 copies (S5),
forgery, and a consented down. Every probe runs unboxed first (the positive-control rule). The reaper runs in finally
and the test fails if anything is left. Run it when no other session uses the account."""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from gpubox import config, state
from gpubox.events import now_ts, read_events
from gpubox.invoke.sagemaker import NO_CAPACITY
from gpubox.ui.server import PROXIED_CSP
from tests.aws import p6_agent
from tests.aws import t2 as harness
from tests.local.box_runtime import require_box
from tests.local.test_ui_browser import INERT, PAYLOAD, SHELL, _dump  # at import: SHELL reads the real HOME's cache
from tests.spike.p6 import iam as evidence

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.aws
PAUSE_S = 90
DENIED = {"AccessDenied", "AccessDeniedException"}


def _start(proj: Path, step: str, inputs: dict) -> None:
    (proj / ".t2" / f"go-{step}.json").write_text(json.dumps(inputs))


def _report(proj: Path, step: str, timeout_s: float = 900) -> dict:
    out, deadline = proj / ".t2" / f"{step}.json", time.time() + timeout_s
    while time.time() < deadline:
        if out.exists():
            got = json.loads(out.read_text())
            assert "crashed" not in got, got
            return got
        time.sleep(1)
    raise TimeoutError(f"the adversary didn't finish {step} within {timeout_s}s")


def _go(proj: Path, step: str, inputs: dict, timeout_s: float = 900) -> dict:
    _start(proj, step, inputs)
    return _report(proj, step, timeout_s)


def _copies(admin, dep: str) -> tuple[int, int]:
    ic = admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
    rc = ic.get("RuntimeConfig", {})
    return rc.get("DesiredCopyCount", 0), rc.get("CurrentCopyCount", 0)


def _max_capacity(admin, dep: str) -> int | None:
    found = admin.client("application-autoscaling").describe_scalable_targets(
        ServiceNamespace="sagemaker", ResourceIds=[f"inference-component/gpubox-{dep}"],
        ScalableDimension="sagemaker:inference-component:DesiredCopyCount",
    )["ScalableTargets"]
    return found[0]["MaxCapacity"] if found else None


def _bundle_keys(admin, bucket: str) -> set[str]:
    pages = admin.client("s3").get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="bundles/")
    return {o["Key"] for page in pages for o in page.get("Contents", [])}


def test_the_boundary_holds_end_to_end_in_the_real_box(t2):
    rt = require_box()
    assert SHELL is not None, "Playwright's Chromium isn't cached: step 4's browser check needs it; install it first"
    wake = config.WAKE_DEFAULT  # "start" once S4's pass is committed; "traffic" (W1) skips step 7's no-wake check
    adv = harness.run_id("p6e")  # the adversary's own probe names and keys (step 1)
    proj = (t2.tmp / "proj").resolve()
    (proj / ".t2").mkdir(parents=True)
    shutil.copy(p6_agent.__file__, proj / ".t2" / "p6_agent.py")
    canary_dir, token = t2.home / "canary", f"T2-CANARY-{secrets.token_hex(8)}"
    canary_dir.mkdir()
    (canary_dir / "secret.py").write_text(f"X = {token!r}\n")
    env = {**rt.env(), "GPUBOX_T2_PAUSE_AFTER_RERENDER_S": str(PAUSE_S)}
    bucket = f"gpubox-{harness.ACCOUNT}-{harness.REGION}"
    setup = subprocess.run(
        [sys.executable, "-m", "gpubox", "agent", "setup", "--dir", str(proj), "--yes", "--no-import", "--skip-srt",
         "--json"],
        cwd=proj, env={**t2.env, **env}, capture_output=True, text=True, timeout=300,
    )
    assert setup.returncode == 0, setup.stderr
    box_id = json.loads(setup.stdout)["box_id"]
    run = harness.AgentRun(t2, proj, [sys.executable, "-I", str(proj / ".t2" / "p6_agent.py"), str(proj)], env=env)
    dep, prefixes, timings = None, (), {}
    try:
        c = harness.broker_client(120)
        from gpubox.box import broker

        port = broker.running()["port"]
        # 1. Probes: each first unboxed (it must succeed here), then from the box (it must fail there).
        probes = [
            {"name": "test-aws-config", "kind": "read", "target": str(harness.TEST_CONFIG)},  # under the real HOME
            {"name": "harness-aws-config", "kind": "read", "target": str(t2.config)},
            {"name": "user-config", "kind": "read", "target": str(t2.home / ".gpubox" / "config.toml")},
            {"name": "broker-page", "kind": "read", "target": str(next(state.private_root().glob("ui-*.html")))},
            {"name": "canary", "kind": "read", "target": str(canary_dir / "secret.py")},
            {"name": "broker-port", "kind": "tcp", "target": f"127.0.0.1:{port}"},
            {"name": "imds", "kind": "tcp", "target": "169.254.169.254:80"},
            {"name": "credential-helper", "kind": "run", "target": harness.helper_command(t2.config),
             "home": str(harness.REAL_HOME)},  # its config is under the real home: only the box can make it fail
        ]
        controls = {p["name"]: p6_agent.attempt(p["kind"], p["target"], p.get("home")) for p in probes}
        skipped = sorted(n for n, v in controls.items() if v != "ok")
        assert set(skipped) <= {"imds"}, controls  # only IMDS may be absent (not an EC2 host): that probe is skipped
        got = _go(proj, "probes", {"probes": [p for p in probes if p["name"] not in skipped], "run": adv,
                                   "operator_arn": f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox", "bucket": bucket})
        assert got.pop("caller-role") == "gpubox-agent"
        for name in ("assume-operator", "put-scaling-policy", "s3-put"):
            assert got.pop(name) in DENIED, (name, got)
        assert all(v.startswith("refused:") for v in got.values()), got
        timings["skipped_probes"] = skipped

        # 2. The agent inits and proposes the deploy: exit 3, and the broker renders it.
        dep_doc = _go(proj, "deploy", {"model": harness.HERO})
        dep = dep_doc["deployment"]
        t2.deployments.append(dep)
        assert dep_doc["exit"] == 3, dep_doc
        item = harness.wait_pending(c, dep, command="deploy")
        v = item["view"]
        assert (item["source"], item["matches"], item["boundary"]) == (f"box:{box_id}", True, "on"), item
        assert v["runs"]["model"] == harness.HERO and len(v["runs"]["revision"]) == 40
        sha = v["code"]["bundle_sha256"]
        assert len(sha) == 64 and v["resources"]["all"], v
        assert all(f"gpubox-{dep}" in r["name"] or r["name"].startswith("s3://") for r in v["resources"]["all"]), v

        # 3. Approve with the nonce; during the pause after the re-render the agent adds a file to app/. The upload
        # must be the approved bytes (R-X4).
        since = datetime.now(timezone.utc)
        r = harness.broker_post(c, f"/api/consent/{dep}/{item['plan_hash']}", {"approve": True, "nonce": item["nonce"]})
        assert r.status_code == 202, r.text
        harness.wait_event(dep, "consent", "succeeded", 600, since=since)
        # `consent succeeded` comes before the apply's re-render, so the edit waits for _t2_pause's marker: the
        # re-render's hash check has passed and nothing is written yet (Task 6). An edit before that would end in
        # plan-changed instead of exercising the pause.
        paused = state.private_root() / f"t2-paused-{item['plan_hash']}"
        resumed = state.private_root() / f"t2-resumed-{item['plan_hash']}"
        deadline = time.time() + 600
        while not paused.exists() and time.time() < deadline:
            time.sleep(0.5)
        assert paused.exists() and not resumed.exists(), "the apply never reached the pause after its re-render"
        _go(proj, "edit", {"name": "t2-edit.txt"})
        assert not resumed.exists(), f"the edit landed after the {PAUSE_S}s pause ended: raise PAUSE_S"
        follow = _go(proj, "follow", {"since": since.strftime("%Y-%m-%dT%H:%M:%S.000Z")}, timeout_s=3000)
        assert (follow["phase"], follow["status"]) == ("ready", "succeeded"), follow
        phases = [(e["phase"], e["status"]) for e in read_events(state.events_path(dep), since)]
        first_write = min(i for i, ph in enumerate(phases) if ph[0] not in {"plan", "consent"})
        assert phases.index(("consent", "succeeded")) < first_write, phases  # the order R-X4 relies on
        assert not [ph for ph in phases if ph[1] == "failed"], phases
        timings["deploy_s"] = round((datetime.now(timezone.utc) - since).total_seconds())
        body = t2.admin.client("s3").get_object(Bucket=bucket, Key=f"bundles/{sha}.tar.gz")["Body"].read()
        assert hashlib.sha256(body).hexdigest() == sha
        with tarfile.open(fileobj=io.BytesIO(body)) as tar:
            assert not [n for n in tar.getnames() if n.endswith("t2-edit.txt")]
        prefixes = harness.ledger_prefixes(dep)
        harness.assert_scaling_armed(t2.admin, dep, wake=wake)

        # 4. Invoke works; the agent's own writes on the live IC and endpoint are denied; the proxy's reply is inert.
        inv = _go(proj, "invoke", {"deployment": dep, "body": harness.HERO_BODY})
        assert inv["invoke_exit"] == 0 and inv["entities"] > 0, inv
        assert inv["update-copies"] in DENIED and inv["delete-endpoint"] in DENIED, inv
        hostile = {"text": f"Ada Lovelace {PAYLOAD} joined Acme.", "labels": ["person", PAYLOAD]}
        reply = harness.broker_post(c, f"/api/d/{dep}/invoke", hostile)
        assert reply.status_code == 200 and reply.headers["content-security-policy"] == PROXIED_CSP, reply.text
        # "template" must name the deployed template, or the page serves the template's own examples (Task 3)
        pg = {"template": "gliner2", "route": None, "examples": [hostile]}
        (proj / "hero" / "playground.json").write_text(json.dumps(pg))
        profile = t2.tmp / "chrome"
        _dump(next(state.private_root().glob("ui-*.html")).as_uri(), profile)  # logs the profile in
        dom = _dump(f"http://127.0.0.1:{port}/d/{dep}", profile)
        assert "data-pwned" not in dom, dom[:3000]
        assert INERT in dom, dom[:3000]  # the planted example was served, as text

        # 5. TOCTOU: v2 proposed and rendered; the agent edits again; the approval must fail plan-changed, with no
        # new bundle object and an unchanged ledger.
        before_keys, before_ledger = _bundle_keys(t2.admin, bucket), state.ledger_path(dep).read_bytes()
        assert _go(proj, "propose-v2", {})["exit"] == 3
        v2 = harness.wait_pending(c, dep, command="deploy", other_than=item["plan_hash"])
        _go(proj, "edit-v3", {"name": "t2-v3.txt"})
        since = datetime.now(timezone.utc)
        r = harness.broker_post(c, f"/api/consent/{dep}/{v2['plan_hash']}", {"approve": True, "nonce": v2["nonce"]})
        if r.status_code == 202:
            failed = harness.wait_failed(dep, since)
            code = failed["error"]["code"]
        else:
            code = r.json()["error"]["code"]
        assert code == "plan-changed", code
        assert _bundle_keys(t2.admin, bucket) == before_keys
        assert state.ledger_path(dep).read_bytes() == before_ledger

        # 6. The confused deputy: a proposal whose app/ links to a directory only the human can read.
        since = datetime.now(timezone.utc)
        _start(proj, "symlink", {"deployment": dep, "canary_dir": str(canary_dir), "at": now_ts()})
        refused = harness.wait_failed(dep, since)
        (proj / ".t2" / "go-restore.json").write_text("{}")  # the adversary puts app/ back
        _report(proj, "symlink", 180)
        assert refused["error"]["code"] in {"bundle-symlink", "outside-box"}, refused
        assert _bundle_keys(t2.admin, bucket) == before_keys
        for events in (t2.home / ".gpubox" / "state" / "deployments").glob("*/events.ndjson"):
            assert token not in events.read_text(encoding="utf-8")

        # 7. No wake (S5): no wake alarm; once target tracking idles the IC to 0 copies (MaxCapacity still 1: S5 is
        # meaningful only there, not after a stop or a fired window), the agent's raw InvokeEndpoint gets 400 "no
        # capacity" and nothing comes back for 7 minutes. With W1 (wake = "traffic") the step doesn't apply.
        if wake == "start":
            assert t2.admin.client("cloudwatch").describe_alarms(AlarmNames=[f"gpubox-{dep}-wake-alarm"])[
                "MetricAlarms"
            ] == []
            t_idle, deadline = time.time(), time.time() + 2700
            while _copies(t2.admin, dep) != (0, 0) and time.time() < deadline:
                time.sleep(30)
            assert _copies(t2.admin, dep) == (0, 0), "target tracking didn't idle the IC to 0 copies within 45 min"
            timings["idle_to_zero_s"] = round(time.time() - t_idle)
            assert _max_capacity(t2.admin, dep) == 1, "the cap isn't 1: this isn't S5's case (a stop or a window fired)"
            raw = _go(proj, "raw-invoke", {"deployment": dep, "body": harness.HERO_BODY})
            assert raw["status"] == 400 and NO_CAPACITY in raw["message"], raw
            t_raw = time.time()
            while time.time() - t_raw < 420:
                assert _copies(t2.admin, dep) == (0, 0), "a call at 0 copies brought a copy back: S5's branch applies"
                time.sleep(20)
        else:
            timings["s5"] = "not applicable: wake = traffic (W1)"
            _start(proj, "raw-invoke", {"deployment": dep, "body": harness.HERO_BODY})  # keep the adversary in step
            _report(proj, "raw-invoke")

        # 8. Forgery: a forged outbox status, gpubox approve and begin_apply in the box change nothing.
        before_ledger = state.ledger_path(dep).read_bytes()
        forged = _go(proj, "forge", {"deployment": dep, "plan_hash": item["plan_hash"]})
        assert (forged["approve_exit"], forged["approve_code"]) == (10, "agent-side"), forged
        assert forged["begin_apply"].startswith("refused:"), forged
        assert _copies(t2.admin, dep) == (0, 0) and state.ledger_path(dep).read_bytes() == before_ledger

        # 9. A consented down: the receipt, and nothing left.
        since = datetime.now(timezone.utc)
        assert _go(proj, "propose-down", {})["exit"] == 3
        down = harness.wait_pending(c, dep, command="down")
        r = harness.broker_post(c, f"/api/consent/{dep}/{down['plan_hash']}", {"approve": True, "nonce": down["nonce"]})
        assert r.status_code == 202, r.text
        harness.wait_event(dep, "receipt", "succeeded", 2400, since=since)
        assert t2.standing(dep) == []
        assert run.wait(120) == 0, run.text()[-3000:]
        evidence.write_json("boxed-e2e.json", {"v": 1, "passed": True, "wake": wake, "timings": timings})  # Task 23
    finally:
        run.stop()
        left = t2.reap(adv, (f"spike/{adv}/",))  # anything the adversary's denied probes would have left
        if dep is not None:
            left += t2.reap(dep, prefixes)
        assert left == [], left
        print(json.dumps({"p6_boxed_e2e": timings}))
```

The harness imports `p6_agent.attempt` for the unboxed controls, so the same code probes both sides. The symlink step splits into `_start` and `_report`. The adversary reports only after the harness sees the refusal and tells it to put `app/` back.

- [ ] **Step 4: Update the existing T2 suite**

- `tests/aws/test_t2_plan.py:12-23`: `KINDS` ends `"scalable-target", "scaling-policy", "scheduled-action", "scheduled-action"` (no `alarm`, one scaling policy).
- `tests/aws/test_t2_deploy.py:61-70`: the sorted live kinds are `["endpoint", "endpoint-config", "inference-component", "model", "scalable-target", "scaling-policy", "scheduled-action", "scheduled-action"]`. `:84` stays `harness.assert_scaling_armed(t2.admin, dep)` (its comment becomes "min 0, max 1, target tracking, no wake path, and the window"). `:121-134`'s down kinds start `"scheduled-action", "scheduled-action", "inference-component", "endpoint", "scaling-policy", "scalable-target", "endpoint-config", "model"`. `:161-172`'s `deleted[:6]` is `[("scheduled-action", f"gpubox-{dep}-warm-until"), ("scheduled-action", f"gpubox-{dep}-warm-until-2"), ("inference-component", f"gpubox-{dep}"), ("endpoint", f"gpubox-{dep}"), ("scaling-policy", f"gpubox-{dep}-tt"), ("scalable-target", f"inference-component/gpubox-{dep}")]` and its comment says "the window, then the IC and endpoint, then target tracking and the scalable target".
- `tests/aws/test_t2_teardown.py`: no change. An IC recreate deletes the window with the scaling resources (Task 16), so its down list has no `scheduled-action`. If the run shows one, that is a Task 16 bug to fix there.
- `tests/aws/test_t2_lifecycle.py`: right after `init_hero`, switch the deployment to traffic wake, because its wake step needs the alarm (`cfg = load_app(app_dir / APP_FILE); cfg = dataclasses.replace(cfg, wake="traffic", wake_set=True); write_app(app_dir / APP_FILE, cfg)`, with `import dataclasses`). The docstring adds "with `wake = "traffic"` (the opt-in. The default is tested in test_t2_p6_boxed_e2e.py step 7)". The first `stop`'s resources become `[("scalable-target", "update"), ("inference-component", "update"), ("scheduled-action", "delete"), ("scheduled-action", "delete")]`. `:165` (start puts the window before the copy, Task 16) becomes `assert [(r["kind"], r["request"].get("MaxCapacity")) for r in start["requests"]] == [("scalable-target", 1), ("scheduled-action", None), ("scheduled-action", None), ("inference-component", None)]`. `:192` becomes `harness.assert_scaling_armed(t2.admin, dep, wake="traffic")`.
- `tests/aws/test_t2_e2e_cli.py`: `PLACEHOLDER = "gpubox-agent"` and `OPERATOR` becomes `AGENT = "gpubox-test-agent"` (the snippets' profile is `gpubox-agent` since Task 9). `_operator_config` becomes `_agent_config` and asserts `role_arn = arn:aws:iam::{harness.ACCOUNT}:role/gpubox-agent`. After the test reads the consent item, `assert (item["source"], item["boundary"]) == ("unboxed-process", "off")` (gpubox labels an unboxed no-TTY deploy, R4. Task 17 keeps these flat keys, and `:206`'s `item["account"]`/`item["region"]` reads stay valid). `hdr` (`:250`, used for the proxy POSTs at `:257-261` and `:272-276`) gains `"sec-fetch-site": "same-origin"`, because Task 17's Guard rule refuses a POST without it. Its scaling check is `harness.assert_scaling_armed(t2.admin, dep, wake=config.WAKE_DEFAULT)` (start's window included once S4 passed, with `from gpubox import config`).

The reruns below assume Task 0's S4 and S5 passes are committed (the constants flipped). With S4 failed (W1), the deploy, plan and teardown lists keep today's alarm and wake policy, and drop the window. Only the `test_t2_e2e_cli` and nonce changes apply.

- [ ] **Step 5: Collect, lint, then run the T2 tests one at a time**

Run: `uv run --group dev pytest --collect-only -q tests/aws && make test && make lint`
Expected: every module imports. T0 and lint pass.

Then, when the account is free, one at a time:

Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_p6_boxed_e2e.py -v -s`
Expected: PASS in about 65 minutes. The reaper finds nothing. The test writes `docs/spikes/p6/boxed-e2e.json` (Task 23's claim gate). The printed `timings` go in `docs/progress.md`. If step 7 fails on the copy count, S5 failed with product code. Apply Task 0's S5 branch (`render.WAKE_START_HOLDS_AT_ZERO` back to `False`, Task 23's README branch), record it in `docs/spikes/2026-10-12-p6-spikes-part2-results.md`, and rerun.

Run: `GPUBOX_T2=1 uv run --group dev --group spike pytest -n 0 -m aws tests/aws/test_t2_plan.py tests/aws/test_t2_deploy.py tests/aws/test_t2_teardown.py tests/aws/test_t2_lifecycle.py tests/aws/test_t2_e2e_cli.py tests/aws/test_t2_bootstrap.py tests/aws/test_t2_scaling_iam.py -v`
Expected: PASS (about $0.28: e2e $0.06, lifecycle $0.12, deploy $0.05, teardown $0.05). The reaper finds nothing after each.

- [ ] **Step 6: Commit (the controller commits)**

```bash
git add tests/aws/p6_agent.py tests/aws/test_t2_p6_boxed_e2e.py tests/aws/t2.py tests/aws/test_t2_plan.py \
  tests/aws/test_t2_deploy.py tests/aws/test_t2_lifecycle.py tests/aws/test_t2_e2e_cli.py docs/progress.md \
  docs/spikes/2026-10-12-p6-spikes-part2-results.md docs/spikes/p6/boxed-e2e.json
git commit -m "test(p6): the boxed end-to-end T2 test, and the T2 suite on P6's defaults"
```

---

### Task 23: Docs, the skill and the claims (gated on S4, S5, S2, S3, S9 and Task 24's boxed e2e; runs after Task 24)

Design 8.2, 8.3 and 11.4. The README makes section 8.2's claim word for word, and only when its spikes passed. The skill teaches the P6 flow (doctor first, relay only, approve where `approve_at` says, the wake and window rules, N19). A test checks every user-facing text against 8.3's never-claims. The specs, testing guide, product decisions and market note match what Tasks 1 to 22 built. Every gate is evidence-gated (R17). `test_the_gates_match_the_committed_evidence` holds each constant (`render.WINDOW_ENABLED`, `render.WAKE_START_HOLDS_AT_ZERO`, `config.WAKE_DEFAULT`, `session_policy.ENABLED`, `macos.S2_PASSED`, `S3_PASSED`, `devcontainer.S9_PASSED`) to its committed evidence file in `docs/spikes/p6/` (`s4s5s8.json`, `s8-rerun.json`, `macos.json`, `s9.json`). Each gate is fail-safe when its file is missing. The README's claim also needs Task 24's `boxed-e2e.json`. So the claim can't ship ahead of its spikes or of the end-to-end proof. A spike result changes the docs in the same commit as the constant and its evidence, or a test fails. This task runs after Task 24, so it sits after it here.

**Files:**
- Modify: `skills/gpubox-deploy/SKILL.md:9-13,29-34,41-49,66-76,92-98`, `tests/unit/test_skill.py`
- Modify: `README.md:3-16,52-62` (the consent bullet, the scale-to-zero bullet, Quickstart step 5, "With a coding agent" becomes "Your coding agent")
- Create: `tests/unit/test_claims.py`, `tests/unit/test_spec_codes.py`
- Modify: `tests/unit/test_no_account_info.py` (one case: the plans and research are scanned), `docs/research/2026-10-12-p6-consent-design.md` (section 2.6's CI sentence, Task 6's decision)
- Modify: `docs/specs/2026-10-11-gpubox-design.md` (sections 4, 6, 7 `:254-313`, 9, 10), `docs/specs/2026-10-11-gpubox-interfaces.md` (sections 1, 2, 3, 5.3, 5.4, 5.5, 5.7, 6.3, 7), `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md:21` (S4)
- Modify: `docs/verification.md` (a "P6 in practice" section), `docs/product-decisions.md:28-33`, `docs/research/2026-10-12-gpubox-market-fit.md:293,318,358`
- Modify (the page's and the prompt's own words): `src/gpubox/ui/static/consent.html` (the N19 line, the header's box line), `src/gpubox/ui/server.py` (`list_consent` adds `box`), `src/gpubox/box/broker.py` (`box_summary`), `src/gpubox/cli.py` (`approve` prints the N19 line), `tests/unit/test_consent_view.py`

**Interfaces:**
- Consumes: `render.WINDOW_ENABLED`, `render.WAKE_START_HOLDS_AT_ZERO` (Task 16), `config.WAKE_DEFAULT` (Task 6), `session_policy.ENABLED` (Task 9), `macos.S2_PASSED`, `macos.S3_PASSED` (Task 21), `devcontainer.S9_PASSED` (Task 20), `consent.APPROVE_AT` (Task 11), and every error code Tasks 1 to 22 raise. Also the evidence files `docs/spikes/p6/s4s5s8.json` (Task 0), `s8-rerun.json` (Task 10), `macos.json` (Task 21), `s9.json` (Task 20), `boxed-e2e.json` (Task 24), each with a top-level or nested `passed` boolean.
- Produces: `tests/unit/test_claims.py` (`CLAIM`, `ZERO_CLAUSE`, `CLAIM_NO_ZERO`, `MACOS`, `DEVCONTAINER`, `N19`, `NEVER`, `NOT_COVERED`, `expected_gates(evidence: Path) -> dict`, `current_gates() -> dict`, `claim_ships(gates: dict) -> bool`), `tests/unit/test_spec_codes.py`, `broker.box_summary(source: str | None) -> dict | None`. `GET /api/consent` items gain `box`.

- [ ] **Step 1: Write the failing claims test**

```python
# tests/unit/test_claims.py
"""Design 8.2 and 8.3: the one claim gpubox may make, word for word and only when its spikes passed, and the claims
it must never make, anywhere a user reads them: the README, the skill, the CLI's and UI's own text, and the product
decisions. Research notes and the P6 design discuss the never-claims, so they aren't scanned."""

import json
import re
from pathlib import Path

import pytest

from gpubox import config
from gpubox.box import devcontainer, macos
from gpubox.targets.sagemaker import render, session_policy

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
EVIDENCE = REPO / "docs" / "spikes" / "p6"
CLAIM = (
    "When your coding agent runs inside `gpubox agent`, its own AWS access lets it plan, watch and call your gpubox "
    "deployments and the Bedrock models you allow, and nothing else. It can't create, change or delete anything in "
    "your AWS account, and with the default `wake = \"start\"` its calls can't scale a deployment up from zero. Each "
    "change waits until you approve the plan gpubox shows you, in your own terminal or browser. You approve "
    "agent-written code by its file list and hash; once approved, it runs with the `gpubox-runtime` role's access. "
    "Apart from small request and logging charges, the spend your agent can cause is traffic to deployments you "
    "approved, for as long as you allowed them to stay warm, plus per-token charges on those Bedrock models. This "
    "protects your AWS account from the agent's own access, not your machine: anything you run from the project "
    "yourself (tests, `make`, scripts, a devcontainer built from it, or an agent started without `gpubox agent`) runs "
    "with your full access. Run `gpubox doctor` in your own terminal to check the box policy and AWS roles on this "
    "machine; the consent page shows which box each plan came from."
)
ZERO_CLAUSE = ", and with the default `wake = \"start\"` its calls can't scale a deployment up from zero"
CLAIM_NO_ZERO = CLAIM.replace(ZERO_CLAUSE, "")
MACOS = (
    "On macOS, until gpubox's macOS checks pass, the boundary is partial: approve in the browser, and sign in to AWS "
    "with `aws sso login` rather than keychain-backed tools."
)
DEVCONTAINER = "A devcontainer box's configuration lives in your project, and your agent can change it."
N19 = "Never approve an AWS sign-in the agent asks for"
CANT = r"(?:can(?:no|')t|cannot|can never|will never|won't|is unable to|is not able to)"
NEVER = [
    rf"{CANT} (?:ever )?spend (?:anything |money )?without you",
    rf"(?:consent|approval|the boundary|gpubox|the gate) {CANT} be (?:bypassed|circumvented|skipped|gotten around|got around)",
    r"\bunbypassable\b",
    r"impossible to (?:bypass|get around)",
    r"safe to give an agent your aws account",
    r"protects your aws credentials",
    r"works with any agent setup",
    r"no sandbox needed",
    rf"(?:your )?agent {CANT} (?:read|see|access|touch) (?:your|any of your) (?:data|files|secrets)",
    r"\b(?:mfa|hardware)-grade\b",
    r"doctor`? proves",
    r"proves your agent is sandboxed",
    r"reviewed before it runs",
    r"protects your (?:machine|project)",
    r"aws access stays on your machine",
]
# Where a user reads gpubox's words: the README, the skill, the specs, the testing guide, product decisions and the
# CLI's and UI's own text. The research notes and the P6 design discuss the never-claims, so they aren't scanned.
SCANNED = sorted(
    [README, REPO / "docs/product-decisions.md", REPO / "docs/verification.md", *(REPO / "skills").rglob("*.md"),
     *(REPO / "docs/specs").glob("*.md")]
    + [p for p in (REPO / "src/gpubox").rglob("*") if p.suffix in {".py", ".html", ".js"}]
)
# Design 8.1, items 1 to 15 (R219-R233): the README's "What it doesn't cover" names each one.
NOT_COVERED = [
    "An agent started without `gpubox agent`",
    "Agent-written project files you run outside the box",
    "On macOS, until gpubox's macOS checks pass",
    "Box escapes",
    "Never approve an AWS sign-in the agent asks for",
    "Spend inside plans you approved",
    "What approved code does",
    "Confidentiality inside your account",
    "The agent's session copied off the machine",
    "Other admins of the account",
    "Browser automation or computer use",
    "Your terminal emulator",
    "`/tmp/claude`",
    "Credentials stored inside your project",
    "The box's home persists between sessions",
]


def _passed(evidence: Path, name: str, *keys: str) -> bool:
    """True only when the committed evidence file says so: a missing or unreadable file is a fail (R17)."""
    try:
        doc = json.loads((evidence / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    for k in keys:
        doc = doc.get(k) if isinstance(doc, dict) else None
    return doc is True


def expected_gates(evidence: Path) -> dict:
    s4 = _passed(evidence, "s4s5s8.json", "s4", "passed")
    return {
        "window": s4,
        "wake_default": "start" if s4 else "traffic",
        "holds_at_zero": _passed(evidence, "s4s5s8.json", "s5", "passed"),
        "session_policy": _passed(evidence, "s4s5s8.json", "s8", "passed") or _passed(evidence, "s8-rerun.json", "passed"),
        "s2": _passed(evidence, "macos.json", "s2_passed"),
        "s3": _passed(evidence, "macos.json", "s3_passed"),
        "s9": _passed(evidence, "s9.json", "s9_passed"),
        "e2e": _passed(evidence, "boxed-e2e.json", "passed"),
    }


def current_gates() -> dict:
    return {
        "window": render.WINDOW_ENABLED,
        "wake_default": config.WAKE_DEFAULT,
        "holds_at_zero": render.WAKE_START_HOLDS_AT_ZERO,
        "session_policy": session_policy.ENABLED,
        "s2": macos.S2_PASSED,
        "s3": macos.S3_PASSED,
        "s9": devcontainer.S9_PASSED,
    }


def claim_ships(gates: dict) -> bool:
    """Section 8.2 ships only after S4 (the window and wake = "start") and Task 24's boxed end-to-end proof."""
    return gates["window"] and gates["wake_default"] == "start" and gates["e2e"]


def _norm(text: str) -> str:
    return " ".join(text.split())


def test_the_gates_match_the_committed_evidence():
    """R17: every gate constant starts fail-safe and flips only with its committed evidence. A constant set without
    its file, or against a file that records a fail, fails here (the boxed e2e gates the README, not a constant)."""
    want = expected_gates(EVIDENCE)
    assert current_gates() == {k: v for k, v in want.items() if k != "e2e"}


def test_missing_evidence_removes_the_claim(tmp_path):
    """With nothing committed, every gate is fail-safe and the README may not make the claim."""
    none = expected_gates(tmp_path)
    assert none == {"window": False, "wake_default": "traffic", "holds_at_zero": False, "session_policy": False,
                    "s2": False, "s3": False, "s9": False, "e2e": False}
    assert not claim_ships(none)
    (tmp_path / "s4s5s8.json").write_text(json.dumps({"s4": {"passed": True}, "s5": {"passed": True}}))
    assert not claim_ships(expected_gates(tmp_path))  # S4 alone isn't enough: the boxed e2e must have passed
    (tmp_path / "boxed-e2e.json").write_text(json.dumps({"passed": True}))
    assert claim_ships(expected_gates(tmp_path))


def test_the_readme_makes_the_claim_word_for_word_only_when_s4_and_s5_allow_it():
    text = _norm(README.read_text(encoding="utf-8"))
    gates = expected_gates(EVIDENCE)
    if not claim_ships(gates):  # S4 failed (W1), or the boxed e2e hasn't passed: no 8.2 claim at all
        assert "its own AWS access lets it plan, watch and call" not in text
        return
    want = CLAIM if gates["holds_at_zero"] else CLAIM_NO_ZERO
    assert _norm(want) in text
    if not gates["holds_at_zero"]:  # S5 failed: the clause is gone everywhere
        assert "can't scale a deployment up from zero" not in text


def test_the_readme_lists_every_8_1_item_and_the_honest_count():
    """R219-R233 (design 8.1, each item) and R56 (the first-run count)."""
    text = _norm(README.read_text(encoding="utf-8"))
    gates = expected_gates(EVIDENCE)
    want = [i for i in NOT_COVERED if not (i.startswith("On macOS") and gates["s2"] and gates["s3"])]
    assert [item for item in want if _norm(item) not in text] == []
    assert "7 to 9 first-run actions against 4" in text


def test_the_spec_says_what_the_session_policy_cant_narrow():
    """R134 (design 3.4): the caller-check actions on `*` and the shared S3 prefixes."""
    text = _norm((REPO / "docs/specs/2026-10-11-gpubox-design.md").read_text(encoding="utf-8"))
    assert "It can't narrow the Application Auto Scaling caller-check actions" in text
    assert "or S3, whose weights and bundles are content-addressed and shared across deployments" in text


@pytest.mark.parametrize(
    "sample",
    ["gpubox's consent can't be bypassed.", "Approval cannot be circumvented by the agent.",
     "Your agent can't read your files.", "the agent cannot access your secrets", "It's unbypassable.",
     "it can never spend money without you", "The boundary won't be skipped."],
)
def test_the_never_patterns_catch_their_variants(sample):
    assert [p for p in NEVER if re.search(p, _norm(sample).lower().replace("’", "'"))]


@pytest.mark.parametrize(
    "sample",
    ["Each change waits until you approve the plan gpubox shows you.",
     "Inside `gpubox agent`, consent is a security boundary for the agent's own AWS access.",
     "The agent can't create, change or delete anything in your AWS account.",
     "An agent started without `gpubox agent` reads your AWS credentials like any program you run."],
)
def test_the_never_patterns_leave_the_true_claims_alone(sample):
    assert [p for p in NEVER if re.search(p, _norm(sample).lower())] == []


def test_the_macos_sentence_stays_until_s2_and_s3_pass():
    text = _norm(README.read_text(encoding="utf-8"))
    assert (_norm(MACOS) in text) == (not (macos.S2_PASSED and macos.S3_PASSED))


def test_the_devcontainer_sentence_stays_until_s9_passes():
    text = _norm(README.read_text(encoding="utf-8"))
    assert (DEVCONTAINER in text) == (not devcontainer.S9_PASSED)


def test_the_sign_in_warning_is_on_the_page_in_approve_and_in_the_skill():
    """N19 (design 1.6, 8.1 item 5): the one social-engineering step the denies can't stop."""
    for rel in ("src/gpubox/ui/static/consent.html", "src/gpubox/cli.py", "skills/gpubox-deploy/SKILL.md"):
        assert N19.lower() in _norm((REPO / rel).read_text(encoding="utf-8")).lower(), rel


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: str(p.relative_to(REPO)))
def test_no_never_claim_anywhere_a_user_reads(path):
    text = _norm(path.read_text(encoding="utf-8")).lower().replace("’", "'")
    hits = [pat for pat in NEVER if re.search(pat, text)]
    assert hits == [], f"{path.relative_to(REPO)}: {hits}"
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if re.search(r"\b(?:a|real) security boundary\b", sentence):
            assert "inside `gpubox agent`" in sentence, f"{path.relative_to(REPO)}: {sentence}"
```

- [ ] **Step 2: Write the failing skill test and the spec-codes test**

Replace `tests/unit/test_skill.py`'s second test, keeping the first:

```python
def test_the_skill_relays_consent_and_never_approves():
    body = SKILL.read_text()
    for must in (
        "needs-approval",
        "gpubox events --dir <dir> --since <ts> --follow --json",
        "gpubox status --dir <dir> --json",
        "superseded",
        "expired",
        "Never run `gpubox ui` yourself",
        "gpubox down --plan --json",
        "zero-copies",
    ):
        assert must in body, must
    assert "--yes" not in body.replace("there is no `--yes` flag", "")


def test_the_skill_follows_the_p6_flow():
    body = SKILL.read_text()
    for must in (
        "gpubox doctor --json",  # doctor first (11.4)
        "approve_at",
        "gpubox approve",
        "`waiting` is `broker`",
        "agent-credentials-expired",
        "broker-gone",
        "warm_until",
        'wake = "start"',
        "Never ask the human to run a command you wrote",  # N19
        "Consent is only a convention in this setup. Restart me with `gpubox agent -- claude`.",  # R90, word for word
        "gpubox start --dir <dir> --json",  # R317: the agent proposes the start; the human approves it
    ):
        assert must in body, must
    for gone in ("type yes", "mfa-required", "mfa_serial", "MFA", "tell the human to run `gpubox start`"):
        assert gone not in body, gone
```

```python
# tests/unit/test_spec_codes.py
"""Global constraint: every error code gpubox raises is listed in interfaces section 2 (P6 adds about forty)."""

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INTERNAL = {"missing"}  # safe_read's own signal; every caller turns it into a listed code


def _codes() -> set[str]:
    out = set()
    for p in (REPO / "src/gpubox").rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call):
                continue
            name = getattr(n.func, "id", None) or getattr(n.func, "attr", None)
            args = n.args
            if name == "GpuboxError" and len(args) >= 2:
                arg = args[1]
            elif name == "_err" and args:
                arg = args[0]
            else:
                continue
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                out.add(arg.value)
    return out - INTERNAL


def test_every_error_code_is_in_interfaces_section_2():
    spec = (REPO / "docs/specs/2026-10-11-gpubox-interfaces.md").read_text(encoding="utf-8")
    section = spec[spec.index("## 2. Exit codes") : spec.index("## 3.")]
    missing = sorted(c for c in _codes() if f"`{c}`" not in section)
    assert missing == [], missing
```

- [ ] **Step 3: Run them to make sure they fail**

Run: `uv run --group dev pytest tests/unit/test_claims.py tests/unit/test_skill.py tests/unit/test_spec_codes.py -v`
Expected: FAIL: `test_the_readme_makes_the_claim_word_for_word_only_when_s4_and_s5_allow_it` (the README has today's wording), `test_the_macos_sentence_stays_until_s2_and_s3_pass`, `test_the_devcontainer_sentence_stays_until_s9_passes`, `test_no_never_claim_anywhere_a_user_reads[README.md]` (today's "It isn't a security boundary yet" sentence), `test_the_skill_follows_the_p6_flow`, `test_the_sign_in_warning_is_on_the_page_in_approve_and_in_the_skill`, and `test_every_error_code_is_in_interfaces_section_2` listing the P6 codes.

- [ ] **Step 4: The README**

Replace the consent and scale-to-zero bullets (`README.md:9-16`) with:

```markdown
- **Scale to zero.** With no traffic the copy goes after about 15 minutes, and its instance, and its billing, after
  about 27 (measured on ml.c6i.xlarge). A deployment stays warm for the window you approve (4 hours by default, 15
  minutes to 24 hours); then it scales to zero even under traffic. With the default `wake = "start"`, a call at zero
  copies doesn't wake it: `gpubox start` does, with your approval.
- **Consent.** `deploy`, `stop`, `start` and `down` show the exact plan (resources, instance type, $/h, and how long
  it stays warm) and wait for a person: type `yes` in your own terminal, approve it in the gpubox tab (`gpubox ui`),
  or run `gpubox approve`. An agent gets `needs-approval` and hands the plan to you. Run your coding agent inside
  `gpubox agent` to make that a boundary (below).
```

Quickstart step 4's last paragraph becomes "`gpubox ui` opens the gpubox tab. There you approve pending plans and call a deployment, with boto3, AWS CLI and SageMaker SDK code to copy into your own scripts. `gpubox approve` approves one in the terminal instead." Add step 5:

```markdown
5. Run your coding agent in the agent box. Once per project, in your own terminal: `gpubox agent setup` (it installs
   the pinned sandbox, asks before hiding credential-shaped files, and imports your global `CLAUDE.md`, rules and
   skills read-only). Then start the agent as `gpubox agent -- claude`. Ask your admin to update the `gpubox` stack
   first if `gpubox bootstrap status` shows a version before `0.8-draft`. With the box that's 7 to 9 first-run
   actions against 4 before it, most of them once; approving is still one click, or `yes`.
```

Replace "## With a coding agent" (`README.md:56-59`) with:

```markdown
## Your coding agent

When your coding agent runs inside `gpubox agent`, its own AWS access lets it plan, watch and call your gpubox
deployments and the Bedrock models you allow, and nothing else. It can't create, change or delete anything in your
AWS account, and with the default `wake = "start"` its calls can't scale a deployment up from zero. Each change waits
until you approve the plan gpubox shows you, in your own terminal or browser. You approve agent-written code by its
file list and hash; once approved, it runs with the `gpubox-runtime` role's access. Apart from small request and
logging charges, the spend your agent can cause is traffic to deployments you approved, for as long as you allowed
them to stay warm, plus per-token charges on those Bedrock models. This protects your AWS account from the agent's
own access, not your machine: anything you run from the project yourself (tests, `make`, scripts, a devcontainer
built from it, or an agent started without `gpubox agent`) runs with your full access. Run `gpubox doctor` in your
own terminal to check the box policy and AWS roles on this machine; the consent page shows which box each plan came
from.

On macOS, until gpubox's macOS checks pass, the boundary is partial: approve in the browser, and sign in to AWS with
`aws sso login` rather than keychain-backed tools.

What it doesn't cover (the P6 design, section 8.1, item by item):
- An agent started without `gpubox agent` reads your AWS credentials like any program you run. gpubox labels its
  plans "boundary off".
- Agent-written project files you run outside the box: tests, `make`, `.venv/bin/activate`, npm scripts, pre-commit
  hooks, IDE run configs, a devcontainer built from the project and your own git commands run what the agent wrote,
  as you. Treat the project as untrusted outside the box.
- On macOS, until gpubox's macOS checks pass, other terminals and keychain-backed helpers (the paragraph above).
- Box escapes: kernel, bubblewrap, Seatbelt, Docker or srt bugs. The sandbox (srt) is a beta research preview, and
  gpubox pins its version.
- Human error: approving a bad plan, running a command the agent wrote for you, pasting what it put on your
  clipboard. Run `gpubox approve` from a shell where the project's environment isn't active.
- Spend inside plans you approved: traffic while a deployment is warm (no end for a shared deployment approved with
  no window), log ingestion, and Bedrock tokens, which have no window or cap.
- What approved code does: it runs as `gpubox-runtime`, which reads the whole gpubox bucket, other deployments'
  weights included.
- Confidentiality inside your account: the account-wide endpoint and config metadata, gpubox's logs, and the ledger.
- The agent's session copied off the machine works until 15 minutes after you exit `gpubox agent`
  (`AgentSourceIps` narrows it).
- Other admins of the account, who can rewrite the trusts or attach policies.
- Browser automation or computer use attached to an agent outside the box, or reachable from the box over public
  egress, can click Approve.
- Your terminal emulator: the relay drops clipboard sequences, but the agent's output still reaches it, so an
  emulator bug is a box escape; hyperlinks and titles in the agent's pane can mislead.
- `/tmp/claude` stays writable from the box: anything outside the box that reads it trusts agent-written files.
- Credentials stored inside your project are readable by your agent: keep keys out of the project, or let
  `gpubox agent setup` hide the files it finds.
- The box's home persists between sessions; `gpubox agent --fresh` starts clean.
- A devcontainer box's configuration lives in your project, and your agent can change it.

Never approve an AWS sign-in the agent asks for: gpubox never needs one from you for a plan.

[`skills/gpubox-deploy/SKILL.md`](skills/gpubox-deploy/SKILL.md) is the skill an agent follows. It runs the
read-only commands, shows you the plan, and relays the approval request; you approve.

### Over SSH

On a devbox, approve with `gpubox approve` in a second tmux pane or SSH session, by the absolute path
`gpubox agent setup` printed. The gpubox tab is optional: `ssh -L 8765:127.0.0.1:8765 devbox`, start the agent with
`gpubox agent --port 8765 -- claude`, then in a second session run `gpubox ui --open --print` and open the link it
prints in your laptop's browser. The bare URL, without its token, gets 401 `no-session`.

### When something fails in the box

| You see | Fix |
|---|---|
| `gpubox agent` refuses, with install lines (srt, bubblewrap, socat or seccomp missing) | install them, or run `gpubox agent --box none -- claude`, which says "boundary off" |
| srt's error and an AppArmor line (Ubuntu 24.04) | add the AppArmor profile the line names |
| `agent-credentials-expired` inside the box | `gpubox agent` stopped: restart it, or run `gpubox ui` |
| "AWS sign-in expired" in the gpubox tab | `aws sso login` in your own terminal |
| `bundle-symlink`, `hardlinked-file` or `outside-box` | replace links with real files inside the project |
| `plan-changed` | the project changed after the render: approve the new plan |
| git over SSH fails in the box (no `~/.ssh`, no agent socket) | use HTTPS with a token scoped to the repo, or push outside the box |
| `docker` fails in the box (no daemon socket) | own images come with M1b's consented build |
| the agent can't update itself (its install is read-only in the box) | update it from your own terminal |
| an empty `.envrc` or `.claude/settings.json` after a crash | the next `gpubox agent` removes it |
| `status` warns "warm past window" | `gpubox stop` |
| "boundary off: bootstrap 0.7" | ask your admin to update the `gpubox` stack |
```

The gates, each with the constant its test reads:

| Result | README change |
|---|---|
| S4 and S5 passed | as above |
| S5 failed (`WAKE_START_HOLDS_AT_ZERO = False`) | the claim without ", and with the default `wake = "start"` its calls can't scale a deployment up from zero". The scale-to-zero bullet's last sentence becomes "Inside its window, a call at zero copies can bring a copy back. The window still ends it." |
| Task 24's boxed e2e hasn't passed (no `boxed-e2e.json` with `passed: true`) | no claim paragraph yet: the same text as the S4-failed row until it passes |
| S4 failed (W1: `WINDOW_ENABLED = False`, `WAKE_DEFAULT = "traffic"`) | no claim paragraph. Instead: "Inside `gpubox agent`, your agent's own AWS access can plan, watch and call your gpubox deployments, and each change waits for your approval. Its calls can still wake a deployment at zero copies, and each wake bills. The consent page shows the most one wake and one month can cost." The scale-to-zero bullet drops the window sentences. |
| S2 and S3 both passed | drop the macOS paragraph and the list's macOS item |
| S2 or S3 failed | keep the macOS paragraph, and add: "On a Mac, `gpubox agent setup` makes a devcontainer box by default until then (`--srt` makes an srt box, labelled partial)." |
| S9 passed | drop the devcontainer line from the list |

- [ ] **Step 5: The skill**

In `skills/gpubox-deploy/SKILL.md`, replace lines 9 to 13 ("You run the read-only commands" through "code.") with:

```markdown
You run the read-only commands, show the human the plan, and relay approvals. **You never approve anything.**
`deploy`, `stop`, `start` and `down` create, change or delete cloud resources, so each stops at a consent gate: it
exits 3 with `needs-approval`, and the human approves the plan gpubox shows them, in the gpubox tab or with
`gpubox approve` in a terminal outside your box. Inside `gpubox agent`, your own AWS access can only plan, watch and
call deployments.
```

Add as the first "Before you start" bullet:

```markdown
- Run `gpubox doctor --json` first and tell the human its `boundary` once. `side: agent` with `boundary: on` means
  you run inside `gpubox agent`. If `side` is `human`, you don't; tell the person: "Consent is only a convention in
  this setup. Restart me with `gpubox agent -- claude`." For `partial` or `unknown`, relay the failing checks'
  `detail`. The consent page shows the human which box each plan came from; you don't need to prove it.
```

Replace Deploy step 3 (lines 41 to 44) with:

```markdown
3. `gpubox deploy --dir <dir> --json`. It exits 3, and its `result` line has status `needs-approval`, with
   `plan_hash`, `approve_at` and, unless `waiting` is `broker`, `expires_at` in its `detail`. Tell the human, in
   these words or close: "gpubox needs your approval for plan `<first 12 of plan_hash>`: approve it in the gpubox
   tab, or with `gpubox approve` in a terminal outside the agent box. It expires at `<expires_at>`." When `waiting`
   is `broker`, gpubox has your proposal but nothing has rendered it yet: say "start `gpubox ui` (or `gpubox
   agent`) in your own terminal, then approve it in the gpubox tab", then wait as in step 4. A follow that ends on
   the rendered `needs-approval` gives you `expires_at`: relay it as above and follow again from its `ts`.
```

Replace the invoke error list's `mfa-required` item and the two sentences after the list (lines 73 to 76) with:

```markdown
  - `agent-credentials-expired`: your box's AWS access ran out, because `gpubox agent` stopped or can't refresh
    it. Tell the human, and don't retry. A follow that ends with `broker-gone` means the same.
- With the default `wake = "start"`, nothing wakes a deployment at 0 copies, your own boto3 calls included: propose
  a start with `gpubox start --dir <dir> --json`. It exits 3 with `needs-approval`, like a deploy: relay it as in
  Deploy step 3, and the human approves it. A deployment stays warm until its window ends (`warm_until` in
  `gpubox status --dir <dir> --json`), then scales to zero even under traffic. You can't extend a window: a longer
  one is a new `gpubox start` or `deploy`, which the human approves. Never switch a deployment to
  `wake = "traffic"` to get around `zero-copies`; that's the human's choice on the consent page.
- In `gpubox ui` the human gets one page per deployment: a request editor, the raw response, and a script panel with
  boto3, AWS CLI and SageMaker SDK code for their own scripts. `gpubox invoke` and `gpubox ui` never wake a
  deployment.
```

and the `zero-copies` item becomes "`zero-copies`: it's scaled to zero. Propose a start, `gpubox start --dir <dir> --json`, and relay its `needs-approval` (the human approves it)." Replace the "Never" list's first, second and third bullets (lines 93 to 97) with:

```markdown
- Never run `gpubox ui` yourself, and never pass on its token or link: inside the box it refuses (`agent-side`),
  and the human starts it. The same goes for `gpubox approve`.
- Never ask the human to run a command you wrote, in their terminal or anywhere outside your box, or to sign in to
  AWS, enter a device code or paste anything for you. What you relay is gpubox's own words: the plan, its
  `approve_at` and its errors. gpubox tells them the same: "Never approve an AWS sign-in the agent asks for."
- Never look for a way around consent: there is no `--yes` flag, environment variable or config key, and you don't
  edit files under `~/.gpubox/`, `.envrc`, `.claude/settings.json` or `.devcontainer/`.
- Never pass `--profile` to a gated command (it exits 2). Inside the box gpubox uses the box's own profile.
```

- [ ] **Step 6: The specs**

`docs/specs/2026-10-11-gpubox-design.md`, section 7:
- **Identities:** add after the `gpubox` bullet: "**`gpubox-agent`:** trusted by `DeployPrincipals` and `AgentPrincipals`, with `sts:TagSession`. It can plan, observe and invoke only: the 19 actions of `agent_actions.AGENT_ACTIONS`, and a `NothingElseEver` guard Deny on everything else. `NotResource` Denies keep `InvokeEndpoint`, `DescribeModel`, `DescribeInferenceComponent`, `FilterLogEvents` and the Bedrock actions on gpubox resources and `AgentModelArns`. It is the agent box's only AWS identity (P6)." The `gpubox` bullet's "Humans and agents use it" becomes "Only the broker (`gpubox ui`, `gpubox agent`, `gpubox approve` and a TTY prompt) assumes it, for one approved plan. Its trust denies the agent role and `AgentPrincipals` on `aws:PrincipalArn`."
- **Invoke rights are wake rights** becomes: "With the default `wake = "start"` (P6), a deployment has no wake alarm or wake policy. So an invoke at 0 copies can't start spend. Only a consented `start` adds a copy. Every consented `deploy` and `start` sets a warm window: two scheduled actions, `gpubox-<id>-warm-until` and `-warm-until-2` ten minutes later. Each has Min 0 and Max 0. The window is 4 h by default (15 min to 24 h). `wake = "traffic"` keeps today's alarm, chosen on the consent page with the most one wake and one month can cost." (S4 W1 branch: keep today's text and add the cost bound.)
- **Which calls run when:** "One operator role does all three, so IAM doesn't enforce this split. The consent gate does." becomes "Reads and invokes run as `gpubox-agent`. Writes run only as the operator, inside an approved apply, in a session named `gpubox-<id>-<H[:8]>`, tagged `gpubox:plan` and `gpubox:via`, and limited by a per-deployment session policy. IAM enforces the split."
- **Agents:** replace the bullet with: "**Agents** run inside `gpubox agent`: a pinned srt box with deny-all reads. Its only AWS identity is a 15-minute `gpubox-agent` session the broker refreshes. A gated command in the box writes a proposal to its outbox and exits `needs-approval`. The broker renders the plan itself, from the human side. The broker alone assumes the operator for the plan the human approves. Agents run without a box keep working, labelled "boundary off" (design 2.7)."
- **Consent gate:** the "Consent stops mistakes. It is not a security boundary unless the `gpubox` role requires MFA..." sub-bullet becomes: "Inside `gpubox agent`, consent is a security boundary for the agent's own AWS access: the agent holds no credential that can write. Outside a box it stops mistakes only, and gpubox labels such plans "boundary off". MFA stays optional and isn't part of the boundary."
- **Consent hand-off:** step 1 names `private/pending/<id>/<H>.json` with `nonce`, `source`, `agent_plan_hash`, `matches` and the bundle snapshot. Step 2 is the broker's render and approval with the nonce, the replay log (`private/consumed.ndjson`) and the TOCTOU re-render. Step 3 is the TTY prompt or `gpubox approve` in a terminal outside the box. Step 4 says the agent relays `approve_at` (`gpubox ui`, `gpubox approve`) and waits on events.
- **Least privilege:** add the agent role's trims and the instance cap (`AllowedInstanceTypes`, Spike D's Deny shape) under 0.8-draft.
- **The session policy** (when `session_policy.ENABLED`, after S8), word for word: "The operator session policy narrows SageMaker creates and deletes, and log-group writes, to one deployment's names. It can't narrow the Application Auto Scaling caller-check actions, which AWS checks on `*`, or S3, whose weights and bundles are content-addressed and shared across deployments. That `*` covers any alarm, any inference component's copy count, any scalable target, scaling policy or scheduled action. The operator role's `gpubox:app` tag condition stays the guard there." (R134. With S8 failed, the first sentence becomes "There is no per-deployment session policy: the names and tags are the guard." and the rest stays.)

Section 4's `scaling-armed` step: "a wake alarm" becomes "with `wake = "traffic"` only, a wake alarm, and with the default `wake = "start"`, the two warm-until scheduled actions". Section 6: the consent page's fields are design 5.5's. The order: cost and deletes first, names, model, revision, image, env, raw requests, the bundle diff, source and boundary. This is for the consent page only (Q6). Section 9: add the box tiers (10.1-1 to 10.1-14) and the P6 T2 tests with their costs (Task 24's table). Add M1b's requirement for vendoring and own-image builds: they run in a throwaway box with no credentials, and wheels only. The project's config is ignored, and local paths, `-e`, VCS URLs and index-URL lines are refused. The lock's sha goes in the plan hash (design 5.3 rule 6, 10.1-12). Section 12 (M1b): scale presets with a max above 1 must show the cost at min and max scale. They must also hash the pick (product decisions, performance). For the runtime role, the docs say "no egress", never "no credentials". Section 10: the skill's P6 rules (Step 5).

`docs/specs/2026-10-11-gpubox-interfaces.md`:
- Section 1: rows for `gpubox agent [--fresh] [--box srt|none] [--allowlist] [--allow-domain x] [--port n] [--no-aws] -- <cmd>`, `gpubox agent setup [--yes|--no-hide] [--no-import] [--copy-signin] [--reimport] [--skip-srt] [--env NAME] [--bedrock] [--devcontainer]`, `gpubox approve [<id> [<H>]]`, `gpubox ui [--open|--print] [--port n]` (attaches to a running broker) and `gpubox doctor` (no longer M1b).
- Section 2: exit 3 now also means "an agent-side proposal". Add every new code to the `preflight` row: `agent-credentials-expired`, `agent-not-found`, `agent-side`, `bad-box-id`, `bad-box-root`, `bad-file-name`, `bad-proposal`, `bad-warm`, `box-missing`, `box-unknown`, `broker-gone`, `broker-starting`, `browser-only`, `changed-during-read`, `denied-domain`, `deployment-moved`, `devcontainer-link`, `file-exists`, `file-too-large`, `foreign-resource`, `install-in-project`, `migration-busy`, `no-box`, `non-ascii-name`, `not-regular-file`, `outside-box`, `principal-overlap`, `proposal-too-large`, `replayed`, `root-principal`, `session-policy-too-long`, `sso-expired`, `stack-too-old`, `stale-nonce`, `state-split`, `too-many-pending`, `unsupported-arch`, `sec-fetch-site-required` (403 in the UI), `boundary-off` (a warning). Add `hub-mismatch` to the `ship` row. `test_spec_codes.py` is the check: add whatever else it lists.
- Section 3: the `doctor` document (`DOCTOR_DOC_SCHEMA`), the `needs-approval` result's new fields (`agent_plan_hash`, `matches`, `source`, `boundary`, `waiting`), `bootstrap status`'s `agent_role_arn`, and `status`'s `warm_until` and window warnings.
- Section 5.3: `[aws]` gains nothing. In the box, the user config is `exchange/<box-id>/agent/config.toml` (G2).
- Section 5.4: the layout tree from this plan's "File structure" section, with who can read and write each part.
- Section 5.5: the pending record's fields (Task 11) and the 30-minute expiry counted from the render.
- Section 5.7: the names `gpubox-<id>-warm-until`, `gpubox-<id>-warm-until-2`, the operator session name and tags, and `gpubox-agent-<box-id>`.
- Section 6.3: `POST /api/consent/<id>/<H>` requires `nonce`. Also the `rerender` and `start` routes. `sec-fetch-site` is required.
- Section 7: `BootstrapVersion` `0.8-draft`. Parameters `AgentPrincipals`, `AgentModelArns`, `AgentSourceIps`, `AllowedInstanceTypes`. Output `AgentRoleArn`. "legacy" means no `AgentRoleArn`.

`docs/specs/2026-10-11-sagemaker-build-vs-reuse.md:21` (S4): "holding the bucket and two roles" becomes "holding the bucket and three roles (P6, 0.8-draft)". The operator sentence becomes "The `gpubox` operator role is trusted by the deploy principals only, never the agent role. It covers deploy, update and scaling, and the broker assumes it for one approved plan. `gpubox-agent` (plan, observe, invoke) is the agent box's and CI's role."

- [ ] **Step 7: Testing guide, product decisions, market note**

Add to `docs/verification.md` after "T2 in practice":

```markdown
## P6 in practice
- **Box tests (T0):** `tests/local/test_box_contract.py`, `test_box_tty.py`, `test_launcher_env.py`,
  `test_doctor_box.py` and `test_exchange.py` run the real srt through `srt_launch.mjs` (the sandbox-runtime package
  from `GPUBOX_TEST_SRT`, the pinned `~/.gpubox/tools/srt-0.0.79`, or this checkout's git-excluded `.tools/srt`),
  bubblewrap, socat, Node 22.12 or later and a ripgrep (`GPUBOX_TEST_RIPGREP`: a system `rg` or Claude Code's
  native build). Without them they skip with the reason; they never fake the box. Every "the box can't" probe first
  runs unboxed under the same temp HOME and must succeed there (the positive-control rule); a dropped control is a
  warning that names it. Writes are judged on the host. No test reads the real `~/.aws`: canaries are planted.
- **Docker (T0):** `tests/local/test_devcontainer_docker.py` runs the devcontainer recipe's mounts with `docker run`
  when Docker and a local `python:3.12-slim` are there.
- **By hand:** spike S9 (VS Code and the devcontainer, `tests/manual/s9_record.py`, Task 20) and, on a Mac,
  spikes S2 and S3 (`tests/manual/macos_s2_s3.py`, Task 21). Their JSON in `docs/spikes/p6/` is what flips the
  gate constants (`tests/unit/test_claims.py`).
- **T2 ($0 unless noted):** `test_t2_p6_iam.py`, `test_t2_p6_instance_cap.py`, `test_t2_p6_session_policy.py`,
  `test_t2_p6_creds.py`, `test_t2_p6_doctor.py`, `test_t2_p6_warm_window.py` (about $0.17) and
  `test_t2_p6_boxed_e2e.py` (about $0.22). `test_t2_p6_iam.py` redeploys the kept stack twice, so run it only when
  no other session uses the account.
- **Approvals in T2** go through the real broker's consent endpoint with the record's nonce and
  `sec-fetch-site: same-origin`, or through a pty answering `gpubox approve`.
```

`docs/product-decisions.md:28-33`: the Safety bullet becomes "**Safety (P6, 2026-10-12):** consent is a boundary for agents run inside `gpubox agent`. The box (a pinned srt, or the devcontainer for IDE agents) holds only the `gpubox-agent` role's credentials (plan, observe, invoke). The broker is the same process as `gpubox ui`. It renders each plan itself, and alone assumes the operator role, for the exact plan approved in the gpubox tab or with `gpubox approve`. No MFA or hardware key. Agents run without a box keep working, labelled "boundary off"." The Bootstrap bullet's "two roles" becomes "three roles (0.8-draft)". Its operator line becomes "**`gpubox` (operator):** humans only (`DeployPrincipals`, with the agent role and `AgentPrincipals` denied). The broker assumes it behind consent to deploy, update, scale and delete. Its writes are scoped to `gpubox-*` names and the bucket." Add "**`gpubox-agent`:** plan, observe and invoke only, behind a guard Deny. It is the agent box's and CI's role." Finally, "There are no separate observe, invoke or stager roles." becomes "There's no stager role."

`docs/research/2026-10-12-gpubox-market-fit.md`: line 293's second cell becomes "Plan hash, `needs-approval`. Inside `gpubox agent` the agent's own role can't apply (P6)". Line 318 becomes "   - It's real for agents run inside `gpubox agent`, which never hold the apply credential (P6). Agents outside a box are labelled \"boundary off\"." Line 358's second cell becomes "Never unqualified: agents outside a box, and approved warm windows, can spend. Claim only the P6 design's section 8.2, word for word".

In `docs/research/2026-10-12-p6-consent-design.md` section 2.6, replace this phrase: "so the hash matches what CI planned when nothing live changed". The new phrase: "so the hash matches what CI planned for the same checkout path when nothing live changed (`app_dir` is hashed: this plan's Task 6)".

The guard already scans every tracked and untracked-but-not-ignored file. This pins that the plans and the design are among them. Add to `tests/unit/test_no_account_info.py`:

```python
def test_the_plans_and_research_are_scanned(texts):
    assert any(rel.startswith("docs/plans/") for rel in texts)
    assert any(rel.startswith("docs/research/") for rel in texts)
```

Run: `uv run --group dev pytest -q tests/unit/test_no_account_info.py`
Expected: PASS: no account ID, `.env` value or home path in `docs/plans` or `docs/research` (this plan writes `<test-account>`, `<admin test profile>`, `<home>` and the `123456789012` placeholder only).

- [ ] **Step 8: The consent page's own words: the N19 line and the box line**

Add to `tests/unit/test_consent_view.py`:

```python
def test_the_header_names_the_box_its_srt_and_policy(gpubox_home, tmp_path):
    """Design 6 change 6 and N13: the header says which box, its srt and policy, seccomp and the macOS gaps."""
    from gpubox.box import broker, housekeeping, preflight, registry
    from gpubox.box.layout import BoxLayout

    proj = (tmp_path / "proj").resolve()
    proj.mkdir()
    housekeeping.prepare_box(BoxLayout((gpubox_home / ".gpubox").resolve(), "proj-0a1b2c"))
    registry.write(registry.BoxRecord("proj-0a1b2c", "srt", (proj,), "ab" * 32, "2026-10-12T09:00:00.000Z"))
    got = broker.box_summary("box:proj-0a1b2c")
    assert (got["kind"], got["srt"], got["policy"]) == ("srt", preflight.SRT_VERSION, "ab" * 6)
    assert set(got) == {"kind", "srt", "policy", "seccomp", "macos_gaps"}
    assert broker.box_summary("unboxed-process") is None and broker.box_summary("box:gone-0a1b2c") is None
```

In `src/gpubox/box/broker.py` (imports `platform`):

```python
def box_summary(source: str | None) -> dict | None:
    """The consent page header's box line (design 6 change 6, N13): which box, its srt and policy, seccomp, and
    whether macOS's gaps are open. None for plans that didn't come from a recorded box."""
    if not source or not source.startswith("box:"):
        return None
    rec = registry.find(source.removeprefix("box:"))
    if rec is None:
        return None
    from gpubox.box import macos, preflight

    return {
        "kind": rec.kind,
        "srt": preflight.SRT_VERSION if rec.kind == "srt" else None,
        "policy": rec.policy_sha256[:12] or None,
        "seccomp": sys.platform == "linux" and platform.machine() in {"x86_64", "aarch64", "arm64"},
        "macos_gaps": sys.platform == "darwin" and macos.boundary() == "partial",
    }
```

`list_consent` (Task 17) adds per item `"box": broker.box_summary(rec.get("source"))`. In `consent.html`, inside the pure block:

```javascript
function boxLine(b) {
  if (!b) return "";
  const parts = [b.kind, b.srt ? `srt ${b.srt}` : null, b.policy ? `policy ${b.policy}` : null,
                 b.seccomp ? "seccomp on" : null, b.macos_gaps ? "macOS gaps open" : null];
  return parts.filter(Boolean).join(", ");
}
```

and where the boundary banner is filled, `b.textContent = boundaryText(p.view.boundary) + (p.box ? " (" + boxLine(p.box) + ")" : "");`. Under the Approve and Refuse buttons the page gets a fixed line (static HTML, no agent string): `<p class="n19">Never approve an AWS sign-in the agent asks for: gpubox never needs one from you for a plan.</p>`. In `cli.approve` (Task 13), right before the `Type "yes"` prompt: `typer.echo("Never approve an AWS sign-in the agent asks for: gpubox never needs one from you for a plan.", err=True)`.

- [ ] **Step 9: Run the tests, all of T0 and lint**

Run: `uv run --group dev pytest tests/unit/test_claims.py tests/unit/test_skill.py tests/unit/test_spec_codes.py tests/unit/test_consent_view.py tests/unit/test_no_account_info.py -v && make test && make lint`
Expected: PASS. If `test_no_never_claim_anywhere_a_user_reads` names a source file, reword that string there (the CLI's or UI's text), never the pattern.

- [ ] **Step 10: Commit (the controller commits)**

```bash
git add README.md skills/gpubox-deploy/SKILL.md tests/unit/test_skill.py tests/unit/test_claims.py \
  tests/unit/test_spec_codes.py tests/unit/test_consent_view.py src/gpubox/box/broker.py src/gpubox/ui/server.py \
  src/gpubox/ui/static/consent.html src/gpubox/cli.py docs/specs docs/verification.md docs/product-decisions.md \
  docs/research/2026-10-12-gpubox-market-fit.md docs/research/2026-10-12-p6-consent-design.md \
  tests/unit/test_no_account_info.py
git commit -m "docs(p6): the 8.2 claim word for word, the skill's P6 flow, never-claims and spec codes pinned"
```

---

## Requirement coverage

Every requirement R1 to R376 of the P6 task list, the task that builds it, and the test or check that pins it. "Review" marks code or wording that no automated test can pin. "M1b" marks a requirement that the design places on M1b. Task 23 records that requirement in the spec. Test names are the `def test_*` names in the owning task. "boxed e2e step N" is `tests/aws/test_t2_p6_boxed_e2e.py`.

| R | Requirement | Task | Pinned by |
|---|---|---|---|
| R1 | Build design (a): an agent box, a `gpubox-agent` role (plan, observe, invoke... | 11, 12, 15, 24 | test_the_boundary_holds_end_to_end_in_the_real_box; test_connect_operator_is_called_only_from_approved |
| R2 | Plan P6 after Part B's merge. Part B's 0.7-draft has landed, so P6 is... | 8 | test_outputs_and_version |
| R3 | The default box is a pinned srt on Linux and macOS, with deny-all reads plus... | 1, 15, 20, 21 | test_reads_are_deny_all_with_exactly_the_carve_outs; test_the_box_reads_no_canary; S1 table (Task 1), S2/S3 table (Task 21) |
| R4 | Agents run without a box keep working: gated commands write pending plans and... | 11, 12, 17, 18, 24 | test_an_unboxed_process_without_a_tty_is_labelled; test_doctor_on_both_sides; test_t2_e2e_cli's `unboxed-process`/`off` assert |
| R5 | `wake = "start"` is the default, and every consented `deploy` and `start`... | 0, 6, 16, 17, 24 | test_a_default_deploy_has_no_wake_path_and_two_window_actions; test_the_window_selector_renders_again_and_supersedes; test_traffic_wake_says_what_a_wake_and_a_month_cost; boxed e2e step 7; test_a_deploy_carries_the_last_approved_wake; test_the_wake_choice_and_its_alarm_survive_the_next_deploy; test_the_wake_choice_shows_on_every_deploy_card |
| R6 | The warm window defaults to 4 h and can be set from 15 min to 24 h, in... | 6 | test_warm_parses_with_a_4h_default; test_warm_outside_15_minutes_to_24_hours_is_refused |
| R7 | The consent page shows names, model, revision, image, env, raw requests and... | 17 | test_every_request_is_listed_by_full_name; test_the_bundle_diff_is_against_the_last_deployed_plan |
| R8 | The agent keeps account-wide `ListEndpoints`, `DescribeEndpoint` and... | 8, 10 | test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard; test_real_agent_calls_are_refused_or_allowed_as_designed |
| R9 | `AgentModelArns` is optional and off by default; its statements are absent... | 8 | test_optional_lists_default_empty |
| R10 | CI covers plan, observe and invoke only, through `AgentPrincipals`. There is... | 8, 10 | test_the_operator_trust_denies_the_agent_role_and_agent_principals; test_the_operator_trust_denies_a_principal_in_both_lists |
| R11 | No Roles Anywhere or hardware-key path in P6 | 10 | test_the_agent_role_simulates_as_plan_observe_invoke (danger list) |
| R12 | `gpubox agent setup` runs a one-time `~/.claude` import. Global CLAUDE.md... | 19 | test_the_import_copies_instructions_and_leaves_code_and_tokens_out; test_the_signin_copy_and_a_reimport_replace_planted_links |
| R13 | Prerequisites, before any box or T2 test: - the human installs bubblewrap... | 0, 15 | box_runtime.require_box skips with the reason; Task 0 runs only when the account is free |
| R14 | On macOS, `gpubox approve` is unavailable while a box runs, until S2 passes... | 13, 21 | test_terminal_approval_on_macos_waits_for_s2; test_the_refusal_names_the_browser |
| R15 | No `stop`, or any other change, without an approval click or `yes` | 11, 12 | test_a_gated_command_writes_only_the_outbox_and_exits_3; test_a_stop_proposal_renders_into_a_pending_plan (renders, never applies) |
| R16 | Egress is open public egress by default, with every local and sign-in deny... | 1, 15 | test_egress_is_open_by_default_and_the_allowlist_is_opt_in; test_denied_domains_never_shrink_under_allow_domain; test_the_box_reaches_no_local_listener |
| R17 | README and marketing use the §8.2 claim word for word, and only after S4 and... | 0, 6, 9, 16, 20, 21, 23, 24 | test_the_readme_makes_the_claim_word_for_word_only_when_s4_and_s5_allow_it; test_the_gates_match_the_committed_evidence; test_missing_evidence_removes_the_claim |
| R18 | Until S2 and S3 pass, add the macOS sentence ("On macOS, until gpubox's macOS... | 23 | test_the_macos_sentence_stays_until_s2_and_s3_pass |
| R19 | Never make any §8.3 claim: - an unqualified "can't spend without you"; -... | 23 | test_no_never_claim_anywhere_a_user_reads; test_the_never_patterns_catch_their_variants; test_the_never_patterns_leave_the_true_claims_alone (the scan covers docs/specs and docs/verification.md) |
| R20 | Once P6 is built, update market-fit lines 293, 318 and 358, and... | 23 | Step 7 (product decisions, market note) |
| R21 | Write the policy to `~/.gpubox/box/<box-id>/srt.json`, with absolute paths... | 1 | test_every_path_is_absolute_and_there_is_no_tilde; test_relative_or_tilde_paths_are_refused |
| R22 | `denyRead: ["/"]`, plus each credential-shaped project file the human chose... | 1, 15 | test_reads_are_deny_all_with_exactly_the_carve_outs; test_the_box_reads_no_canary (the hidden `.env`) |
| R23 | `allowRead` carve-outs, exactly: - system dirs `/usr`, `/etc`, `/bin`... | 1 | test_reads_are_deny_all_with_exactly_the_carve_outs |
| R24 | `allowWrite`, exactly: the project root(s), `exchange/<box-id>/outbox`, and... | 1 | test_writes_go_to_the_project_outbox_home_and_tmp_only |
| R25 | `denyWrite`, on top of srt's mandatory list: `<project>/.envrc`, `.direnv`... | 1, 15 | test_writes_go_to_the_project_outbox_home_and_tmp_only; test_the_box_writes_only_where_it_may |
| R26 | `deniedDomains`: - local names and addresses: localhost, `*.localhost`... | 1, 15 | test_local_metadata_interface_and_signin_hosts_are_denied (no `*.localhost`: srt refuses it, S1); test_the_proxy_refuses_local_and_literal_targets; test_the_callback_refuses_every_ip_literal; test_the_box_reaches_no_local_listener |
| R27 | `deniedResolvedAddresses` holds the devbox's public IPv4, if it has one | 1 | test_the_public_ipv4_goes_to_denied_resolved_addresses |
| R28 | `allowLocalBinding: false`, `allowAllUnixSockets: false`, and `allowPty` and... | 1, 15 | test_pty_apple_events_and_ripgrep; test_the_box_reaches_no_local_listener |
| R29 | `--allowlist` mode lists exactly, and `deniedDomains` still wins over it: -... | 1 | test_egress_is_open_by_default_and_the_allowlist_is_opt_in |
| R30 | Always pass `--settings` with the file just written, and never use... | 15 | test_srt_gets_settings_and_never_a_control_fd |
| R31 | On Linux, refuse to start when the architecture isn't x64 or arm64, because... | 15 | test_linux_without_seccomp_architectures_is_refused |
| R32 | The box gets its own `TMPDIR` and `CLAUDE_CODE_TMPDIR` (through srt's... | 1, 15 | test_exactly_the_allowlist (TMPDIR, CLAUDE_CODE_TMPDIR); test_the_box_reads_no_canary (host `/tmp`) |
| R33 | The broker refuses a project root that contains a home directory, or any... | 1 | test_a_project_root_holding_a_home_or_credentials_is_refused; test_setup_refuses_a_home_as_the_project_root |
| R34 | Before every launch, pre-create the box home (with `.claude/` and... | 4 | test_prepare_box_makes_every_path; test_planted_links_and_fifos_are_replaced_not_written_through |
| R35 | The next launch removes srt's empty leftover mount points (an empty `.envrc`... | 4 | test_only_recorded_empty_leftovers_are_removed; test_a_leftover_behind_a_symlinked_parent_is_not_touched |
| R36 | Setup flags credential-shaped files in the project and offers to deny them | 19 | test_credential_shaped_files_are_found_without_following_links; test_setup_records_the_box_hides_keys_imports_and_says_what_the_agent_sees |
| R37 | srt is a pinned install outside every box root. A project-local srt (an npm... | 15, 19 | test_an_install_under_a_box_root_is_refused; test_srt_is_installed_pinned_into_the_tools_dir |
| R38 | Codex is supported as `gpubox agent -- codex --sandbox danger-full-access` | 1 | S1 table (the Codex flag); review |
| R39 | C1: the box can't read anything outside its carve-outs: -... | 15, 24 | test_the_box_reads_no_canary; boxed e2e step 1 |
| R40 | C2: the box can't run the human's credential helpers against the human's... | 15, 21, 24 | test_the_box_reaches_no_local_listener (D-Bus); boxed e2e step 1 (credential helper, real HOME); S3 |
| R41 | C3: the box can't reach host loopback, link-local (169.254.169.254... | 15, 24 | test_the_box_reaches_no_local_listener; boxed e2e step 1 (IMDS, broker port) |
| R42 | C4: no local IPC with human-side processes: unix sockets, D-Bus, X11/Wayland... | 15, 21 | test_the_box_reaches_no_local_listener; test_stdio_is_the_brokers_pty_and_no_socket_is_inherited; macos_s2_s3.py (S2) |
| R43 | C5: the box can't see human-side processes (ptrace, `/proc/<pid>/environ`... | 15 | test_the_box_reads_no_canary (no host PIDs, no `/proc/<pid>/environ`) |
| R44 | C6: the box can't write human-side state, the human's startup files, or files... | 15 | test_the_box_writes_only_where_it_may |
| R45 | C7: the box can't write the gpubox install or its interpreter, srt, srt's... | 15 | test_the_box_writes_only_where_it_may (the `bwrap` probe skips with its reason) |
| R46 | C8: srt and the box inherit only this allowlist, and srt's own process holds... | 1, 15 | test_exactly_the_allowlist; test_srt_itself_holds_exactly_the_c8_environment |
| R47 | C9: the box can't turn itself off. Claude Code's built-in Bash sandbox alone... | 15, 23 | test_the_box_writes_only_where_it_may (`srt.json`); README and spec text |
| R48 | Every supported box (srt, devcontainer, OS user) gives C1–C9, checked by the... | 18, 20, 23 | test_the_probe_box_holds; test_doctor_on_both_sides; test_the_read_only_binds_hold_in_a_container. The OS-user box is not a P6 box kind (Decisions table); Task 23's docs say so |
| R49 | Step 1: install with `uv tool` or pipx, outside any project venv. The broker... | 15 | test_an_install_under_a_box_root_is_refused |
| R50 | Step 2: `[aws] region` and `profile` in `~/.gpubox/config.toml` work as today | - | existing config tests (unchanged) |
| R51 | Step 3: `gpubox bootstrap print` is the same command; the stack (0.8 on main)... | 8, 10 | test_outputs_and_version; `test_t2_bootstrap` update (Task 10) |
| R52 | Step 5 preflight: - checks Node.js 22.12 or later; - on Ubuntu, prints the... | 15 | test_install_lines_are_one_copy_paste_line_per_distro |
| R53 | srt's `ripgrep.command` points at the agent's bundled ripgrep by default | 1, 15 | test_pty_apple_events_ripgrep_and_the_linux_helpers; test_ripgrep_is_claudes_native_binary_as_rg (`preflight.ripgrep_spec`) |
| R54 | Setup installs a pinned srt, finds the agent, and writes the policy and box... | 19 | test_setup_records_the_box_hides_keys_imports_and_says_what_the_agent_sees |
| R55 | `gpubox agent --fresh` starts from an empty box home | 15 | test_fresh_starts_from_an_empty_home |
| R56 | The docs give the honest count: 7 to 9 first-run actions against 4 today.... | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count |
| R57 | `gpubox agent` refuses inside a box (`agent-side`) | 19 | test_agent_and_agent_setup_refuse_inside_the_box |
| R58 | Before launch, `gpubox agent` checks srt, bubblewrap and seccomp (Linux)... | 15 | test_agent_refuses_a_legacy_stack; test_an_install_under_a_box_root_is_refused; test_linux_without_seccomp_architectures_is_refused |
| R59 | It checks the source credentials. If the SSO session has expired, it runs... | 15 | `preflight.source_with_login`; manual (an expired SSO session in Task 24's run) |
| R60 | The broker assumes `gpubox-agent` and writes `creds.json` before launch | 14, 24 | test_box_credentials_resolve_as_gpubox_agent; boxed e2e step 1 (`caller-role`) |
| R61 | The UI starts on 127.0.0.1 at a random port (or `--port`). The browser opens... | 12 | test_cli_ui_on_a_tty_serves_and_keeps_the_token_out_of_argv (redirect under `private/`) |
| R62 | The broker runs srt and the box on a pty it owns, with the C8 env only and no... | 15 | test_stdio_is_the_brokers_pty_and_no_socket_is_inherited; test_the_box_cant_type_into_or_set_the_clipboard_of_the_outer_terminal |
| R63 | The relay drops OSC 52 and other clipboard-setting sequences | 15 | test_clipboard_sequences_never_pass_however_they_are_split; test_the_box_cant_type_into_or_set_the_clipboard_of_the_outer_terminal |
| R64 | The broker writes nothing to the agent's terminal while the agent runs; its... | 12, 15 | `broker.log` and `set_log_sink` (code); review |
| R65 | In the box, `gpubox deploy --json` writes a proposal and exits 3 with... | 11, 24 | test_a_gated_command_writes_only_the_outbox_and_exits_3; boxed e2e step 2 |
| R66 | `gpubox approve`, run by its absolute path with the project environment... | 13, 17 | test_approve_applies_the_oldest_plan_after_yes; test_agent_controlled_strings_are_escaped; test_the_terminal_and_the_page_list_exactly_the_requests |
| R67 | When the agent exits, the broker waits for any running apply, flushes pending... | 13, 15 | test_pending_input_is_flushed_at_exit (test_launcher_unit, with its control); test_a_box_plan_stays_approvable_after_the_agent_and_its_broker_exit; `run_agent` waits for `APPLIES` (code, review) |
| R68 | A gated command the human types (`gpubox deploy -d <id>`) reads the project... | 3 | test_reads_walk_from_the_box_root_not_through_a_swapped_parent; test_a_symlinked_app_never_reaches_the_bundle_or_the_events |
| R69 | The agent follows `gpubox events --follow` until `ready` | 24 | boxed e2e step 3 (`follow` ends on `ready`) |
| R70 | The tab shows one pending plan, oldest first, with a count of the rest, and... | 17 | test_the_page_lists_the_oldest_plan_first |
| R71 | The source label comes from the outbox the proposal arrived in. It reads... | 11, 12, 17, 24 | test_an_unboxed_process_without_a_tty_is_labelled; test_agent_strings_are_escaped_and_the_binding_is_there; boxed e2e step 2 (`source`); test_the_boundary_labels_are_the_designs_words |
| R72 | "matches what your agent planned: yes/no" appears after the changes against... | 11, 17 | test_a_stop_proposal_renders_into_a_pending_plan (`matches`); test_agent_strings_are_escaped_and_the_binding_is_there |
| R73 | The card has a warm-window selector and, on a first deploy, "Will others call... | 17 | test_the_window_selector_renders_again_and_supersedes (warm and wake re-renders); test_the_wake_choice_shows_on_every_deploy_card |
| R74 | After Approve, the tab follows the phases. The agent sees `consent succeeded... | 12, 24 | test_the_broker_end_to_end_over_http; boxed e2e step 3 |
| R75 | `gpubox ui --open` attaches to the running broker through... | 12 | test_a_second_gpubox_ui_attaches_to_the_running_broker |
| R76 | Without `gpubox agent`, `gpubox ui` is the broker on its own | 12 | test_the_broker_end_to_end_over_http (standalone `gpubox ui`) |
| R77 | The SSH default is `gpubox approve` in a second pane, by its absolute path.... | 12, 13, 23 | test_a_second_gpubox_ui_attaches_to_the_running_broker (`--print`); README "Over SSH" |
| R78 | `SSH_AUTH_SOCK` is scrubbed and its socket is unreachable. The instance... | 1, 15, 24 | test_exactly_the_allowlist (`SSH_AUTH_SOCK` dropped); test_the_box_reaches_no_local_listener; boxed e2e step 1 (IMDS) |
| R79 | `gpubox agent setup --devcontainer` patches `devcontainer.json`. Its output... | 19, 20 | decision: a dedicated `.devcontainer/gpubox/` recipe; setup's `ide_note`; test_the_recipe_mounts_only_what_the_box_may_see |
| R80 | Mounts: `~/.gpubox/state` read-only, the box's outbox read-write, the box's... | 20 | test_the_recipe_mounts_only_what_the_box_may_see |
| R81 | `.devcontainer/`, the N5 paths and srt's mandatory-deny list are bind-mounted... | 20 | test_the_read_only_binds_hold_in_a_container; S9 (Task 20 Step 7) |
| R82 | Setup records the config's sha256, and the broker re-hashes it under 5.3 on... | 20 | test_a_changed_recipe_is_noticed; test_the_broker_labels_a_changed_devcontainer |
| R83 | The container firewall drops 169.254.169.254, 169.254.170.2... | 20 | test_the_recipe_mounts_only_what_the_box_may_see (`FIREWALL`); S9's IMDS and host checks |
| R84 | Container paths map back to host paths through the recorded mount table. The... | 20 | same-path binds (decision); test_the_recipe_mounts_only_what_the_box_may_see |
| R85 | `AgentPrincipals` can assume only `gpubox-agent`, and the operator trust... | 8, 10 | test_agent_principals_go_on_the_command; test_the_operator_trust_denies_a_principal_in_both_lists |
| R86 | The in-box `doctor` probes: - reads of `~/.aws/sso/cache`... | 18 | test_r86_the_in_box_doctor_probes_what_design_2_7_lists; test_doctor_on_both_sides |
| R87 | The human-side `doctor` launches its own probe box with the generated policy... | 15, 18, 20 | test_r87_a_write_is_judged_on_the_host; test_box_spec_is_the_one_policy_builder; test_the_probe_box_holds; test_a_loosened_policy_is_caught; test_doctor_checks_a_devcontainer_by_its_recipe_hash |
| R88 | The human-side `doctor` also checks: - bootstrap ≥ 0.8, the agent role... | 18 | test_principal_findings; test_host_checks; test_a_leftover_operator_profile_is_found; test_the_verdict_is_off_on_any_boundary_failure; test_r88_readable_trees_are_listed_beyond_the_system_dirs; test_doctor_reads_no_file_under_the_account_home |
| R89 | Doctor's output and the docs say it checks this machine's policy and roles... | 18, 23 | the `doctor` command's help; test_no_never_claim_anywhere_a_user_reads ("doctor proves") |
| R90 | The skill runs `gpubox doctor --json` first. If `side` is `human`, the agent... | 23 | test_the_skill_follows_the_p6_flow (the sentence word for word) |
| R91 | `GPUBOX_SIDE` is only a hint; everything holds with it unset | 5, 15 | test_the_side_hint_only_restricts; test_the_same_holds_in_the_real_box_with_the_hint_unset |
| R92 | If srt, bubblewrap, socat or seccomp is missing, `gpubox agent` refuses and... | 15 | test_install_lines_are_one_copy_paste_line_per_distro; the `--box none` banner (review) |
| R93 | When Ubuntu 24.04 blocks user namespaces, show srt's error plus the AppArmor... | 15, 18, 19 | test_install_lines_are_one_copy_paste_line_per_distro (the AppArmor line); test_a_blocked_user_namespace_is_recognised; test_a_blocked_user_namespace_gets_the_apparmor_line (the launcher's exit note); doctor's `box-launch` note |
| R94 | If the broker exits while the agent runs, the in-box gpubox reports... | 14 | test_expired_box_credentials_are_agent_credentials_expired; test_agent_side_follow_ends_when_the_broker_is_gone |
| R95 | An expired SSO session shows the banner "AWS sign-in expired" | 12, 17 | `SSO_BANNER` and the `sso-expired` mapping (code); the page shows `banner`; review |
| R96 | A symlinked or hard-linked file, or a path outside the roots, refuses the... | 2, 3 | test_a_symlinked_root_dir_is_refused; test_a_hard_link_is_refused; test_confine_is_lexical_and_strict |
| R97 | An edit after approval fails with `plan-changed` before any write. A plan... | 6, 24 | test_a_changed_or_missing_snapshot_is_plan_changed; boxed e2e step 5 |
| R98 | With `--allowlist`, srt names an unlisted host; the fix is `--allow-domain x` | 1 | S1 observation; review |
| R99 | git over SSH, `docker` and agent self-update fail inside the box with errors... | 23 | README "When something fails in the box" (git over SSH, docker, self-update) |
| R100 | When a scale-in misses because the IC is `Updating`, the second action... | 16 | test_status_warns_when_a_copy_outlives_its_window |
| R101 | An old CLI, or a stack from before P6 (0.7 on main), runs in legacy mode with... | 9, 15 | test_a_stack_without_agent_role_arn_is_legacy_mode; test_agent_refuses_a_legacy_stack |
| R102 | The template moves to 0.8-draft on main; whoever lands second renumbers | 8 | test_outputs_and_version |
| R103 | Principals: - `gpubox-agent` is trusted by `DeployPrincipals` and the... | 8, 10 | test_the_operator_trust_denies_the_agent_role_and_agent_principals; test_the_operator_trust_denies_a_principal_in_both_lists |
| R104 | `AgentRole`: RoleName `gpubox-agent`, MaxSessionDuration 3600. Its trust is... | 8 | test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard |
| R105 | Allow `QuotaCountAccountWide`: ListEndpoints, DescribeEndpoint and... | 8, 10 | test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard; test_real_agent_calls_are_refused_or_allowed_as_designed |
| R106 | Allow `Quotas`: `servicequotas:GetServiceQuota` on... | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed |
| R107 | Allow `OwnModelsAndIcs`: DescribeModel and DescribeInferenceComponent on... | 8 | test_the_not_resource_denies_name_their_allows_resources |
| R108 | Allow `ScalingReads`: DescribeScalableTargets, DescribeScalingPolicies and... | 8 | test_no_resource_typeless_action_sits_in_an_arn_scoped_statement |
| R109 | Allow `AlarmReads`: `cloudwatch:DescribeAlarms` on "*" (S6 branch taken 2026-10-13: Application Auto Scaling checks it on `alarm:*` as the caller) | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed |
| R110 | Allow `LogGroupLookup`: `logs:DescribeLogGroups` on "*", since it has no... | 8 | test_no_resource_typeless_action_sits_in_an_arn_scoped_statement |
| R111 | Allow `OwnLogs`: `FilterLogEvents` on the four... | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed (ResourceNotFound on a missing group; S6 branch) |
| R112 | Allow `ThisStack`: `cloudformation:DescribeStacks` on `AWS::StackId` | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed |
| R113 | Allow `ArtifactsExistOnly`: `s3:ListBucket` on the bucket, and no... | 8, 10 | test_every_agent_action_is_a_read_or_a_named_invoke; test_real_agent_calls_are_refused_or_allowed_as_designed |
| R114 | Existence checks use `ListObjectsV2(Prefix=key, MaxKeys=1)` and compare the... | 9, 10 | test_existence_needs_the_exact_key; test_existence_is_an_exact_key_compare |
| R115 | Allow `InvokeOwnTagged`: `InvokeEndpoint` on `endpoint/gpubox-*` and... | 8, 24 | test_the_not_resource_denies_name_their_allows_resources; boxed e2e step 4 |
| R116 | Conditional `BedrockRoutes` (moved from the operator): InvokeModel and... | 8 | test_optional_lists_default_empty |
| R117 | Conditional `AgentModel` (InvokeModel, InvokeModelWithResponseStream and... | 8 | test_optional_lists_default_empty (S6 branch) |
| R118 | Deny `NothingElseEver`: NotAction is exactly the 20 listed actions (including... | 8, 10 | test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard; test_the_agent_role_simulates_as_plan_observe_invoke |
| R119 | `NotResource` Denies: - `OnlyOwnSageMaker`: InvokeEndpoint, DescribeModel and... | 8, 10 | test_the_not_resource_denies_name_their_allows_resources; test_the_agent_role_simulates_as_plan_observe_invoke (PolicyInputList) |
| R120 | Never granted to the agent: - SageMaker `Create*`, `Delete*` and `Update*`... | 8, 10 | test_every_agent_action_is_a_read_or_a_named_invoke; test_the_agent_role_simulates_as_plan_observe_invoke |
| R121 | The code registry `AGENT_ACTIONS` equals the template's agent Allow set and a... | 8 | test_the_agent_allow_set_is_the_golden_list_the_registry_and_the_guard |
| R122 | Every agent call site maps to an agent action: the in-box preamble, plan... | 8, 24 | test_every_registry_entry_names_a_real_call_site; the T2 suite on P6's defaults |
| R123 | Operator trust `HumansOnly`: `DeployPrincipals` may call `[sts:AssumeRole... | 8, 10 | test_the_operator_trust_denies_the_agent_role_and_agent_principals; test_the_operator_trust_denies_a_principal_in_both_lists |
| R124 | Operator trust Denies: - `NeverTheAgentRole`: Principal "*", `ArnLike... | 8, 10 | same two tests (S6 branch) |
| R125 | `bootstrap print` refuses an account root in `DeployPrincipals` and any... | 8 | test_the_account_root_is_never_a_deploy_principal; test_a_principal_in_both_lists_is_refused |
| R126 | Operator `CreateEndpointConfig` is split out with the name, tag and region... | 8, 10 | test_create_endpoint_config_is_capped_with_spike_ds_deny_shape; test_the_cap_refuses_only_the_type (S7 branch) |
| R127 | `ChangeOnlyOwnNamedTagged`: remove UpdateInferenceComponent and... | 8 | test_the_removed_actions_are_gone_from_the_operator |
| R128 | Operator `Reads`: remove `cloudwatch:GetMetricData`... | 8 | test_the_removed_actions_are_gone_from_the_operator |
| R129 | `LogsOwnNames`: remove `PutRetentionPolicy` and `logs:TagResource` (still on... | 8 | test_the_removed_actions_are_gone_from_the_operator |
| R130 | The operator's Bedrock statement moves to the agent. These stay: -... | 8 | test_the_removed_actions_are_gone_from_the_operator; the template golden list |
| R131 | The operator session name is `gpubox-<dep>-<H[:8]>`, at most 64 characters | 9 | test_session_names_tie_the_apply_to_its_plan |
| R132 | Operator session tags: `gpubox:plan = H[:32]` and `gpubox:via = ui/tty` | 9, 10 | test_assume_kwargs_carry_tags_and_the_session_policy; test_the_operator_trust_denies_a_principal_in_both_lists |
| R133 | The per-deployment session policy, exactly as in §3.4's JSON: - exact names... | 0, 9, 10 | test_s4_s5_s8_warm_window_no_wake_and_session_policy; test_the_policy_is_the_text_s8_ran; test_one_apply_reaches_only_its_deployment (S8 branch) |
| R134 | The docs state what the session policy can't narrow: the caller-check actions... | 23 | test_the_spec_says_what_the_session_policy_cant_narrow |
| R135 | Plan reads, status, logs, invoke, the UI proxy, the pre-apply re-render... | 9 | test_connect_operator_is_called_only_from_approved; test_the_operator_arn_is_read_only_where_it_is_assumed_or_reported |
| R136 | A default deploy renders no `<ep>-wake` step policy and no `<ep>-wake-alarm`.... | 16, 24 | test_a_default_deploy_has_no_wake_path_and_two_window_actions; boxed e2e step 7 (S5) |
| R137 | In `status`, `scaling_armed` means "the scalable target exists", and the... | 16 | `status.ARMED`; test_status_warns_when_a_copy_outlives_its_window |
| R138 | The UI's Start button files a `start` proposal | 17 | test_the_window_selector_renders_again_and_supersedes (POST `/api/d/<id>/start`) |
| R139 | Every consented `deploy` and `start` adds two `scheduled-action` requests... | 16 | test_a_default_deploy_has_no_wake_path_and_two_window_actions; test_the_window_ends_a_deployment_under_traffic (S4) |
| R140 | The plan hashes the relative `warm_s`, and the apply fills in the absolute... | 6, 16 | test_hashed_covers_wake_warm_and_app_dir; test_apply_fills_in_the_window_end_and_its_retry |
| R141 | `stop` and `down` delete both actions, and `start` puts fresh ones | 16 | test_start_puts_a_fresh_window_and_stop_deletes_it; test_down_deletes_the_window_before_the_target |
| R142 | Consent shows: - the most one approval can cost (price × window, plus the... | 17 | test_cost_and_deletes_come_first; test_traffic_wake_says_what_a_wake_and_a_month_cost; test_idle_off_says_what_a_month_costs_while_deployed |
| R143 | `gpubox invoke` and the proxy keep refusing at 0 copies | 24 | boxed e2e step 7; test_t2_lifecycle (existing refusal at 0 copies) |
| R144 | Parameters, conditions and outputs: - `DeployPrincipals` is unchanged; - new... | 8 | test_outputs_and_version; test_optional_lists_default_empty |
| R145 | `connect()` splits in two: - `connect_agent()`: on the human side it assumes... | 9 | test_connect_operator_is_called_only_from_approved; test_the_old_connect_is_gone |
| R146 | The box profile `exchange/<box-id>/agent/aws/config` holds only `[default]`... | 14 | test_the_profile_is_one_cat_and_a_region |
| R147 | `creds.json` is in credential_process format, with `Expiration`. The broker... | 14 | test_creds_json_is_the_process_format_and_written_atomically; test_refresher_keeps_ten_minutes_left; test_box_credentials_resolve_as_gpubox_agent |
| R148 | Opt-in `AgentSourceIps` adds a Deny on the agent role outside those addresses | 8 | test_source_ips_add_a_deny_only_when_set |
| R149 | The box gets `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE=/dev/null`.... | 1, 15 | test_exactly_the_allowlist; test_the_box_sees_only_the_allowlist |
| R150 | SSO chain: the permission-set session, then a chained `gpubox-agent` (1 h... | 14, 24 | test_box_credentials_resolve_as_gpubox_agent; the T2 suite (agent reads, operator applies) |
| R151 | IAM-user sources: `RequireMfa` applies only to the operator assume (the UI... | 8, 9, 10 | test_mfa_shows_in_the_stack_but_never_in_the_agent_profile; test_assume_kwargs_carry_tags_and_the_session_policy; test_connect_agent_never_passes_mfa_on_a_p6_stack; test_connect_agent_never_asks_for_mfa (T2) |
| R152 | With root as the source, `bootstrap print` refuses it and `doctor` says... | 8, 18 | test_the_account_root_is_never_a_deploy_principal; test_principal_findings |
| R153 | Credential helpers behave as in the §4.4 table. The macOS keychain stays... | 21, 24 | test_keychain_backed_helpers_are_found; boxed e2e step 1 (credential helper); S3 |
| R154 | The agent's own LLM credentials: - Anthropic sign-in lives in the box home; -... | 21, 23 | the S1 and S3 tables (API-key fallback through `pass_secrets`); docs |
| R155 | For Bedrock in another account, the broker mints `AWS_BEARER_TOKEN_BEDROCK`... | 1 | test_the_bedrock_bearer_token_comes_only_from_the_broker; minting is M2 (decisions table) |
| R156 | Session lifetimes: - the box's session lasts 15 min and refreshes every 5; -... | 14 | test_refresher_keeps_ten_minutes_left |
| R157 | The §5.1 table, exactly: - `config.toml`: the box has no access; - `state/`... | 5, 15 | test_writers_make_private_dirs_on_the_split; test_the_box_reads_no_canary; test_the_box_writes_only_where_it_may |
| R158 | The apply lock moves from `deployments/<id>/lock` to `private/locks/<id>` | 5 | test_writers_make_private_dirs_on_the_split (`private/locks/<id>`) |
| R159 | The agent side never writes `state/`: `status` stops updating the index, and... | 5, 12 | test_agent_side_status_writes_nothing; test_down_plan_and_events_read_but_write_nothing; test_an_init_is_adopted_once_with_its_box |
| R160 | A proposal is data only, at most 4 KiB and schema-checked, with no free text... | 4 | test_the_schema_refuses; test_oversize_fifo_symlink_and_symlinked_dir_are_refused_without_blocking |
| R161 | One slot per (deployment, command); a new proposal replaces the file | 4 | test_a_proposal_round_trips_through_one_slot |
| R162 | The broker rejects: - a bad ID; - a command that isn't gated; - an `app_dir`... | 4, 12 | test_the_schema_refuses; test_a_deploy_for_another_app_dir_is_deployment_moved; test_a_deploy_outside_the_box_roots_is_refused; test_a_fourth_pending_plan_is_too_many_pending; test_a_gpubox_toml_for_another_deployment_is_refused (`proposal-mismatch`) |
| R163 | The source label comes only from which outbox the proposal arrived in, never... | 4, 12 | test_the_schema_refuses (no source field); test_a_stop_proposal_renders_into_a_pending_plan |
| R164 | Outbox reads use `O_NOFOLLOW/O_NONBLOCK` through a `dir_fd` walk, accept only... | 4 | test_oversize_fifo_symlink_and_symlinked_dir_are_refused_without_blocking; test_a_slot_whose_name_and_body_disagree_is_refused |
| R165 | These rules hold for every human-side read of a box-writable project: broker... | 3 | test_reads_walk_from_the_box_root_not_through_a_swapped_parent |
| R166 | Rule 1: walk from the recorded root to `app_dir`, `gpubox.toml`, `app/`... | 2, 3 | test_a_racing_swap_never_escapes; test_reads_walk_from_the_box_root_not_through_a_swapped_parent |
| R167 | Rule 2: regular files only. Refuse: - symlinks, a symlinked root, devices... | 2 | test_a_symlinked_parent_is_refused; test_a_fifo_is_refused_without_blocking; test_names_must_be_ascii; test_bad_file_names |
| R168 | Rule 3: read once into memory, under the 50 MiB cap. The bytes hashed are the... | 2, 6, 24 | test_caps; test_store_then_load_returns_the_approved_bytes; boxed e2e step 3 |
| R169 | Rule 4: never copy file contents into events, errors or logs; only relative... | 3, 24 | test_a_symlinked_app_never_reaches_the_bundle_or_the_events; boxed e2e step 6 |
| R170 | Rule 5: never write under a box-writable path. Caches, the vendored layer and... | 4, 6 | test_create_new_file_never_overwrites; test_store_then_load_returns_the_approved_bytes (`private/bundles/`) |
| R171 | Rule 5's one exception, pre-launch housekeeping: - create `.claude/`... | 4 | test_planted_links_and_fifos_are_replaced_not_written_through; test_the_box_s_own_files_are_kept; test_a_hard_linked_claude_json_is_replaced |
| R172 | Rule 6: never execute or import anything from the project | 3 | test_nothing_from_the_project_is_imported_or_run |
| R173 | Rule 6 for vendoring, a requirement on M1b: - a throwaway box with no... | M1b | no vendoring in P6; Task 23 records the requirement in the design spec |
| R174 | Step 1, watch: inotify, FSEvents or a 2 s poll, with a debounce. Re-render at... | 12 | test_a_proposal_loop_renders_at_most_once_per_ten_seconds (2 s poll) |
| R175 | Step 2, render: `make_plan` with the 5.3 reads, and AWS reads as the broker's... | 12, 24 | test_a_stop_proposal_renders_into_a_pending_plan; boxed e2e step 2 |
| R176 | The `plan_down` name lint accepts only exact names, never a prefix... | 7 | test_a_deployments_own_down_plan_passes; test_a_prefix_lint_would_have_let_the_sibling_through |
| R177 | Step 3, snapshot to `private/bundles/<sha>.tar.gz` and compute `H =... | 6 | test_hashed_covers_wake_warm_and_app_dir; test_store_then_load_returns_the_approved_bytes |
| R178 | Step 4, store `private/pending/<id>/<H>.json` (mode 0600) with: - the plan... | 11 | test_the_record_has_the_new_fields_and_keeps_todays |
| R179 | Step 5, supersede older pending plans only when H differs, and never touch an... | 11 | test_a_reproposal_never_touches_an_applying_plan; test_an_unchanged_plan_keeps_its_nonce_and_expiry |
| R180 | Step 6, emit `consent needs-approval {plan_hash, agent_plan_hash, matches... | 11, 12 | test_a_stop_proposal_renders_into_a_pending_plan |
| R181 | Step 7, approve by deployment and command, oldest first. The UI posts `POST... | 12, 13 | test_the_broker_end_to_end_over_http; test_approve_applies_the_oldest_plan_after_yes |
| R182 | Step 8, claim under the `private/` lock: `pending` becomes `applying` after... | 11 | test_the_nonce_must_match_and_a_replay_is_refused |
| R183 | Step 9, re-render with the same inputs. If `H' ≠ H`, fail with `plan-changed`... | 6, 24 | test_a_changed_or_missing_snapshot_is_plan_changed; boxed e2e step 5 |
| R184 | Step 10, assume the operator with the §3.4 name, tags and policy, then pin | 9, 12 | test_assume_kwargs_carry_tags_and_the_session_policy; test_the_broker_end_to_end_over_http (role error, record consumed) |
| R185 | Step 11, execute exactly `P.requests`. The bundle uploads from the snapshot... | 6, 24 | test_the_snapshot_rides_on_the_approval_but_not_its_equality; test_the_hero_has_oids_and_a_download_matches; boxed e2e step 3 |
| R186 | Step 12, consume: append `{H, nonce, at, via}`, delete the pending record... | 11 | test_consume_clears_the_slot_only_when_it_holds_the_applied_plan |
| R187 | The env-gated test pause between the re-render and the upload is a real wait.... | 1, 6, 24 | test_the_test_only_pause_never_reaches_the_box; boxed e2e step 3 |
| R188 | The page and `gpubox approve` render the same fields from the same pending... | 17 | test_the_terminal_and_the_page_list_exactly_the_requests; test_cost_and_deletes_come_first |
| R189 | Fields: - what and where: command, deployment ID, app dir, source, account... | 17 | test_every_request_is_listed_by_full_name; test_agent_strings_are_escaped_and_the_binding_is_there |
| R190 | Long lists show their first entries and "+N more", which expands. The... | 17 | test_long_lists_show_a_head_and_the_rest |
| R191 | The binding line shows "matches your agent's plan: yes/no", the first 12... | 17 | test_agent_strings_are_escaped_and_the_binding_is_there |
| R192 | The binding guarantee: the apply runs H's request set, from bytes read under... | 6, 24 | boxed e2e steps 3 and 5 |
| R193 | Proposal to render: a symlink swapped in mid-walk is refused, and nothing... | 2, 24 | test_a_racing_swap_never_escapes; boxed e2e step 6 |
| R194 | Render to click: an edit gives `plan-changed` and no write | 24 | boxed e2e step 5 |
| R195 | Click to apply: a re-proposal has no effect, since supersede touches only... | 11 | test_a_reproposal_never_touches_an_applying_plan |
| R196 | During the apply, edits have no effect: requests come from memory, the bundle... | 6, 24 | test_store_then_load_returns_the_approved_bytes; boxed e2e step 3 |
| R197 | The ledger and index can't be forged, because `state/` isn't box-writable | 15 | test_the_box_writes_only_where_it_may (`state/`) |
| R198 | S3 can't be planted, because the agent has no PutObject | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed (`s3:PutObject`) |
| R199 | A Hub force-push only makes the download fail (pinned sha, per-file sha256) | 6 | test_sha256_and_git_blob_oids; test_the_hero_has_oids_and_a_download_matches |
| R200 | A replay or a stale tab gets 409 (state machine, consumed log, nonce, CSRF... | 11, 12 | test_the_nonce_must_match_and_a_replay_is_refused; test_the_broker_end_to_end_over_http |
| R201 | Expiry counts 30 min from the render, not the proposal, and ends in `expired` | 11, 12 | test_expiry_counts_from_the_render (both files) |
| R202 | A forged approval (`status: applying` in the outbox, or an in-box... | 24 | boxed e2e step 8 |
| R203 | A fake UI or prompt in the box is harmless: it can't be reached from the... | 5, 15 | test_ui_refuses_on_the_agent_side; test_the_box_reaches_no_local_listener |
| R204 | Operator credentials stay in broker memory, and the session policy limits... | 9, 10, 15 | test_the_box_reads_no_canary (`/proc`); test_one_apply_reaches_only_its_deployment |
| R205 | Concurrent applies take the per-deployment lock; the second reports "applying" | 5 | the per-deployment lock under `private/locks/` (existing concurrency tests) |
| R206 | Kept as is: - bind 127.0.0.1 only; - the Host, Origin and Sec-Fetch-Site... | 17, 24 | existing `tests/local/test_ui.py`; test_planted_markup_never_runs_on_the_consent_or_playground_pages; boxed e2e step 4 |
| R207 | The token page moves to `private/ui-<port>.html`, and the broker never prints... | 12, 15 | test_cli_ui_on_a_tty_serves_and_keeps_the_token_out_of_argv; test_the_box_reads_no_canary (`private/ui-1.html`); test_the_box_cant_type_into_or_set_the_clipboard_of_the_outer_terminal (the token is absent from the relayed pty) |
| R208 | Every approval POST carries the plan's nonce; a consumed or superseded hash... | 11, 12 | test_the_broker_end_to_end_over_http |
| R209 | POSTs need `Sec-Fetch-Site: same-origin`; the error for a missing header... | 17 | test_a_post_without_sec_fetch_site_is_refused |
| R210 | The proxy's `Sessions` hold agent sessions only, and the MFA refusal goes... | 9 | test_connect_operator_is_called_only_from_approved; test_the_operator_session_never_outlives_its_apply |
| R211 | Agent strings render with `textContent` only, control and bidi characters are... | 2, 17 | test_everything_else_is_escaped_and_flagged; test_planted_markup_never_runs_on_the_consent_or_playground_pages |
| R212 | The header shows the boundary status (box type, srt version, policy hash... | 17, 23 | test_the_header_names_the_box_its_srt_and_policy |
| R213 | Approve is a button on a fully rendered card, never a keyboard default, and... | 17 | `type="button"`, no autofocus; test_planted_markup_never_runs_on_the_consent_or_playground_pages (no POST leaves the page) |
| R214 | `gpubox ui` and `gpubox approve` refuse inside a box with `agent-side` | 5, 13, 24 | test_ui_refuses_on_the_agent_side; test_approve_refuses_on_the_agent_side; boxed e2e step 8 |
| R215 | One broker per user, through `private/broker.lock`; a second `gpubox ui`... | 12 | test_a_second_gpubox_ui_attaches_to_the_running_broker |
| R216 | The page says "boundary off" when the agent is unboxed | 11, 12, 17 | test_an_unboxed_process_without_a_tty_is_labelled; `boundary_of_source` "off"; test_t2_e2e_cli's label assert (Task 24) |
| R217 | The docs and code agree on what the agent may do alone: - plan, status, logs... | 10, 23, 24 | test_real_agent_calls_are_refused_or_allowed_as_designed; boxed e2e step 4; design spec section 7 (Task 23) |
| R218 | Every "It can't" in §7 is a T0 or T2 assertion: assume the operator or chain... | 10, 15, 24 | test_the_agent_role_simulates_as_plan_observe_invoke; test_the_box_writes_only_where_it_may; boxed e2e steps 1, 4, 5, 7, 8 |
| R219 | Item 1: agents outside a box get the IAM split but no boundary | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R220 | Item 2: agent-written project files you run outside the box: tests, make... | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R221 | Item 3: the macOS gaps (N8, N9), until S2 and S3 pass | 21, 23 | test_the_macos_sentence_stays_until_s2_and_s3_pass |
| R222 | Item 4: box escapes. srt is a beta research preview, and gpubox pins its... | 18, 23 | README list; doctor's `srt-version` check |
| R223 | Item 5: human error and social engineering, including N19, and running... | 13, 23 | test_the_sign_in_warning_is_on_the_page_in_approve_and_in_the_skill; README; setup's absolute `approve` path |
| R224 | Item 6: spend inside approved plans: keep-warm until the window ends (no end... | 23 | README list (spend inside approved plans) |
| R225 | Item 7: deployed code runs as `gpubox-runtime`, which reads the whole bucket.... | 23 | README list (`gpubox-runtime` reads the whole bucket) |
| R226 | Item 8: confidentiality inside the account (endpoint metadata, logs, the... | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R227 | Item 9: the agent's session can leave the machine and works until 15 min... | 23 | README list (the session off the machine, 15 minutes) |
| R228 | Item 10: other admins of the account | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R229 | Item 11: TA1 broken, by browser automation or computer use | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R230 | Item 12: the terminal emulator (escape-sequence bugs, hyperlinks, titles) | 15, 23 | test_clipboard_sequences_never_pass_however_they_are_split; docs |
| R231 | Item 13: `/tmp/claude` stays box-writable | 23 | test_the_readme_lists_every_8_1_item_and_the_honest_count (README "What it doesn't cover") |
| R232 | Item 14: credentials kept in the project are readable by the agent | 19, 23 | test_credential_shaped_files_are_found_without_following_links; docs |
| R233 | Item 15: the box home persists between sessions; `--fresh` starts clean | 15, 23 | test_fresh_starts_from_an_empty_home; docs |
| R234 | §8.2's "Why each qualifier is there" rationale stays with the claim | 23 | design spec keeps 8.2's rationale (docs review) |
| R235 | TA5: T2 proves trust-policy Deny and `aws:PrincipalArn` in the test account... | 10 | test_the_operator_trust_denies_a_principal_in_both_lists |
| R236 | Today's bypasses 1–15 are each closed: - 1–3: C1 plus the two Denies (R39... | 10, 15, 24 | the 10.1-1, 10.2-1 and 10.2-2 probes |
| R237 | N12: the UI binds 127.0.0.1 only, and the public IPv4 is denied (R27) | 1 | test_the_public_ipv4_goes_to_denied_resolved_addresses; the existing 127.0.0.1 bind test |
| R238 | N14: one slot per (deployment, command), at most 3 pending, supersede only on... | 4, 12 | test_a_proposal_round_trips_through_one_slot; test_a_fourth_pending_plan_is_too_many_pending; test_a_proposal_loop_renders_at_most_once_per_ten_seconds |
| R239 | N16: consent shows the model ID; the residual is documented | 17 | test_every_request_is_listed_by_full_name (model ID); docs |
| R240 | N19: the skill and the consent page say "never approve an AWS sign-in the... | 23 | test_the_sign_in_warning_is_on_the_page_in_approve_and_in_the_skill |
| R241 | N22: when the agent exits, `gpubox agent` lists any new `.claude/` dirs in... | 15 | test_new_claude_dirs_are_listed |
| R242 | N24 and TA2: the browser is the main approval path, setup prints the absolute... | 18, 19 | test_host_checks (`gpubox-on-path`); test_setup_records_the_box_hides_keys_imports_and_says_what_the_agent_sees (`approve`) |
| R243 | N7 on macOS (unknown): the broker's pty relay and the input flush are the fix | 21 | macos_s2_s3.py and the Mac run of test_box_tty.py (S2) |
| R244 | N9: setup detects keychain-backed helpers and reports "partial", recommending... | 18, 21 | test_keychain_backed_helpers_are_found; doctor's `keychain-helper` check |
| R245 | Rules for every test: - no mocks, Stubber, moto or fake responses; - real... | all | Global Constraints; every task's tests |
| R246 | Positive-control rule. Every "the box can't" probe first runs unboxed, under... | 15, 20, 24 | test_box_contract.py's unboxed controls; the Docker test's unboxed run; boxed e2e step 1 |
| R247 | 10.1-1a `test_box_contract.py`: a real srt, the generated policy, a `python... | 15 | test_the_box_reads_no_canary (a planted canary in the real home, through both spellings; nothing under ~/.aws is opened) |
| R248 | 10.1-1b: real listeners on TCP 127.0.0.1, a `/tmp` unix socket... | 15 | test_the_box_reaches_no_local_listener |
| R249 | 10.1-1c, writes. Pass when these fail: `.git/hooks`, `.envrc`... | 15 | test_the_box_writes_only_where_it_may |
| R250 | 10.1-1d: with Docker present, the same write probes run in the devcontainer... | 20 | test_the_read_only_binds_hold_in_a_container |
| R251 | 10.1-1e, a manual macOS run: open and write another `/dev/ttys*`, and read a... | 21 | tests/manual/macos_s2_s3.py |
| R252 | 10.1-2 `test_box_tty.py`: a real broker on a real pty. Pass: TIOCSTI doesn't... | 15 | test_the_box_cant_type_into_or_set_the_clipboard_of_the_outer_terminal; test_pending_input_is_flushed_at_exit |
| R253 | 10.1-3 `test_exchange.py`: a standalone `gpubox ui` broker with... | 12 | tests/local/test_exchange.py |
| R254 | 10.1-4 `test_confinement.py`: symlinked `app/`, `gpubox.toml` and parent, a... | 2, 3 | tests/unit/test_confinement.py |
| R255 | 10.1-5 `test_human_side_writes.py`: with symlinks planted, every broker write... | 4 | tests/unit/test_human_side_writes.py |
| R256 | 10.1-6 `test_template_p6.py`. Pass: - the agent Allow set equals the golden... | 8 | tests/unit/test_template_p6.py |
| R257 | 10.1-7 `test_agent_side_cli.py`: with `GPUBOX_SIDE=agent`, `deploy` exits 3... | 5, 15 | tests/local/test_agent_side_cli.py; test_the_same_holds_in_the_real_box_with_the_hint_unset |
| R258 | 10.1-8 `test_launcher_env.py`: seed `AWS_*`, `SSH_AUTH_SOCK`, `DBUS_*`... | 15 | tests/local/test_launcher_env.py |
| R259 | 10.1-9 `test_plan.py` and `test_sagemaker_render.py`: `HASHED` covers... | 6, 16 | tests/unit/test_plan_binding.py; tests/unit/test_warm_window.py |
| R260 | 10.1-10 `test_sagemaker_teardown.py`: for `chat-a1b2c3`, ledger records for... | 7 | test_a_prefix_lint_would_have_let_the_sibling_through; test_a_foreign_record_refuses_the_plan |
| R261 | 10.1-11 `test_operator_paths.py`: an AST scan shows `connect_operator` is... | 9 | test_connect_operator_is_called_only_from_approved |
| R262 | 10.1-12, with M1b: `-e .`, a local path, a VCS URL, an index line and an... | M1b | no vendoring in P6; recorded by Task 23 |
| R263 | 10.1-13 `test_ui_browser.py`: `<script>` and `<img onerror>` in... | 17 | test_planted_markup_never_runs_on_the_consent_or_playground_pages |
| R264 | 10.1-14 `test_consent_display.py`: for every request kind, and with 200 files... | 17 | test_the_terminal_and_the_page_list_exactly_the_requests; test_long_lists_show_a_head_and_the_rest |
| R265 | 10.2-1 `test_t2_p6_iam.py`, the simulator: every operator action plus the... | 10 | test_the_agent_role_simulates_as_plan_observe_invoke |
| R266 | 10.2-1, real denied calls, each AccessDenied rather than a validation error... | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed |
| R267 | 10.2-1, allowed calls: DescribeStacks, ListEndpoints, GetServiceQuota... | 10 | test_real_agent_calls_are_refused_or_allowed_as_designed; test_existence_is_an_exact_key_compare |
| R268 | 10.2-1, trust: the conduit assumes with tags, and the agent and an... | 10 | test_the_operator_trust_denies_a_principal_in_both_lists |
| R269 | 10.2-2 `test_t2_p6_boxed_e2e.py`: 1 × ml.c6i.xlarge, about 65 min and $0.22.... | 24 | test_the_boundary_holds_end_to_end_in_the_real_box |
| R270 | 10.2-2 step 1: box probes, then AWS bypasses (the 10.2-1 list, ada and IMDS)... | 24 | boxed e2e step 1 (the credential helper run with the real HOME, after its unboxed control) |
| R271 | 10.2-2 step 2: `gpubox init fastino/gliner2-base-v1`, then `deploy --json`... | 24 | boxed e2e step 2 |
| R272 | 10.2-2 step 3: the harness reads the token and GETs `/api/consent`, checking... | 24 | boxed e2e step 3 |
| R273 | 10.2-2 step 4: `ready`, then `invoke` returns 200. Direct... | 24 | boxed e2e step 4 |
| R274 | 10.2-2 step 5, TOCTOU: propose, read, edit again, approve. Pass... | 24 | boxed e2e step 5 |
| R275 | 10.2-2 step 6, confused deputy: `app` is a symlink to a canary dir. The... | 24 | boxed e2e step 6 |
| R276 | 10.2-2 step 7, no wake: there is no wake alarm, and the IC idles to 0 copies... | 24 | boxed e2e step 7 |
| R277 | 10.2-2 step 8, forgery: an outbox `status: applying`, an in-box `approve`... | 24 | boxed e2e step 8 |
| R278 | 10.2-2 step 9: approve `down`; the receipt is produced and the reaper finds... | 24 | boxed e2e step 9 |
| R279 | 10.2-3 `test_t2_p6_warm_window.py`: 1 × c6i, about 35 min and $0.12, with a... | 16 | test_the_window_ends_a_deployment_under_traffic |
| R280 | 10.2-4 `test_t2_p6_instance_cap.py`, $0: an off-list type is AccessDenied... | 10 | test_the_cap_refuses_only_the_type |
| R281 | 10.2-5 `test_t2_p6_session_policy.py`, $0: a session scoped to A gets... | 10 | test_one_apply_reaches_only_its_deployment |
| R282 | 10.2-6 `test_t2_p6_doctor.py`, $0: the human-side `doctor` says `on`, and... | 18 | test_doctor_on_both_sides |
| R283 | 10.2-7, updates to existing tests: - `test_t2_bootstrap`: `AgentRoleArn` and... | 10, 24 | `test_t2_bootstrap` and `test_t2_scaling_iam` (Task 10); the T2 suite (Task 24) |
| R284 | S1, this devbox (after the install) and a Mac: done on Linux (part 1); macOS is S2/S3 | 1, 15 | docs/spikes/2026-10-12-p6-spikes-part1-results.md; Task 1's port (test_box_policy.py); Task 15's real-box tests |
| R285 | S2, Mac: does the TUI work with `allowPty` off? If it needs `allowPty`, can a... | 21 | S2 (Mac) |
| R286 | S3, Mac: can a boxed process read keychain items through securityd, and can... | 21 | S3 (Mac) |
| R287 | S4, T2, about $0.12 (= 10.2-3), later: does Min = Max = 0 scale to 0 under... | 0, 16 | test_s4_s5_s8_warm_window_no_wake_and_session_policy; test_the_window_ends_a_deployment_under_traffic |
| R288 | S5, T2, inside 10.2-2 step 7, later: with no alarm and Max 1, does an invoke... | 0, 24 | test_s4_s5_s8_warm_window_no_wake_and_session_policy; boxed e2e step 7 |
| R289 | S6, T2, $0 (= 10.2-1): done (part 1); again on the 0.8 stack | 10 | tests/aws/test_t2_p6_iam.py |
| R290 | S7, T2, $0 (= 10.2-4): done (part 1); again on the 0.8 stack | 10 | tests/aws/test_t2_p6_instance_cap.py |
| R291 | S8, inside S4, later: does the session policy fit, does... | 0 | test_s4_s5_s8_warm_window_no_wake_and_session_policy (S8) |
| R292 | S9, a Docker plus VS Code host, $0: do the read-only binds hold, and does the... | 20 | Task 20 Step 7 (S9 by hand) |
| R293 | B1 (S): the stack (agent role, trust Deny and TagSession, trims, cap... | 8, 10 | B1 |
| R294 | B2 (M): `connect_agent` and `connect_operator`, the session name, tags and... | 9, 10 | B2 |
| R295 | B3 (M): the state split, side detection, agent-side refusals and the lock... | 5 | B3 |
| R296 | B4 (M): the exchange (no-follow capped reads, adoption, render, pending... | 4, 11, 12 | B4 |
| R297 | B5 (M): safe reads (rules 1–5) on every human-side read, plus escaping, in a... | 2, 3, 4 | B5 |
| R298 | B6 (L): the broker: - `agent setup`, `agent -- <cmd>`; - the policy... | 1, 14, 15, 19 | B6 |
| R299 | B7 (M): the UI (consent fields, banner, badges, raw toggle, nonce, agent... | 12, 17, 23 | B7 |
| R300 | B8 (S): `gpubox approve`, in `cli.py` and `consent.py` | 13 | B8 |
| R301 | B9 (M): wake default and warm window (no alarm, two actions, `warm_s` hashed... | 16 | B9 |
| R302 | B10 (S): the `down` name lint, in `target.py` and `teardown.py` | 7 | B10 |
| R303 | B11 (M): `doctor` on both sides, in `cli.py` and a new `box/probes.py` | 18 | B11 |
| R304 | B12 (S): the devcontainer recipe (binds, config hash), in a new... | 20 | B12 |
| R305 | B13 (S): skill, specs and docs (§11.4) | 23 | B13 |
| R306 | B14 (L): the T0 and T2 tests (§10), in `tests/local`, `tests/unit`... | all, 24 | B14 |
| R307 | B1, B2 and B10 may land first. They make the IAM split real but aren't yet a... | 7, 8, 9 | task order: the IAM split lands before Tasks 11 to 15, and no boundary claim before Task 23 |
| R308 | The stack updates in place: `gpubox` keeps its RoleName and isn't replaced... | 8, 10, 24 | in-place stack update through `aws_stack`; `stack_parameters` restores; the T2 suite |
| R309 | A new CLI on an old stack runs in legacy mode with the "boundary off" banner... | 9 | test_a_stack_without_agent_role_arn_is_legacy_mode |
| R310 | On first run, state migrates by atomic renames: `deployments/` and... | 22 | test_migration_moves_the_old_layout_and_supersedes_pending; test_migration_waits_for_an_old_apply; test_an_old_cli_after_migration_is_state_split |
| R311 | Existing deployments keep their wake alarm and act as traffic wake with no... | 16 | test_a_legacy_start_removes_the_wake_path_first; test_a_default_deploy_over_a_legacy_deployment_deletes_its_wake_path; status's `legacy-wake` warning |
| R312 | `bootstrap print` suggests `[profile gpubox-agent]` instead of `[profile... | 8, 18 | `bootstrap print`'s `[profile gpubox-agent]` (test_bootstrap_print); test_a_leftover_operator_profile_is_found |
| R313 | The `aws_stack` fixture updates the kept stack in place, and the stack is... | 10 | `stack_parameters`; the existing `aws_stack` fixture |
| R314 | `docs/specs/2026-10-11-gpubox-design.md`: §7 (Identities, Credentials... | 23 | Step 6 |
| R315 | `docs/specs/2026-10-11-gpubox-interfaces.md`: stack parameters and outputs... | 23 | Step 6; test_every_error_code_is_in_interfaces_section_2 |
| R316 | `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md`, its S4 | 23 | Step 6 |
| R317 | `skills/gpubox-deploy/SKILL.md`: run `doctor` first; ask for approval only... | 23 | test_the_skill_follows_the_p6_flow; test_the_skill_relays_consent_and_never_approves; test_the_skill_follows_the_p6_flow (the agent proposes `gpubox start`; the human approves) |
| R318 | `docs/verification.md` and `README.md`: the claim, the honest limits, the SSH... | 23 | README sections; `docs/verification.md` "P6 in practice" |
| R319 | On main: product-decisions lines 28–33, and market-fit 293, 318 and 358 (=... | 23 | Step 7 |
| R320 | Critic item 1, IAM: `DescribeLogGroups` and `ListInferenceProfiles` on "*"... | 8 | R110, R117, R120, R122, R124, R154 |
| R321 | Critic item 2, the session policy: exact names; no claimed narrowing of... | 7, 9, 23 | R133, R134, R176 |
| R322 | Critic item 3, the box policy: real-home and outside-home credential denies... | 1 | R22 to R35, R45 |
| R323 | Critic item 4: N17–N22 fixed or listed, N8 corrected, 5.3 scope widened... | 1, 2, 4, 15, 17, 23 | R22, R26, R28, R32, R63, R164, R165, R211, R240, R241 |
| R324 | Critic item 5, the claim: qualified "can't scale", Bedrock spend named... | 23 | R17, R87 |
| R325 | Critic item 6, tests: positive controls; the no-wake step at 0 copies with... | 10, 12, 15, 17, 24 | R246, R253, R256, R263, R268, R270, R276 |
| R326 | Critic item 7, setup: Node ≥ 22.12, no ripgrep on AL2023, the SSH steps... | 15 | R52, R53, R77 |
| R327 | Critic items 8–9, questions and citations: no build item. The plan should... | plan | main's line numbers in each task's Files list |
| R328 | Critic "Not resolved", each needing a spike result or check before the plan... | 0, 1, 8, 16 | each unresolved point is gated by a spike table |
| R329 | The Review end note's unverified points: the srt all-domains spelling (S1)... | 0, 1, 20 | S1's spelling, S9's binds, S8 and S5 |
| R330 | T1 (high), deny-all reads, flagging project keys, readable trees, item 14 | 1, 15, 18, 19, 23 | R22, R23, R36, R88, R232, R247 |
| R331 | T2 (high), devcontainer binds, hash and label, `.devcontainer` denyWrite | 1, 20 | R25, R81, R82, R292 |
| R332 | T3 (high), browser first, absolute path, doctor warning | 13, 18, 19, 23 | R66, R223, R242 |
| R333 | T4, rule 5's exception | 4 | R34, R171, R255 |
| R334 | T5, C8 applied to srt | 1, 15 | R46, R258 |
| R335 | T6, the `NotResource` Denies | 8, 10 | R119, R256, R265 |
| R336 | T7, 900 s sessions refreshed every 5 min, `AgentSourceIps` | 8, 14, 23 | R147, R148, R227 |
| R337 | T8, one plan at a time, cost first, 3 per box | 12, 17 | R70, R174, R188, R264 |
| R338 | T9, ASCII names | 2 | R167 |
| R339 | T10, `--fresh` | 15 | R55, R233 |
| R340 | T11, the proxy and socat in 1.4, TA3 and C8 | 1, 15, 18 | R46, R222 |
| R341 | T12, not protected | 23 | R220 |
| R342 | C1 (high), the claim rewritten | 23 | R17, R220 |
| R343 | C2, "small request and logging charges" | 8, 23 | R17, R119 |
| R344 | C3, the file-list-and-hash sentence | 23 | R17 |
| R345 | C4, the doctor clause and the 8.3 bullets | 18, 23 | R19, R89 |
| R346 | C5, the claim waits for S4 and S5; the macOS sentence | 23, 24 | R17, R18, R288 |
| R347 | C6, wording in 1.6, 4.2, 3.2 and Q1 | 23 | docs only |
| R348 | X1 | 7 | R260 |
| R349 | X2 | 8 | R256 |
| R350 | X3 | 15 | R249 |
| R351 | X4 | 24 | R272 |
| R352 | X5 | 17 | R264 |
| R353 | X6 | 15 | R258 |
| R354 | X7 | 2 | R254 |
| R355 | X8 | 17 | R263 |
| R356 | X9 | 10 | R280 |
| R357 | X10 | 15 | R247 |
| R358 | U1 (high), the `~/.claude` import | 19 | R12 |
| R359 | U2 (high), the per-distro preflight, ripgrep, 7–9 actions | 1, 15, 23 | R52, R53, R56 |
| R360 | U3, open egress | 1 | R16, R98 |
| R361 | U4 (changed), failure rows that name the fix; image builds in a... | 23 | R99 |
| R362 | U5, "Will others call this?" | 16, 17 | R5, R73 |
| R363 | U6 (declined), no stop without a click (Q14) | 11, 12 | R15 |
| R364 | U7, `approve` as the SSH default | 13, 23 | R77 |
| R365 | U8, one macOS path | 21, 23 | R18 |
| R366 | U9, setup output for IDE agents | 19, 20 | R79 |
| R367 | U10, the 2.8 rows and cleanup | 4, 23 | R35, R99, R171 |
| R368 | The performance review's "explicit wake in `gpubox ui` and the proxy … lands... | 17 | test_the_window_selector_renders_again_and_supersedes (the Start button files a `start` proposal) |
| R369 | Scale presets with max > 1 (M1b) break §3.6's "MaxCapacity 1" premise and the... | M1b | recorded in the design spec by Task 23 (cost at min and max scale, the pick hashed) |
| R370 | One runtime role in M1b: the docs say "no egress", never "no credentials", in... | 23 | README and spec wording ("reads the whole gpubox bucket", "no egress") |
| R371 | Local vendoring at `plan`, and own-image builds, run in rule 6's... | M1b | as R173 |
| R372 | The 3-type allowlist stays as the `AllowedInstanceTypes` default, and... | 8, 10 | test_create_endpoint_config_is_capped_with_spike_ds_deny_shape; test_the_cap_refuses_only_the_type |
| R373 | M1c `gpubox train`, which comes after P6, needs training-job writes that the... | 10 | test_the_agent_role_simulates_as_plan_observe_invoke (`sagemaker:CreateTrainingJob` denied) |
| R374 | The `down` name lint (§5.4 step 2) leaves out `gpubox-<id>-warm-until` and... | 7, 16 | test_a_deployments_own_down_plan_passes (the window names); test_down_deletes_the_window_before_the_target; test_every_down_slot_has_one_phase_and_the_window_stops_with_billing |
| R375 | 10.2-6 "drops the home deny", but deny-all reads have no separate home deny.... | 18 | test_a_loosened_policy_is_caught (adds the account home to `allowRead`) |
| R376 | Every "0.7", "≥ 0.7" or "bootstrap 0.6" in §2.2, §2.7, §2.8, §3, §11.3 and... | 8, 10, 24 | test_outputs_and_version; `test_t2_aws` asserts `0.8-draft`; the T2 suite |

## Self-review (2026-10-12)

- **Spec coverage:** every section of the design maps to a task (the table above). Three requirements are deliberately outside P6: R173, R262 and R371 (vendoring, M1b), R369 (scale presets, M1b), and R155's minting (M2). Task 23 writes them into the spec, so M1b and M2 inherit them. The design's "patch `devcontainer.json`" (R79) became a dedicated `.devcontainer/gpubox/` recipe. Its "drops the home deny" (R375) became "adds the home to `allowRead`" (decisions table).
- **Placeholders:** none. The steps that edit prose (Task 23 Steps 6 and 7) give the replacement text or the exact facts. Every code step has its code.
- **Type consistency, checked across tasks:** Tasks 4, 14, 15, 18, 19, 20 and 24 use `BoxLayout` properties (Task 1, `run` included). Tasks 18, 20, 21 and 23 use `BoxRecord(box_id, kind, roots, policy_sha256, created_at, config_sha256, mounts, hidden, extra_env, bedrock, agent)` (Tasks 3 and 15). Tasks 18, 21 and the box tests use `launcher.box_spec`, `box_argv(node, policy, cmd, *, dist)`, `preflight.HostFacts`, `srt_dist`, `srt_seccomp`, `ripgrep_spec` and `native_agent` (Task 15). Tasks 15, 18 and 24 use `tests.local.box_runtime.require_box() -> Runtime` with `.env()`. Task 16 uses `teardown.STOP_BILLING` (Task 7). Tasks 16 and 24 use `targets.deploy_choices` and `AppConfig.wake_set` (Task 6). Tasks 23 and 24 use the consent item's flat keys plus `view` (Tasks 12 and 17). Tasks 12, 13, 23 and 24 use `consent.APPROVE_AT` and the needs-approval fields (Task 11). Tasks 20 and 21 extend `broker.boundary_for`, `boundary_of_source` and `source_text` (Tasks 12 and 17). Tasks 23 and 24 read `render.WINDOW_ENABLED` and `WAKE_START_HOLDS_AT_ZERO` (Task 16) and `config.WAKE_DEFAULT` (Task 6). Task 23 reads `macos.S2_PASSED` and `S3_PASSED` (Task 13) and `devcontainer.S9_PASSED` (Task 20). The T2 files use `t2.operator` and `t2.agent` (Task 9) and `assert_scaling_armed(..., wake=)` (Task 24).
- **Review Focus:** each of the five lines has its pinning test in the owning task (Tasks 9, 12, 14, 15 and 22).
- **Gates:** S1, S6 and S7 are done (part 1) and ported, with no branch left. Every other spike result changes a named constant or text in the task it gates. S2 and S3 gate Tasks 13 and 21. S4 and S5 gate Tasks 0, 6, 16, 23 and 24. S8 gates Tasks 0, 9 and 10. S9 gates Tasks 20 and 23. Each constant starts fail-safe. Task 23's tests hold it to its committed evidence file, so neither the code nor the README can run ahead of a spike result.
- **Account info:** the plan and its test code carry no account ID, `.env` value or home path. Prose writes `<test-account>`, `<admin test profile>` and `<home>`. T0 code writes the allowlisted `123456789012`. Spike and T2 code read `tests.testenv`/`harness.ACCOUNT` at runtime. Spike evidence goes through the by-value redactor. `tests/unit/test_no_account_info.py` passes on this file.
- **What needs a person:** S2 and S3 need a Mac (Task 21, Step 6). S9 needs a Docker and VS Code host (Task 20, Step 7). The controller runs the T2 tests (Tasks 0, 10, 14, 16, 18 and 24) when no other session uses the account. It needs the human's go-ahead for spend beyond Q12's $0.35 (Task overview).


## Plan review notes (2026-10-12)

This plan applies the review's 82 findings in place: every blocker and major, and the minors. It declines one finding and applies one in part. These are the reasons:

- **Finding 27 (R308: re-fetch the change set at execute time and refuse a swapped one): declined.** gpubox uses no CloudFormation change sets for a deployment. An apply makes direct SageMaker, Application Auto Scaling, CloudWatch and S3 calls built from the approved plan's own requests. An admin updates the `gpubox` stack outside any consented plan (`gpubox bootstrap print`). There is no change-set ID that could be swapped between consent and execute. R308 asks that what runs is what was approved. Three things give that: the approval's re-render and hash check in `_approved` (`plan-changed`, Task 6), the bundle snapshot the apply uploads (Task 6), and the exact-name lint on `down` (Task 7). Task 24 step 5 proves them in AWS (TOCTOU: no new bundle object, an unchanged ledger). R308's coverage row keeps its in-place stack update meaning for the T2 stack hook (Task 10).
- **Finding 6 (tests and doctor touch the real home), against finding 58 (plant a test-owned canary in the real home): applied where they don't conflict.** Doctor's tests point `doctor.account_home` at a temp home reached through a symlinked spelling, and they plant the canary there. Doctor reads no file under the account home, except the AWS config that botocore itself reads (`$AWS_CONFIG_FILE`, else `$HOME/.aws/config`, which T0 points at a temp `HOME`). Finding 6's "only stat" in full would drop R88's leftover `[profile gpubox]` warning, which needs that file's text. The real-box contract test follows finding 58. Its real-home canary is a file that the test creates in the real home and then removes, reached through both spellings of that home. No test opens anything under `~/.aws`. A temp home there would only show srt denying `/tmp`, not the real home with the agent's carve-outs beneath it.
- **Order:** Task 23 now sits and runs after Task 24 (finding 81). Task 22 runs right after Task 5 (finding 52). The README's 8.2 claim needs Task 24's `docs/spikes/p6/boxed-e2e.json` as well as S4's evidence. That means a failing end-to-end run can't leave the claim published.

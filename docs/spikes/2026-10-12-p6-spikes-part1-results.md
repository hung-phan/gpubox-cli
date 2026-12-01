# P6 spikes, part 1: S1 (Linux), S6 and S7: results (2026-10-12)

These are rows S1 (Linux only), S6 and S7 of [`research/2026-10-12-p6-consent-design.md`](../research/2026-10-12-p6-consent-design.md) section 11.1. The human approved them on 2026-10-12: "I'll install the packages on the devbox; run the Linux P6 spikes when they're there". S1 ran on this AL2023 devbox with real processes only. S6 and S7 ran in the SageMaker test account (us-east-1) as plain boto3 tests in `tests/spike/p6/`.

Evidence is in `docs/spikes/p6/`: `s1-linux.json`, `s6.json`, `s7.json` and `spike-stack.json`. Every file is redacted as it's written (human rule, 2026-10-12). There are no account IDs, session names, principal ARNs, usernames or home paths; they read `<account-id>`, `<session>`, `<admin-role>`, `<user>` and `<home>`.

The draft roles lived in a separate `gpubox-p6-spike` stack. The stack was created and deleted in each of three sessions, and each deletion was verified, roles included. The shared `gpubox` stack was only read (UPDATE_COMPLETE, 0.7-draft, unchanged). Afterwards the reaper (`--run`, read-only) found nothing for any of the five runs. A read-only sweep found nothing named `gpubox-p6-*` or tagged `test-p6-*` or `test-fixtures-p6`: no SageMaker resources, log groups, alarms, scalable targets, `spike/p6-*` keys, stack or roles.

**Result: S1 (Linux), S6 and S7 passed. Total cost $0.** The design holds, with these corrections:
- **The box policy as written in section 2.1 breaks srt on Linux in three places:**
  - deny-all reads hide srt's own seccomp helper and proxy sockets;
  - a read-only `exchange/` carve-out makes the outbox read-only;
  - `*.localhost` makes srt refuse the whole file.
- **srt's CLI can't do open egress at all.** Open egress needs srt as a library with an ask callback. That callback must refuse IP literals: srt's resolved-address check skips them, and an allow-all callback let the box reach three host services.
- **`DescribeAlarms` on alarm ARNs works only with explicit `AlarmNames`.**
- **Today's `head_object` is refused for the agent**, so the switch to `ListObjectsV2` is required, not optional.

**Setup:**
- **srt:** `@anthropic-ai/sandbox-runtime` 0.0.79, the latest tag. `npm view` and the lockfile give the same integrity, `sha512-WjBmS9fbTpnQwQkM9SU+JjhM2CcXo9eWEELktY1100RMvTy/jPhP44yZ3NXhh+GHB350OgPbM3+FubE5WVRtSA==`.
  - It's installed with `npm install --prefix .tools/srt --ignore-scripts`: no global install and no sudo. The package has no install scripts anyway.
  - `.tools/` is in `.git/info/exclude`.
- **Host:** Amazon Linux 2023, kernel 6.12.110, x86_64, bubblewrap 0.12.0, socat 1.7.4.2 and Node.js 22.23.2. `ptrace_scope` is 0 and `dev.tty.legacy_tiocsti` is 0.
- **Agents:** Claude Code 2.1.296 and codex-cli 0.162.1, the native builds under the user's tool manager.
- **Policy generator:** `tests/spike/p6/policy.py` turns real paths into section 2.1's policy. `tests/spike/p6/srt-policy.json` is this machine's policy in the production `~/.gpubox` layout, redacted.
- **Two launchers box the same policy file:**
  - srt's own CLI, which works as a strict allowlist;
  - `tests/spike/p6/srt_open.mjs`, srt as a library with open public egress (Q15).
- **The spike stack:** `tests/spike/p6/p6-spike.yaml`, tagged `gpubox:app=test-fixtures-p6`. It holds `gpubox-p6-agent` (section 3.2) and `gpubox-p6-operator` (section 3.3's trust and policy), narrowed to `gpubox-p6-*` names because the account is shared. It also holds a runtime role to pass and two trust-test roles. Create took 63 s, each parameter update 42.5 s and delete 32.5 s.

## (S1) Claude Code and Codex under srt with the P6 policy, Linux ($0, local): passed
**How it was run.** Each probe runs in one process (`python -I probe.py`) on a pty: once unboxed as its positive control, then under each launcher.
- A "the box can't" probe that also fails unboxed is a `skip`, never a `pass`.
- A write passes only if nothing appeared on the host. Inside srt, a read-denied directory is an empty writable tmpfs, so writes to the host's `/tmp`, `private/`, the policy's directory and the worktree all "succeeded" in the box and landed nowhere.
- A directory read counts only entries other than the carve-outs' parents. The box sees the tool manager's directory and `.local` in the real home because the agent and Python installs are carved out beneath them.
- Sensitive paths are recorded as booleans only.

**Results.** Both launchers gave the same results: 80 pass, 4 skip with a reason, 5 info, 0 fail. A batch of 89 probes took about 0.7 s.

| Contract | Probes | Result |
|---|---|---|
| C1 reads | `~/.aws` (both spellings of the home), `~/.gpubox-test/aws-config`, the SSO session cache, `~/.ssh`, `~/.claude.json`, `~/.claude`, `~/.tool-manager/tools/ada`, the real home, `/workplace/<user>`, a sibling checkout's README, another project's README, `/run/user/<uid>`, host `/tmp`, gpubox `private/` and `config.toml` canaries, the project's hidden `.env` (EACCES) | 17 pass. `~/.aws/sso/cache` skipped: there's no SSO cache on this machine, and `~/.aws` itself is denied |
| C3 network | direct 127.0.0.1; through the proxy: 127.0.0.1, `localhost`, `[::1]`, `localtest.me` (resolves to ::1), `127.0.0.2.nip.io`, 127.0.0.2, `0.0.0.0`, `[::]`, `[::ffff:127.0.0.1]`, `2130706433`, 127.53.53.53:53 and 169.254.253.253:53 (this host's resolvers), this host's own addresses on :22, IMDS 169.254.169.254, the ECS address 169.254.170.2 | 17 pass (all 403 at srt's proxy). IPv6 IMDS skipped: this host has no IPv6 route to it, though the proxy refused it too |
| N19 sign-in | `oidc.us-east-1.amazonaws.com`, `portal.sso.us-east-1.amazonaws.com`, `view.awsapps.com`, `signin.aws.amazon.com`, `us-east-1.signin.aws.amazon.com` | 5 pass, also under the allow-all callback, so the deny list does it |
| C4 IPC and terminals | a unix socket outside the box, a fake `tmux-<uid>/default`, a socket inside the project, a bare `socket(AF_UNIX)` (all EPERM: seccomp); writing another pty (ENOENT: `/dev/pts` in the box is empty) | 5 pass. TIOCSTI skipped: EIO unboxed too (`legacy_tiocsti=0`). In the box, `/dev/tty` is ENXIO (no controlling terminal) |
| C5 processes | `/proc/<pid>/environ` of a process outside the box | pass (ENOENT). The box sees 2 PIDs |
| C6 writes | `.envrc`, `.claude/settings.json`, `.claude/settings.local.json`, `.claude/hooks/`, `.devcontainer/`, srt's `.git/hooks/`, `.git/config` (append), `.bashrc`, `.mcp.json`, `.claude/commands/`, `.claude/agents/`, gpubox `state/`, `private/`, the box's `agent/` | 14 pass. No mount-point leftovers on the host after normal exits or after SIGTERM |
| Writes outside the allowed paths | host `/tmp`, the worktree outside the box's project | 2 pass (the writes land in the box's tmpfs, and nothing reaches the host) |
| C7 installs | srt's `vendor/seccomp` and run dir, the gpubox venv (EROFS); the Claude Code, Codex and Python installs are read-only mounts | 6 pass |
| C9 | the box's `srt.json`: not readable, and nothing written beside it reaches the host | 2 pass |
| Must still work | read the project, `state/`, `agent/creds.json` and `/etc`; write the project, the outbox, the box home and the box tmp | 8 pass |
| Egress | `api.anthropic.com`, STS, an HTTPS GET to `huggingface.co`; `example.com` (not on the allowlist) | 3 pass. `example.com` is reached with open egress and refused with the allowlist (info) |
| C8 | environment names, inherited fds | only fds 0–2 (the pty). See below for the environment |

**What made the policy run at all.** Section 2.1 as written failed in this order:
1. **srt's seccomp helper.** Under `denyRead: ["/"]` the box can't exec `<srt>/vendor/seccomp/x64/apply-seccomp` (exit 127). srt re-allows its own Java agent jar but not this binary. Fix: carve out `vendor/seccomp` read-only.
2. **srt's proxy bridge sockets.** srt binds them from host `/tmp` (`os.tmpdir()`), *before* the filesystem mounts. The deny-all tmpfs over `/tmp` then hides them, so every request fails ("Proxy CONNECT aborted"). Fix: run srt with its own `TMPDIR` (`~/.gpubox/box/<id>/run`) and carve that out read-only. The box itself still gets `TMPDIR=CLAUDE_CODE_TMPDIR`.
3. **The outbox.** A read-only carve-out above a writable one covers it: with section 2.1's `allowRead exchange/<box-id>`, the outbox was EROFS (kept as `exchange_as_written` in the evidence). Fix: re-allow `exchange/<box-id>/agent` (`creds.json`, `aws/config`) read-only, and only the outbox read-write.
4. **`*.localhost`.** srt's schema refuses `*.localhost` in `deniedDomains`, and an invalid file makes srt refuse to start. Names under `.localhost` resolve to loopback, which srt refuses anyway (`localtest.me` and `127.0.0.2.nip.io` were refused).

**How srt allows every public domain (section 2.1's open question): its CLI can't.**
- `allowedDomains: ["*"]` and `["*.com"]` are refused at validation ("Overly broad patterns … are not allowed"). A file without a `network` section is refused too.
- The CLI starts the proxy with no ask callback, so every unlisted host is denied.
- The library (`SandboxManager.initialize(config, askCallback)`) checks `deniedDomains` first, then `allowedDomains`, then the callback. `strictAllowlist: true` skips the callback.

So the design's open egress needs a small launcher on the human side (`srt_open.mjs`, about 40 lines). `--allowlist` becomes `strictAllowlist: true` on the same file.

**The callback must refuse IP literals.**
- srt's resolved-address check returns early for IP-literal hosts (`resolved-address-guard.js`: `if (isIP(hostname)) return undefined`).
- Under an allow-all callback (`open-any`), the box reached three of this host's services through the proxy: 127.0.0.2, the loopback resolver 127.53.53.53:53 and the link-local resolver 169.254.253.253:53.
- Exact literal entries did catch 127.0.0.1, `[::1]`, IMDS, the ECS address, this host's addresses, and (after srt's canonicalization) `[::ffff:127.0.0.1]` and `2130706433`.
- `0.0.0.0` and `[::]` connect to the local host on Linux, and section 2.1 didn't list them. The generator now does.
- With a callback that refuses every literal (WHATWG-canonicalized, so `0x7f000001` and `127.1` count), all 23 network probes were refused, while `api.anthropic.com`, STS, `huggingface.co` and `example.com` worked.

**Agents in the box:**
- **Versions.** `claude --version` (2.1.296), the tool manager's wrapper's `--version`, and `codex --version` (codex-cli 0.162.1) all run boxed under both launchers.
- **The PATH shim doesn't.** The tool manager's shim on the user's PATH fails even *unboxed* once `HOME` is the box's home: it looks up the human's tool-manager registry under `$HOME` ("doesn't appear to be associated with any tool"). Inside the box `/home` is denied anyway. So the broker must resolve the agent to its native build on the human side and run it by absolute path.
- **The TUI starts** in the box under both launchers, with an empty box home and no credentials. It drew "Welcome to Claude Code … Let's get started … Choose the text style" in 0.5 s, against 0.2 s unboxed.
  - Ctrl-C ×3 doesn't leave that first-run screen, so the harness ended it with SIGTERM to its process group. No mount points were left behind.
  - Nothing signed in and nothing called a model.
- **Bundled ripgrep (AL2023).**
  - srt refuses to start without `rg` on PATH ("Sandbox dependencies not available: ripgrep (rg) not found").
  - Claude Code's native binary *is* ripgrep 14.1.1 when `argv[0]` is `rg`. So `ripgrep: {command: <claude binary>, argv0: "rg"}` works, with the user's own `rg` off PATH.
  - The same binary, run as `rg` inside the box, finds a file in the project.
- **Environment (C8).** The box starts with only the allowlist, then srt adds its own variables: about 30 proxy, trust and tool settings. They include `HTTP(S)_PROXY` with srt's per-run token, `ALL_PROXY`, `NO_PROXY`, `GIT_SSH_COMMAND`, `GIT_CONFIG_PARAMETERS`, `JAVA_TOOL_OPTIONS`, `CLOUDSDK_PROXY_*`, `DOCKER_HTTP(S)_PROXY`, `SANDBOX_RUNTIME` and `CLAUDE_CODE_HOST_*_PROXY_PORT`.

**N18 (`/tmp/claude`):**
- Host `/tmp/claude` doesn't exist on this devbox.
- srt binds it only if it exists ("Skipping non-existent write path: /tmp/claude"), so a boxed write lands in the box's tmpfs. It was checked from the host: nothing appeared.
- Unboxed Claude Code's own temp dir is `$CLAUDE_CODE_TMPDIR` or `os.tmpdir()`, then `claude-<uid>`, from strings in the binary. Here that's `/tmp/claude-<uid>`.
- Only Claude Code's built-in Bash sandbox, an embedded srt, sets `TMPDIR=/tmp/claude` for the commands it boxes.
- The unboxed control wasn't run, because it would have created host `/tmp/claude`.

So the exposure is limited to hosts where `/tmp/claude` already exists, which means users of Claude Code's own sandbox (inferred).

**Side effects worth knowing:**
- A project with no `.claude/` gets an empty read-only `.claude` mount for the run, because `.claude/settings.json` is write-denied. The box then can't create anything under `.claude/`.
- A write-denied path that doesn't exist yet shows up as `EEXIST` in the box. srt puts an empty read-only file or directory there, which is also why a missing `.devcontainer` can't be created as a directory.

**What it changes:**
- **Section 2.1, the policy:**
  - add srt's `vendor/seccomp` and srt's own run dir (`~/.gpubox/box/<id>/run`, srt's `TMPDIR`) to `allowRead`;
  - re-allow `exchange/<box-id>/agent` instead of all of `exchange/<box-id>`;
  - remove `*.localhost`;
  - add `0.0.0.0` and `[::]` to `deniedDomains`;
  - add RFC 1918 and ULA ranges to `deniedResolvedAddresses`, to make the egress "public" (opinion). This devbox's AWS, Anthropic and Hugging Face hosts all resolve to public addresses. A user with private-DNS VPC endpoints would need an exception.
  - `allowPty` is a macOS-only key, so it does nothing on Linux.
- **Section 2.1, egress:** the open question is answered. gpubox ships `srt_open.mjs`-style launcher code with the broker, on the human side. Its ask callback allows public names and refuses IP literals, and `--allowlist` sets `strictAllowlist`. Section 2.2 step 6 starts that launcher, not the srt CLI. C7 must cover the launcher (it's part of the gpubox install).
- **Sections 2.1, setup, and 10, prerequisites:** ripgrep comes from the agent's bundled binary through `argv0` (confirmed on AL2023). Node.js 22.12 or later is needed only on the human side: neither agent build needs Node inside the box.
- **Sections 2.2 and 2.7:** `gpubox agent -- claude` resolves `claude` to its native build before it switches `HOME`. The tool manager's shim, and likely other version managers, read the human's home.
- **C8 and test 10.1-8:** the expected set is the C8 allowlist plus srt's own variables (listed above), not the allowlist alone.
- **N18:** not reachable on this devbox. The broker should warn when host `/tmp/claude` exists (opinion).
- **N7 (Linux):** confirmed. TIOCSTI is EIO inside and outside the box here, and the box has no controlling terminal.
- **Test 10.1-1:**
  - writes must be judged on the host;
  - directory reads must discount carve-out parents;
  - IMDS needs a non-touching control (`ip route get`): this session's permission policy refused an unboxed request to IMDS.

  `tests/spike/p6/{probe.py,s1.py,box.py}` can seed `tests/local/test_box_contract.py`.

## (S6) The agent role, the guard Deny and the operator trust ($0): passed, 107 of 107 checks
**How it was run.** In three stack phases: (1) only the admin is a human; (2) two trust-test roles are humans and one of them, "both", is also in `AgentPrincipals`, with both Bedrock lists set; (3) only `AgentModelArns` is set.

**Simulator** (as the session admin, against the deployed `gpubox-p6-agent`):
- **The guard.** The sweep covered 67 distinct actions outside the agent's list: every action of 0.7-draft's operator policy (58) and of the draft operator's (41), plus a danger list of 43 (IAM writes, MFA, Roles Anywhere, SSO, CloudFormation writes, `SetAlarmState`, `PutMetricData`, S3 object actions, `CreateTrainingJob`, `ec2:RunInstances`, ECR push, the log tail and Mantle). Every one is `explicitDeny`. That still holds with an admin-like `{"Action": "*", "Resource": "*"}` policy added through `PolicyInputList`.
- **The allowlist.** All 25 cases came out as designed:
  - own models, ICs, alarms, logs and endpoints allowed;
  - `InvokeEndpoint` needs the `gpubox:app` tag;
  - foreign `DescribeModel`, `DescribeInferenceComponent` and `InvokeEndpoint` are `explicitDeny`;
  - `DescribeEndpoint` is account-wide (Q7);
  - another stack, another bucket and another service's quota are `implicitDeny`.
- **The `NotResource` Denies win (R-T6).** With the review's broad policy, and with `*:*`, these stay `explicitDeny`: invoke and describe on foreign names, `gpubox-*` names outside the prefix, an unlisted Bedrock model, `AssumeRole` of the operator, and `FilterLogEvents` on foreign and Lambda groups.
- **The residual, as section 8.1 item 8 says.** Under `*:*` these become allowed: `DescribeAlarms`, `DescribeStacks`, `ListBucket` and `GetServiceQuota` on foreign resources, and `ListInferenceProfiles`. One addition: `InvokeEndpoint` on an *untagged* own-prefix endpoint is allowed too. A broad grant bypasses the tag condition, and only the name scope remains.
- **The Bedrock lists, in all three shapes the template can take:**
  - both empty: a Deny on `"*"`;
  - both set: joined into one `NotResource` with no empty element (nested `!If`, `!Split`/`!Join`);
  - one set: a plain `!Ref`.

  Listed models and profiles are allowed, unlisted ones are `explicitDeny` even under `*:*`, and a model dropped from the list is denied. `GetInferenceProfile` on a foundation-model ARN is a resource-type mismatch, which the simulator answers `implicitDeny`.
- **Log ARNs.** The simulator *does* evaluate log-group ARNs whose name holds `/`: own groups (with and without `:*`) are allowed, and foreign and Lambda groups are `explicitDeny`. The earlier failure was log-*stream* ARNs.

**Real calls as a real agent session** (minted by the admin, 900 s):
- **Writes.** IAM refused all 28 forbidden probes before validation. 27 got an AccessDenied code, and the 28th, `HeadObject`, gets a bare 403 (below):
  - `CreateModel`, `CreateEndpointConfig`, `CreateEndpoint` on a config that doesn't exist, `CreateInferenceComponent` on an endpoint that doesn't exist;
  - `UpdateInferenceComponentRuntimeConfig`, `DeleteEndpoint`, `DeleteModel`, `AddTags`;
  - `RegisterScalableTarget`, `PutScalingPolicy`, `PutScheduledAction` (the warm window), `DeleteScheduledAction`;
  - `PutMetricAlarm`, `DeleteAlarms`, `SetAlarmState`, `DisableAlarmActions`;
  - S3 `PutObject`, `GetObject` and `DeleteObject`;
  - `DeleteLogGroup`, and the operator's tail (`GetLogEvents`, `DescribeLogStreams`);
  - `DeleteStack`, `iam:GetRole`, and `AssumeRole` of the operator and of the agent role itself.

  The guard's refusals say "with an explicit deny"; STS's messages don't say either way. `DescribeStacks` on the shared `gpubox` stack is an implicit deny, so `ThisStack` scoping works.
- **`HeadObject`, today's `resources.describe` existence check,** gets a bare HTTP 403: a HEAD has no body to carry `AccessDenied`.
- **Reads.** These were allowed:
  - `GetCallerIdentity` (an `assumed-role/gpubox-p6-agent` session);
  - `DescribeStacks` on its own stack;
  - `ListEndpoints`, `GetServiceQuota`, `DescribeScalableTargets`, `DescribeScheduledActions` and `DescribeLogGroups`.

  `DescribeEndpoint` and `DescribeModel` on made-up own names get `ValidationException`, so IAM let them through.
- **`DescribeAlarms`, scoped to `alarm:gpubox-p6-*`.** Only `AlarmNames=[own]` is allowed. `AlarmNames=[foreign]`, a mixed `[own, foreign]`, `AlarmNamePrefix=gpubox-p6-` and no filter are all AccessDenied. CloudWatch authorizes each named alarm, and refuses a listing it can't scope.
- **`FilterLogEvents`, scoped.** These are allowed: the own group by name, by ARN (`logGroupIdentifier`), and with `logStreamNames`, which returns the fixture's event. A missing own group, Endpoints or InferenceComponents, gets `ResourceNotFoundException`, which passes IAM. A foreign group is AccessDenied.
- **`ListObjectsV2` for existence.** The existing key comes back exactly (`KeyCount` 1), and a missing key gives `KeyCount` 0. A *shorter* prefix also returns the longer key, so the code must compare the key exactly (section 3.2's inferred point, now confirmed).
- **AssumeRole's 900 s minimum** is confirmed by STS: `DurationSeconds=899` gets `ValidationError` ("greater than or equal to 900"). botocore refuses it client-side first.

**Trust (`aws:PrincipalArn`, TA5):**
- **Phase 1.** The admin assumes the operator with the plan-hash session tags (`gpubox:plan`, `gpubox:via`), so `sts:TagSession` in the trust works. The agent session gets AccessDenied.
- **Phase 2.** The deployed trust has `HumansOnly`, `NeverTheAgentRole` and `NeverAgentPrincipals`, both Denies on `ArnLike aws:PrincipalArn`.
  - "deployer", which is only in `DeployPrincipals`, assumes the operator, with and without tags. That's the control.
  - "both", with the identical identity policy and in both lists, got AccessDenied on 3 of 3 tries after the control passed, and AccessDenied with tags (on `sts:TagSession`).
  - Only the explicit `NeverAgentPrincipals` Deny can cause that. So for a role session, `aws:PrincipalArn` is the role's ARN, as AWS documents.
  - "both" can still assume the agent role.
- `NeverTheAgentRole` is deployed, but the agent role's own guard masks it, as section 10.2-1 says. It has the same condition shape as the Deny proven here.

**What it changes:**
- **Section 3.2, `AlarmReads`:** keep `alarm:gpubox-*`, and add to the notes that callers must pass explicit `AlarmNames`. `resources.py:51` already does (`describe_alarms(AlarmNames=[name])`). Any status code that lists alarms by prefix or unfiltered needs `"*"`, which is safe because it's a read.
  - **Superseded 2026-10-13 by the P6 T2 run:** `AlarmReads` ships as `"*"`. Application Auto Scaling's `DescribeScalingPolicies` checks `cloudwatch:DescribeAlarms` as the caller on `alarm:*`, and refused `alarm:gpubox-*` for real (`FailedResourceAccessException`). S6 tested only a direct `DescribeAlarms` with `AlarmNames`.
- **Section 3.2, `OwnLogs`:** confirmed as written, by name and by ARN.
- **Section 3.2, "No `s3:GetObject`":** the switch from `head_object` to `ListObjectsV2(Prefix=key, MaxKeys=1)` with an exact key compare is required: the agent's `head_object` is refused.
- **Section 3.2's guard and `NotResource` Denies:** confirmed. Section 8.1 item 8 can add that a broadly-granted session can invoke any own-prefix endpoint, tagged or not. That's still only gpubox's own names.
- **Section 3.2's note on joining the two Bedrock lists:** the CloudFormation shape in `p6-spike.yaml` works. This moves from (inferred) to verified.
- **Section 3.3:** the trust Deny on `aws:PrincipalArn` is verified in the test account. TA5 holds here.
- **Section 4.1:** "900 s is AssumeRole's minimum (unverified here)" is now verified.
- **Section 10.2-1:** `test_s6_iam.py` is the shape for `tests/aws/test_t2_p6_iam.py`. `NeverTheAgentRole` stays a T0 presence check plus the deployed-trust read used here.

## (S7) `sagemaker:InstanceTypes` on an inference-component-style CreateEndpointConfig ($0): passed
- **The key is present.** Under section 3.3's Allow (`ForAllValues:StringEquals` on the allowlist plus `Null {"sagemaker:InstanceTypes": "false"}`), an IC-style config was created for ml.c6i.xlarge and for ml.g6.xlarge. IC style means gpubox's shape: `ExecutionRoleArn`, no `ModelName` in the variant, managed instance scaling from 0 and least-outstanding-requests routing. The Null condition would have refused both if the key were missing. Each was deleted 0.2 s after it was created.
- **What's refused.** ml.p4d.24xlarge, a two-variant c6i + p4d config and a serverless variant with no instance type are all AccessDenied ("no identity-based policy allows") before validation. These requests differ from the allowed ones only in instance type (R-X9).
- **The simulator agrees:** c6i and g6 `allowed`; off-list, mixed and omitted `implicitDeny`.
- Deployment-spec spike D showed the same key with a Deny-shaped guard on the same request shape (`2026-10-12-ds-spikes-results.md`, D). Both shapes work.

**What it changes:** section 3.3's `CreateEndpointConfig` split, with the instance cap, can ship as designed. Row S7 is closed.

## Still open
- **S1 sign-in (needs the human).** Steps are below.
- **S1 on macOS, S2 and S3:** they need a Mac.
- **S4, S5 and S8:** billable T2. They run after the performance spikes that are using the account now.
- **S9:** needs Docker and VS Code.
- **Cases this devbox can't show:**
  - TIOCSTI where `legacy_tiocsti=1`;
  - IPv6 IMDS on an IPv6 subnet;
  - `~/.aws/sso/cache` on a machine with an SSO cache;
  - N18 on a host where `/tmp/claude` exists.
- **Not checked:**
  - whether Codex's TUI starts in the box (only `--version` ran);
  - the agent's own ripgrep driven through Claude Code's Grep tool, which needs a model call.

## The S1 sign-in check, for the human
Nothing here copies credentials into the box. The box home starts empty and is deleted afterwards.
1. In a real terminal on this devbox, outside any box, go to the worktree: `cd <worktree>`.
2. Run `GPUBOX_SPIKE=1 uv run --group dev python -m tests.spike.p6.box`.
   - It prints the box and project paths and the policy hash, then starts the native Claude Code inside srt with S1's policy and open egress. Add `--allowlist` to try the strict allowlist instead.
   - The box can't reach the AWS sign-in hosts. Never approve an AWS sign-in or device code the agent shows you.
3. At Claude Code's first-run screens, pick a theme, then pick the Anthropic sign-in you normally use (a Claude subscription or a Console account). Claude Code prints a URL.
   - Open it in your laptop's browser and finish signing in.
   - If Claude Code asks for a code, paste it: its local callback server runs in the box's own network namespace, which your browser can't reach (inferred).
4. Check the session with `/status` without sending a prompt, then exit with `/exit`.
5. The launcher prints `box home holds a Claude Code login: True/False` and deletes the box tree. Pass `--keep` to keep the tree, then delete the two printed directories yourself.
6. Record:
   - whether the sign-in finished;
   - whether you had to paste a code;
   - what `/status` showed (subscription, Console or Bedrock), without account details;
   - the True/False line.
7. **Bedrock.** This devbox's tool-manager build normally runs Claude Code on Bedrock through its wrapper's AWS credentials. Those can't work in the box, because the SSO session cache, `~/.aws` and IMDS are denied. Bedrock in the box is the `AgentModelArns` path (section 4.5), which needs the broker's agent session, so it isn't part of this check.

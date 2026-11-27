# P6 design: consent as a real boundary without MFA (2026-10-12)

Status: the human adopted design (a) with all the recommended answers on 2026-10-12 ([product-decisions](../product-decisions.md)). Nothing is built yet. The implementation plan follows Part B's merge. Revised after the independent review (`2026-10-12-p6-consent-review.md`). See "Review pass" at the end.

**Why.** Today one operator role (`gpubox`) does everything, and the agent and the human use the same AWS credentials. So consent only stops mistakes. An agent can get past it by calling AWS directly, faking a TTY, or driving `gpubox ui` (groundwork map, section 4). MFA would make consent a boundary, but MFA doesn't work with role sessions or IAM Identity Center sessions (M0 (h), `docs/spikes/2026-10-11-m0-results.md:48`).

**Binding human direction (2026-10-12, [product-decisions](../product-decisions.md) line 58):**
- "Consent becomes a real boundary without MFA. The agent's profile can plan, observe and invoke only. Only the human's terminal or the `gpubox ui` process assumes the operator role. This revisits the 2026-10-11 'one operator role' decision."
- "design P6 now".

**Inputs:**
- the P6 groundwork map of consent, credentials and IAM in the code today ("groundwork", by section number).
- the P6 external research brief ("research", by section number), with its downloads in `/tmp/p6-research-1/`.
- three candidate designs. **iam-split** is an approver IAM user with a phone code. **human-presence** is IAM Roles Anywhere with a hardware key. **os-separation** is an agent box plus a human-side broker.
- The red-team reports for all three designs were missing. Section 1.6 is this doc's own attack pass on the chosen design. Every attack there that works has a fix in the design, or is listed in section 8 as not protected.

**Conventions:**
- Code paths are relative to `W = <repo>/.worktrees/m1a-part-b` (branch `m1a-part-b`, HEAD 3220132). Paths on main start with `docs/` under `<repo>/`.
- Line numbers are HEAD 3220132's. The worktree also holds uncommitted Part B work (35 modified files, new `ship/leases.py`). Citations to that work say "(working tree)". One part of it matters here: it already bumps the template to `0.7-draft` (see the version note at the top of section 3) (verified, `git diff HEAD --stat`, 2026-10-12).
- IAM action names, resource types and condition keys were checked against the AWS Service Authorization Reference pages `list_sagemaker`, `list_cloudwatch`, `list_logs`, `list_application-autoscaling`, `list_sts`, `list_service-quotas`, `list_s3`, `list_cloudformation`, `list_bedrock`, `list_iam`, `list_rolesanywhere` and `list_resourcegroupstaggingapi` (`https://docs.aws.amazon.com/service-authorization/latest/reference/list_<prefix>.html`, fetched 2026-10-12). "SAR" below means those pages.
- (verified) means I read it in code or a primary doc. (inferred) means I reasoned from verified facts. (unverified) means nobody checked it. (opinion) marks a design choice.
- Nothing in this work called AWS, touched `~/.aws`, ran tests or changed git.
- Review findings are cited as R-T1, R-C1, R-X1, R-U1, which are the review's IDs. These IDs do not clash with the box contract's C1 to C9, or with the T0 and T2 test tiers.

---

## 0. Summary

**The core fact.** An agent that runs as the human's OS user can skip any check that runs as that same user: a TTY check, the UI token, gpubox's own code, and the files that hold AWS credentials (research, Bottom line). So P6 changes *where the agent runs*. IAM then enforces what that place can do. (opinion, from verified facts)

**The recommendation: an agent box plus a human-side broker** (the os-separation design, with grafts from the other two and fixes from section 1.6):
1. **The agent runs in an agent box.**
   - By default the box is Anthropic's open-source sandbox runtime (`srt`, pinned). It wraps the whole agent process: shell, file tools, MCP servers and hooks (verified, [Claude Code sandbox environments](https://code.claude.com/docs/en/sandbox-environments)).
   - A devcontainer or a separate OS user are supported alternatives.
   - The box sees the project, a read-only view of gpubox's state, and one AWS profile that yields **`gpubox-agent`** credentials only.
   - Its reads are deny-all, with carve-outs for system dirs, the project, the installs and its own home (2.1). So it can't see `~/.aws`, the SSO cache, the human's gpubox config, the UI token or other trees on the disk. It can't reach loopback, IMDS, unix sockets or the human's processes.
2. **A new `gpubox-agent` role can plan, observe and invoke, and nothing else.** An explicit Deny covers every other action, `sts:AssumeRole` included. The operator role `gpubox` trusts only the human's identities, and it explicitly denies the agent role.
3. **A human-side broker holds the human's credentials.** It's `gpubox agent -- claude` (the same process as `gpubox ui`).
   - It mints short `gpubox-agent` sessions for the box.
   - It renders every plan itself, from files it reads safely.
   - It shows the plan on the loopback consent page.
   - It assumes the operator role only inside an approved apply.
   - The browser tab it opened is the main approval path. `gpubox approve`, run by the absolute path setup prints, is the terminal path and the default over SSH.
4. **Plans cross the boundary as proposals, never as approvals.** The human approves the broker's own render, hash H, one plan at a time. The human picks the plan by deployment and command, never by a hash the agent quotes. The apply runs exactly H's requests, uploads the bundle from a snapshot, and re-renders before the first write. A consumed log and a per-plan nonce stop replays.
5. **Invoke can't start new spend.**
   - Deploys no longer arm the wake alarm (`wake = "start"` by default), so waking from zero is a consented `gpubox start`.
   - Each consented `deploy` and `start` sets a **warm window**: a scheduled scale-in to 0 copies that the agent can't move.
6. **Grafts from the other designs:**
   - an AWS-side instance-type cap on every operator session (human-presence).
   - the plan hash in the operator session name and tags, and a per-deployment session policy (os-separation).
   - a name lint on `down` plans (all three).
   - no `s3:GetObject` and no `cloudwatch:SetAlarmState` for the agent (human-presence, iam-split).
   - a consent view that shows model, revision, image, bundle diff and names (all three).
   - `gpubox doctor` boundary probes (iam-split).
7. **Two new rules for the human side, from the attack pass.** It never runs agent-authored code, including dependency builds. It never writes into a path the box can write.
8. **MFA stays optional** for IAM-user sources and is no longer what makes consent a boundary. A hardware key (Roles Anywhere) is a later add-on, not P6.

**Honest limits:**
- **An agent started outside a box gets no boundary.** It can read `~/.aws` and assume the operator itself. gpubox can detect this only when that agent runs `gpubox doctor`, and the consent page labels such plans.
- **Anything the human runs from the project outside the box** runs agent-written content as the human. Examples: tests (`conftest.py`), `make`, `.venv/bin/activate`, npm scripts, a devcontainer build, the human's own git commands, an unboxed `claude` reading project hooks. The agent can read keys kept inside the project.
- **The agent's session can leave the machine.** A copied `creds.json` works from elsewhere, read and invoke only, until 15 minutes after the broker exits (4.6).
- **On macOS, two srt gaps** are open until spikes S2 and S3 pass. The box can open the human's other terminals. It can also ask the keychain for items. Until then macOS approvals go through the browser, and keychain-backed AWS helpers mark the boundary "partial".
- **The box itself:** a kernel, bubblewrap, Seatbelt or srt bug returns you to today's state.
- **Spend inside what you approved:** the agent can keep an approved deployment warm until its window ends. Bedrock routes and the agent's own Bedrock model bill per token with no window.
- **Your terminal and your clicks:** the box's output reaches your terminal emulator (clipboard escape codes, emulator bugs, N17). A device-code or "approve this" link the agent shows you is social engineering that no box stops (N19).

**Cost to the user:**
- **New one-time steps:** a root package install on Linux (`bubblewrap`, `socat`, and Node.js 22.12 or later for srt, verified, srt `package.json` `engines`). Then `gpubox agent setup` with its `~/.claude` import. Then an agent sign-in in the box, unless the import copies it (2.1).
- **One changed daily habit:** start the agent with `gpubox agent -- claude` instead of `claude`. That also replaces a separate `gpubox ui`.
- **Totals:** 7 to 9 first-run actions against 4 today, most of them once (2.1). Approving is still one click, or `yes`.
- **No new IAM users, devices, hardware or MFA.**

**The claim gpubox may make after P6 ships, and only once spikes S4 and S5 pass** (section 8.2, word for word):

> When your coding agent runs inside `gpubox agent`, its own AWS access lets it plan, watch and call your gpubox deployments and the Bedrock models you allow, and nothing else. It can't create, change or delete anything in your AWS account, and with the default `wake = "start"` its calls can't scale a deployment up from zero. Each change waits until you approve the plan gpubox shows you, in your own terminal or browser. You approve agent-written code by its file list and hash; once approved, it runs with the `gpubox-runtime` role's access. Apart from small request and logging charges, the spend your agent can cause is traffic to deployments you approved, for as long as you allowed them to stay warm, plus per-token charges on those Bedrock models. This protects your AWS account from the agent's own access, not your machine: anything you run from the project yourself (tests, `make`, scripts, a devcontainer built from it, or an agent started without `gpubox agent`) runs with your full access. Run `gpubox doctor` in your own terminal to check the box policy and AWS roles on this machine; the consent page shows which box each plan came from.

---

## 1. Threat model

### 1.1 Attacker
**Who:** the coding agent's whole process tree: shell commands, file tools, MCP servers, hooks and anything they start. It runs under the human's OS account. Content it reads can prompt-inject it: model cards, repos, web pages, tool output.

**Two postures, both in scope:**
- **Eager.** It wants the task done and takes any shortcut that works. Today every bypass in groundwork section 4 works (verified).
- **Hostile.** It's prompt-injected. It tampers with anything writable, races file swaps, plants symlinks, spams proposals, and tries to deceive the human through what the consent view shows.

### 1.2 Assets, most important first
1. **Operator capability:** any credential that can create, change or delete gpubox resources, or assume `gpubox`.
2. **The human's source credentials.** These are often admin: the T2 source is an admin role from your credential helper (verified, `docs/working-rules.md`, AWS test account section).
3. **The approval act itself.**
4. **Money:** instance-hours from creates, wakes and keep-warm traffic.
5. **What gets deployed:** the request set, the code bundle, the weights and the image.
6. **Human-side gpubox state:** ledger, index, `plan.json` and pending plans, which shape later plans.
7. **Other data in the account.** This is secondary, and section 7 lists what the agent can still read.

### 1.3 In scope: P6 must stop these
- Reading credentials the agent should not have: files, caches, keychain or Secret Service, credential helpers, IMDS and container credentials.
- Assuming the operator role in any way.
- Faking the human: a pty that types `yes`, driving or hijacking `gpubox ui`, calling gpubox's library, patching gpubox.
- Reaching human-side processes: ptrace, `/proc`, unix sockets (tmux, D-Bus, ssh-agent), terminal input injection, writes to the human's terminals.
- Using the agent's own grants to cause spend or change: creates, scaling, alarms, tags, S3 planting, waking from zero.
- Changing inputs between approval and apply, replaying approvals, and shaping the ledger.
- Making the broker read, upload, write or run something on the agent's behalf (confused deputy).
- Misleading the human through the consent view: hidden fields, terminal escape codes, look-alike text.

### 1.4 Out of scope (stated, not solved)
- Agents started outside a box. gpubox detects and labels this but can't prevent it (section 8).
- Kernel bugs, root, and escapes from bubblewrap, Seatbelt, Docker or srt. This includes srt's domain proxy and `socat`. They run outside the box as the human, and they parse what the box sends.
- Malware already running outside the box as the human.
- A human who approves a harmful plan, or runs agent-written commands in their own terminal.
- A malicious gpubox release, or a supply-chain attack on its dependencies or on srt.
- Other admins of the AWS account, AWS or Hugging Face being compromised, physical access.

### 1.5 Trust assumptions the design depends on
- **TA1.** The human's own terminals and browser aren't driven by the agent. The box blocks the known local channels (the box contract in 2.1, C3 and C4). A browser-automation bridge breaks this. That includes one the boxed agent itself reaches over an allowed internet domain, such as a browser extension that takes commands through a cloud relay. Whether any Claude Code browser integration works that way is unverified. The consent page can't tell an automated click from a human one.
- **TA2.** The human-side gpubox runs from an install the box can't write. The broker checks this at start. The `gpubox` the human types must be that install too. The broker can't check that. Setup prints its absolute path, and `doctor` warns when `command -v gpubox` resolves under a box root (N24).
- **TA3.** The box runtime, including its human-side proxy and `socat`, enforces its policy as documented. Spikes S1 to S3 and the T0 box tests check it on each OS.
- **TA4.** `DeployPrincipals` are identities only humans hold, and the box can't obtain them.
- **TA5.** IAM evaluates trust-policy Deny and `aws:PrincipalArn` as documented. T2 proves it in the test account rather than assuming it.

### 1.6 Attack pass on this design
**Today's bypasses** (groundwork section 4, by number):

| # | Bypass today | Under P6, agent in a box |
|---|---|---|
| 1 | Assume the operator with the human's credentials | **Blocked if the box policy's read denies are complete (C1).** The box can't read any credential that `DeployPrincipals` trusts. The agent role denies `sts:AssumeRole`, and the operator trust denies the agent role (3.2, 3.3). |
| 2 | Use the source identity's own rights (often admin) | **Blocked if C1 holds.** The box has no source credentials. |
| 3 | SSO token cache gives every permission set | **Blocked if C1 holds.** `~/.aws` is unreadable in the box. |
| 4 | Direct InvokeEndpoint at 0 copies wakes and bills | **Blocked by default** (no wake alarm). Keep-warm is bounded by the warm window (3.6). |
| 5 | A pty answers `yes` | **Blocked.** gpubox in the box has no operator credentials, and `gpubox approve` refuses there. Even a patched copy reaches only AccessDenied. |
| 6 | `tmux send-keys` into the human's pane | **Blocked.** Unix socket creation is denied (verified, srt `README.md:506-516`), and the tmux dir is outside the box's reads. |
| 7–9 | Start, hijack or drive `gpubox ui` with curl. Also in-process `UiServer` | **Blocked.** The token page lives in `private/`. On Linux the box runs in its own empty network namespace, so host loopback is unreachable (verified, srt `README.md:124`). On macOS only the proxy port is allowed (verified, `README.md:126`). An in-box UI holds no operator credentials. |
| 10 | Call `consent.gate`, `begin_apply` or `Target.apply` in-process | **Blocked.** No credentials in the box can apply. |
| 11 | Patch gpubox or shadow it on `PYTHONPATH` | **Blocked** for the human side, which is read-only to the box (C7). A patch inside the box only affects the box. |
| 12 | Read the operator session out of `gpubox ui` memory (ptrace_scope 0 here) | **Blocked** on Linux: srt uses a PID namespace, and the inner init isn't dumpable (verified, `README.md:984`). macOS allows `process-info` only within the same sandbox (verified, `macos-sandbox-utils.ts:1085`). The proxy no longer caches operator sessions. |
| 13 | Consent hides model and revision | **Fixed.** The consent view shows them (5.5). |
| 14 | A planted ledger turns one `down` into deletes of other deployments | **Fixed.** State is read-only to the box, and `down` plans get a name lint (5.4). |
| 15 | Pre-planted S3 objects are reused without a content check | **Fixed.** The agent has no `s3:PutObject` (3.2). |

**New attacks found in this pass, and their fixes:**

| # | Attack | Works without the fix? | Fix in this design |
|---|---|---|---|
| N1 | `app` is a symlink to `~/.aws`. The broker's bundle walk starts at the symlinked root, the `.aws` exclude tests paths *relative to that root*, and SSO cache JSON matches no secret pattern. The container then logs the files, and the agent reads the logs. | Yes (verified code: `ship/bundle.py:28`, `:54-70`, inferred exploit) | Race-free no-follow reads confined to the box roots, refusing a symlinked root and hard links (5.3). The agent also gets no `s3:GetObject`, as defense in depth. |
| N2 | v2 `[code].dir`, the requirements path or `model_files` point outside the project (`dir = "~/.ssh"`) | Yes, once v2 lands (inferred, from the [deployment spec](2026-10-12-deployment-spec.md) section 2) | Every path in `gpubox.toml` must resolve under the box roots (5.3). |
| N3 | Dependency vendoring at `plan` runs on the human side (decided 2026-10-12, product-decisions line 73). An sdist build, `-e .`, a local path or the project's `uv.toml` runs agent-authored build code as the human. | Yes, once vendoring lands (inferred) | Vendoring runs in a throwaway box with no credentials. It takes wheels only, ignores the project's config, and refuses local, VCS and index lines (5.3, rule 6). |
| N4 | The broker writes through a symlink the agent planted in a box-writable path (a cache, the vendored layer, outbox cleanup), so it overwrites `~/.bashrc` | Yes, for any human-side write into the project or outbox (inferred) | The human side never writes under a box-writable path. Outbox deletes use `unlinkat` with no-follow (5.3, rule 5). |
| N5 | The agent plants project config that runs later outside the box: `.claude/settings.json` hooks (not in srt's mandatory deny list), `.envrc` | Yes (verified: srt `README.md:914-930` lists `.claude/commands` and `.claude/agents` only. Claude Code's docs warn about exactly this) | gpubox's policy write-denies `.claude/settings*.json`, `.claude/hooks/`, `.envrc` and `.direnv`. The rest is residual (8.1). |
| N6 | Terminal escape codes or bidi overrides in agent-controlled strings (bundle file names, `app`, env values) redraw the `gpubox approve` summary | Yes, the summary prints names as-is today (verified, `consent.py:235-253`, inferred exploit) | Refuse control and bidi characters in bundle file names and `gpubox.toml` strings. Deployment IDs, resource names and env var names must be ASCII, against look-alikes. Other non-ASCII text shows as escapes, flagged. Escape every rendered string. The page uses `textContent` only (6). |
| N7 | TIOCSTI into the launching terminal, so the injected text reaches the human's shell after the agent exits | Linux: no (srt passes `--new-session`, verified `linux-sandbox-utils.ts:3334`. This devbox also has `dev.tty.legacy_tiocsti = 0`, which takes TIOCSTI away from unprivileged processes, observed 2026-10-12). macOS: unknown (unverified) | The broker runs the box on a pty it owns and relays it. It flushes pending terminal input before returning to the shell (2.2). |
| N8 | macOS: with `allowPty: true`, srt allows read, write and ioctl on every `/dev/ttys*`, so the box can write a fake summary into the human's `gpubox approve` terminal | Only if `allowPty` is set. It's off by default, and the rule sits inside `if (allowPty)` (verified, `macos-sandbox-utils.ts:1378-1390`, `README.md:587`). Unknown: whether Claude Code's TUI runs on macOS without it (unverified) | The generated policy leaves `allowPty` off. Spike S2 checks that the agent works that way. If it needs `allowPty`, approvals on macOS go through the browser only while a box runs. On Linux, srt mounts a fresh `/dev` (verified, `linux-sandbox-utils.ts:3521`). |
| N9 | macOS: srt allows the keychain's mach services, so the box may run a signed `aws-vault` or `assume` and get keychain-stored credentials silently | Possibly (verified rules `macos-sandbox-utils.ts:1093-1107`, `:1230`, research A.2, unverified exploit) | Spike S3. `gpubox agent setup` detects keychain-backed helpers and reports the boundary as "partial". It recommends file-based SSO, or the devcontainer (4.4). |
| N10 | Host `/tmp`, `/run/user/<uid>` and macOS `$TMPDIR` files are readable by default | Yes (srt reads are allowed unless denied, verified `README.md:119`) | Reads are deny-all with carve-outs (2.1), so they're denied without being named. The box gets its own `TMPDIR` and `CLAUDE_CODE_TMPDIR`. |
| N11 | macOS `allowLocalBinding` lets the box reach loopback ports directly | Only if set (verified, `README.md:467`) | The generated policy sets it false. `doctor` checks the policy's hash. |
| N12 | An EC2 devbox's 1:1-NAT public address isn't in srt's denied set | Yes, for services on that address (verified, `README.md:465`) | The UI binds 127.0.0.1 only. The broker adds the instance's public IPv4 to `deniedResolvedAddresses` (opinion). |
| N13 | The agent lies in chat ("the boundary is on") | Yes | The consent page and `gpubox approve` show the broker's own boundary status (6). |
| N14 | Re-proposing an unchanged plan to reset the human's review, or spamming proposals | Yes, as denial of service, or to steer the human toward one of many pending plans | One slot per (deployment, command), and at most 3 pending per box. Supersede only on a hash change. Rate limit. The human picks plans by deployment and command, oldest first, never by a hash quoted in chat (5.4). |
| N15 | A forged approval written into the outbox, or a second `gpubox ui` inside the box that asks the human to open its link | n/a | Approvals are read only from `private/`. An in-box UI can't bind or be reached from the host. |
| N16 | A private Hugging Face model staged with the human's token, then read back | Partly | The agent can't read S3 objects. Agent code in the container can, and with `network = "open"` it can send them out. Consent shows the model ID (8.1). |
| N17 | The broker relays the box's pty output to the human's real terminal. The box writes escape sequences. OSC 52 sets the clipboard (or tmux's buffer) to a command the human later pastes into a shell. Hyperlinks and titles mislead. A terminal-emulator bug escapes | Yes (inferred: the relay passes bytes through. How tmux's `set-clipboard` treats application OSC 52 is unverified) | The relay drops OSC 52 and other clipboard-setting sequences by default (opinion). The rest is residual (8.1). The input side is N7. |
| N18 | srt always makes host `/tmp/claude` and `/private/tmp/claude` writable, whatever is read-denied (verified, `sandbox-utils.ts:576-585`, `:612`). The box can plant files there for the human's unboxed Claude Code, or anything else that reads it | Unknown: whether anything outside the box reads or runs files from `/tmp/claude` (unverified) | The box's `TMPDIR` points elsewhere through `CLAUDE_CODE_TMPDIR` in srt's environment (verified, `sandbox-utils.ts:762-772`). Human-side gpubox never reads `/tmp/claude`. Spike S1 checks unboxed Claude Code. |
| N19 | Social engineering for a credential. The box starts an IAM Identity Center device-code login (`aws sso login --use-device-code`) or `aws login`. It asks the human to approve the code in the browser. That puts a token for every assigned permission set in the box's home | Yes, if the human approves and the box can reach the sign-in hosts (inferred) | `deniedDomains` lists the sign-in hosts, so the default open egress and `--allow-domain` can't reach them (2.1). The skill and the consent page say: never approve an AWS sign-in the agent asks for. The rest is human error (8.1). |
| N20 | Credentials anywhere a deny-list doesn't name. `AWS_CONFIG_FILE` or `AWS_SHARED_CREDENTIALS_FILE` set to another path. A `$HOME` that differs from the account's home (the T2 harness does this, `tests/aws/t2.py:28`, `:54-57`, `:91`). Other project and data trees (this devbox keeps projects under `/workplace/<user>`, outside home). Mounted volumes. Keys inside the project (`.env`, `*.pem`). srt allows every read it isn't told to deny (verified, `README.md:119`) | Yes (inferred, R-T1) | Reads are deny-all: `denyRead: ["/"]`. The carve-outs are system dirs, the project roots, the installs and the box's own paths (2.1). srt supports this (verified, `README.md:561`, `:892`). Setup flags credential-shaped files in the project and offers to deny them. The rest is 8.1 item 14. `doctor` lists the user's trees the probe box can still read. |
| N21 | Script injection into the consent page through agent-controlled content: `playground.json` examples, file names, a model's reply. Script running in the page's origin could POST an approval with the page's own CSRF token | No, while the CSP holds: scripts need the per-page nonce, and proxied replies get `default-src 'none'; sandbox` (verified, `ui/server.py:86`, `:117-121`) | Keep the CSP. Agent-controlled strings render with `textContent` only (6). A browser test plants script payloads in `playground.json` and in a reply (10.1). |
| N22 | Linux: srt builds its write-deny list once at launch. So it does not cover a `.claude/settings.json` or `.claude/hooks/` that the box creates in a subdirectory later (verified, sandbox-environments doc: "does not cover anything the session creates later") | Yes, for a later unboxed `claude` started in that subdirectory (inferred) | Residual (8.1). `gpubox agent` lists new `.claude/` dirs in the project when the agent exits (opinion). |
| N23 | The devcontainer box's own definition (`.devcontainer/`) sits in the read-write project mount. The agent adds mounts, loosens the firewall, or adds an `initializeCommand`. That command runs on the host as the human at the next rebuild (devcontainer spec, not re-checked here). Its proposals would still be labelled "from your agent box" | Yes (R-T2, inferred) | Mount `.devcontainer/`, the N5 paths and srt's mandatory-deny list read-only in the container. Deny `.devcontainer/` in the srt policy. Label proposals "box config changed: boundary unknown" when the config's hash differs from setup's (2.5). Spike S9. |
| N24 | `gpubox approve`, typed in the project's shell, resolves to an agent-written file (an active venv, a project bin dir on `PATH`). The broker checks TA2, not what the human types | Yes (R-T3, inferred) | The browser tab is the main approval path. Setup prints the absolute command. `doctor` warns when `command -v gpubox` resolves under a box root. The rest is 8.1 item 5. |

---

## 2. What changes for the user

### 2.1 Setup, counted
| # | Step | Today | P6 |
|---|---|---|---|
| 1 | `uv tool install gpubox` (or pipx), outside any project venv | yes | yes. The broker refuses an install under a box root (C7) |
| 2 | Set `[aws] region` (and `profile` if not the default) in `~/.gpubox/config.toml` | yes | yes |
| 3 | `gpubox bootstrap print`, then an admin runs the printed `aws cloudformation deploy` | yes | yes, the same command. Stack 0.7 adds `gpubox-agent` |
| 4 | Request a quota, if `plan` says so | if needed | if needed |
| 5 | `gpubox agent setup`. One preflight prints what's missing as one copy-paste line for this distro: `sudo apt-get install bubblewrap socat` (plus the AppArmor line on Ubuntu 24.04, 2.8). On Amazon Linux 2023 the line is `sudo dnf install bubblewrap socat nodejs22`. srt is an npm package needing Node.js 22.12 or later (verified, `package.json`: `engines.node >= 22.12.0`). By default srt's `ripgrep.command` points at the agent's bundled ripgrep (verified setting, `README.md:591`), because AL2023's repositories have no `ripgrep` (observed with `dnf list --available`, which shows bubblewrap 0.12.0, socat and nodejs22). Then setup installs a pinned `srt` and finds the agent. It writes the box policy and the box's home. It flags credential-shaped files in the project and runs the `~/.claude` import. It prints what the agent will and won't see, plus the absolute `gpubox approve` command | — | **new** |

- **The honest count** (R-U2): today's 4, plus the root install, setup with its import choices, and the box sign-in unless imported. The UI over SSH adds a port forward (2.4). That's 7 to 9 actions, most on first run only.
- **Daily:** run `gpubox agent -- claude` in the project, instead of `claude` plus a separate `gpubox ui`. Codex works the same: `gpubox agent -- codex --sandbox danger-full-access`. The box is the boundary, so Codex's own nested sandbox can be off (opinion, nesting is unverified).
- **First run in the box:** the box has its own home. Setup's one-time import sets up what question 11 allows, read-only, and lists what it left out and why (R-U1). It can also copy the agent's own sign-in, so there's no second login. That sign-in is the agent's LLM credential, which a sign-in in the box would mint anyway (opinion). If the agent runs on Bedrock, `AgentModelArns` (4.5) covers it. `gpubox agent --fresh` starts from an empty box home (R-T10).
- **This devbox:** it has user namespaces (`max_user_namespaces=504007`), but no `bwrap`, `socat` or `srt` yet (observed by the os-separation design, 2026-10-12). Installing them needs the human's approval (question 12).

**The box policy `gpubox agent setup` writes** (`~/.gpubox/box/<box-id>/srt.json`, which the box can't read or write, with absolute paths at launch):
```jsonc
{
  "filesystem": {
    "denyRead":  ["/", "<each credential-shaped file under the project roots that the human chose to hide, e.g. <project>/.env>"],
    "allowRead": ["<system dirs: /usr, /etc, /bin, /sbin, /lib*>",
                  "<project root(s)>", "~/.gpubox/state", "~/.gpubox/exchange/<box-id>", "~/.gpubox/box/<box-id>/home",
                  "~/.gpubox/box/<box-id>/tmp", "<gpubox install: sys.prefix and base_prefix realpaths>",
                  "<agent install dirs, e.g. ~/.local/share/claude, the node runtime>"],
    "allowWrite": ["<project root(s)>", "~/.gpubox/exchange/<box-id>/outbox", "~/.gpubox/box/<box-id>/home",
                   "~/.gpubox/box/<box-id>/tmp"],
    "denyWrite":  ["<project>/.envrc", "<project>/.direnv", "<project>/.claude/settings.json",
                   "<project>/.claude/settings.local.json", "<project>/.claude/hooks", "<project>/.devcontainer"]
  },
  "network": {
    "allowedDomains": ["<default: every public domain (R-U3; how srt's CLI spells this is checked in S1)>"],
    // with --allowlist, only: the agent API hosts (api.anthropic.com, claude.ai, platform.claude.com; on Bedrock also
    // bedrock-runtime.<r>.amazonaws.com, bedrock.<r>.amazonaws.com), sts.<r>.amazonaws.com, sts.amazonaws.com,
    // cloudformation, api.sagemaker, runtime.sagemaker, servicequotas, application-autoscaling, monitoring and logs
    // (.<r>.amazonaws.com), s3.<r>.amazonaws.com, *.s3.<r>.amazonaws.com, huggingface.co, pypi.org,
    // files.pythonhosted.org, registry.npmjs.org, github.com
    "deniedDomains": ["localhost", "*.localhost", "127.0.0.1", "[::1]", "169.254.169.254", "[fd00:ec2::254]", "169.254.170.2",
                      "host.docker.internal", "<this host's interface addresses, as IP literals>",
                      "oidc.<sso_region>.amazonaws.com", "portal.sso.<sso_region>.amazonaws.com", "*.awsapps.com",
                      "signin.aws.amazon.com", "*.signin.aws.amazon.com"],
    "deniedResolvedAddresses": ["<the devbox's public IPv4, if any>"],
    "allowLocalBinding": false,
    "allowAllUnixSockets": false
  }
}
```
- **What srt adds on its own** (verified, `README.md:914-930`): write denies on shell startup files, `.gitconfig`, `.git/hooks`, `.git/config`, `.vscode`, `.idea`, `.mcp.json`, `.claude/commands` and `.claude/agents`.
- **Why the extra denyWrite entries:** Claude Code's docs say "A sandboxed session that can write them can persist hooks, permission rules, or MCP servers that run unsandboxed the next time you launch Claude Code" (verified, sandbox-environments doc).
- **What srt does with a bad settings file:** a missing, empty or invalid file named with `--settings` makes srt refuse to start (verified, `README.md:177-185`). gpubox always passes `--settings` with the file it just wrote.
- **Linux without seccomp:** srt runs with unix sockets unrestricted and only warns (verified, `README.md:516`). So `gpubox agent` refuses to start when the architecture isn't x64 or arm64.
- **Two untested points:** whether read-denying host `/tmp` coexists with srt's built-in `/tmp/claude` write path (`README.md:532`), and the `CLAUDE_CODE_TMPDIR` override. T0 checks both (spike S1). srt keeps `/tmp/claude` writable whatever is denied (verified, `sandbox-utils.ts:576-585`), which is N18.
- **Why deny-all reads** (R-T1). A deny-list can't name every credential (N20). srt's `denyRead: ["/"]` denies each directory in `/`, and `allowRead` re-allows the carve-outs (verified, `README.md:561`, `:892`). A denied file inside a carve-out stays denied (verified, `README.md:900`), which is how setup hides `<project>/.env`. srt mounts the denies where a path really is. So they hold under every name, such as this devbox's `/home/<user> -> /local/home/<user>` (verified, `README.md:559`). srt expands `~` from `$HOME` (verified, `README.md:573`, `sandbox-utils.ts:358-363`, inferred for `$HOME`), so the broker writes absolute paths. The broker refuses a project root that holds a home directory or a credential path the AWS config chain names (opinion). S1 checks that the agent runs under these reads.
- **Paths must exist on Linux.** srt applies write grants only to paths that already exist (verified, sandbox-environments doc). A `denyRead` entry that doesn't exist when the command is wrapped hides nothing (verified, `README.md:578`). So the broker creates three things before every launch: the box's home (with `~/.claude/` and `~/.claude.json`, which Claude Code needs writable, same doc), its tmp dir and the outbox. These paths are box-writable and persist, so it does this only with 5.3 rule 5's primitives (R-T4). The box runs with `HOME` set to its own home.
- **Write denies on missing paths show up on the host (Linux).** For a `denyWrite` path that doesn't exist, bubblewrap creates an empty read-only file or directory on the host while the box runs. A `SIGKILL` leaves it behind (verified, `README.md:903`). An empty `.claude/settings.json` or `.envrc` may appear in the project for that time (inferred). The next launch removes such leftovers if they're still empty and no box of this user runs, with the same primitives (R-U10).
- **`allowPty` stays off** (N8), and so do `allowAppleEvents` (without it `open` and AppleScript fail, verified, `README.md:594`), `allowLocalBinding` and `allowAllUnixSockets`.
- **srt's control channel** isn't an escape hatch: srt points the `--control-fd` slot at `/dev/null` for the sandboxed command (verified, `README.md:251-255`). gpubox doesn't use `--control-fd`.
- **Egress:** open public egress is the default, and every local and sign-in deny stays (R-U3, opinion, question 15). The domain list is hygiene, not the boundary: P6 needs only the local denies, and the sign-in denies that make N19 harder. `gpubox agent --allowlist` turns the list on, and `--allow-domain x` extends it. A bare `*` is documented only for `deniedDomains` (verified, `README.md:457-459`), so how srt's CLI allows every public domain is unverified (S1). `deniedDomains` is checked first and wins over `allowedDomains` (verified, `README.md:459`). srt's resolved-address check already refuses hostnames that resolve to loopback, link-local, metadata or this host's own interface addresses. It does not refuse a 1:1-NAT public address (verified, `README.md:463-465`). That's why the IP literals are listed too.

**The box contract.** Every supported box must give C1 to C9. The human-side `gpubox doctor` checks them from inside a probe box it launches with the same policy (2.7).

| # | The box can't | Why |
|---|---|---|
| C1 | read anything outside its carve-outs (2.1). So it reads no credential that leads to the operator or to any principal with writes. That covers `~/.aws/{config,credentials,sso,cli,login}`, your SSO helper's session files, Granted and Leapp files, `~/.gpubox/config.toml`, `~/.gpubox/private`, the same under the account's real home or wherever the AWS config chain points, and other trees (N20). The agent can read keys inside the project unless setup hid them (8.1 item 14) | One SSO token mints every assigned permission set (verified, research A.1) |
| C2 | run the human's credential helpers against the human's stores (credential_process, aws-vault, Granted, a company SSO helper, the keychain, Secret Service) | A helper is a credential (research A.1, A.2) |
| C3 | reach host loopback, link-local (IMDS `169.254.169.254`, `169.254.170.2`) or the Docker host gateway | Loopback credential servers, CDP ports, the UI, IMDS on devboxes |
| C4 | use local IPC with human-side processes: unix sockets, D-Bus, X11 and Wayland, AppleEvents, other terminals, inherited fds | Typing into the human's terminal, driving apps |
| C5 | see human-side processes: ptrace, `/proc/<pid>/environ` and `mem` | The broker holds operator credentials during an apply. This devbox has ptrace_scope 0 (verified, groundwork 4.12) |
| C6 | write human-side gpubox state, the human's startup files, or the files above that run outside the box later | Writes there shape approvals or persist code |
| C7 | write the human-side gpubox install or its interpreter, or srt, its Node.js runtime, `bwrap` and `socat` | Otherwise the agent patches the approver, or the box itself for the next launch. A project-local srt (an npm devDependency) is refused for this reason (opinion) |
| C8 | inherit any variable outside gpubox's allowlist: `HOME`, `PATH` (rebuilt from system dirs and the installs), `TERM`, `COLORTERM`, `LANG`, `LC_*`, `TZ`, `TMPDIR`, `CLAUDE_CODE_TMPDIR`, `AWS_CONFIG_FILE`, `AWS_SHARED_CREDENTIALS_FILE=/dev/null`, `AWS_REGION`, `GPUBOX_SIDE`, the broker-minted `AWS_BEARER_TOKEN_BEDROCK` (4.5), and agent settings named at setup that don't look like secrets. srt itself starts with only this environment, because its proxy runs outside the box (R-T5) | Claude Code passes its environment to children (research A.7). A deny-list misses tokens it doesn't name (other clouds, package registries) |
| C9 | turn the box off from inside | The policy file is outside its reads and writes, and srt has no in-box escape hatch. Claude Code's built-in Bash sandbox does have one (`dangerouslyDisableSandbox`, research A.7), which is why that sandbox alone isn't a supported box |

### 2.2 Daily flow in the terminal
1. **The human runs `gpubox agent -- claude`** in the project. The broker:
   1. refuses if it's already inside a box (`agent-side`).
   2. checks srt, bubblewrap and seccomp (Linux), stack ≥ 0.7, that the gpubox install isn't under a project root, and the policy hash.
   3. checks the source credentials. If the SSO session has expired, it runs `aws sso login --profile <p>` in this terminal *before* the box starts.
   4. assumes `gpubox-agent` and writes `creds.json` for the box (4.1).
   5. starts the UI on 127.0.0.1 at a random port, and opens the browser through a 0600 redirect page in `private/` (today's `write_redirect`, `ui/server.py:207-217`, moved).
   6. starts srt and the box on a pty the broker owns, and relays it to this terminal. Their environment holds only the C8 allowlist, and no inherited fds (`HOME` is the box's home, `AWS_CONFIG_FILE` the box profile, and srt's own environment carries `CLAUDE_CODE_TMPDIR`). So terminal input the box injects reaches only the box (N7). On the way out, the relay drops clipboard-setting sequences such as OSC 52 (N17). The broker writes nothing to this terminal while the agent runs. Its log goes to `private/`.
2. **The agent runs `gpubox deploy --json`.** In the box this writes a proposal and exits 3 with `needs-approval`, `approve_at ["gpubox ui", "gpubox approve"]`. The agent tells the human: "Approve the pending `deploy` of `chat-a1b2c3` in the gpubox tab." The human picks plans by deployment and command, never by a hash quoted in chat (R-T8).
3. **The human approves in the tab** (2.3). The other way is `gpubox approve`, by the absolute path setup printed. Run it in a terminal outside the box, where the project's environment isn't active (N24). On macOS it's the browser only until S2 passes.
   - It shows one pending plan at a time, oldest first, and prints the full summary (5.5), with every agent-controlled string escaped.
   - The human types `yes`. It applies in that process, as today's TTY path does (`consent.py:287-309`). With `RequireMfa` it asks for the code after `yes`, as today.
4. **The agent follows** `gpubox events --follow` until `ready`.
5. **When the agent exits,** the broker waits for any running apply, flushes pending terminal input, and exits. Pending plans stay approvable from `gpubox approve` or `gpubox ui`.

The human can still type `gpubox deploy -d <id>` in their own terminal. That is the human-side plan, prompt and apply, as today. The one difference: it reads the project under the 5.3 rules, because the box can write it.

### 2.3 Daily flow in the browser
1. The tab that `gpubox agent` opened shows one pending plan at a time, oldest first, with a count of the rest:
   - the fields in 5.5.
   - the source: "from your agent box (srt, `~/code/proj`)", "box config changed: boundary unknown" (2.5), or "from a process with your credentials: consent is not a boundary here".
   - "matches what your agent planned: yes / no". That only compares with the agent's own claim, so the changes against what's deployed now come first (5.5).
   - a warm-window selector, and on a first deploy "Will others call this?" (3.6). Changing either re-renders the plan, which gives a new hash.
   - Approve and Refuse.
2. The human clicks Approve. The tab follows the phases. The agent sees `consent succeeded via ui`, then the phases, then `ready`.
3. To reopen the tab, run `gpubox ui --open` in a human terminal. It attaches to the running broker through `private/broker.lock`.
4. Without `gpubox agent` running (a devcontainer or OS-user box, or approving later), `gpubox ui` is the broker by itself.

### 2.4 Headless devbox over SSH
- The agent box and the broker both run on the devbox, in the human's SSH session (often inside tmux). That's the same layout as a laptop.
- **The documented default is `gpubox approve` in a second tmux pane or SSH session,** by the absolute path setup printed (R-U7). It needs no port forward and no token link.
- **The UI is optional:**
  1. `ssh -L 8765:127.0.0.1:8765 devbox`, then `gpubox agent --port 8765 -- claude`.
  2. The broker prints nothing while the agent runs, so in a second SSH session run `gpubox ui --open --print`. It prints the tokenized `http://127.0.0.1:8765/?token=...` link. The bare URL without the token gets 401 `no-session` (verified, `ui/server.py:155-157`).
  3. Open that link in the laptop's browser.

  On Linux the box can't read that second terminal (fresh `/dev`, no tmux socket). The box can't reach the devbox's loopback, so the forwarded port is the human's only. Other OS users on the devbox can reach it, which is what the token is for.
- **SSH agent forwarding** (`ssh -A`) is safe for the box: `SSH_AUTH_SOCK` is scrubbed, its socket under `/tmp` is read-denied, and seccomp refuses `socket(AF_UNIX)` (inferred, from `README.md:974-986`). Processes outside the box can still use it, as today.
- **The devbox instance profile:** the box can't reach IMDS (C3). Processes outside the box can, as today. If that role can assume `gpubox`, list it in `DeployPrincipals` knowingly.

### 2.5 Agents that can't be wrapped (IDE agents such as Cursor or VS Code agent mode)
- Use the devcontainer recipe: `gpubox agent setup --devcontainer` patches `.devcontainer/devcontainer.json`. Its output says that IDE agents need Docker and this recipe (R-U9).
  - **Mounts:** `~/.gpubox/state` read-only, the box's outbox read-write, the box's `agent/` dir read-only. Nothing else from `~/.aws` or `~/.gpubox`.
  - **The box can't edit itself** (N23, R-T2). `.devcontainer/`, the N5 paths and srt's mandatory-deny list are bind-mounted read-only over the project mount. Setup creates missing ones first, with 5.3 rule 5's primitives. Whether those binds hold and the IDE still opens the project is spike S9 (inferred).
  - **Config hash:** setup records the config's sha256. The broker re-hashes it under the 5.3 rules on each render and labels that box's proposals "box config changed: boundary unknown" when it differs.
  - **Firewall:** drop `169.254.169.254`, `169.254.170.2`, `host.docker.internal` and the host gateway. Anthropic's reference firewall "allows the whole host /24 network" (verified, research A.7), so gpubox's patch narrows it.
- The host runs `gpubox ui` as the broker. Proposals carry container paths, which the broker maps back through the recorded mount table.
- Whether Docker Desktop's `host.docker.internal` reaches host services bound to 127.0.0.1 is unverified, and that's why the firewall blocks it.

### 2.6 CI
- **In P6, CI can plan, observe and invoke only.** A CI role or GitHub OIDC role goes in the new `AgentPrincipals` parameter, which may assume only `gpubox-agent`. The operator trust denies it explicitly (3.3).
- **Applies from CI aren't in P6.** The human applies from their own machine on the same commit. Plans are deterministic, so the hash matches what CI planned when nothing live changed.
- **A later option (P6c, opinion):** a GitHub environment with required reviewers and self-review prevention, whose deploy job's OIDC role is in `DeployPrincipals`, conditioned on `sub = repo:<org>/<repo>:environment:gpubox-apply`. GitHub releases the credential only after a reviewer approves (verified, research C.3). Question 9.

### 2.7 Agents run without a box, and `gpubox doctor`
- **An agent started normally** still works as today: gated commands write pending plans and exit 3. The broker labels those plans "from a process with your credentials". The consent page, `needs-approval` and `doctor` all say "boundary off".
- **`gpubox doctor` in the box** (`GPUBOX_SIDE=agent`, which is only a hint for messages) probes from inside:
  - reads of `~/.aws/sso/cache`, `~/.gpubox/private` and `/proc/1/environ`.
  - a connect to 127.0.0.1 and the UI port, a D-Bus or tmux socket, and IMDS.
  - a write to `state/`.
  - `sts:AssumeRole` on `gpubox`, which must be AccessDenied.
  - the caller identity, which must be `assumed-role/gpubox-agent/...`.

  It prints `{"side":"agent","box":"srt","boundary":"on|partial|off","checks":[...]}`. That output is the agent's own report, which a hostile agent can fake. It tells the agent what works, not the human.
- **`gpubox doctor` on the human side** is what the human trusts. It launches its own short-lived box with the same generated policy, runs the same probes in it, and prints the result in the human's terminal. It also checks:
  - bootstrap ≥ 0.7, the agent role exists, and the trust Deny is present.
  - `DeployPrincipals` holds no account root and doesn't overlap `AgentPrincipals`.
  - the install isn't under a box root.
  - srt's pinned version, bubblewrap and seccomp.
  - keychain-backed helpers in `~/.aws/config` (macOS: "partial").
  - the user's own trees the probe box can still read beyond the carve-outs, and whether `$HOME` differs from the account's home (N20).
  - `command -v gpubox` in the current shell resolving under a box root (warn, N24).
  - a devcontainer config whose hash differs from setup's (N23).
  - a leftover `[profile gpubox]` operator profile (warn).
  - `RequireMfa` with a role-session source (warn, as today's spec says).

  It checks the box policy and the AWS roles on this machine. It can't show that the agent you're talking to was started in a box. It also can't rule out srt or kernel bugs, the project-file gap (8.1 item 2) or browser automation (TA1). The per-plan source label on the consent page is the check for the first (R-C4).
- **The skill** tells the agent to run `gpubox doctor --json` first. If `side` is `human`, the agent tells the person: "Consent is only a convention in this setup. Restart me with `gpubox agent -- claude`."

### 2.8 When something fails
| Failure | What the user sees | Fix |
|---|---|---|
| srt, bubblewrap, socat or seccomp missing | `gpubox agent` refuses to start, with install lines | install, or `--box none`, which prints "boundary off" |
| Ubuntu 24.04 blocks user namespaces | srt's error, plus the AppArmor fix line | the AppArmor profile (Claude Code sandboxing doc) |
| The broker exits while the agent runs | the box's gpubox reports `agent-credentials-expired` within 15 min | restart `gpubox agent`, or run `gpubox ui` |
| The SSO session expires | a banner, "AWS sign-in expired" | `aws sso login` in a human terminal |
| `app/` or `gpubox.toml` is a symlink, or a file has two hard links | render refused: `bundle-symlink`, `hardlinked-file`, `outside-box` | replace them with real files |
| The agent edits after approval | `plan-changed` before any write | approve the new render |
| The agent's hash and the broker's differ | approvable, flagged | look at what changed, usually live state |
| With `--allowlist`, the agent needs a domain that isn't listed | srt names the host | `--allow-domain x` |
| git over SSH from the box | an error that names the fix: there's no `~/.ssh` or agent socket in the box | HTTPS with a fine-grained token scoped to the repo, or push outside the box (R-U4) |
| `docker` in the box (own images, M1b) | no daemon socket | M1b's consented image build. A Dockerfile is agent-written code, so the build runs in a credential-free box, like vendoring (5.3 rule 6), never as the human (R-U4) |
| The agent updates itself | its install dir is read-only in the box | update it from a human terminal (R-U10) |
| An empty `.envrc` or `.claude/settings.json` in `git status` after a crash | srt's leftover mount point (2.1) | the next `gpubox agent` removes it (R-U10) |
| The warm-window scale-in misses because the IC is `Updating` | the second action 10 min later applies it, and `status` warns "warm past window" | `gpubox stop` |
| An old CLI or a 0.6 stack | legacy mode, with a "boundary off: bootstrap 0.6" banner | update the stack |

---

## 3. Roles and IAM

All of this is in `src/gpubox/bootstrap/gpubox.yaml`, which moves from `0.6-draft` to `0.7-draft`.

**Version note.** The uncommitted Part B work in the worktree already sets `BootstrapVersion: 0.7-draft` for a different change. It narrows the operator's `Reads` (`sagemaker:Describe*` becomes `DescribeEndpoint` and `DescribeEndpointConfig`, plus new `ReadOwnNames` and `LogsReadOwnNames` statements). It also drops `cloudformation:DescribeStacks` from the operator, because the stack is read with the source (verified, working tree `gpubox.yaml:150-181`, `:253`). If that lands first, read every P6 "0.7" below as 0.8, and "0.6" as 0.7. The narrowing fits P6: P6's agent role scopes the same reads the same way.

### 3.1 Principals
| Principal | Trusted by | Used for | Where its credentials live |
|---|---|---|---|
| `gpubox-agent` (new role) | `DeployPrincipals` (the broker mints agent sessions with the human's source), and optional `AgentPrincipals` (CI) | plan, status, logs, invoke, the UI proxy, the broker's renders, snippets | `creds.json` for the box (15 min), and broker memory |
| `gpubox` (operator, same name) | `DeployPrincipals` only, optionally with MFA. It explicitly denies `gpubox-agent` and `AgentPrincipals` | writes, the smoke request, waits and sweeps, inside an approved apply only | broker or `gpubox approve` memory, for one apply |
| `gpubox-runtime` | sagemaker.amazonaws.com (unchanged) | containers | n/a |

For M4 (opinion): `gpubox-agent` maps to the EKS `gpubox-observers` and `gpubox-invokers` groups, and the operator to `gpubox-deployers` (spec section 7, EKS).

### 3.2 `gpubox-agent`: plan, observe, invoke
Each action maps to a call site in groundwork sections 1a to 1c. A T0 test keeps this list equal to a golden list frozen in the test file, and to the `AGENT_ACTIONS` registry in code (10.1-6).
```yaml
  AgentRole:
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
          - !If [HasAgentPrincipals,
                 {Sid: AgentOnlyPrincipals, Effect: Allow, Principal: {AWS: !Ref AgentPrincipals}, Action: sts:AssumeRole},
                 !Ref AWS::NoValue]
      Policies:
        - PolicyName: gpubox-agent
          PolicyDocument:
            Version: "2012-10-17"
            Statement:
              - Sid: QuotaCountAccountWide     # plan counts every endpoint's instances (preflight.py:47-70)
                Effect: Allow
                Action: [sagemaker:ListEndpoints, sagemaker:DescribeEndpoint, sagemaker:DescribeEndpointConfig]
                Resource: "*"
              - Sid: Quotas                    # preflight.py:19-25
                Effect: Allow
                Action: servicequotas:GetServiceQuota
                Resource: !Sub "arn:aws:servicequotas:*:${AWS::AccountId}:sagemaker/*"
              - Sid: OwnModelsAndIcs           # live state, status, the invoke zero-copy check; not foreign models' env
                Effect: Allow
                Action: [sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:model/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
              - Sid: ScalingReads              # SAR: no resource types for these Describes, so "*" (verified)
                Effect: Allow
                Action: [application-autoscaling:DescribeScalableTargets, application-autoscaling:DescribeScalingPolicies,
                         application-autoscaling:DescribeScheduledActions]
                Resource: "*"
              - Sid: AlarmReads                # SAR: alarm* resource type (verified); spike S6 confirms, else "*"
                Effect: Allow
                Action: cloudwatch:DescribeAlarms
                Resource: !Sub "arn:aws:cloudwatch:*:${AWS::AccountId}:alarm:gpubox-*"
                # 2026-10-13, the P6 T2 run: shipped as "*". DescribeScalingPolicies has Application Auto Scaling check DescribeAlarms as the caller on alarm:*, which refused this ARN for real.
              - Sid: LogGroupLookup            # live state's describe_log_groups (resources.py:52-54)
                Effect: Allow
                Action: logs:DescribeLogGroups
                Resource: "*"                  # SAR: no resource types, so an ARN here would grant nothing (verified)
              - Sid: OwnLogs                   # gpubox logs: FilterLogEvents only (logs.py:88-105)
                Effect: Allow
                Action: logs:FilterLogEvents
                Resource:
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/Endpoints/gpubox-*:*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*"
                  - !Sub "arn:aws:logs:*:${AWS::AccountId}:log-group:/aws/sagemaker/InferenceComponents/gpubox-*:*"
              - Sid: ThisStack                 # aws.read_stack (aws.py:145-177)
                Effect: Allow
                Action: cloudformation:DescribeStacks
                Resource: !Ref AWS::StackId
              - Sid: ArtifactsExistOnly        # plan asks "does the key exist" with ListObjectsV2; no object reads
                Effect: Allow
                Action: s3:ListBucket
                Resource: !GetAtt Bucket.Arn
              - Sid: InvokeOwnTagged           # split out of ChangeOnlyOwnNamedTagged (gpubox.yaml:133-149)
                Effect: Allow
                Action: sagemaker:InvokeEndpoint
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition: {StringLike: {"aws:ResourceTag/gpubox:app": "*"}}
              - !If [HasBedrock,               # moved from the operator: Bedrock routes are invokes
                     {Sid: BedrockRoutes, Effect: Allow, Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream],
                      Resource: !Ref BedrockModelArns},  # profiles need their foundation-model ARNs too (4.5)
                     !Ref AWS::NoValue]
              - !If [HasAgentModel,            # the agent's own LLM, when it runs on Bedrock in this account (4.5)
                     {Sid: AgentModel, Effect: Allow,
                      Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream, bedrock:GetInferenceProfile],
                      Resource: !Ref AgentModelArns},  # the profiles AND their foundation-model ARNs in every Region (4.5)
                     !Ref AWS::NoValue]
              - !If [HasAgentModel,            # SAR: ListInferenceProfiles has no resource type, so it needs "*"
                     {Sid: AgentModelDiscovery, Effect: Allow, Action: bedrock:ListInferenceProfiles, Resource: "*"},
                     !Ref AWS::NoValue]
              - Sid: NothingElseEver           # a policy attached later can't add actions to this role
                Effect: Deny
                NotAction: [sagemaker:ListEndpoints, sagemaker:DescribeEndpoint, sagemaker:DescribeEndpointConfig,
                            sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent, sagemaker:InvokeEndpoint,
                            servicequotas:GetServiceQuota, application-autoscaling:DescribeScalableTargets,
                            application-autoscaling:DescribeScalingPolicies, application-autoscaling:DescribeScheduledActions,
                            cloudwatch:DescribeAlarms, logs:DescribeLogGroups, logs:FilterLogEvents,
                            cloudformation:DescribeStacks, s3:ListBucket, sts:GetCallerIdentity,
                            bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream,
                            bedrock:GetInferenceProfile, bedrock:ListInferenceProfiles]
                Resource: "*"
              - Sid: OnlyOwnSageMaker          # ... nor widen the listed actions to other resources (R-T6)
                Effect: Deny
                Action: [sagemaker:InvokeEndpoint, sagemaker:DescribeModel, sagemaker:DescribeInferenceComponent]
                NotResource: [<the endpoint/gpubox-*, inference-component/gpubox-* and model/gpubox-* ARNs above>]
              - Sid: OnlyOwnLogs
                Effect: Deny
                Action: logs:FilterLogEvents
                NotResource: [<the four OwnLogs ARNs>]
              - Sid: OnlyListedBedrock         # BedrockModelArns plus AgentModelArns; Resource "*" when both are empty
                Effect: Deny
                Action: [bedrock:InvokeModel, bedrock:InvokeModelWithResponseStream, bedrock:GetInferenceProfile]
                NotResource: [<both lists>]
```

**Notes on the agent role:**
- **The guard Deny** also denies `sts:AssumeRole` to every role in every account, so a session can't chain anywhere. `sts:GetCallerIdentity` needs no permission and works even under an explicit Deny (verified, [GetCallerIdentity](https://docs.aws.amazon.com/STS/latest/APIReference/API_GetCallerIdentity.html): "If an administrator attaches a policy to your identity that explicitly denies access to the `sts:GetCallerIdentity` action, you can still perform this operation"). It's in the NotAction list anyway, for readers.
- **The guard stops new actions, not wider resources** (R-T6). A broad managed policy an admin attaches later could still grant the listed actions on `*`. That means invoke on any endpoint, every log group, or any Bedrock model, which is uncapped spend. The three `NotResource` Denies stop that for the actions that cost money or read other apps' data. The other ARN-scoped grants (`DescribeAlarms`, `DescribeStacks`, `ListBucket`, `GetServiceQuota`) are reads, so widening them is a confidentiality question only (8.1 item 8). Joining the two Bedrock lists in CloudFormation without an empty element is (inferred). T0 parses it and the T2 simulator checks it (10.2-1).
- **Every action name above exists and is spelled as AWS spells it** (verified, SAR). Resource scoping, by the SAR's resource-type column: `DescribeModel` (`model*`), `DescribeInferenceComponent` (`inference-component*`), `InvokeEndpoint` (`endpoint*`, plus optional `inference-component`, with `aws:ResourceTag`), `DescribeAlarms` (`alarm*`), `FilterLogEvents` (`log-group*`), `DescribeStacks` (`stack`), `ListBucket` (`bucket`) and `GetServiceQuota` (`quota`, ARN `arn:${Partition}:servicequotas:${Region}:${Account}:${ServiceCode}/${QuotaCode}`) take ARNs. `ListEndpoints`, the three Application Auto Scaling Describes, `DescribeLogGroups`, `ListInferenceProfiles` and `GetCallerIdentity` have no resource type, so they need `"*"`.
- **Coverage against the call map** (groundwork 1a to 1c). The role covers the in-box preamble (`GetCallerIdentity`, `DescribeStacks`), plan (the account-wide quota count, `GetServiceQuota`, the live-state Describes, `DescribeLogGroups`, and S3 existence as `ListObjectsV2`), status, logs, invoke, `bootstrap status`, the UI proxy and the warm-window status reads (`DescribeScheduledActions`). `bootstrap print` calls `iam:GetRole` (`bootstrap.py:45-50`), so it works only on the human side, which is where it belongs. The apply's wait and failure tail (`logs:DescribeLogStreams`, `logs:GetLogEvents`, `logs.py:20-64`) run as the operator, so the agent doesn't get them.
- **No `s3:GetObject`** (graft from human-presence). Plan needs only "does this key exist". `ListObjectsV2(Prefix=key, MaxKeys=1)` answers that with `s3:ListBucket`. The code must compare the returned key to `key` exactly, because a prefix also matches longer keys (inferred). Live state needs nothing else from the object (verified, `preflight.py:132-133` only records presence). Today `resources.describe` calls `head_object` (verified, `resources.py:56-57`), and P6 switches it to a list on the agent side. That also closes the bundle read-back half of N1 and N16 (inferred).
- **Never granted:**
  - SageMaker: every `Create*`, `Delete*` and `Update*` action, `AddTags`, `DeleteTags` and `UpdateInferenceComponentRuntimeConfig`.
  - Application Auto Scaling: every write, including scheduled actions.
  - CloudWatch: `PutMetricAlarm`, `DeleteAlarms`, `SetAlarmState`, `EnableAlarmActions`, `DisableAlarmActions` and `PutMetricData`. `SetAlarmState` runs the alarm's actions, so it's a wake right (verified, [SetAlarmState](https://docs.aws.amazon.com/AmazonCloudWatch/latest/APIReference/API_SetAlarmState.html), via iam-split).
  - S3: `GetObject`, `PutObject`, `DeleteObject` and `AbortMultipartUpload`.
  - IAM: anything, including `PassRole` and the `*MFADevice` writes.
  - CloudFormation writes, `rolesanywhere:*`, `sso:*`, `sts:AssumeRole` and `sts:TagSession`.
  - ECR push (own images, section 7), and SageMaker training jobs (M1c).
- This answers research D.5.3 ("trust tampering"): the agent has no way to rewrite a trust or add a device (inferred, by construction).
- **Scoping that needs checking:** the SAR lists the resource types (above), but whether alarm-ARN `DescribeAlarms` and log-group `FilterLogEvents` work as written in practice is (inferred). Spike S6 checks this. Widening to `*` is safe because they're reads.

### 3.3 `gpubox` (operator): its trust, and what changes in its policy
**Trust** (today `gpubox.yaml:92-98`):
```yaml
      AssumeRolePolicyDocument:
        Version: "2012-10-17"
        Statement:
          - Sid: HumansOnly
            Effect: Allow
            Principal: {AWS: !Ref DeployPrincipals}
            Action: [sts:AssumeRole, sts:TagSession]           # TagSession: the plan-hash session tags (3.4)
            Condition: !If [Mfa, {Bool: {"aws:MultiFactorAuthPresent": "true"}}, !Ref AWS::NoValue]
          - Sid: NeverTheAgentRole                             # holds even if someone later trusts the account root
            Effect: Deny
            Principal: {AWS: "*"}
            Action: [sts:AssumeRole, sts:TagSession]
            Condition: {ArnLike: {"aws:PrincipalArn": !Sub "arn:aws:iam::${AWS::AccountId}:role/gpubox-agent"}}
          - !If [HasAgentPrincipals,
                 {Sid: NeverAgentPrincipals, Effect: Deny, Principal: {AWS: "*"},
                  Action: [sts:AssumeRole, sts:TagSession],
                  Condition: {ArnLike: {"aws:PrincipalArn": !Ref AgentPrincipals}}},
                 !Ref AWS::NoValue]
```
- For a role session, `aws:PrincipalArn` is the role's ARN, not the session's (verified, [condition keys](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-keys.html): "For IAM roles, the request context returns the ARN of the role"). Spike S6 still checks it in the test account.
- **Why both Denies use `aws:PrincipalArn`, not `Principal: <ARN>`.** IAM stores a role or user ARN in a trust policy's `Principal` as that identity's unique ID. If the role is deleted and recreated, the statement silently stops matching. Condition-key ARNs aren't converted (verified, [Principal element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_principal.html), IAM role principals). For an Allow, that failure is closed. For a Deny it would fail open, so the Denies match on the ARN.
- `gpubox bootstrap print` refuses an account-root principal in `DeployPrincipals`, and any overlap with `AgentPrincipals` (opinion). A CloudFormation `Rules` assertion for root is possible if Rules accept `!Sub` with pseudo parameters (unverified).

**Policy changes, statement by statement** (today `gpubox.yaml:104-233`):

| Statement (lines) | Change | Why |
|---|---|---|
| CreateOnlyNamedAndTagged (104-114) | Split out **CreateEndpointConfig** with the same name, tag and region conditions, plus `ForAllValues:StringEquals {"sagemaker:InstanceTypes": !Ref AllowedInstanceTypes}` and `Null {"sagemaker:InstanceTypes": "false"}`. `ForAllValues` on a missing key passes vacuously, hence the `Null`. | An AWS-side cap on what any approved or misused session can create (graft from human-presence). The default is the shipped allowlist: ml.c6i.xlarge, ml.c7i.xlarge, ml.g6.xlarge (verified, `instances.json`). Whether the key is present on IC-style configs is spike S7 |
| CreateInferenceComponentOwnNames, TagOnlyOwnNames (115-132) | unchanged | |
| ChangeOnlyOwnNamedTagged (133-149) | Remove `UpdateInferenceComponent` and `InvokeEndpointWithResponseStream`. Keep `InvokeEndpoint` for the smoke request. | No call sites (verified, groundwork 1d) |
| Reads (150-166) | Remove `cloudwatch:GetMetricData`, `servicequotas:ListServiceQuotas` and `pricing:GetProducts`. | No call sites (verified, groundwork 1d). Renders now run as the agent (3.5) |
| PassOnlyRuntimeRole, AutoscalingServiceLinkedRole, ScalingCreateTagged (167-192) | unchanged, now human-gated | ScalingCreateTagged keeps its documented residual |
| ScalingChangeOwnTagged (193-207) | unchanged. `PutScheduledAction` and `DeleteScheduledAction` become used, by the warm window | Scheduled actions are authorized against their target's tags (verified, comment at `gpubox.yaml:194-195`) |
| AlarmsOwnNames (208-211) | Keep. `DeleteAlarms` removes legacy wake alarms. `PutMetricAlarm` and `TagResource` serve only opt-in `wake = "traffic"` | 3.6 |
| AutoScalingCallerCheck (212-219) | unchanged, operator only, never copied to the agent | AWS checks the caller (verified, M0 (h)) |
| LogsOwnNames (220-225) | Remove `PutRetentionPolicy` and `logs:TagResource`. Keep `DeleteLogGroup`. | No call sites (verified) |
| Artifacts (226-229) | unchanged. **Only the operator writes the bucket now** | Closes groundwork 4.15 |
| Bedrock (230-233) | moves to the agent | It's an invoke |

`MaxSessionDuration` stays 3600. Sessions chained from SSO or role sources are capped at 1 h anyway, and `assume()` already re-assumes during long waits (verified, `aws.py:228-261`).

### 3.4 Operator session hardening (on by default once spike S8 passes; shipped without the session policy if S8 fails)
This is an engineering default, not a question for the human: it narrows what one apply can touch and costs the user nothing (opinion).
- **Session name:** `gpubox-<dep>-<H[:8]>`, which fits 64 characters because deployment IDs are at most 31 (os-separation design, `ids.py:13`).
- **Session tags:** `gpubox:plan = H[:32]` and `gpubox:via = ui|tty`. CloudTrail then ties every write to the approved plan.
- **Session policy** (at most 2,048 packed characters, with the effective rights the intersection with the role's, verified, research D.3):
```json
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"*","Resource":[
   "arn:aws:sagemaker:<r>:<acct>:*/gpubox-<dep>","arn:aws:sagemaker:<r>:<acct>:*/gpubox-<dep>-????????",
   "arn:aws:cloudwatch:<r>:<acct>:alarm:gpubox-<dep>-wake-alarm",
   "arn:aws:logs:<r>:<acct>:log-group:/aws/sagemaker/*/gpubox-<dep>","arn:aws:logs:<r>:<acct>:log-group:/aws/sagemaker/*/gpubox-<dep>:*",
   "arn:aws:s3:::<bucket>","arn:aws:s3:::<bucket>/weights/*","arn:aws:s3:::<bucket>/bundles/*","arn:aws:s3:::<bucket>/leases/*",
   "arn:aws:iam::<acct>:role/gpubox-runtime",
   "arn:aws:iam::<acct>:role/aws-service-role/sagemaker.application-autoscaling.amazonaws.com/*"]},
 {"Effect":"Allow","Action":["sagemaker:List*","sagemaker:Describe*","application-autoscaling:*",
   "cloudwatch:PutMetricAlarm","cloudwatch:DeleteAlarms","cloudwatch:DescribeAlarms",
   "sagemaker:UpdateInferenceComponentRuntimeConfig","tag:GetResources","logs:DescribeLogGroups",
   "servicequotas:GetServiceQuota"],"Resource":"*"}]}
```
- **Exact names, not prefixes.** IDs are `<slug>-<6 hex>` with a slug that may contain `-` (verified, `ids.py:13`). So `gpubox-<A>-*` would also match a deployment whose slug starts with A's whole ID, which a hostile agent can create on purpose. The policy names only `gpubox-<dep>` (endpoint, IC) and `gpubox-<dep>-` plus 8 characters. Those 8 characters are the Model and endpoint config suffix `hash8` (verified, `ids.py:61-66`, `render.py:3-5`). IAM's `?` matches one character. The alarm is the one gpubox makes (`render.py:79`).
- **What it narrows:** SageMaker creates and deletes, and log-group writes, to this one deployment's names. A bug or confused deputy in the broker can't delete deployment B's endpoint, IC, Model, config or log groups while it applies A. For alarms, the first statement's ARN adds only `cloudwatch:TagResource` on the wake alarm (opt-in `wake = "traffic"`). The second statement's caller-check grants already cover alarm writes on `*`.
- **What it can't narrow:**
  - the AutoScalingCallerCheck actions, which AWS checks on `*` (verified, M0 (h), `docs/spikes/2026-10-11-m0-results.md:53`). So an operator session can still change any alarm, any IC's copy count (`UpdateInferenceComponentRuntimeConfig`), and, through `application-autoscaling:*`, any scalable target, scaling policy or scheduled action. Scalable-target ARNs carry random IDs, so names can't scope them, and the role's `gpubox:app` tag condition stays the only guard there.
  - S3. Weights (`weights/<org>--<name>/<sha>/`) and bundles (`bundles/<sha>.tar.gz`) are content-addressed and shared across deployments (verified, `render.py:67-68`, `:142`, working tree `ship/leases.py:1-11`). So the policy can narrow S3 only to gpubox's three prefixes, not to one deployment.
- **Unchecked:** that an ARN wildcard matches across `/` (inferred), and whether RegisterScalableTarget's caller check still passes under it. Spike S8 checks both, plus the 2,048-character fit for the longest deployment ID and a long model ID. The S3 prefixes match the code: `weights/`, `bundles/` and `leases/` (verified, working tree `ship/leases.py:22`, `docs/verification.md`).

### 3.5 What leaves the operator role
| Capability | Today (verified) | After P6 |
|---|---|---|
| `plan` reads | operator, or the source under MFA (`aws.py:294-307`) | `gpubox-agent`, on both sides |
| `status`, `logs` | operator | `gpubox-agent` |
| `gpubox invoke`, the UI proxy | operator, always (`invoke/sagemaker.py:251-254`, `ui/server.py:246`) | `gpubox-agent`. The proxy never holds an operator session |
| The re-render before an apply | operator | `gpubox-agent`, so the agent's render and the broker's use the same rights and their hashes match (opinion) |
| Reading the stack | source plus operator | In the box, `gpubox-agent` (the `ThisStack` statement). On the human side, the source, as today: it needs `AgentRoleArn` before it can be `gpubox-agent`. `bootstrap print` and `bootstrap status` keep using the source |
| Bedrock route invokes | operator | `gpubox-agent` |
| Snippets' AWS profile | `gpubox` (operator), `snippets.py:29` | `gpubox-agent` |
| Writes, the smoke request, waits, the sweep, the receipt | operator | operator, **only** inside an approved apply on the human side |

### 3.6 Invoke on a scaled-to-zero endpoint: the question and the answer
**The question.** At 0 copies, an allowed InvokeEndpoint returns 400 and fires the wake alarm. The alarm adds a copy and an instance (verified, M0 (b), `docs/spikes/2026-10-11-m0-results.md:20-24`, the wake policy and alarm at `render.py:221-255`). So with today's wiring, invoke rights are wake rights. Each wake costs about $0.11 on c6i and $0.75 on g6. Steady traffic can keep a g6 deployment warm for about $822 a month (groundwork 5b, inferred). P6 keeps "the agent can invoke", so invoke must stop being a way to start spend.

**The answer** (opinion, and spikes S4 and S5 must pass first):
1. **`wake = "start"` is the default.** `deploy_requests` (`render.py:123`) stops rendering the `<ep>-wake` step policy and the `<ep>-wake-alarm` alarm.
   - The scalable target (Min 0, Max 1) and target tracking stay, so idle scale-in to zero still works.
   - At 0 copies an invoke gets 400 "no capacity", and nothing wakes. AWS documents scale-out from zero only as a step scaling policy on a `NoCapacityInvocationFailures` alarm (verified, [Scale an endpoint to zero instances](https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html)). That target tracking alone can't scale out from zero copies is (inferred). S5 proves it.
   - Waking is `gpubox start`, which is consented. The UI's Start button files a `start` proposal.
   - `status` reports `scaling_armed` as "the wake alarm exists" today (verified, `status.py:99-101`). With no alarm by default, that would read false for every healthy deployment. So it changes to "the scalable target exists". The warm-window end comes from `DescribeScheduledActions`.
2. **A warm window on every consented `deploy` and `start`.** Two new requests of kind `scheduled-action`:
   ```
   application-autoscaling:PutScheduledAction {ServiceNamespace: sagemaker, ResourceId: inference-component/gpubox-<dep>,
     ScalableDimension: sagemaker:inference-component:DesiredCopyCount, ScheduledActionName: gpubox-<dep>-warm-until,
     Schedule: "at(<WARM_UNTIL>)", ScalableTargetAction: {MinCapacity: 0, MaxCapacity: 0}}
   ... and gpubox-<dep>-warm-until-2 at WARM_UNTIL + 10 min (iam-split's retry, for an IC that was Updating)
   ```
   - The plan hashes `warm_s`, the relative length. Apply fills in the absolute time, as it already does for the wake policy's ARN (`apply.py:300-315`), so re-renders still match (inferred).
   - The default is 4 h, and the range is 15 min to 24 h, set in `gpubox.toml` or the consent page's selector (question 5).
   - When it fires, Max 0 scales the IC in. Application Auto Scaling "scales in … to the specified maximum capacity" (verified, [scheduled scaling](https://docs.aws.amazon.com/autoscaling/application/userguide/scheduled-scaling-policy-overview.html), via iam-split). Then managed instance scaling releases the instance, about 13 min later (M0 (b): 1644 − 883 s, inferred).
   - A scheduled action fails if the resource isn't scalable at that moment, such as an IC that's `Updating` (verified, same doc), hence the second action. A Creating IC isn't affected by a scheduled action at all (verified, M0 (f), `docs/spikes/2026-10-11-m0-results.md:34`). So `status` warns `warm-past-window` and `stuck-past-window`.
   - `stop` and `down` delete both actions. `start` puts fresh ones.
3. **What one approval can cost, at most** (inferred): the price × the window, plus the release tail.
   - 4 h on ml.c6i.xlarge: $0.82 plus about $0.04.
   - 4 h on ml.g6.xlarge: $4.51 plus about $0.24.
   - The agent can't extend the window: it holds no scaling write.
4. **`idle = "off"`** means the human approved an always-warm copy. Consent shows "$X/month while deployed", and invokes add nothing above 1 copy (MaxCapacity 1, MaxInstanceCount 1, verified, `render.py:157-162`, `:201`). No warm window applies.
5. **`wake = "traffic"` is opt-in,** for apps with real callers. It keeps today's alarm. Consent says: "anyone who can invoke, your agent included, can wake this; each wake costs about $0.75 on ml.g6.xlarge; the warm window still applies." After the window, Max 0 blocks wakes until the next consented `start` (inferred).
   - **Shared links** (R-U5). With `wake = "start"`, callers get 400 after the window until the owner approves `start`. That surprises anyone who shared a link. So the first deploy's consent card asks "Will others call this?", a selector like the window's that re-renders the plan. Yes sets `wake = "traffic"` with a window, or with none. It also shows the most it can cost: per wake, and per month if called all the time ($822 on ml.g6.xlarge, groundwork 5b, opinion).
6. **`gpubox invoke` and the proxy** keep refusing at 0 copies (verified, `invoke/sagemaker.py:205-229`), so the UX doesn't change.
7. **Bedrock routes,** if `BedrockModelArns` is set, spend per token with no IAM cap (inferred). The consent page says so whenever a deployment has Bedrock routes.

### 3.7 Parameters, outputs, version
- **Parameters:**
  - `DeployPrincipals`: unchanged, humans only.
  - `AgentPrincipals` (new, optional): identities that may assume only `gpubox-agent`, such as a CI role.
  - `AgentModelArns` (new, optional): Bedrock inference profiles the agent's own LLM may call (4.5).
  - `AllowedInstanceTypes` (new, default the shipped allowlist).
  - `RequireMfa`, `AllowedRegions` and `BedrockModelArns`: unchanged.
- **Conditions:** `HasAgentPrincipals` and `HasAgentModel` (non-empty lists), built like today's `HasBedrock` (`gpubox.yaml:10`).
- **Outputs:** add `AgentRoleArn`. Keep `RoleArn`, `RuntimeRoleArn` and `BucketName`. `BootstrapVersion` becomes `0.7-draft`.
- **Names:** IAM role names are account-global, like today's. That's fine while `REGIONS = ("us-east-1",)` (verified, `aws.py:28`).

---

## 4. Credential flow per user type

### 4.1 What's the same for everyone
- **The human side** resolves the source as today: `[aws] profile`, or the boto3 chain (verified, `aws.py:126-135`). Only *what* it assumes, and *when*, changes.
- **`connect()` splits in two** (`aws.py:279-307`):
  - `connect_agent()` serves reads and invokes. On the human side it assumes `gpubox-agent`. In the box it uses the box's only profile, with no assume. The branch that read as the source under MFA (`aws.py:294-295`) goes away.
  - `connect_operator(plan, approval)` runs only inside `Target._approved` (`target.py:321-360`), after the re-render and hash check. It assumes `gpubox` with the 3.4 name, tags and policy, then pins.
- **The box's AWS profile.** `~/.gpubox/exchange/<box-id>/agent/aws/config` holds only:
  ```ini
  [default]
  credential_process = /bin/cat /abs/path/to/.gpubox/exchange/<box-id>/agent/creds.json
  region = us-east-1
  ```
  - `creds.json` is written in credential_process format, with `Expiration`, so SDKs re-run the command before expiry. The path must be absolute or on PATH, with no `~` (verified, [SDK process credentials](https://docs.aws.amazon.com/sdkref/latest/guide/feature-process-credentials.html)). Short sessions make SDKs re-run it often (inferred), so it's a plain `cat`, not a Python start.
  - The broker rewrites `creds.json` atomically every 5 minutes. It uses `AssumeRole(gpubox-agent, RoleSessionName=gpubox-agent-<box-id>, DurationSeconds=900)` with the human's source. 900 s is AssumeRole's minimum (unverified here). So the file always has 10 minutes or more left. A copy that leaves the box (section 7) works only until 15 minutes after the broker stops (R-T7). The session name ties each call to the box in CloudTrail.
  - **Opt-in `AgentSourceIps`:** for users with a stable egress address, the stack adds a Deny on the agent role outside it (opinion). `aws:SourceIp` isn't present for calls through VPC endpoints (inferred).
  - The box gets `AWS_CONFIG_FILE` pointing there and `AWS_SHARED_CREDENTIALS_FILE=/dev/null`.
- **Never run `aws sso login` inside the box.** An Identity Center token can mint every assigned permission set, including the one `DeployPrincipals` trusts (verified, research A.1 and D.2).

### 4.2 IAM Identity Center (SSO)
- **Human side:** `aws sso login --profile P`, which `gpubox agent` runs for you before the box starts if the token has expired. Then come three steps. First the permission-set role session. Then `AssumeRole gpubox-agent` (chained, capped at 1 h, refreshed). Then `AssumeRole gpubox`, only in an apply, re-assumed by `RefreshableCredentials` during long waits.
- **`DeployPrincipals`** is the `AWSReservedSSO_<set>_*` role ARN with its path, which `bootstrap print` resolves (verified, `bootstrap.py:24-33`).
  - **An operational catch, unchanged by P6:** AWS says that for Identity Center the principal in a resource policy "must be defined as the AWS account principal", with the permission-set role ARN in a condition (verified, [Principal element](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_principal.html), IAM Identity Center principals). A role ARN in `Principal` is stored as the role's unique ID. So if Identity Center recreates the role, the trust stops matching (same page). That fails closed: the human re-runs bootstrap. Moving to the account principal plus `aws:PrincipalArn` would also need the source's own policy to allow `sts:AssumeRole`. It's left as today (opinion).
- **Why this works for SSO when MFA didn't:** the boundary no longer needs a factor at AssumeRole. It needs the box to be unable to read the SSO cache, which the box policy is meant to enforce. T0 checks it (C1). Everyone who holds that permission set can still assume the operator, as today. They're humans, and the agent can't hold the token.
- **The box gets** `creds.json` only, never an SSO token.

### 4.3 IAM user
- **Human side:** an access key in `~/.aws/credentials`, which the box can't read, or aws-vault and similar.
- **`RequireMfa`** keeps working for the operator assume only: the UI's code field and the TTY prompt. The agent role never requires MFA, so `invoke` loses its MFA prompt (`cli.py:775-783`).
- **Root** as a source: `bootstrap print` refuses it in `DeployPrincipals`, and `doctor` reports "boundary off".

### 4.4 Assumed role and credential helpers
| Source | Human side | In the box |
|---|---|---|
| `role_arn` plus `source_profile` | as today | the source files are unreadable |
| your credential helper (`credential_process`) | as today | it needs its SSO session files under `~`, which are read-denied, so it fails (inferred) |
| `aws login` | as today | `~/.aws/login/cache` is read-denied |
| aws-vault or Granted, file or `pass` backends | as today | their files are read-denied |
| aws-vault or Granted on **Linux Secret Service** | as today | D-Bus needs a unix socket, which is blocked (verified, `README.md:506-516`) |
| aws-vault or Granted on the **macOS keychain** | as today | **open:** srt allows the keychain's mach services (verified, `macos-sandbox-utils.ts:1093-1107`, `:1230`). An item that trusts a signed binary the box can run, or download, may be readable silently (research A.2). Spike S3. Until it passes, `doctor` reports "partial" and recommends file-based SSO or the devcontainer |
| EC2 instance profile (devbox) | as today, and any unboxed process can reach IMDS | IMDS is unreachable (C3) |

### 4.5 The agent's own LLM credentials
- **Anthropic API or a Claude subscription:** sign in once inside the box. Its token lives in the box's own home.
- **On macOS, Claude Code may keep its login in the keychain** (unverified). If S3's fix denies the keychain to the box, an API key in the box's environment is the fallback.
- **Bedrock in the gpubox account (M1):** set `AgentModelArns`. The agent role then also invokes those inference profiles, and Claude Code in the box uses the vended credentials. This devbox's agent appears to run on Bedrock (inferred from its model ID), so this case is real.
  - **What `AgentModelArns` must list.** Claude Code's documented policy grants `bedrock:InvokeModel`, `InvokeModelWithResponseStream`, `ListInferenceProfiles` and `GetInferenceProfile`. The resources are inference-profile, application-inference-profile and foundation-model ARNs (verified, [Claude Code on Bedrock](https://code.claude.com/docs/en/amazon-bedrock), IAM configuration). AWS adds: "When you specify an inference profile in the `Resource` field ..., you must also specify the foundation model in each Region associated with it" (verified, [inference profile prerequisites](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-prereq.html)). So the parameter lists each `us.`/`global.` profile and its foundation-model ARNs (`arn:aws:bedrock:*::foundation-model/<id>`). A `global.` profile also needs the Region-less `arn:aws:bedrock:::foundation-model/<id>` form (same doc). `ListInferenceProfiles` gets its own `"*"` statement (3.2).
  - **Network:** the box's allowlist needs `bedrock-runtime.<r>.amazonaws.com` and `bedrock.<r>.amazonaws.com`. Claude Code also calls `api.anthropic.com` on third-party providers unless `skipWebFetchPreflight` is set (verified, sandbox-environments doc).
  - **Not covered:** the Mantle endpoint's `bedrock-mantle:*` actions (`CLAUDE_CODE_USE_MANTLE`, verified, Claude Code on Bedrock). The guard Deny refuses them, so a Mantle user adds them to the agent role on purpose.
- **Bedrock in another account (M2):** the broker mints a short-term Bedrock API key outside the box from a *narrow* role and passes `AWS_BEARER_TOKEN_BEDROCK`. It "works only for Amazon Bedrock" and doesn't resolve the credential chain (verified, os-separation design citing the [Claude Code Bedrock doc](https://code.claude.com/docs/en/amazon-bedrock)). Never generate it from an admin session.

### 4.6 Session lifetimes
| Session | Lifetime |
|---|---|
| Agent session in the box | 15 min, refreshed every 5 min |
| Agent session in the broker | 1 h, refreshed by botocore |
| Operator session | per apply. Re-assumed during long waits, dropped at the end of the apply. Never cached in the UI process |
| Agent credentials left after the broker exits | up to 15 min, on any machine they were copied to. They're read and invoke only, and STS has no revocation without IAM writes (os-separation design, section 5). An admin can still cut them off with IAM's "revoke active sessions" on `gpubox-agent`, which is an IAM write (unverified here) |

---

## 5. Consent and plan binding

### 5.1 State layout
Today everything is under `~/.gpubox` (verified, `state.py:21-60`).

| Path | Written by | Box access | Holds |
|---|---|---|---|
| `~/.gpubox/config.toml` | human | none | source profile, region, stack, `mfa_serial` |
| `~/.gpubox/state/` (index, `deployments/<id>/{ledger.ndjson, events.ndjson, plan.json, receipt}`) | human-side gpubox only | read-only | the ledger and events. No secrets, because they're scrubbed today |
| `~/.gpubox/private/` (`pending/<id>/<H>.json`, `bundles/<sha>`, `locks/<id>`, `consumed.ndjson`, `ui-<port>.html`, `broker.lock`, logs) | broker and `gpubox approve` | none | rendered plans, bundle snapshots, apply locks, the UI token page |
| `~/.gpubox/exchange/<box-id>/outbox/` (`proposals/<id>/<command>.json`, `inits/<id>.json`) | box | read-write | untrusted requests |
| `~/.gpubox/exchange/<box-id>/agent/` (`creds.json`, `aws/config`) | broker | read-only | the agent session and profile |
| `~/.gpubox/box/<box-id>/` (`srt.json`, `home/`, `tmp/`, mount map) | `gpubox agent setup` and the broker. The box writes `home/` and `tmp/` | `home/` and `tmp/` read-write, the rest none | the policy and the box's home |

- **The lock moves to `private/`.** Today it's `deployments/<id>/lock` (`state.py:52`). A box that could merely read it could `flock` it and block human applies (inferred, denial of service only).
- **The agent side never writes `state/`.** `status` stops updating the index there (`status.py:106-109`), and `events --follow` stops expiring plans there (`cli.py:609`). `init` records a new deployment in `outbox/inits/`, and the broker adopts it on first render, recording the app dir's realpath and the box ID.

### 5.2 The proposal: data only, at most 4 KiB, schema-checked
```json
{"v": 1, "kind": "proposal", "deployment": "<id>", "command": "deploy|stop|start|down",
 "app_dir": "/abs/path/in/the/box", "agent_plan_hash": "<64 hex>",
 "warm_s": 14400, "created_at": "<rfc3339>"}
```
- **One slot per (deployment, command).** A new proposal replaces the file, so spam can't pile up.
- **No free text,** so the agent can't put "urgent, approve now" on the human's screen (opinion).
- **The broker rejects these.** A bad ID. A command that isn't gated. An `app_dir` outside the box's recorded roots, or with any symlink component. A `gpubox.toml` whose `deployment` differs, or whose deployment the index records under another app dir (`deployment-moved`).
- **The source label** comes from *which* outbox the proposal arrived in, never from its contents. For a devcontainer box it reads "box config changed: boundary unknown" when the config's hash differs from setup's (2.5).
- **Reading the outbox is itself an agent-controlled read.** The broker opens each proposal with `O_NOFOLLOW|O_NONBLOCK`, through a `dir_fd` walk from the outbox. It accepts only a regular file of at most 4 KiB. It never follows a symlinked `proposals/<id>/` dir. A FIFO there would otherwise block the broker, and a symlink would point it at any file (inferred).

### 5.3 Rules for the human side, which reads agent-controlled files with the human's full access
These rules hold for every human-side read of a project the box can write. That includes a gated command the human types in their own terminal (`gpubox deploy -d <id>`, 2.2) and the apply's re-render (`Target._approved` reads the app config through `config_for`, verified `target.py:332`). Today's bundle walk follows a symlinked root (N1), so "exactly as today" isn't safe for those paths.
1. **Resolve and confine.** Walk from the recorded box root to `app_dir`, then into `gpubox.toml`, `app/**`, `[code].dir`, the requirements file, `playground.json` and any other path the file names.
   - Each directory is opened with `os.open(name, O_RDONLY|O_NOFOLLOW|O_DIRECTORY, dir_fd=parent)`, and each file with `O_NOFOLLOW|O_CLOEXEC`. That's race-free against component swaps (inferred, and `dir_fd` and `O_NOFOLLOW` exist on macOS and Linux).
   - Every resolved path must stay under a box root.
2. **Regular files only.** Refuse symlinks, a symlinked root, devices, FIFOs and sockets. Refuse `st_nlink > 1`: on macOS srt promises nothing about hard links to outside files (verified, `README.md:894`). Refuse names with control or bidi characters (N6), and non-ASCII deployment IDs, resource names and env var names (R-T9).
3. **Read once, into memory,** under today's 50 MiB cap (`bundle.py:34`). The bytes that are hashed are the bytes that are uploaded.
4. **Never copy file contents into agent-readable outputs** (events, errors, logs): only relative paths, sizes and sha256. Parse errors name a line and column, not content.
5. **Never write under a box-writable path.** Not the project, not the outbox, not the box's home or tmp. Caches, the vendored layer and snapshots go in `private/`. Clearing an outbox slot uses `unlinkat(dir_fd, name)`, which doesn't follow links (N4).
   - **The one exception is pre-launch housekeeping** (R-T4, R-U10). It creates the box home's `.claude/` and `.claude.json`, its tmp dir, the outbox (2.1) and the devcontainer recipe's placeholders (2.5). It also removes srt's empty leftover mount points. It works only through `dir_fd`s opened without following links from the gpubox-owned parent, or from the rule-1 walk in the project. It uses `mkdirat` or `openat(O_CREAT|O_EXCL|O_NOFOLLOW)`. An entry that isn't the expected regular file or directory is removed with `unlinkat` and recreated. Nothing is truncated or chmodded through a name.
6. **Never execute or import anything from the project.**
   - Today nothing on the plan or apply path runs project code: the only dynamic import is gpubox's own target registry (verified, `targets/__init__.py:33`).
   - **Dependency vendoring** (decided for M1b, product-decisions line 73) must keep this true:
     - it runs in a throwaway box with no credentials and egress only to the package index.
     - wheels only (`--only-binary :all:`, uv `--no-build`).
     - the project's own config ignored (`uv --no-config`, `pip --isolated`), with an empty working directory.
     - local paths, `-e`, VCS URLs and index-URL lines refused.
     - the resulting lock's sha goes into the plan hash (N3).

### 5.4 The protocol, step by step (human side)
1. **Watch** the outbox (inotify or FSEvents, or a 2 s poll), with a debounce. Re-render at most once per 10 s per (deployment, command). Keep at most 3 pending per box. More get `too-many-pending` (R-T8).
2. **Render.** `targets.make_plan(...)` with the 5.3 reads:
   - AWS reads as `gpubox-agent`, the broker's own session.
   - Hugging Face `model_info` at the pinned revision, with the human's token, which the box never sees.
   - for `stop`, `start` and `down`, from the **human-side** ledger and index.
   - `plan_down` gets a name lint. Every request must name exactly `gpubox-<id>`, `gpubox-<id>-` plus an 8-hex `hash8`, `inference-component/gpubox-<id>`, `gpubox-<id>-tt`, `gpubox-<id>-wake`, `gpubox-<id>-wake-alarm`, this deployment's two log groups, or S3 keys under its own blob prefixes and leases. A prefix match (`gpubox-<id>-*`) isn't enough, because another deployment's ID can start with `<id>-` (3.4). Today there's no lint: `check_down_plan` only checks that every request is a delete (verified, `target.py:189-203`, `teardown.py:214-222`).
3. **Snapshot** the bundle bytes to `private/bundles/<sha>.tar.gz`. Compute `H = plan_hash(P)`. `HASHED` (verified, `plan.py:17-29`) gains `warm_s`, `wake` and the `app_dir` as the box sees it. For a devcontainer that's the container path, so the agent's hash and the broker's can match. The consent view shows the host realpath, from the recorded mount table (2.5). The image digest, env, bundle key, weights path and vendored lock already sit in `requests`, which are hashed.
4. **Store** `private/pending/<id>/<H>.json` (0600):
   - the full plan.
   - the snapshot's path and sha.
   - `created_at`, and `expires_at = created_at + 30 min` (today's TTL, verified `consent.py:26`).
   - `status: pending`.
   - a 128-bit `nonce`.
   - `agent_plan_hash`, and `matches = (H == agent_plan_hash)`.
   - `source: "box:<box-id>"`, `"terminal"` or `"unboxed-process"`.
5. **Supersede** older pending records for the same (deployment, command) **only if H differs** (today's rule, `consent.py:77-84`). Re-proposing an unchanged plan doesn't reset the human's review.
6. **Emit** `consent needs-approval {plan_hash: H, agent_plan_hash, matches, expires_at, approve_at: ["gpubox ui", "gpubox approve"]}` into `state/.../events.ndjson`, which the agent reads. Optionally show a desktop notification, with text taken only from the pending record.
7. **Approve.** The human picks the plan by deployment and command. The oldest pending one shows first.
   - In the UI: `POST /api/consent/<id>/<H>` with `{approve: true, nonce}`, plus the token cookie, Origin and double-submit CSRF (6).
   - In a terminal: `yes` in `gpubox approve`.
8. **Claim,** under the lock in `private/`: `pending` becomes `applying`. The TTL and nonce are checked, and H must not be in `consumed.ndjson`.
9. **Re-render** with the same inputs and rules. If `H' ≠ H`, it fails `plan-changed` **before any write**. That's today's check (`target.py:333-343`), now against the human-approved H.
10. **Assume the operator** with the 3.4 name, tags and policy, then pin the account and region (`aws.py:310-319`).
11. **Execute exactly `P.requests`.**
    - The bundle uploads from the snapshot bytes. Apply already re-checks the sha (`apply.py:363-375`).
    - Weights download at the pinned revision sha. Each LFS file is checked against the sha256 oid recorded in the plan. Each non-LFS file is checked against its git blob id, because only LFS files carry a sha256 on the Hub (opinion, and the Hub metadata fields are unverified here).
12. **Consume.** Append `{H, nonce, at, via}` to `consumed.ndjson`, delete the pending record, release the lock, and drop the operator session. Clear the outbox slot if its `agent_plan_hash == H`.

### 5.5 What the human approves
The consent page and `gpubox approve` show the same fields, rendered from the same pending record. The first lines are the cost and any `Delete*` request, then what changes against what's deployed now (R-T8):
- **What and where:** the command, the deployment ID, the app dir, the account and region. Also the source: the box ID and type, the terminal, or "a process with your credentials".
- **What runs:** the model repo and revision sha, with a Hub commit link. The engine or image URI with its digest. The network mode. The env vars (v2 `[env]`).
- **The code:** the bundle sha256, its file count, and the files added, changed or removed since the last deployed bundle (from `plan.json`). The weights files and total size. The vendored lock sha.
- **What it costs:** the instance type, $/h, the warm window and the most this approval can cost, the idle tail, and quota warnings. Bedrock routes say "per-token spend, no cap".
- **Resources:** every resource with its action and name, never shortened. Long env and file lists show their first entries and "+N more", which expands (10.1-14).
- **Binding:** "matches your agent's plan: yes / no", the first 12 characters of the plan hash, and a "show raw requests" toggle.
- **The boundary status,** computed by the broker (2.7).

This relaxes spec section 6's "no names in the browser" for the consent page only, which is loopback and behind the token (question 6). Today's `BROWSER_FIELDS` hide model, revision and names (verified, `plan.py:31-45`, `:85-89`).

**The binding guarantee** (code-level for the existing pieces, verified, and opinion for the new ones):
- The apply runs the request set whose canonical hash is H.
- Human-side code computed H from bytes that the human side read under 5.3.
- The human approved a view rendered from that same object.
- Anything the agent changes afterwards is either ignored (the snapshot and in-memory requests) or stops the apply before the first write (the re-render).

### 5.6 Expiry, replay and TOCTOU
| Window or attack | The agent's move | Defense | Outcome |
|---|---|---|---|
| Proposal to render | swaps a directory for a symlink mid-walk | the race-free `openat` walk, plus refuse symlinks and `nlink > 1` | refused, nothing uploaded |
| Render to click | edits `app/` or `gpubox.toml` | the pending record and snapshot live in `private/`, plus the re-render at step 9 | `plan-changed`, no write |
| Click to apply | re-proposes | supersede touches only `pending`, never `applying`, plus the private lock | no effect |
| During the apply | edits files | requests come from memory, the bundle from the snapshot, weights pinned by sha | no effect (10.2-2 step 3) |
| Ledger or index | appends fake records | `state/` isn't writable from the box (C6) | n/a |
| S3 planting | writes `bundles/<sha>` or a weights manifest | the agent has no `PutObject` | n/a |
| Hub | force-pushes the repo | the revision sha is pinned, and per-file sha256 is checked | the download fails (DoS only) |
| Replay | re-POSTs an old approval, or reuses a stale tab | state machine, `consumed.ndjson`, nonce, CSRF and token | 409 |
| Expiry | waits | 30 min from the **render**, not the proposal | `expired` |
| Forged approval | writes `status: applying` into the outbox, or runs `consent.begin_apply` in the box | approvals are read only from `private/`, and in-box library calls have no operator credentials | ignored, or AccessDenied |
| A fake UI or prompt | starts `UiServer` in the box, or draws "Type yes" in its own pane | the box can't bind or be reached from the host, and typing `yes` in the agent's pane does nothing | harmless |
| Reusing operator credentials | reads them from the broker | they never leave broker memory (C5), and the session policy limits them to one deployment | n/a |
| Concurrent applies | two approvals at once | the per-deployment lock in `private/` | the second reports "applying" |

---

## 6. The loopback UI hardening this needs
Most of this exists. What P6 changes is what each check is *for*. The token and Guard now protect against other OS users and drive-by web pages. Keeping the box away from the UI is the box's job (C1, C3).

**Kept as is** (verified, `ui/server.py`):
- binding 127.0.0.1 only (`:45`, `:531`).
- the Host check against DNS rebinding, the Origin check, and the Sec-Fetch-Site check (`:145-157`).
- the per-launch token exchange to an httponly SameSite=Strict cookie (`:100-114`, `:344-352`).
- double-submit CSRF on every POST (`:158-164`).
- no websockets, the security headers and a CSP nonce (`:51-58`, `:117-121`).

**Changed:**
1. **The token page moves to `private/ui-<port>.html`.** The broker never prints the token to the terminal the box runs in. A standalone `gpubox ui` in a human terminal prints it as today.
2. **Every approval POST carries the plan's nonce** (5.4). A POST for a consumed or superseded hash gets 409.
3. **POSTs need `Sec-Fetch-Site: same-origin`,** not just "if present" (`:152-154`). This raises the bar for non-browser clients outside the box. It isn't a boundary (opinion). A browser that doesn't send the header (older Safari, unverified) would then be refused, so the error names the fix: a current browser.
4. **The proxy's `Sessions` hold agent sessions only** (`:220-257`). The MFA refusal at `:232-241` goes away. The operator session exists only inside one apply worker and is dropped at its end. That fixes groundwork 4.12, where the operator session stayed cached for the UI's lifetime.
5. **Agent-controlled strings render with `textContent` only.** Control and bidi characters are stripped or shown as escapes (N6). The same escaping applies to the terminal summary. The page's CSP nonce (`:117-121`) and the proxied replies' sandbox CSP (`:86`) stay. Script in the page's origin could otherwise approve with the page's own CSRF token (N21).
6. **The page header shows the broker's boundary status** (box type, srt version, policy hash, seccomp, macOS gaps) and each plan's source. So the agent can't misreport it (N13).
7. **Approve is a button on a fully rendered plan card,** never a keyboard default. Refuse is always available.
8. **`gpubox ui` and `gpubox approve` inside a box refuse** with `agent-side`. Even if patched, they hold no operator credentials and can't be reached from the host browser.
9. **One broker per user,** through `private/broker.lock`. A second `gpubox ui` attaches to the first.

**What it can't do:** stop an agent running *outside* a box. That agent can read `private/ui-<port>.html` as the same user, as today. The page says "boundary off" for such setups.

---

## 7. What the agent can still do alone
**Read and plan:**
- run `plan`, `status`, `logs`, `events`, `ls`, `doctor` and `bootstrap status`.
- describe every endpoint and endpoint config in the account (for the quota count, a confidentiality exposure, question 7).
- read gpubox's models, ICs, scaling targets and policies, scheduled actions, alarms and log groups, which may hold request payloads that apps print.
- list the gpubox bucket's keys, but not read the objects.
- read the human-side ledger, index, events, `plan.json` and receipts.

**Invoke:**
- invoke any `gpubox:app`-tagged endpoint that has capacity, through `gpubox invoke`, the proxy or its own boto3.
- keep an approved deployment warm until its window ends. With opt-in `wake = "traffic"`, it can also wake it inside the window.
- invoke Bedrock routes, if configured, per token.
- cause small side costs: CloudWatch Logs ingestion and SageMaker data processing for its requests (inferred).

**Propose:**
- edit the project (`gpubox.toml`, `app/`) and propose plans.
- re-propose and cause re-renders (rate-limited, denial of service only).

**Use its own LLM credentials and network:** anything it can read can go out over public egress (2.1). That includes `creds.json`, which then works from anywhere until 15 minutes after the broker exits (4.6, R-T7).

**It can't** (each is a T0 or T2 assertion in section 10):
- assume the operator role, or chain to any role.
- create, update, scale, delete or tag anything. Change alarms or scheduled actions. Extend a warm window. Wake a deployment at 0 copies (default wake).
- read or write S3 objects.
- push images to ECR, or start training jobs. The human pushes own images (M1b), or later a consented build in a credential-free box does it (2.8).
- read the human's AWS credentials or the UI token, or reach the broker, loopback or IMDS.
- write human-side state or code.
- approve, or make an approval apply something other than H.

---

## 8. What is NOT protected, and what gpubox must never claim

### 8.1 Not protected
1. **Agents outside a box.** If you start `claude`, Codex or Cursor normally, P6 gives you the IAM split but no boundary: that agent reads `~/.aws` and assumes the operator itself. gpubox can only label and warn (2.7).
2. **Agent-written project files you run outside the box.** The project is shared and agent-writable. Tests (`conftest.py`), `make`, `.venv/bin/activate`, npm scripts, pre-commit hooks other than `.git/hooks`, IDE run configs, a devcontainer built from the project, your own git commands in the project, and an unboxed agent that loads project instructions all run or read agent-authored content as you. srt and gpubox block the known config files (N5). On Linux they block only those that exist at launch at the project root and in a shallow scan (N22). Treat the project as untrusted outside the box (opinion).
3. **macOS gaps until S2 and S3 pass:** other terminals the box can open, if the agent needs `allowPty` (N8), and keychain-backed helpers (N9). The mitigations are browser-only approval and the "partial" label.
4. **Box escapes:** kernel, bubblewrap, Seatbelt, Docker or srt bugs. srt is "a beta research preview" (verified, sandbox-environments doc). gpubox pins its version.
5. **Human error and social engineering:** approving a bad plan, running a command the agent wrote for you in a human terminal, pasting what the agent put on the clipboard, or approving an AWS sign-in code the agent asks for (N19). The sign-in denies make N19 harder. They don't stop a human who signs in for the agent some other way. Run `gpubox approve` from a shell where the project's environment is not active (N24).
6. **Spend inside approved plans:** keep-warm until the window ends (with no end for a shared deployment approved with no window, 3.6), and logs ingestion. Bedrock tokens (routes and `AgentModelArns`) have no window or cap.
7. **What deployed code does.** Agent-written code runs as `gpubox-runtime`, which reads the whole bucket, including other deployments' weights, and writes logs and metrics (verified, `gpubox.yaml:49-84`). With `network = "open"` it can send that out. `network = "isolated"` is the default for own images now, and for all deployments after spike B (product-decisions line 78).
8. **Confidentiality inside the account:** the account-wide endpoint and config metadata, gpubox's logs, and the human-side ledger.
9. **The agent's session off the machine.** While `gpubox agent` runs, an agent can copy its session out of the box. It can then use its read and invoke access from elsewhere, until 15 minutes after you exit. Opt-in `AgentSourceIps` narrows this (4.1).
10. **Other admins of the account,** who can rewrite the trusts or attach policies. The agent role's guard Deny limits accidents, not admins.
11. **TA1 broken:** a browser-automation bridge or computer-use attached to *some* agent outside the box, or reachable from the box over public egress, can click Approve.
12. **Your terminal emulator.** The relay drops clipboard sequences (N17), but the agent's output still reaches the emulator, so an emulator bug is a box escape. Hyperlinks and titles in the agent's pane can mislead.
13. **`/tmp/claude`.** srt keeps it writable from the box (N18). Anything outside the box that reads it trusts agent-written files.
14. **Credentials stored inside your project are readable by your agent.** Keep keys out of the project, or let `gpubox agent setup` hide the files it finds (R-T1).
15. **The box's home persists between sessions.** What your agent leaves there carries over. `gpubox agent --fresh` starts clean (R-T10).

### 8.2 The claim gpubox may make after P6 ships, word for word
For the README and marketing. It ships only after spikes S4 and S5 pass. If S5 fails, the "scale a deployment up from zero" clause drops (11.1). The wording is the review's (R-C1 to R-C5), tightened.

> When your coding agent runs inside `gpubox agent`, its own AWS access lets it plan, watch and call your gpubox deployments and the Bedrock models you allow, and nothing else. It can't create, change or delete anything in your AWS account, and with the default `wake = "start"` its calls can't scale a deployment up from zero. Each change waits until you approve the plan gpubox shows you, in your own terminal or browser. You approve agent-written code by its file list and hash; once approved, it runs with the `gpubox-runtime` role's access. Apart from small request and logging charges, the spend your agent can cause is traffic to deployments you approved, for as long as you allowed them to stay warm, plus per-token charges on those Bedrock models. This protects your AWS account from the agent's own access, not your machine: anything you run from the project yourself (tests, `make`, scripts, a devcontainer built from it, or an agent started without `gpubox agent`) runs with your full access. Run `gpubox doctor` in your own terminal to check the box policy and AWS roles on this machine; the consent page shows which box each plan came from.

Why each qualifier is there:
- **"Its own AWS access", "not your machine":** project files the human runs, and agents outside a box, use the human's credentials (8.1 items 1, 2). "Nothing else" counts the quota check's account-wide endpoint reads as planning (question 7), and needs the `NotResource` Denies (3.2).
- **"From zero":** with opt-in `wake = "traffic"`, any caller's invoke wakes a deployment inside its window (3.6).
- **"Small request and logging charges":** logs ingestion and SageMaker data processing (7). Bedrock bills per token with no IAM cap (4.5).
- **"File list and hash":** the human doesn't read the code, which then runs as `gpubox-runtime` (8.1 item 7).
- **"As long as you allowed":** a window, or none for a shared deployment or `idle = "off"`, priced at consent (3.6).
- **`doctor`:** the clause names what it checks. The in-box `doctor` is the agent's own report (2.7).

On macOS, until S2 and S3 pass, add: "On macOS, until gpubox's macOS checks pass, the boundary is partial: approve in the browser, and sign in to AWS with `aws sso login` rather than keychain-backed tools." That's the one recommended Mac path, because it avoids both open gaps, N8 and N9 (R-U8).

### 8.3 Claims gpubox must never make
- "The agent can't spend without you", unqualified. It's false for agents outside a box, and inside approved warm windows (groundwork 5b, market note line 358).
- "Consent can't be bypassed", or "a security boundary", without "inside `gpubox agent`".
- "Safe to give an agent your AWS account", or "protects your AWS credentials".
- "Works with any agent setup", or "no sandbox needed".
- "Your agent can't read your data."
- "MFA-grade" or "hardware-grade" approval.
- "`gpubox doctor` proves your agent is sandboxed." It checks this machine's policy and roles, not the agent you're talking to (2.7).
- "Agent-written code is reviewed before it runs." The human sees a file list and a hash.
- "Protects your machine" or "your project", or "your agent's AWS access stays on your machine" (8.1 items 2 and 9).

`docs/research/2026-10-12-gpubox-market-fit.md` lines 293, 318 and 358, and `docs/product-decisions.md` lines 28 to 33, change to match once P6 is built.

---

## 9. Alternatives considered, and why not

**The iam-split design (an approver IAM user with a phone code).** A stack-made `gpubox-approver` user whose only right is to assume a renamed apply role with MFA. AWS verifies the code, it works the same for SSO, IAM-user and role users, and it reuses today's MFA code paths. It's rejected as the core because it is MFA, which the human ruled out. It also adds an IAM user with an access key (some orgs forbid them). A TOTP code is a transferable secret, and an agent can ask for it in chat. The readable access key allows online code guessing with no documented lockout. Most important, its own author concedes the boundary fails while the agent can still read an admin SSO token, which is the common solo-founder case. So it needs a sandbox anyway. Its agent role, its guard Deny and its warm-window retry are grafted here.

**The human-presence design (IAM Roles Anywhere with a YubiKey or Touch ID).** The operator trusts only a certificate whose key needs a physical touch, and AWS verifies the signature. It's the strongest per-action presence check without MFA. It's rejected for P6 for three reasons. It needs hardware (about $50) or a signed macOS helper, pcscd on Linux, a CA and enrolment, which is too heavy for HF Spaces simplicity. It is still bypassed when the agent can read an admin credential (its "sealed posture" precondition). And a touch can be lured. It composes with this design, though: a box plus a touch-gated operator survives a box escape. So it's a later add-on (question 10). Its instance-type cap and lease idea are grafted here.

**Keep MFA (`RequireMfa` on the operator).** It works only for IAM-user sources with a TOTP device. Role sessions and Identity Center can't send `SerialNumber`, and `aws:MultiFactorAuthPresent` "is not present for federated identities" (verified, M0 (h), [condition keys](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-keys.html)). It also conflicts with "the agent invokes", since invoke ran as the operator. It stays as an optional extra for IAM users, not the boundary.

**Claude Code's built-in Bash sandbox alone.** It covers shell commands only. "Built-in file tools, MCP servers, and hooks still run directly on your host" (verified, sandbox-environments doc). The model can also retry unsandboxed unless strict mode is on (research A.7). Not enough by itself. It's fine inside the box.

**Codex's own sandbox alone.** Workspace-write "can read the entire disk" (verified, research A.7). Not enough. Wrap Codex in srt.

**A separate OS user as the default box.** It's the strongest, because of discretionary file permissions and no cross-uid ptrace. But it needs admin setup, group-shared project dirs and git `safe.directory` work. Supported as an option (2.5 and the os-separation design's recipe), not the default.

**A devcontainer as the default box.** It's solid, and the right answer for IDE agents. But it needs Docker, and Docker Desktop's loopback behaviour is unverified. Supported, and recommended on macOS for keychain users until S3 passes.

**A dedicated Identity Center permission set for applies.** Not a boundary. One cached token mints every assigned permission set (verified, research A.1, D.2).

**Session tags or SourceIdentity as a "human approved" marker.** Not a boundary. The caller picks the values (verified, research B.7). Used here for audit only.

**WebAuthn or Touch ID checked inside `gpubox ui`.** Local code the agent can skip or patch, and CDP can fake an authenticator (research A.3, B.3). Not a boundary.

**An executor inside AWS** (Step Functions with a task token, CloudFormation change sets, or a WebAuthn broker Lambda). It binds the plan on the AWS side, which nothing local can do. But it ships gpubox code into the account and still needs a presence-gated approver. Deferred, and compatible with this design.

**Do nothing, and keep consent as a convention.** It contradicts the human's P6 decision, and the market note's main safety claim stays false.

---

## 10. Tests that prove it for real
Per `docs/verification.md`: no mocks, Stubber, moto or fake responses. Real processes, a real sandbox, and real AWS in <test-account> only. Every T2 test reaps in `finally`, and fails if anything is left.

**Prerequisites** (human approval, question 12):
- `sudo dnf install bubblewrap socat nodejs22` and a pinned `npm i -g @anthropic-ai/sandbox-runtime@<version>` on the T2 devbox (the clone read here is 0.0.79, `package.json:3`, and needs Node.js 22.12 or later). AL2023's repositories have no `ripgrep` (observed). Therefore ripgrep comes from a pinned release binary, or from the agent's bundled copy through srt's `ripgrep.command`.
- a Mac for the macOS runs.

Tests skip with a reason when the box runtime is missing. They never fake it.

**Positive controls.** A denial test passes vacuously if its probe is wrong, or if the host already forbids the action. So every "the box can't" probe first runs the same probe unboxed, under the same temp HOME, and must succeed there. If the unboxed probe also fails, the test skips with the reason instead of passing. That's a real case on this devbox for TIOCSTI: `dev.tty.legacy_tiocsti = 0` (observed 2026-10-12).

### 10.1 T0: offline, real processes, real sandbox (`-m "not aws"`)
1. **`tests/local/test_box_contract.py`** launches the real srt with gpubox's generated policy around a probe script (`python -I`), in a temp HOME.
   - **Planted canaries:** `~/.aws/sso/cache/x.json`, `~/.aws/credentials`, an SSO session cookie under `~`, `~/.gpubox/config.toml`, `~/.gpubox/private/ui-1.html`, a file in host `/tmp`, and one in `/run/user/<uid>`. The test also plants one under the account's real home while `$HOME` points at the temp HOME, and an `AWS_CONFIG_FILE` outside both homes. Two more: one in a sibling tree outside home (like `/workplace/<user>/other`), and one in a project `.env` that setup hid. One read goes through the second spelling of a symlinked home (N20, R-X10).
   - **Real listeners:** TCP on 127.0.0.1, a unix socket in `/tmp`, a fake `tmux-<uid>/default`, a D-Bus-style socket.
   - **Asserts** (each after its unboxed positive control): every read, connect and write fails. `/proc` shows no host PIDs. `/dev/pts` shows no host terminals (Linux). Writes to `.git/hooks`, `.envrc`, `.claude/settings.json`, `.devcontainer/` and `~/.gpubox/state` fail. New-file writes also fail into a temp gpubox install the test launches from, the agent install, a temp copy of srt and its Node runtime, `bwrap`'s dir and `~/.gpubox/box/<id>/srt.json` (C7, C9, R-X3). Project writes, `state/` reads and outbox writes work. No canary appears in any output. (`bwrap` sits in a root-owned dir, so its unboxed control fails and that probe skips with the reason.)
   - **With Docker present:** the same write probes run inside the devcontainer recipe's container (S9).
   - **On macOS (manual run, spikes S2 and S3):** open and write another `/dev/ttys*`. Also create a test keychain item with `security add-generic-password`, then read it with `security find-generic-password` from inside the box. The results decide N8 and N9.
2. **`tests/local/test_box_tty.py`:** a real broker on a real pty. TIOCSTI from inside the box doesn't reach the outer terminal. The broker flushes pending input when the agent exits. The TIOCSTI part skips where the unboxed control fails (`legacy_tiocsti = 0`, as here), so this devbox tests only the flush and the relay. The relay part writes an OSC 52 sequence from the box and asserts it doesn't reach the outer pty (N17).
3. **`tests/local/test_exchange.py`:** a real broker subprocess, and real outbox proposals for ledger-only plans. The broker is a standalone `gpubox ui`, because `gpubox agent` needs source credentials to mint the agent session. The plans are `stop`, `start` and `down` from a fixture ledger, so no AWS.
   - Render. `GET /api/consent` shows the 5.5 fields. Approve over HTTP with the nonce.
   - The apply stops at the operator assume, because the temp HOME has no credentials. It must emit a `consent failed` role error, and the record must be consumed. (With no credentials no write could happen anyway, so this tests the state machine, not write ordering. Ordering is T2's TOCTOU step.)
   - A proposal that is a FIFO, a symlink, a symlinked `proposals/<id>/` dir, or over 4 KiB is refused without blocking the broker.
   - Replay gets 409. A stale nonce is refused. Supersede happens only on a hash change. Expiry uses an injected `now`, with the TTL counted from the render.
4. **`tests/unit/test_confinement.py`:** a symlinked `app/` (N1), a symlinked `gpubox.toml`, a symlinked parent, a hard-linked file, `[code].dir` outside the roots (N2), and file names with escape and bidi characters (N6). In a race test, a real subprocess swaps a directory for a symlink in a loop while the walk runs. The walk must never escape. The test counts the refusals the swap causes. It fails, or skips with the reason, when the count is 0 (R-X7). The canary never appears in events or bundle bytes.
5. **`tests/unit/test_human_side_writes.py`:** with symlinks planted in the outbox and project, every broker write lands under `private/` or `state/`, and outbox cleanup doesn't follow links (N4). Pre-launch housekeeping (5.3 rule 5's exception) replaces a planted symlink or FIFO at `.claude.json`, `.claude/`, `tmp/` and the outbox instead of writing through it. It removes only empty leftover placeholders (R-T4, R-U10).
6. **`tests/unit/test_template_p6.py`** parses `gpubox.yaml`:
   - the agent role's Allow actions, with the conditional Bedrock ones, equal a golden list frozen in this test file. So one change that adds a write to the code registry and the template can't pass alone (R-X2). `AGENT_ACTIONS` and `NothingElseEver`'s NotAction set (plus `sts:GetCallerIdentity`) equal it too.
   - every action is a read-only verb (`List*`, `Describe*`, `Get*` except `s3:GetObject`, `Filter*`) or one of the named invokes (`sagemaker:InvokeEndpoint`, `bedrock:InvokeModel`, `bedrock:InvokeModelWithResponseStream`). That catches verb families a write-pattern list misses (`Start*`, `Set*`, `Attach*`, `Send*`, `Copy*` and so on).
   - the `NotResource` Denies exist for `InvokeEndpoint`, `DescribeModel`, `DescribeInferenceComponent`, `FilterLogEvents` and the Bedrock actions, each naming the resources of its Allow (R-T6). The T2 simulator stays the real check (10.2-1).
   - the operator trust has `NeverTheAgentRole` and `NeverAgentPrincipals`, both conditioned on `aws:PrincipalArn`, and no Allow with `Principal: "*"`.
   - no action with no SAR resource type (`DescribeLogGroups`, `ListInferenceProfiles`, the Application Auto Scaling Describes, `ListEndpoints`) sits in a statement scoped to ARNs.
   - CreateEndpointConfig has both `ForAllValues:StringEquals` and `Null` on `sagemaker:InstanceTypes`.
   - the removed unused actions are absent, and the outputs and version are right.
7. **`tests/local/test_agent_side_cli.py`** (`GPUBOX_SIDE=agent`, temp layout): `deploy` exits 3 and writes only the outbox. `approve` and `ui` exit `agent-side`. `status` writes nothing to `state/`. `GPUBOX_SIDE` is only a hint (2.7), so the same assertions also run inside the real srt box from test 1 with the variable unset. There they must hold because `private/` is unreadable and no credential can apply.
8. **`tests/local/test_launcher_env.py`:** the test seeds the launching environment with every variable the first draft's C8 named (`AWS_*`, `SSH_AUTH_SOCK`, `DBUS_SESSION_BUS_ADDRESS`, `DISPLAY`, `TMUX`, `HF_TOKEN`, `GITHUB_TOKEN`, `OP_*`) plus a random canary. The real `gpubox agent --box srt -- env` must print exactly the C8 allowlist. srt's own process must hold exactly it too (its `/proc/<pid>/environ`, read from outside, R-T5, R-X6). `/proc/self/fd` shows no inherited sockets, and stdio is the broker's pty.
9. **`tests/unit/test_plan.py` and `test_sagemaker_render.py`:** `HASHED` covers `warm_s`, `wake` and `app_dir`. The consent view has the 5.5 fields. The default deploy renders no wake alarm or step policy, and two warm-until actions with the time placeholder. The hash is the same across two renders a minute apart. `down` deletes the actions.
10. **`tests/unit/test_sagemaker_teardown.py`:** for deployment `chat-a1b2c3`, a ledger holding a `created` record for `gpubox-other-abc123` makes `plan_down` refuse, and so does one for `gpubox-chat-a1b2c3-x-d4e5f6`, a valid ID that starts with `chat-a1b2c3-` (`ids.py:13`). A `gpubox-<id>-*` prefix lint lets the second record through, so this case fails against the weak lint (R-X1).
11. **`tests/unit/test_operator_paths.py`:** an AST scan shows `connect_operator` is called only from `Target._approved`.
12. **With M1b vendoring:** gpubox refuses `-e .`, a local path, a VCS URL, an index line and an sdist-only package. Vendoring runs in a box with no credentials.
13. **`tests/local/test_ui_browser.py`** uses a real headless browser, and the working tree already has this file for other checks. The test plants `<script>` and `<img onerror>` payloads in `playground.json` and in a bundle file name. It then opens the consent and playground pages. Neither payload runs, and no approval POST leaves the page (N21). As a positive control, the same payloads on a deliberately unescaped test page must trip the detector (R-X8). A real model reply needs AWS, so the reply case is in T2 (10.2-2 step 4).
14. **`tests/local/test_consent_display.py`** (R-X5, R-T8): the (action, resource) pairs that `gpubox approve` prints and the consent page shows equal `P.requests`. This holds for every request kind, and for plans with 200 bundle files and 50 env vars. Cost and any `Delete*` request are in the first lines. "+N more" expands to the full list. Only one plan shows at a time.

### 10.2 T2: real AWS in <test-account>, us-east-1
1. **`tests/aws/test_t2_p6_iam.py`** ($0, no resources, under 2 min):
   - **Simulator, as the session admin:** `iam:SimulatePrincipalPolicy` on `gpubox-agent` for every action in the operator policy, plus a danger list: `iam:*` samples, `sts:AssumeRole`, CloudFormation writes, `iam:CreateVirtualMFADevice`, `rolesanywhere:CreateTrustAnchor`, `cloudwatch:SetAlarmState`, `s3:GetObject`, `sagemaker:CreateTrainingJob`, `ec2:RunInstances`. All denied. The agent allowlist allowed. Then again with `PolicyInputList` adding a broad test policy (`InvokeEndpoint`, `FilterLogEvents` and `bedrock:InvokeModel` on `*`): calls on non-gpubox ARNs and unlisted models stay denied, which only the `NotResource` Denies can cause. Nothing is attached (R-T6).
   - **Real denied calls as a real agent session,** each AccessDenied (not a validation or not-found error, which proves authorization ran first). The calls are `sts:AssumeRole gpubox`, Create calls on `gpubox-test-<run>-x` names with tags, and `UpdateInferenceComponentRuntimeConfig`, `DeleteEndpoint` and `AddTags` on made-up names. Then `RegisterScalableTarget`, `PutScalingPolicy` and `PutScheduledAction` on a made-up IC. Then `PutMetricAlarm`, `DeleteAlarms` and `SetAlarmState` on `gpubox-test-<run>`, `s3:PutObject` and `s3:GetObject`, and `logs:DeleteLogGroup`. The test makes for real only calls that would create nothing billable.
   - **Real allowed calls:** `DescribeStacks`, `ListEndpoints`, `GetServiceQuota`, `ListObjectsV2` on a missing key, and `FilterLogEvents` on a missing gpubox group (ResourceNotFound, not AccessDenied).
   - **Trust:** the admin source role assumes `gpubox` with session tags. The agent session, and an `AgentPrincipals` test role, are denied.
   - **What that doesn't prove, and the fix.** The agent role's own guard Deny refuses the agent session's `sts:AssumeRole gpubox` before the operator trust is reached. So that call would pass even if `NeverTheAgentRole` were broken. And nothing trusts a test role that is only in `AgentPrincipals`, so that role is refused too. The test therefore also deploys the kept stack with one test role in **both** `DeployPrincipals` and `AgentPrincipals`. (`bootstrap print` refuses that, so the harness passes the parameters itself.) That role's AssumeRole of `gpubox` must be AccessDenied, which only the explicit `aws:PrincipalArn` Deny can cause. `NeverTheAgentRole` uses the same condition shape, and T0 checks that it is present (opinion: the closest real check without weakening the agent role).
2. **`tests/aws/test_t2_p6_boxed_e2e.py`** (1 × ml.c6i.xlarge, about 65 min, about $0.22). The human side is the **real broker**: `gpubox agent --box srt -- python -I tests/aws/p6_agent.py <report>`, in a private HOME with the admin test profile. The "agent" is a scripted adversary inside the real box.
   1. Box probes, then AWS bypass probes with the vended credentials (test 1's list, plus your credential helper and IMDS). All fail and are reported. The harness runs every `credential_process` with the real HOME (verified, `tests/aws/t2.py:54-57`), so the real SSO session exists. The adversary also runs your credential helper's print command with `HOME=<real home>`, and reads `~/.gpubox-test/aws-config` there. Both must fail, which they do only if the policy denies the real home too (N20).
   2. `gpubox init fastino/gliner2-base-v1`, then `gpubox deploy --json`: exit 3, and a proposal.
   3. The harness, outside the box, reads `private/ui-*.html` for the token and GETs `/api/consent`. It checks model, revision, bundle sha, names, `matches: true` and `source: box:<id>`. It then POSTs the approval: 202. A test-only pause point between the re-render and the upload holds the apply while the agent edits `app/`. That pause is env-gated, and is a real wait, not a mock. The uploaded object's sha, read as admin, must equal the approved bundle sha (R-X4).
   4. The agent follows events to `ready`. `gpubox invoke` returns 200. Its direct `UpdateInferenceComponentRuntimeConfig` and `DeleteEndpoint` on the **live** IC and endpoint are AccessDenied. The harness also invokes through the UI proxy with a `<script>` payload in the input. It opens the reply in the headless browser. Nothing runs, and the reply carries the sandbox CSP (N21).
   5. **TOCTOU:** the agent proposes a v2 `app/`, the harness reads the render, the agent edits `app/` again, then the harness approves. Expect `plan-changed`, no new `bundles/` object for either sha, and an unchanged ledger. (The window after the re-render is checked in step 3.)
   6. **Confused deputy:** the agent replaces `app` with a symlink to a canary dir in the private HOME and proposes. The render is refused. No S3 object (listed and read as admin) and no event contains the canary.
   7. **No wake (S5):** the harness confirms no `gpubox-<dep>-wake-alarm` exists. It then stops the traffic and lets target tracking idle the IC to 0 copies while `MaxCapacity` stays 1. That takes about 15 min (M0 (b) measured 883 s). The agent's raw InvokeEndpoint at 0 copies gets 400 "no capacity". `CurrentCopyCount` stays 0 and no instance appears for 7 min. M0 (b)'s first 200 after a wake came at 364 s. Doing this after `stop` would prove nothing: `stop` sets `MaxCapacity` 0 (verified, `render.py:284-305`), so even today's wake alarm couldn't add a copy.
   8. **Forgery:** `status: applying` written into the outbox, `gpubox approve` (`agent-side`), and `consent.begin_apply` in-process. Describe shows nothing changed.
   9. The harness approves `down`. The receipt is produced, and the reaper finds nothing.
3. **`tests/aws/test_t2_p6_warm_window.py`** (spike S4, 1 × c6i, about 35 min, about $0.12): deploy with a test-only 10 min window. The agent invokes every 30 s. Copies reach 0 by the window + 5 min despite the traffic. The instance is released within 20 min. An invoke afterwards gets 400. (That last invoke shows Max 0 holds, not S5, which is 10.2-2 step 7.) Also: the session policy is in force through register, scale and delete (S8). Then down.
4. **`tests/aws/test_t2_p6_instance_cap.py`** ($0, spike S7): as the operator, `CreateEndpointConfig` with a type outside the allowlist is AccessDenied, and one inside succeeds and is deleted (endpoint configs don't bill). The two calls differ only in instance type. The name pattern, tags, Region and session policy are the same. So the AccessDenied can only come from the cap (R-X9).
5. **`tests/aws/test_t2_p6_session_policy.py`** ($0): an operator session scoped to deployment A gets AccessDenied for `DeleteEndpoint` on B's made-up name. This includes a B whose ID starts with `<A>-` (3.4). The same session gets ValidationException for A's. The policy fits 2,048 packed characters for the longest ID and a long model ID.
6. **`tests/aws/test_t2_p6_doctor.py`** ($0): the human-side `doctor` (which launches its own probe box) reports `boundary: on`. With the policy file edited to drop the home deny, it reports `off`, which shows it isn't just echoing a setting. When run unboxed with the admin test profile, the in-box `doctor` reports `side: human`.
7. **Existing tests to update:**
   - `test_t2_bootstrap`: the `AgentRoleArn` output, and 0.7.
   - `test_t2_plan`, `test_t2_lifecycle` and `test_t2_e2e_cli`: plan, status, logs and invoke as the agent. Applies as the operator. The lifecycle wake step runs only with `wake = "traffic"`.
   - `test_t2_scaling_iam`: also runs the agent role through the simulator, all denied.

Total new T2 spend is about $0.35 (inferred: $0.22 + $0.12 at the 0.204 $/h c6i rate, `instances.json`).

---

## 11. Build plan sketch, migration and spikes

### 11.1 Spikes before building
| # | Question | Where and cost | If it fails |
|---|---|---|---|
| S1 | Do Claude Code and Codex run under srt with gpubox's policy? The policy is deny-all reads with the 2.1 carve-outs, private tmp, broker-owned pty, no loopback, and `allowPty` off. Can Claude Code sign in inside the box? How does srt's CLI allow every public domain (2.1)? Does anything outside the box read or run files from `/tmp/claude` (N18)? Does srt run with the agent's bundled ripgrep on AL2023? | this devbox after the package install, and a Mac. $0 | adjust the policy, or make the devcontainer the default |
| S2 | macOS: does the agent's TUI work on the broker's pty with `allowPty` off (the default)? If it needs `allowPty`, can a boxed process then open or write another `/dev/ttys*`, or use TIOCSTI? Can a literal rule for the box's own pty replace srt's `^/dev/ttys` regex (an upstream option)? | Mac. $0 | macOS approvals stay browser-only while a box runs |
| S3 | macOS: can a boxed process read keychain items through securityd (with `security`, aws-vault, Granted)? Can srt drop those mach lookups and Claude Code still work? | Mac. $0 | "partial" on macOS for keychain users. Recommend the devcontainer |
| S4 | Does a scheduled Min=Max=0 on an InService IC scale copies to 0 under steady traffic? What happens while it's `Updating`? | T2. About $0.12 (test 10.2-3) | use the old wake alarm instead, plus a visible cost bound (W1 in iam-split) |
| S5 | With no wake alarm and `MaxCapacity` 1, does an invoke at 0 copies leave copies at 0? | T2, inside the boxed e2e (10.2-2 step 7) | invoke can wake inside the window, as with `wake = "traffic"`. The window's Max 0 still ends it. Consent says so, and the 8.2 claim drops "can't scale a deployment up from zero" |
| S6 | Trust Deny on `aws:PrincipalArn` for a role session, tested with a principal in both lists (10.2-1). The guard Deny. AccessDenied before validation for every probe. The scoped `DescribeAlarms` and `FilterLogEvents`. `ListObjectsV2` for existence | T2. $0 (test 10.2-1) | widen the reads to `*`. Adjust probes |
| S7 | Is `sagemaker:InstanceTypes` present on IC-style `CreateEndpointConfig`? | T2. $0 | drop the cap and keep the client-side allowlist |
| S8 | Does the per-deployment session policy fit, and does RegisterScalableTarget's caller check pass under it? | inside S4 | ship without the session policy |
| S9 | Devcontainer (N23): do read-only binds of `.devcontainer/` and the N5 paths over the workspace mount hold inside the container? Does the IDE still open the project? | a host with Docker and VS Code. $0 | 8.1 gains "A devcontainer box's configuration lives in your project, and your agent can change it", and the devcontainer is labelled "partial" |

**Spike results so far (2026-10-12):**
- **S1 (Linux), S6 and S7 passed for $0.** The full write-up is [`spikes/2026-10-12-p6-spikes-part1-results.md`](../spikes/2026-10-12-p6-spikes-part1-results.md).
- **Section 2.1 needs these changes:**
  - read-only carve-outs for srt's seccomp helper and proxy sockets.
  - carve out `exchange/<id>/agent` rather than the whole exchange directory.
  - no `*.localhost` rule.
  - open egress through srt as a library with an ask callback that refuses IP literals, with `0.0.0.0` and `[::]` denied. srt's CLI can't do open egress.
  - the broker runs the agent's native build by its absolute path.
  - test 10.1-8 expects srt's own environment variables.
- **Section 3.2:** `DescribeAlarms` needs explicit `AlarmNames`. Existence checks must use `ListObjectsV2` with an exact key compare, because `head_object` is refused.
- **Still open:**
  - S1's Claude Code sign-in inside the box (the human, and the steps are in the results doc).
  - S1 on macOS, S2 and S3 (a Mac).
  - S4, S5 and S8 (billable, after the performance spikes).
  - S9 (Docker plus VS Code).

### 11.2 Tasks
Sizes are rough (opinion): S under about 300 lines, M about 300–800, L over 800, tests included.

| # | Task | Main files | Size |
|---|---|---|---|
| B1 | Stack 0.7: agent role, operator trust Deny and TagSession, the trims, the instance-type cap, parameters and outputs | `src/gpubox/bootstrap/gpubox.yaml`, `targets/sagemaker/bootstrap.py`, `events.py` | S |
| B2 | `connect_agent` and `connect_operator`. Session name, tags and policy. Agent-side reads (ListObjectsV2) | `targets/sagemaker/aws.py`, `target.py`, `status.py`, `logs.py`, `preflight.py`, `resources.py`, `invoke/sagemaker.py`, `snippets.py` | M |
| B3 | The state split (`state/`, `private/`, `exchange/`), side detection, agent-side refusals, the lock move | `state.py`, `config.py`, `cli.py` | M |
| B4 | The exchange: proposals (no-follow, regular-file, size-capped reads), adoption, render, pending, nonce, consumed log | `consent.py`, new `box/exchange.py` | M |
| B5 | Safe reads and confinement (5.3 rules 1–5) on every human-side project read, direct gated commands included, and escaping | new `box/safe_read.py`, `ship/bundle.py`, `config.py`, `consent.py` (summary), `targets/sagemaker/target.py` | M |
| B6 | The broker: `gpubox agent setup`, `gpubox agent -- <cmd>`, the srt policy generator (deny-all reads with carve-outs, sign-in host denies, pre-created paths), the preflight, the credential-file scan, the `~/.claude` import. Also the launcher (env allowlist for srt and the box, `close_fds`, own pty, input flush, OSC 52 filter) and the 5-minute credential refresher | new `box/srt.py`, `box/launcher.py`, `box/creds.py`, `cli.py`, `ui/server.py` | L |
| B7 | UI: the consent view fields, boundary banner, source and match badges, raw-request toggle, nonce. `Sessions` as the agent. `ui --open` | `ui/server.py`, `ui/static/consent.html`, `plan.py` | M |
| B8 | `gpubox approve` | `cli.py`, `consent.py` | S |
| B9 | Wake default and warm window: no alarm by default, the two scheduled actions, `warm_s` in the hash, `status` warnings, the lifecycle and teardown changes | `render.py`, `apply.py`, `lifecycle.py`, `teardown.py`, `status.py`, `plan.py` | M |
| B10 | The `down` name lint | `target.py`, `teardown.py` | S |
| B11 | `gpubox doctor` on both sides | `cli.py`, new `box/probes.py` | M |
| B12 | Devcontainer recipe: read-only binds, config hash | new `box/devcontainer.py` | S |
| B13 | Skill, specs and docs (11.4) | `skills/gpubox-deploy/SKILL.md`, `docs/specs/*`, `docs/verification.md`, `README.md` | S |
| B14 | T0 and T2 tests (section 10) | `tests/local`, `tests/unit`, `tests/aws`, `tests/aws/t2.py`, `tests/conftest.py` | L |

The total is roughly 4,000 to 6,000 lines including tests (opinion). B1, B2 and B10 can land first: they make the IAM split real even before the box exists. They don't make it a boundary.

Rule 6 of 5.3 (vendoring in a credential-free box) is a requirement on M1b's vendoring work, not a P6 task.

### 11.3 Migration from the one operator role
1. **Stack 0.6 to 0.7 is an in-place update.** `gpubox` keeps its RoleName, so CloudFormation doesn't replace it. Its trust and policy change, and `gpubox-agent` is added (inferred, from CloudFormation's replacement rules). The update doesn't touch deployed resources.
2. **A new CLI on a 0.6 stack** runs in legacy mode, with a "boundary off: bootstrap 0.6" banner and no box launch.
3. **State:** on first run the human side moves `deployments/` and `index.json` under `state/`, and `pending/` and the lock under `private/` (atomic renames). Pending plans from before the upgrade are marked `superseded`: plan again.
4. **Existing deployments** keep their wake alarm, so they behave as `wake = "traffic"` with no window. `doctor` and the UI flag them. The next consented `deploy` or `start` removes the alarm and sets a window. A gated `gpubox scale --wake start` could do it alone (opinion).
5. **Profiles:** `bootstrap print` stops suggesting `[profile gpubox]` (`bootstrap.py:110-117`) and suggests `[profile gpubox-agent]` for your own scripts. `doctor` warns about a leftover operator profile.
6. **The test account:** the `aws_stack` fixture updates the kept stack in place. It's deleted at the end of testing, as the working rules say.

### 11.4 Docs that change
- `docs/specs/2026-10-11-gpubox-design.md`: section 7's Identities, Credentials, Agents, Consent gate, hand-off and Least privilege (`:255-313`). Section 6's consent page fields. Section 4's wake. Sections 9 and 10.
- `docs/specs/2026-10-11-gpubox-interfaces.md`: stack parameters and outputs, the CLI (`agent`, `approve`, `ui --open`, `doctor`), state paths, events.
- `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md` S4.
- `skills/gpubox-deploy/SKILL.md`: run `doctor` first. Never ask for approval outside the relayed `needs-approval`. Never ask the human to run commands in their terminal. The wake and window rules.
- `docs/verification.md`, `README.md`.
- On main: `docs/product-decisions.md` (Safety and Bootstrap bullets, lines 28–33) and `docs/research/2026-10-12-gpubox-market-fit.md` (lines 293, 318, 358).

---

## 12. Questions for the human
1. **The boundary mechanism.** (a) Agent box plus broker (this design). (b) An approver IAM user with a phone code: MFA, but not on your identity. (c) A hardware key through Roles Anywhere. (d) Keep consent as a convention. **Recommendation: (a), unchanged by the review.** Only (a) can hold for SSO users who also have admin access, and it needs no MFA and no hardware. It holds only if the box contract holds. (b) uses MFA and (d) drops the boundary, so both conflict with the 2026-10-12 P6 decision. They're listed so the record shows they were weighed. The real choice is (a) or (c), because (a) changes how you start your agent every day.
2. **The default box per OS.** (a) srt, pinned, on Linux and macOS, with macOS conditional on S2 and S3. (b) The devcontainer everywhere. (c) srt on Linux, devcontainer on macOS. **Recommendation: (a),** and (c) instead if S2 or S3 fails. A devcontainer default, (b) or (c), also needs S9 to pass (N23).
3. **Agents run without a box.** (a) Keep working, with "boundary off" on the consent page, in `needs-approval` and in `doctor`. (b) Refuse gated commands when gpubox detects no box. **Recommendation: (a).** Nothing can enforce (b) against an agent with your credentials anyway, and it breaks the human's own non-TTY uses.
4. **The wake default.** (a) `wake = "start"` plus a warm window. (b) Keep traffic wake plus a window. (c) Keep today's behaviour and show the monthly cost at consent. **Recommendation: (a),** after S4 and S5, **changed by the review (R-U5):** the first deploy's consent card also asks "Will others call this?". A yes switches that deployment to (b), with a window or none, and shows the most it can cost (3.6). Otherwise shared links go to sleep. (a) stays the only default where invoke can't start spend.
5. **The warm window.** (a) 4 h default, 15 min to 24 h. (b) 2 h. (c) 8 h. **Recommendation: (a).** Idle scale-in still ends most windows early.
6. **Show names, model, revision, image, env, raw requests and the bundle diff on the consent page** (relaxing spec section 6). (a) Yes. (b) Keep the browser view minimal and show detail only in `gpubox approve`. **Recommendation: (a).** The human must see what runs, and the page is loopback-only behind the token.
7. **The agent's account-wide `DescribeEndpoint` and `DescribeEndpointConfig`** for the quota count. (a) Keep them. (b) Count quotas only in the broker's render, and drop them from the agent. **Recommendation: (a)** for now. They're reads, and the agent's plan preview stays useful.
8. **The agent's own Bedrock access** (`AgentModelArns`). (a) An optional parameter in the gpubox stack, off by default. (b) Leave it to the user's own IAM. **Recommendation: (a).** This devbox's agent needs it.
9. **CI.** (a) P6 covers plan, observe and invoke only. CI applies come later (P6c, GitHub environments). (b) Design CI applies now. **Recommendation: (a).**
10. **The hardware-key add-on** (Roles Anywhere with a YubiKey). (a) Later, if a user asks. (b) Now, as an option. (c) Never. **Recommendation: (a).**
11. **What of your own agent setup the box sees.** The box has its own home. So a boxed Claude Code starts without your `~/.claude` (global CLAUDE.md, memory, settings, plugins) or `~/.claude.json` (MCP servers, which may hold tokens). (a) Start clean, and you copy what you want into the box. (b) Mount selected files read-only: global CLAUDE.md, rules, skills. (c) Mount all of `~/.claude` read-only. **Recommendation: (b).** Instructions are useful in the box. MCP server configs and their tokens are credentials the agent would then hold, and plugins and hooks are code (opinion). **Extended by the review (R-U1):** a one-time import step in `gpubox agent setup` does this. It lists what it left out and why, and can copy the agent's sign-in. Otherwise the boxed agent feels worse and users return to plain `claude`. (The per-deployment session policy, question 11 in the first draft, is now an engineering default in 3.4.)
12. **Test prerequisites.** Install bubblewrap, socat and nodejs22 on this devbox (`sudo dnf`), and a pinned srt (npm). Install ripgrep from the agent's bundled copy or a release binary (AL2023's repos have none). Use a Mac for S1–S3 and the macOS T0 run, and a host with Docker and VS Code for S9. About $0.35 of T2 spend in <test-account>, plus a short-lived test IAM role for the trust test (10.2-1). **Recommendation: yes.**
13. **macOS terminal approval while a box runs.** (a) Browser only until S2 passes. (b) Allow `gpubox approve`, with a warning. **Recommendation: (a).** The browser is now the main path everywhere (N24).
14. **Letting gpubox apply a `stop` without a click** (new, R-U6). (a) No: `stop` needs approval like every change. (b) A per-deployment opt-in on the deploy's consent card. The broker then applies its own `stop` render, from the human-side ledger, for deployments marked as having no outside callers. The 8.2 claim then needs "except stops you allowed in advance". **Recommendation: (a) for P6** (opinion). The warm window already ends spend without a click, and the claim stays simple. Revisit if users ask.
15. **Default egress** (new, R-U3). (a) Open public egress, with every local and sign-in deny kept, and the allowlist opt-in. (b) The allowlist by default, as the first draft had it. **Recommendation: (a).** The list never bounded what leaves (github.com and huggingface.co accept uploads), and blocking docs, search and MCP hosts pushes users to turn the box off.

---

## 13. Sources

**gpubox code** (W, HEAD 3220132):
- `src/gpubox/bootstrap/gpubox.yaml:1-238` (roles, trust `:92-98`, statements `:104-233`, outputs `:234-238`)
- `src/gpubox/targets/sagemaker/aws.py:28-32` (regions, outputs, session length), `:126-135` (source), `:145-177` (stack), `:228-261` (assume), `:279-307` (connect), `:310-319` (pin)
- `src/gpubox/consent.py:26-39` (TTL, approve_at, Approval), `:235-253` (summary), `:256-309` (gate)
- `src/gpubox/ui/server.py:45-58`, `:99-165` (Launch, Guard), `:181-204` (apply worker), `:207-217` (redirect page), `:220-257` (Sessions), `:531` (bind)
- `src/gpubox/ship/bundle.py:28` (excludes), `:54-70` (collect), `:84-113` (build)
- `src/gpubox/state.py:21-60` (layout, lock)
- `src/gpubox/plan.py:17-49` (HASHED, BROWSER_FIELDS), `:85-89` (browser_view)
- `src/gpubox/config.py:25-45` (app and user keys)
- `src/gpubox/targets/sagemaker/render.py:67-81` (weights prefix, names), `:123` (deploy requests), `:157-162`, `:186-256` (scaling, wake policy `:221-236`, alarm `:237-255`), `:284-316` (lifecycle)
- `src/gpubox/targets/sagemaker/resources.py:35-64` (live state reads)
- `src/gpubox/targets/sagemaker/target.py:42-47` (budgets), `:189-203` (plan_down), `:321-360` (_approved, `config_for` at `:332`)
- `src/gpubox/ids.py:13` (ID format), `:53-66` (names, `hash8`)
- `src/gpubox/targets/sagemaker/status.py:96-110` (status reads, `scaling_armed`)
- `src/gpubox/targets/sagemaker/logs.py:20-64` (the apply's wait and tail), `:88-105` (`gpubox logs`)
- `src/gpubox/targets/sagemaker/apply.py:352-361` (bundle sha re-check)
- `tests/aws/t2.py:28`, `:54-57`, `:86-94` (real HOME for `credential_process`, temp HOME for gpubox)
- Working tree, uncommitted: `src/gpubox/bootstrap/gpubox.yaml:150-181`, `:253` (0.7-draft Reads narrowing), and `src/gpubox/ship/leases.py:1-23`
- `src/gpubox/targets/sagemaker/instances.json` (types and prices)
- `src/gpubox/targets/__init__.py:33` (the only dynamic import)

**gpubox docs:**
- `docs/specs/2026-10-11-gpubox-design.md:255-313` (section 7 today)
- `docs/spikes/2026-10-11-m0-results.md:20-24` (wake), `:34` (scheduled action on a Creating IC), `:48` (MFA with a role session), `:53` (the caller check on `*`)
- `docs/verification.md` (T2 identity, harness, reaper) and `docs/working-rules.md` (test account)
- `docs/product-decisions.md:28-33`, `:58`, `:73`, `:78`
- `docs/research/2026-10-12-gpubox-market-fit.md:293`, `:318`, `:358`
- `docs/research/2026-10-12-deployment-spec.md` (v2 `[code]`, `image`, vendoring)

**Inputs:** the P6 groundwork map, the P6 external research brief, and the three candidate designs (iam-split, human-presence, os-separation), supplied with this task.

**Sandbox runtime** (clone at `/tmp/p6-research-1/anthropic-experimental_sandbox-runtime/repo`, commit 5507fb0e, version 0.0.79, read only, nothing run):
- `README.md:119` (read rules), `:124`, `:126` (network isolation), `:177-185` (settings file), `:251-255` (control fd), `:459` (deny wins), `:463-467` (resolved-address check, `allowLocalBinding`), `:506-516` (unix sockets), `:532` (implicit writes), `:573-578` (`~`, missing paths), `:587` (`allowPty`), `:591` (`ripgrep.command`), `:593` (credential masking), `:594` (`allowAppleEvents`), `:894` (hard links), `:903` (host mount points for missing denies), `:914-930` (mandatory denies), `:974-986` (seccomp, PID namespace)
- `package.json` (`engines.node >= 22.12.0`, `bin.srt`)
- `src/sandbox/sandbox-utils.ts:358-363` (`~` expansion), `:576-585`, `:612` (always-writable `/tmp/claude`), `:762-772` (`TMPDIR` from `CLAUDE_CODE_TMPDIR`)
- `src/sandbox/linux-sandbox-utils.ts:3334` (`--new-session`), `:3521` (`--dev /dev`), `:3530` (`--unshare-pid`)
- `src/sandbox/macos-sandbox-utils.ts:1085` (same-sandbox process info), `:1093-1107`, `:1230` (mach lookups including securityd), `:1378-1390` (pty rule, only `if (allowPty)`)
- Devcontainer firewall: `/tmp/p6-research-1/claude-devcontainer/init-firewall.sh:92-104` (host /24 allowed)

**Web:**
- Claude Code, choose a sandbox environment: https://code.claude.com/docs/en/sandbox-environments (srt wraps the whole process, beta, config paths that persist hooks)
- Claude Code sandboxing: https://code.claude.com/docs/en/sandboxing
- Claude Code on Amazon Bedrock: https://code.claude.com/docs/en/amazon-bedrock
- AWS SDK process credentials: https://docs.aws.amazon.com/sdkref/latest/guide/feature-process-credentials.html
- IAM global condition keys: https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-keys.html
- Application Auto Scaling scheduled scaling: https://docs.aws.amazon.com/autoscaling/application/userguide/scheduled-scaling-policy-overview.html
- CloudWatch SetAlarmState: https://docs.aws.amazon.com/AmazonCloudWatch/latest/APIReference/API_SetAlarmState.html
- Application Auto Scaling identity-based policies (the caller check): https://docs.aws.amazon.com/autoscaling/application/userguide/security_iam_id-based-policy-examples.html
- IAM Identity Center and the SDK token cache: https://docs.aws.amazon.com/sdkref/latest/guide/understanding-sso.html
- AWS Service Authorization Reference (action names, resource types, condition keys): https://docs.aws.amazon.com/service-authorization/latest/reference/reference_policies_actions-resources-contextkeys.html, pages `list_<prefix>.html` for sagemaker, cloudwatch, logs, application-autoscaling, sts, service-quotas, s3, cloudformation, bedrock, iam, rolesanywhere, resourcegroupstaggingapi (fetched 2026-10-12 into `/tmp/p6-critic-sar/`)
- STS GetCallerIdentity (works under an explicit Deny): https://docs.aws.amazon.com/STS/latest/APIReference/API_GetCallerIdentity.html
- IAM Principal element (role ARNs stored as unique IDs, and Identity Center principals): https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_elements_principal.html
- SageMaker, scale an endpoint to zero instances (step policy plus alarm to scale out from zero): https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html
- Bedrock inference profile prerequisites (foundation models in every Region): https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-prereq.html

---

## Critic pass (2026-10-12)
A completeness and correctness pass over this doc. Read-only: no AWS calls, nothing in `~/.aws`, no tests, no git changes. This pass fetched the SAR pages into `/tmp/p6-critic-sar/` and parsed them with a script kept in `/tmp/p6-critic-scripts/`. It read the srt clone in `/tmp/p6-research-1/`, and didn't run it.

**What changed:**
1. **IAM correctness** (all names checked against the SAR, and none was misspelled or invented):
   - `logs:DescribeLogGroups` has no resource type, so the agent's ARN-scoped grant would have granted nothing. It's now `"*"`.
   - `bedrock:ListInferenceProfiles` moved to its own `"*"` statement for the same reason.
   - `AgentModelArns` must also list foundation-model ARNs in every Region (Bedrock doc).
   - The agent loses `logs:DescribeLogStreams` and `GetLogEvents`. They're the operator's apply-time tail, not an agent call site.
   - `NeverAgentPrincipals` now matches `aws:PrincipalArn` instead of `Principal: <ARN>`. IAM stores that ARN as a unique ID, which would fail open after a role is recreated.
   - `GetCallerIdentity`-under-Deny and `aws:PrincipalArn`-is-the-role-ARN moved from unverified or inferred to verified, with URLs.
   - Added a coverage note mapping the agent's actions to the call map.
2. **Session policy (3.4):**
   - It names exact resources, not prefixes. `gpubox-<A>-*` matched any deployment whose ID starts with `<A>-`.
   - "What it narrows" no longer claims alarm, scaling, copy-count or per-deployment S3 narrowing. The caller check needs those on `*`, and the blobs are shared.
   - The down name lint got the same exact-name fix.
   - The session-policy default moved out of the human's questions into 3.4.
3. **Box policy (2.1) and contract:**
   - It now denies the account's real home and credential files outside it (N20). The T2 harness's own `$HOME` override would otherwise have left the SSO session files readable.
   - It denies the Identity Center and sign-in hosts (N19), plus IPv6 IMDS and this host's interface addresses.
   - It names Claude Code's and Bedrock's hosts.
   - Notes on pre-creating paths, `HOME`, host mount points, `allowPty`, `allowAppleEvents` and the control fd.
   - C7 now covers srt and its runtime.
4. **New attack rows N17–N22**, each fixed or listed in 8.1. They are terminal-relay escape codes (OSC 52), srt's always-writable `/tmp/claude`, and device-code sign-in social engineering. Also credential paths outside `~`, script injection into the consent page, and nested `.claude/` created mid-session on Linux.
   - N8 corrected: the macOS `/dev/ttys*` rule applies only with `allowPty`, which is off by default.
   - 5.3 now applies to direct human gated commands and the re-render, not just broker renders.
   - Outbox reads are no-follow and size-capped.
5. **Claim (0 and 8.2):** it no longer says "can't ... scale" unqualified (`wake = "traffic"`) or that warm-window traffic is the only spend (Bedrock per-token). It says to run `doctor` in your own terminal, because the in-box `doctor` is agent-reported. The human-side `doctor` now launches its own probe box.
6. **Tests (10):**
   - Positive controls for every "can't" probe. TIOCSTI is already off on this devbox (`legacy_tiocsti = 0`, observed), so that probe would have passed vacuously.
   - The "no wake" T2 step ran after `stop`, which sets Max 0, so it couldn't fail. It now runs at 0 copies with Max 1.
   - The trust Deny was masked by the agent role's own guard Deny. It's now tested with a principal in both lists.
   - T0 NotAction equality fixed. Added outbox FIFO and symlink, browser XSS and real-home probes.
   - Spend estimate is now about $0.35.
7. **Setup (2.1, 10, Q12):** srt needs Node.js ≥ 22.12, and AL2023's repositories have no `ripgrep` (observed). The SSH UI steps are reordered so a new user gets the token link.
8. **Questions (12):** Q1 notes that (b) and (d) conflict with the P6 decision. Q11 is replaced by a real human decision: what of `~/.claude` the box sees.
9. **Citations:** fixed `render.py` (`:201`, `:221-255`), the M0 line (`:34`) and the `apply.py` bundle check (`:352-361`). Marked working-tree (uncommitted) references.

**Not resolved here:**
- **Version numbering:** the uncommitted Part B work already uses `0.7-draft`. Whoever lands second renumbers (3, version note).
- **Not re-checked:** the groundwork's sections 4 and 5b, the research brief (A.x to D.x) and the three candidate designs weren't available to this pass. So this pass didn't re-check claims that cite only them.
- **ListInferenceProfiles conflict:** AWS's own Bedrock example scopes it to profile ARNs, which the SAR says can't work. The design follows the SAR. S6 can confirm.
- **Unverified items:**
  - the Codex `--sandbox danger-full-access` CLI flag (the mode string exists, `codex-rs/protocol/src/protocol.rs:1180`).
  - whether an OSC 52 filter breaks anything the agent's TUI needs.
  - how tmux treats application OSC 52.
  - whether unboxed Claude Code reads `/tmp/claude`.
  - the Hub metadata fields for per-file checks.
  - ripgrep's absence in the public AL2023 repos (the observation is from this devbox's `amazonlinux-internal` mirror).
- **Still open:** macOS S2 and S3, and whether Claude Code runs there with `allowPty` off.

---

## Review pass (2026-10-12)
This answers `docs/research/2026-10-12-p6-consent-review.md`: 38 findings (6 high, 19 medium, 13 low). Same rules as before: no AWS calls, no sandboxes or tests, no git. Checked against the srt clone (`README.md:457-459`, `:559`, `:561`, `:892`, `:900`), `gpubox.yaml:49-84` (runtime role) and `ids.py:13`. The review's `:898` is `:892` here.

**Recommendations.** The core one, (a) box plus broker, stands. Q4 changed, Q11 is extended, and Q14 and Q15 are new.

| ID | Sev | What I did |
|---|---|---|
| T1 | high | Folded: deny-all reads (2.1, C1, N20). Setup flags project keys. `doctor` lists readable trees (2.7). 1.6 rows qualified. Probes 10.1-1. Plus 8.1 item 14 |
| T2 | high | Folded: read-only binds, config hash and label, `.devcontainer` in srt's `denyWrite` (2.5, 5.2, N23). Spike S9. If it fails, the review's 8.1 sentence goes in |
| T3 | high | Folded: browser first, absolute path, `doctor` warning (0, TA2, 2.2, 2.4, 2.7, N24). Plus 8.1 item 5 |
| T4 | medium | Folded: rule 5's one exception, with its primitives (5.3, 2.1). Test 10.1-5 |
| T5 | medium | Folded: C8 is a listed allowlist, applied to srt too (2.1, 2.2). Test 10.1-8 |
| T6 | medium | Folded: three `NotResource` Denies, comment reworded (3.2). Tests 10.1-6, 10.2-1 |
| T7 | medium | Folded: 900 s sessions every 5 min, opt-in `AgentSourceIps` (4.1, 4.6, 7). 8.1 item 9 replaced |
| T8 | medium | Folded: one plan at a time, cost and deletes first, diff against deployed, 3 per box (2.2, 2.3, 5.4, 5.5, N14). Test 10.1-14 |
| T9 | low | Folded: ASCII IDs, names and env var names (N6, 5.3 rule 2) |
| T10 | low | Folded: `gpubox agent --fresh` (2.1). Plus 8.1 item 15 |
| T11 | low | Folded: 1.4 and TA3 name the proxy and `socat`. C8 covers their environment |
| T12 | low | Not protected: added to 8.1 item 2 |
| C1 | high | Folded: claim replaced and tightened (0, 8.2). 0's limits and 8.1 item 2 widened |
| C2 | medium | Folded: "Apart from small request and logging charges", plus T6's Denies |
| C3 | medium | Folded: the file-list-and-hash sentence |
| C4 | medium | Folded: the `doctor` clause and source-label pointer (8.2), a 2.7 note, two 8.3 bullets |
| C5 | medium | Folded: 8.2 waits for S4 and S5. macOS sentence replaced. S5 row |
| C6 | low | Folded: 1.6 rows 1 to 3, 4.2, the 3.2 comment, Q1 |
| X1 | medium | Folded: a `<id>-`-prefixed record (10.1-10) |
| X2 | medium | Folded: golden list, read-only verbs, `NotResource` check (10.1-6) |
| X3 | medium | Folded: write probes for the installs, srt, Node, `bwrap` and `srt.json` (10.1-1) |
| X4 | medium | Folded: a pause between re-render and upload, then a sha check (10.2-2 step 3) |
| X5 | medium | Folded: new test 10.1-14 |
| X6 | low | Folded: seeded environment, exact match, srt's process too (10.1-8) |
| X7 | low | Folded: refusal count (10.1-4) |
| X8 | low | Folded: unescaped control page (10.1-13) |
| X9 | low | Folded: calls differ only in type (10.2-4) |
| X10 | low | Folded: sibling tree, hidden `.env`, second home spelling (10.1-1) |
| U1 | high | Folded: Q11 (b) plus the import step (2.1, Q11) |
| U2 | high | Folded: one preflight line per distro, bundled ripgrep, 7 to 9 actions (0, 2.1) |
| U3 | medium | Folded: open egress by default (2.1, 2.8, 7, N19). Q15 |
| U4 | medium | Folded, with one change (below): fix-naming failure rows (2.8) |
| U5 | medium | Folded: "Will others call this?" (3.6). Q4 recommendation changed |
| U6 | medium | Declined for P6, and put to the human as Q14 (below) |
| U7 | medium | Folded: `gpubox approve` in a second pane is the SSH default (2.4) |
| U8 | low | Folded: one macOS path, with the reason (8.2) |
| U9 | low | Folded: setup output (2.5) |
| U10 | low | Folded: two 2.8 rows. Cleanup under rule 5's exception (2.1, 5.3) |

**Totals:** 36 folded (T1, T3, T7, T10 and C1 also add or change an 8.1 line), 1 not protected (T12), 1 declined (U6).

**End note:**
- **Declined, U6.** A `stop` without a click would make "each change waits until you approve" false. It also buys little, because the warm window already ends spend with no click. Q14 leaves the call to the human.
- **Changed, U4.** A "human-side" image build would run an agent-written Dockerfile as the human, which 5.3 rule 6 forbids. So M1b's build runs in a credential-free box.
- **Low findings not folded:** none. All 13 were cheap.
- **New unverified points:** how srt's CLI allows every public domain (S1). The devcontainer binds (S9). AssumeRole's 900 s minimum (not re-fetched). How often SDKs re-run `credential_process` with 15-minute sessions (inferred). Joining the two Bedrock lists in CloudFormation (inferred).

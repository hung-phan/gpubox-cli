# Verification

How to prove that a change to gpubox works. gpubox creates real cloud resources that cost real money, so a claim
without evidence is worth nothing here. This document teaches you to pick the evidence, to run it, and to read a
failure. `make help` lists every command, and this document says which one answers which question.

The rules that make a run trustworthy, and the mandatory rules for the real cloud, are in `docs/working-rules.md`.
This document says how to meet them.

## What counts as evidence

Ask three questions about every change:

1. **What did I change?** A decision, a rendered request, a message, a manifest, a cloud call.
2. **What could it break?** Name the callers, the tests and the user-facing text it reaches.
3. **What would prove it works?** The cheapest run whose result would be different if the change were wrong.

That third answer is the evidence. A test that passes whether or not the code is right is not evidence. Neither is
a run of the whole suite when the change touches one decision table.

Evidence has to come from the real thing. gpubox never mocks a cloud, a cluster or the Hugging Face Hub, because a
mock proves only what its author already believed (`docs/working-rules.md`). Pure logic gets a plain unit test.
Anything that talks to a service gets a test in a tier that calls the service.

## Pick the cheapest evidence

The tiers, cheapest first. Every change runs `make lint` and `make test`. Then run the tier that covers what the
change touches, and stop there.

| Tier | What it proves | Cost | Command |
|---|---|---|---|
| Dashboard app | the page's own logic, offline, with a per-file coverage gate | none | `make test-frontend` |
| Unit | pure logic: decisions, rendering, hashing, the ledger, the plan's bytes | none | `make test-unit` |
| Integration, local | the CLI, the UI server, a browser, a pty and signalled children, as real processes | none | `make test-local` |
| Integration, Hub | that a real model's files say what detection believes | none, needs the network | `make test-network` |
| Integration, containers | that a pinned engine image accepts the arguments gpubox renders | none, needs Docker | `make test-containers` |
| Integration, k3d | that a real KubeRay operator accepts the manifest gpubox writes | none, a local cluster | `make test-k3d` |
| Ray's Python | that the same logic holds in the Python the Ray images run | none | `make test-ray-python` |
| Integration, AWS | a real SageMaker endpoint, a real training job, a real Bedrock profile | money | `make test-aws` |
| Cluster | a real private EKS Auto Mode cluster, its add-ons and a real GPU node | money | `make test-cluster` |
| Cluster, HyperPod | the same on HyperPod, with its instance groups and task governance | money | `make test-cluster-hyperpod` |
| Stack | the cluster stack alone, deployed by CloudFormation and read back | money | `make test-stack` |
| Install | that the wheel runs the way a user gets it | none | `make install-check` |

The paid tiers are the last resort, not the first move. They exist for what no local run can show: a service's own
behaviour, a quota, a capacity refusal, a node that will not join.

## What proves a change

| What the change touches | What proves it |
|---|---|
| a decision table, a renderer, a hash, a message | `make test-unit`, and the baseline it pins |
| the CLI's shape, its prompts or its exit codes | `make test-local`, then read the first-day path by hand |
| the dashboard or its bundle | `make test-frontend` |
| `infra/` or the committed CloudFormation | `make synth`, then `make test-infra` |
| detection, the Hub client, engine or instance selection | `make test-network` |
| an engine's arguments or its image | `make test-containers` |
| a Ray or Kubernetes manifest | `make test-k3d` |
| a SageMaker, Bedrock, ledger or consent path | `make test-aws`, or `make t2-related` to narrow it |
| cluster create, an add-on, a node group or EFA | `make test-cluster` |
| HyperPod | `make test-cluster-hyperpod` |
| the stack's template | `make test-stack` |

`make t2-related` runs only the AWS tests a change can affect, and Where the detail lives says what it needs
before it can narrow anything.

## Reading a failure

A red run has three possible causes, and they need different answers.

1. **The product is wrong.** The test earned its place. Fix the code, and keep the test.
2. **The test is wrong.** It asserted something the product never promised, most often a measured number. Fix the
   assertion to say what the code must decide, and bound the measurement instead of pinning it.
3. **The machine is different.** The same code passes elsewhere. Then find the difference and probe for it. Never
   weaken an assertion to make a machine happy.

The third cause is real and common. One CI run on a GitHub runner failed three ways: the colour library wrote
escape codes inside a word because it saw `CI`, the runner's AppArmor refused an unprivileged namespace, and the
runner's Python parsed a nesting depth that raises on ours. Each one got a probe that skips where the capability is
absent, or a setting that makes the runner behave like a person's terminal. The same run also found a real product
bug, because `ps` truncates its output at 80 columns where there is no terminal.

For a paid tier, never answer a failure with another blind run. Hold the cluster or the endpoint
(`tests/integration/hyperpod/test_hold.py` keeps a cluster up), look at the live resource read-only, and rerun the
tier only to confirm the fix. A rerun costs the same as the first run.

Fix an easy failure rather than reverting the change that found it. A revert costs another paid run.

## Rules that make evidence trustworthy

A test is evidence only when it drives the real thing and can fail for one reason. These rules keep it that way.

**No mocks.** Never use moto, `unittest.mock`, pytest-mock, a botocore Stubber, a fake kubectl, or a monkeypatched
AWS, Kubernetes or Hub client. Real things replace them: the real Hugging Face Hub, a local Ray Serve, pinned engine
images in local Docker, a local k3d cluster with the real KubeRay operator, and real SageMaker endpoints and real
gpubox-made private EKS clusters in the test account. Pure logic gets a plain unit test.

**Never assert a measured value.** Assert the decision: the code made the right call, the resource exists, the
decision table holds. Bound a measurement only against a limit the product itself sets, such as a constant in
`src/gpubox/`. Record the number with `measured` in `tests/integration/aws/t2.py`. Both halves appear in
`tests/integration/aws/test_t2_p6_session_policy.py`, which compares a tracked record's decisions, excludes that
record's `MEASURED` fields, and bounds each measured field alone. A latency assertion breaks on a new machine.

**A test confines itself.** Fixtures in `tests/conftest.py` do this, and guard tests in `tests/unit/` check them.

| What stays confined | Fixture | Guard test |
|---|---|---|
| HOME, so no test writes the real `~/.gpubox` | `session_home`, `offline_home` | `test_home_guard.py` |
| Every way botocore finds a credential, plus the AWS config files | `offline_tier` | `test_offline_tier.py` |
| A unit test's connects and name lookups, off loopback | `unit_stays_offline` | `test_unit_purity.py` |

The session itself fails when anything under the real `~/.gpubox` changed while it ran. A test that needs a home or
an AWS config writes its own. A server a test starts binds a loopback address only. The one exception is a test of
`gpubox ui --host`, which binds a wildcard address inside a network namespace that has no interface but loopback.

**Hostile inputs stay small.** Test a cap with an input of exactly cap plus one byte, and prove gpubox refused it
unread: give the input a first byte that is not UTF-8, or mode 000, or no data blocks. Reach a backtracking regex or
a deep JSON document by lowering the bound, never by measuring a blow-up. A FIFO must never hang the suite, so read
it in a thread with a one-second join, or run the command as a subprocess with a timeout. Check terminal escaping on
a real pty, where every byte you read is a byte gpubox wrote.

**Consent stays out of reach.** A library test approves in-process through the `approve_plan` fixture. No gpubox
command, flag, environment variable or config file can approve a plan. A gated command never prompts: on a pty and
with no TTY it files a pending plan and exits 3 without reading stdin, and only `gpubox approve` answers.
`tests/integration/local/test_ui.py` proves the consent endpoint refuses a superseded, a changed and an expired
plan, and a cross-origin, a host-rebinding and a CSRF-less request.

**The skill pack is checked like code.** `tests/unit/test_skill.py` runs in `make test`. It proves every command and
flag the pack names exists in the CLI, every code and key it names is text in `src/gpubox/`, every link resolves,
the consent table matches `gpubox approve --command`, `skills/` holds one SKILL.md with no symlink and no large
file, and SKILL.md and the pack stay inside `CORE_MAX` and `PACK_MAX`. You still run the installer by hand after a
change to the pack's layout.

## Read the first-day path by hand

The suite pins bytes and behaviour. It never pins whether a sentence gpubox prints is **true**. So after a change to
messages, to selection or to the shape of the CLI, read the output yourself, the way a new user reads it.
`docs/working-rules.md` makes this a rule, because it finds what no test asserts.

It is free. `init` reads only the Hub. `plan`, `status` and `recommend` (without its benchmark option) write nothing.
`plan` and `recommend` do read live quota, so they need credentials: use the read-only test profile from `.env`.

### Walk the shapes

1. Set `HOME` to a scratch directory and write a `config.toml` in its `.gpubox` folder, with a test profile and a
   region. Your own `~/.gpubox` must stay untouched.
2. Create one app per shape below, then run the commands that shape needs. `skills/gpubox-deploy/` lists the options.
3. Read every line each command prints. Do not skim.
4. Delete the scratch directory.

| Shape | What it shows |
|---|---|
| an embedder on CPU | the cheap path, with no GPU text and no quota limit |
| a chat model on GPU | sizing, quota and the advice `recommend` gives |
| your own code, no model | the skeleton text that an agent must edit |
| a model that carries its own code | the consent text |
| EKS, with a cluster context and without one | target-specific text, and a refusal that asks for a context |
| a directory with no app in it | the error path |

### Ask this of every line

- **Is it true on this target?** Text about one target must never appear in another target's app.
- **Does it name the key the reader must edit, in a section where that key exists?**
- **Does the next command agree?** `recommend` must not rank an instance type that `plan` refuses.
- **Does a refusal say how to get what it demands,** and name the command that produces it?
- **Does it answer about the app you named,** and no other deployment?
- **Is a crash a crash?** An internal error about a missing profile that the command never needed is a defect.
- **If the answer is empty, does it say why,** instead of printing nothing and exiting 0?
- **Is a value you must type next printed in full?** Read at a narrow terminal width too.

### The second day, free

A real-cloud run (`make test-aws`) leaves a whole HOME for each test: the index, the ledgers, the events and the
receipts of real deployments that the test deleted. pytest keeps each one in its temp tree and links the last run as
`pytest-current`. Set `HOME` to one of those `home` folders. Then read `ls`, `status`, `events` and `logs` as a user
reads them the day after. This is the one cheap way to see the text for a deployment that is already gone.

`gpubox ui` refuses to start without a TTY on purpose, so verify the dashboard through
`tests/integration/local/test_ui_dashboard.py` instead of starting a server by hand.

## What each cloud tier proves

Each tier answers one question. Choose the cheapest tier that can answer yours. `make help` names the command for
every tier, and `docs/development.md` says what each command does.

**The k3d tier** proves that the EKS code of gpubox works against a real Kubernetes API server and the real KubeRay
operator: the plan, the deploy, the refusals, the idle path and the rights the plan checks. It creates one local k3d
cluster, `gpubox-test`, with a KubeRay install, and one namespace per test. It costs nothing, apart from one
read-only ECR token for the image pulls. Its rule: the harness uses that one cluster, and never a cluster that `.env`
protects.

**The cluster tier** proves that a private EKS Auto Mode cluster, made by `gpubox cluster create` in a real account,
serves a real model on a real GPU and stays unreachable from outside. It creates one cluster per run in the test
account, and then deletes it. It costs real money, with a cap for each attempt. Its rule: the harness deletes the
cluster whatever happened, and the reaper for the run follows. After an abnormal exit you run the reaper for the run
yourself, and then the verify sweep.

**The HyperPod tier** is the same tier in its other mode. It proves that SageMaker HyperPod nodes join the cluster and
serve a model, and that the EKS add-ons they need are the ones gpubox installs. It adds a HyperPod group, plus a GPU
group for the GPU module alone. Its rule: that GPU group bills from the moment of its launch, so the harness deletes
it on a deadline, and the session holds the GPU lock while the cluster stands.

**The stack tier** proves the cluster stack by itself: the private routing, the S3 gateway endpoint, the EKS API and
the log groups. It deploys the stack with plain CloudFormation, with no node, no add-on and no gpubox command, and it
reads the live resources. It costs about 25 minutes of a NAT network, an empty cluster and one small instance. Its
rule: one NAT network at a time, because the account's Elastic IP quota is small.

**The kept foreign cluster** proves that gpubox works on a cluster it did not make, as a team member who holds only
the rights the deploy skill documents. It creates a private cluster of the shape an admin would build, a team role
and the kubeconfigs, and it stands until you delete it. It bills about $0.40 an hour. Its rule: the reaper keeps it on
purpose and reports it as kept, so only your own delete removes it.

## Verifying in the real cloud

Real-cloud evidence costs money, and one missed delete bills until a person finds it. These rules are mandatory.

### The rules (`docs/working-rules.md`)

| Rule | What it asks |
|---|---|
| One account | Every AWS and EKS test runs in the test account in `.env`. No other account is ours. |
| The account pin | A session reads its caller identity and refuses another account before its first call. |
| Tag everything | A test's resources carry `gpubox:app=test-<deployment id>`. The reaper finds them by that tag. |
| The test deletes | Each test deletes its own resources in a `finally` block and fails when anything remains. |
| A refusal too | A test that expects a refusal deletes the same way, because a regression may deploy anyway. |
| Your own only | The admin role can delete anything in the account. Delete only what your test made. |
| Fixtures remain | The `gpubox` stack and its weights and bundle caches carry `gpubox:app=test-fixtures`. |

### The verify sweep

- Every paid target ends with the reaper's verify sweep (`tests/reaper/reap.py`), whatever the tests did. Make traps
  a Ctrl-C, a closed terminal and a kill of make, waits for pytest, then sweeps.
- The sweep deletes every `test-*` resource and fails, naming each one. A named resource is a teardown defect of the
  test that made it. Fix that teardown. Never accept the sweep as a test's cleanup.
- It never deletes the fixtures. Delete the stack and its caches only when the maintainer ends the testing.
- While another test session runs, the sweep deletes nothing and says so. Run it again after that session ends.
- After any stop that skipped the sweep, such as a background run you killed, run the sweep yourself at once.

### The locks that serialize paid runs

- Paid runs serialize through lock files in `.integration/locks/`, shared by every worktree on this machine.
- An ordinary AWS test holds the suite lock shared. A test marked exclusive runs alone, with priority over the
  shared tests that arrive later.
- Instance slots bound how many SageMaker instances the account holds at once. The cap in `.env` bounds the account,
  not one run. A test with no free slot waits instead of failing.
- A GPU test holds the GPU lock exclusive, so one GPU endpoint exists at a time anywhere on this machine.
- The layout benchmark alone takes that lock shared. It admits a second benchmark only, and it counts the account's
  live GPU instances itself before each create.
- Every wait polls for up to three hours, then fails and names the lock. A hung run elsewhere blocks you with a word.

### Cost

- `make help` marks each paid target and names a cap where the target has one. No code enforces a cap.
- The scale: the CPU AWS suite costs cents, a full p4d GPU chain about $167, an idle EKS cluster about $0.40 an hour.
- Test spend needs no per-run approval. Record a run's spend in `docs/progress.md`. Ask the maintainer first only for
  unusual capacity, such as p5-class instances or anything that must remain up for days.

## Coverage

The floor is 95%. Three numbers must all reach it: every file's line coverage, the total line coverage and the total
function coverage. A function counts as covered when any of its lines runs. The gate is `tests/harness/covgate.py`.
It reads `coverage json` output, lists every file below the floor, and then fails.

### What the gate measures

The gate measures the unit suite and the integration suites together. Each suite writes its own coverage data file in
`build/`. The finish step combines those files and prints one summary line per suite beside the combined line, so you
see which suite covers which code. The data of a paid tier joins the combine only when its file is there. A branch
that ran no paid tier still combines and still gates.

### Which command to run

| You want | Command | Cost |
| --- | --- | --- |
| the offline commit gate | `make test` | free |
| every offline suite, with coverage | `make coverage-offline` | free |
| the whole gate, real AWS included | `make coverage` | real money |
| one failed real-AWS file again, appended to the AWS data | `make coverage-rerun` | real money |
| the combines, the summaries and the 95% gate | `make coverage-finish` | free |
| the 95% gate on the data already in `build/` | `make covgate` | free |

`make test` does not run the 95% gate. It gates the unit and local data with `fail_under` in `pyproject.toml`, a lower
ratchet that only rises. The 95% gate needs the paid suites, because a real AWS call is the only thing that covers the
AWS code. Never cover that code with a stub. Coverage also measures the CLI child processes that a test starts,
through the `patch` setting in `pyproject.toml`.

### What a pragma is for

`# pragma: no cover` marks a line that cannot run, and its comment gives the reason. Never use it to raise a number.
If you want one so that the gate passes, write the missing test instead.

### Coverage is a floor, not evidence

A pass tells you the lines ran. It does not tell you that the behaviour is right. A test that calls a function and
asserts nothing raises coverage and proves nothing. Read the assertions, not the percentage, when you judge a change.
Use coverage for one question: which code did no test run?

## What verification needs configured

Most tiers need nothing. Only the real-cloud tiers and the reaper read your configuration.

| Tier | What it needs |
| --- | --- |
| unit, integration/local, frontend, tooling, the Ray-Python run | nothing |
| integration/hub | the internet, and your own Hugging Face token for the gated and private repo tests |
| integration/containers, integration/k3d | local Docker, and k3d for the cluster one |
| integration/aws, integration/hyperpod, integration/stack, the reaper | `.env` |

### The `.env` file

`.env` lives at the repo root, and git ignores it (also every `.env.*` except `.env.example`). `make setup` copies
`.env.example` to it. `docs/development.md` (Setup) says how to complete it, and `.env.example` describes each
variable next to a placeholder. Read those two files instead of guessing a name.

`tests/conftest.py` loads `.env` once with python-dotenv, so a variable already set in your shell wins. A worktree
without a `.env` of its own uses the main checkout's, because python-dotenv takes the first `.env` in the parent
folders.

### Read the skip reason

A real-cloud test skips when a value it needs is absent, and the reason names the variable:
`set GPUBOX_AWS_ACCOUNT in .env (see .env.example)`. A value still at `.env.example`'s `<placeholder>` counts as
absent. A profile that `.env` names but your AWS config file does not hold skips with its own reason. The reaper
prints the same reason and exits with status 2. `tests/harness/testenv.py` `missing` decides all of this.

A skipped test proves nothing. When you expect real-cloud evidence and the run skips instead, the change stays
unverified. Correct `.env`, then run the tier again.

### Where the tests' own files live

The tests write their local files to `.integration/` in the main checkout, which git ignores: the lock files that
serialise the real-cloud tiers, one marker per deployment a test made, the outcome log, and the evidence records.
`tests/harness/testenv.py` `local_dir` resolves that folder, so every worktree shares one folder and the locks
serialise tests across worktrees.

Nothing writes to your home folder. A session of offline tests moves HOME to a temporary folder, and
`tests/unit/test_home_guard.py` fails when anything under the real `~/.gpubox` changed.
`tests/unit/test_no_home_test_paths.py` fails when a file under `tests/` builds a `~/.gpubox*` path in the real home.
The tests read your `~/.aws` profiles and never write them.

## Where the detail lives

`make t2-related` runs only the paid AWS tests that your change can affect. It needs the commit the change starts
from, and `make help` prints the form. Every instrumented AWS run records which test ran each line. The selector
reads that record, maps each changed line to the tests that ran it, and adds the tests a rule list names for what
coverage cannot see, such as the shared stack template or a data file a test reads. A path the selector cannot
place selects every test, which is the safe answer. The selector prints each node id with its reason, and it stops
without a run when the record is absent. This repository does not carry the record, so one full `make coverage` run
must seed it before the selector can narrow anything.

Read the reasons. "every test" means the selector cannot see your change, not that your change is large.

The rest of the detail lives in the code and in the other documents. Read the file, never a copy of it.

| Piece | Where | What you find there |
|---|---|---|
| The AWS harness | `tests/integration/aws/t2.py` | the private HOME, the account pin, the CLI in a pty, the locks |
| Test configuration | `tests/harness/testenv.py`, `.env.example` | every account, profile, role and cluster name |
| A long run's progress | `tests/harness/testenv.py`, `outcomes_path` | the file a worker appends each failed phase to |
| Shared test data | `tests/harness/helpers.py` | a real plan document, and the state a deploy leaves on disk |
| The reaper | `tests/reaper/reap.py` | which resources are ours, the delete order, the verify sweep |
| The cluster harness | `tests/harness/kube_harness.py` | the guard on each k3d and kubectl call, the test namespace |
| The HyperPod cluster | `tests/harness/hyperpod_frame.py` | the private cluster each HyperPod run makes and deletes |
| The selection data | `tests/harness/t2_select.py`, `RULES` and `DATA` | what coverage misses, where the record is |
| Setup and the targets | `docs/development.md` | the dev kit, what each make target does, the lint caveats |
| Why a behaviour exists | `docs/product-decisions.md` | the reason behind the behaviour you are about to change |
| The rules you must obey | `docs/working-rules.md` | testing, AWS safety and Kubernetes safety |

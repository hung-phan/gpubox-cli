# Working rules

How we work on gpubox. The safety rules for AWS and Kubernetes are mandatory.

## Repo and docs
- Code and docs live in this git repo, `gpubox/`.
- Commit after each meaningful step. Commit locally only: no remotes or pushes without asking.
- Never add a branch, a tag or a remote without asking. Keep the maintainer's name and email on every commit.
- **Nothing internal or personal in the repo.** No employer or project name of the maintainer's, no internal system or host, no tool only this machine has, and no user name. Name what a thing is, never whose it is: "the maintainer's production setup". Every command a doc prints is one a reader can run. Scratch goes in `.scratch/`.
- Only the main session commits. Subagents and workflow agents never create folders, git repos or commits, and they edit only the files they're assigned.
- Specs go in `docs/specs/`, plans in `docs/plans/`, research notes in `docs/research/`, spike evidence in `docs/spikes/`, and the running log in `docs/progress.md`. Clone an open-source project you want to read outside the repo, read-only.
- **No credentials or account info in the repo.** Account IDs, profile, role, cluster and namespace names live in the git-ignored `.env` (template: `.env.example`). The tests and the reaper load that file with python-dotenv. Docs, plans and spike evidence use placeholders (`<test-account>`, `<account-id>`, `gpubox-<account-id>-us-east-1`, `<admin test profile>`, `<home>`). The guard `tests/unit/test_no_account_info.py` runs in `make lint` and `make test`. It refuses a tracked `.env`. In a tracked file it also refuses a 12-digit number outside `tests/data/allowed_account_ids.txt`, any `.env` value, this machine's home path and this machine's user name (`docs/verification.md`).

## How to build
- **Don't reinvent the wheel.** If an existing tool does the job, use it as a dependency, a pattern or a skill, and build only the missing glue. Every spec includes a build-vs-reuse table.
- **Study open source first.** Clone the relevant projects shallowly, read them, never execute them, and fold what you learn into the spec.
- **Use multi-agent workflows** whenever they fit: research, studies, reviews, parallel implementation.
- Keep building. Stop only for decisions that are genuinely the maintainer's.

## Testing
- **No mocks. Run real tests.** Use real Hugging Face Hub calls, real local Ray Serve, and a real local k3d cluster with KubeRay. Use real SageMaker endpoints in the test account, and real gpubox-made private EKS clusters in the test account. Never a shared cluster. Pure logic may have plain unit tests. Never stub AWS, Kubernetes or the Hub.
- **Coverage above 95%.** Each file's line coverage, the total line coverage and the total function coverage must all be at least 95%. A function counts as covered when any of its lines runs. The coverage comes from real tests in both suites, unit and integration. `make coverage` combines unit, integration/local, integration/hub and integration/aws, and then runs the gate. It prints each suite's own numbers next to the combined ones (`docs/verification.md`, Coverage). New code ships at 95% or more. `# pragma: no cover` is only for lines that genuinely can't be reached, each with a reason, never to raise the number.
- **Never assert a measured value.** A test asserts the logic. It checks that the code made the right call, that the
  right resource exists, and that the decision table is correct. It can also check that a number is inside a bound
  the product itself sets (a constant in `src/`, a timeout, a limit). A test never asserts that a latency, a
  throughput or a size equals what a spike once measured. Such an assertion fails when the measurement moves, and it
  says nothing about whether the code is right. Measure freely and record it: `t2.measured(...)` prints the number
  for the docs, and a spike record keeps it. `tests/integration/aws/test_t2_p6_session_policy.py` shows both halves.
  It compares the tracked record's decisions and excludes its measured fields (`MEASURED`). Each measured field has
  its own bound assertion.
- **Read the first-day path by hand** after any change to messages, selection or the CLI's shape (`docs/verification.md`,
  Read the first-day path by hand). It costs nothing, and it finds what no test asserts. The suite pins bytes and
  behaviour. It never pins whether a printed sentence is true.
- **Real-AWS end-to-end runs at the end, not per change.** Each change's gate is `make lint`, `make test` (unit and integration/local) and its code review, with as many unit and local tests as the change needs. Merge a branch once its work is done and reviewed. Run the real-AWS suite (`make test-aws`) once at the end of a plan or milestone. Run it also before a branch that changed AWS paths reaches main. Run it whenever a decision needs real-AWS evidence (spikes). The coverage gate counts that suite, so we check the gate at that run. For a branch, `make t2-related BASE=<its base>` runs only the T2s it can affect (`docs/verification.md`, Where the detail lives).
- **Nothing public or reachable.** Never create public IPs, internet-facing load balancers, public tunnels or open ingress. Reach test resources only through SSM port forwarding, `kubectl port-forward` or private endpoints. Test locally first when you can.
  - The one exception is a gpubox-made EKS cluster's API endpoint. It uses EKS's default: public (IAM-authenticated) and private. gpubox still reaches it through its SSM tunnel. The nodes reach it privately.
  - Local servers started by tests or spikes (Ray Serve, uvicorn, http.server) bind a loopback address only (`127.0.0.1` or `::1`), never `0.0.0.0` or `::`. A devbox's internal network counts as reachable.
    - The one exception is a test of `gpubox ui --host`, which is an opt-in. It binds `0.0.0.0` or `::` only inside an isolated network namespace with no interface but loopback (`unshare -rnmu`). The driver refuses to run anywhere else.
- Local test bench: Docker, k3d, kubectl, helm, node/pnpm, uv, Python 3.12, aws CLI, your credential helper. There is no GPU. The existing k3d clusters in `.env` (`GPUBOX_TEST_PROTECTED_K3D`) aren't ours, so never touch them. Our local cluster is `gpubox-test`.

## AWS test account (SageMaker, CPU and GPU)
- **Every AWS test runs in the test account in `.env` (`GPUBOX_AWS_ACCOUNT`).** Profiles `GPUBOX_AWS_PROFILE` (admin, assuming the role `GPUBOX_AWS_ADMIN_ROLE`) and `GPUBOX_AWS_RO_PROFILE` (read-only) are your own, in the AWS config the SDK finds: `GPUBOX_AWS_CONFIG_FILE` in `.env` (for example `.integration/aws-config`, git-ignored), else `AWS_CONFIG_FILE`, else `~/.aws/config` (`docs/verification.md`, What verification needs configured). Tests pin this account.
- **Read the endpoint quota live before you plan a test.** `sm.gpu_quota_ok` is a read-only check. The limits are small and they differ by instance type, so one endpoint of a type can be all the account allows.
- Use it only to test gpubox. Tag everything you create with `gpubox:app=<name>`. After each test, stop and delete what you created. Then verify nothing is left.
- **The `gpubox` stack (bucket + both roles) and its `weights/` cache stay up between test sessions.** The `aws_stack` session fixture creates the stack if it's missing and updates it in place when the branch's template differs. It never deletes the stack or the cache. Every test still deletes its own endpoints, configs, models, ICs, alarms, scaling targets, logs and `spike/<run>/` objects. The last session out reaps any per-run `test-*` leftovers, and verifies nothing billable remains. Delete the stack and cache when the maintainer says testing is over: `python -m tests.reaper.reap --all-test --include-fixtures --apply --delete-stack`.
- It's an admin role. Never modify or delete resources you didn't create, and ask before any destructive action outside your own tagged test resources.
- Only the account in `GPUBOX_AWS_ACCOUNT` is ours. Any other account an old plan or spike record names is retired: never use it.

## EKS test cluster
- EKS tests run only on a gpubox-made private cluster in the test account (`GPUBOX_AWS_ACCOUNT`). They never run on a shared cluster. That is the cluster tiers (`make test-cluster`, `make test-cluster-hyperpod`, `tests/integration/hyperpod/test_hold.py`). Each of those runs deletes its cluster afterwards, and verifies the deletion.
- **A cluster per run is for tests whose subject is the cluster** — `gpubox cluster create`, the add-ons, a node group, EFA, HyperPod. **A test that only serves a model on a cluster reuses a standing one.** A create plus a delete is about 40 minutes an attempt, and for such a test the cluster is scaffolding, not the subject. A kept cluster bills about $0.40/h idle. Delete it deliberately, and never forget it.
- Test only in the namespace `gpubox-test` the harness creates on that cluster, then delete it with everything in it.

## Test-account rules
- **Credentials:** tests use per-account `credential_process` profiles (your credential helper, printing the admin role's credentials for `--account=<id>`): `GPUBOX_AWS_PROFILE` (and `GPUBOX_AWS_RO_PROFILE`) for the test account in `.env` (`GPUBOX_AWS_ACCOUNT`), the only test account. Any contributor can use profiles of their own, made any way (`docs/verification.md`, What verification needs configured). Tests pin the profile per target and never switch the `default` profile.
- **No budgets or email from tests.** AWS already alerts, so a budget would be redundant. Never create budgets, email, SNS or any other notification. Teardown, the reaper and verify sweeps are the guard.
- **Fixtures:** the `gpubox` stack and the S3 weights cache (tagged `gpubox:app=test-fixtures`) stay up between test sessions. Delete them once testing ends. Service-linked roles and AWS-managed log groups are accepted leftovers.
- **Test spend needs no per-run approval.** Run the real-cloud tiers as often as finishing the work needs, and log the spend in `docs/progress.md`. Every rule above still holds: the test account only, nothing public, teardown plus `reap --verify` after each run, and never touch resources we didn't create. Ask first only for unusual capacity, such as p5-class instances or anything meant to stay up for days.

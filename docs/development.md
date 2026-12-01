# Development

## Setup

```sh
make setup
```

It syncs every dependency group with uv, installs the npm packages of `frontend/` and `infra/`, points git at
`hooks/` so a commit runs `make lint`, and copies `.env.example` to `.env` with mode 600 when there is no `.env`
yet. After it, `make lint` and `make test` run.

The dev group has pytest, pytest-xdist, pytest-cov, ruff, pyrefly and python-dotenv. Integration/aws (T2) also needs
`--group spike`, which has python-dotenv too, for the reaper. `uv sync --group dev` installs the smallest set that
lints and runs the offline tests.

## Set up `.env`

`.env` holds the configuration of the real-AWS tests, and git ignores it. Unit, integration/local and
integration/hub need nothing from it, so a contributor who runs only the offline tests can leave the copied file as
it is. The real-AWS tiers and the reaper read it, and they skip with the name of the missing variable.

`.env.example` is the template, and every variable there carries its own comment. `make setup` copies it. Copy it by
hand with `cp .env.example .env && chmod 600 .env` when you want a second one.

Three values are required, and they all come from one AWS account you may test in. Run
`aws sts get-caller-identity --profile <your profile>` and read them out of the answer:

| Variable | What to set | Where the value comes from |
|---|---|---|
| `GPUBOX_AWS_PROFILE` | the name of your own AWS profile for that account, which is an admin there | you choose the name when you write the profile |
| `GPUBOX_AWS_ACCOUNT` | the account's 12-digit id, which every test pins and never leaves | the `Account` field |
| `GPUBOX_AWS_ADMIN_ROLE` | the name of the role the profile assumes | the role name inside the `Arn` field, between `assumed-role/` and the session name |

`GPUBOX_AWS_REGION` is already `us-east-1` in the template. Change it only for a session in the second region, and a
`GPUBOX_AWS_REGION` in the shell beats the file.

The profile is your own, and it is kept where you want: `~/.aws/config`, or any file `GPUBOX_AWS_CONFIG_FILE` names,
such as `.integration/aws-config`, which git ignores. The profile takes its credentials from a `credential_process`,
or it assumes a role from such a profile. A profile that signs in with SSO does not work, because the CLI tests run
under a temporary HOME where botocore finds no SSO token cache.

Check the three values and the profile, offline and read-only:

```sh
uv run --group dev python -c "
from dotenv import find_dotenv, load_dotenv
load_dotenv(find_dotenv(usecwd=True))
from tests.harness import testenv
print(testenv.missing(testenv.T2_NEEDS) or 'ready')"
```

It prints `ready`, or the one variable to set next.

The rest of `.env` is optional, and each test that needs one of them skips with the reason:

- `GPUBOX_TEST_HF_TOKEN` and `GPUBOX_TEST_HF_PRIVATE_REPO`: the gated and private Hub tests (`.env.example` says
  what the private repo holds).
- `GPUBOX_AWS_RO_PROFILE`: the read-only profile of the same account, for the tests and spikes that need one.
- `GPUBOX_TEST_PROTECTED_K3D`: every local k3d cluster the tests must never touch.
- `GPUBOX_AWS_MAX_INSTANCES`, `GPUBOX_AWS_LLM_INSTANCE`, `GPUBOX_AWS_LAYOUT_BUDGET_USD`: what the paid tiers may
  hold and spend.

`docs/verification.md` (What verification needs configured) says how the tests load the file and where their local
files live. Never commit `.env`, and never print it.

## Make targets

| Target | What it does |
|---|---|
| `make lint` | Read-only: `ruff format --check`, `ruff check`, `pyrefly check`, the account-info guard (`tests/unit/test_no_account_info.py`), then `npm run lint` in `frontend/` and `infra/`. Same as the pre-commit hook. |
| `make format` | `ruff format` plus safe `ruff check --fix`, then `npm run format` in `frontend/` and `infra/`. |
| `make fix-lint` | `ruff format` plus `ruff check --fix --unsafe-fixes`, and prettier + eslint --fix in `frontend/` and `infra/`. Read the diff before you commit it (below). |
| `make test` | The commit gate, offline: `make test-unit` and `make test-local` (two runs, two coverage reports), then `make test-tooling`. Prints a coverage line for unit, integration/local and both combined, then fails under the `fail_under` in `pyproject.toml` on the combined number. |
| `make test-unit` | `tests/unit`, in-process and offline, in parallel (`pytest -n auto`), coverage in `build/unit.coverage`. |
| `make test-local` | `tests/integration/local`, real local processes, offline, in parallel, coverage in `build/local.coverage`. |
| `make test-network` | `tests/integration/hub`, real Hugging Face Hub calls (`-m network`), serial. `make test-hub` is the same target. |
| `make test-aws` | `-m aws tests/integration/aws` against the real test account (`GPUBOX_T2=1`), in parallel (`GPUBOX_AWS_WORKERS`), then the verify sweep (`reap --verify`), passed or failed. **Costs money.** |
| `make test-integration` | `make test-local`, `make test-network` and `make test-aws` in turn. **Costs money.** |
| `make test-tooling` | The offline self-tests of the T2 harness, the reaper and the spike helpers (`tests/integration/aws`, `tests/spike`), without coverage, after `make test-infra`. Part of `make test`. |
| `make test-infra` | `infra/`'s tests: `tsc`, then jest (each template's invariants, and that the committed `src/gpubox/cfn/*.yaml` are what `infra/` synthesizes). Skipped without `infra/node_modules`. |
| `make synth` | `tsc` and the invariant tests, then `infra/` (AWS CDK) into `src/gpubox/cfn/bootstrap.yaml`. |
| `make test-stack` | The cluster stack alone: synthesized, deployed with CloudFormation, checked read-only, deleted, then the verify sweep (`docs/verification.md`, What each cloud tier proves). **Costs money.** |
| `make coverage` | All four suites, each into its own coverage file, then a summary line, then `make covgate`. **Costs money.** |
| `make covgate` | The 95% gate on the combined coverage data already in `build/.coverage`. |
| `make hooks` | Sets `core.hooksPath` to `hooks/`, so `git commit` runs `make lint`. |

**`make fix-lint` applies ruff's unsafe fixes, so read its diff.** PLR6201 rewrites tuple membership
(`x in ("a", "b")`) to a set literal, and a set literal raises `TypeError` when `x` is unhashable. An unhashable `x`
comes from `gpubox.toml` (arrays and tables are legal TOML) or from on-disk JSON. Keep a tuple there, with
`# noqa: PLR6201` and the reason on the same line.

## TypeScript (frontend/, infra/)

Each package carries its own Prettier and ESLint.

- `.prettierrc`: print width 120, two spaces, single quotes, trailing commas.
- `eslint.config.mjs`: typescript-eslint's `recommended` plus `eslint-config-prettier`, so ESLint never argues with
  Prettier. `no-explicit-any` and `no-unused-vars` are warnings. The frontend adds `eslint-plugin-react-hooks`'
  `recommended`.
- `npm run lint` is `prettier --check .` then `eslint --max-warnings 0 .`, so a warning fails it too.
  `npm run format` is `prettier --write .` then `eslint --fix .`.
- A disable names its rule and says why, on the line before.
- `make setup` installs both packages' `node_modules`. Without them, `make lint` and `make format` stop and say so.

The frontend's `tsc` is TypeScript 7, which has no JavaScript API yet, so typescript-eslint cannot use it. We use the
aliases the TypeScript 7 release notes advise: `typescript` is the npm alias of `@typescript/typescript6`, for
typescript-eslint, and `@typescript/native` is the alias of TypeScript 7, whose `tsc` the build runs. Drop both
aliases once typescript-eslint supports TypeScript 7.

## The CloudFormation stacks (infra/)

Every template gpubox deploys is generated from AWS CDK in TypeScript under `infra/`. gpubox deploys the YAML with
plain CloudFormation: no CDK CLI, and no `cdk bootstrap`.

**Two stacks.**

- `infra/lib/bootstrap.ts` makes `src/gpubox/cfn/bootstrap.yaml`, the account setup stack (a bucket and three roles)
  that `gpubox bootstrap print` hands an admin. It stays committed and environment-agnostic.
- `infra/lib/cluster.ts` is the stack `gpubox cluster create` deploys. gpubox synthesizes it at create time, in the
  user's own account and region (`src/gpubox/targets/cluster/synth.py`, through `infra/bin/synth-cluster.ts`).

**What the cluster synth needs.** Node.js 22.18 or later, with npm. The wheel ships `infra/bin`, `infra/lib` and the
lockfile (pyproject's force-include). The first create runs `npm ci --omit=dev --ignore-scripts` into
`~/.gpubox/cache/infra/<lock hash>`. A source checkout uses `infra/node_modules`. The synth runs in a temp directory,
so `cdk.out`, which names the account, never lands in the cwd or the repo. The plan picks the zones read-only and
passes them as CDK's `availability-zones:account=<account>:region=<region>` context, so `ec2.Vpc` takes its default
three AZs. With `--vpc`, the `gpubox:vpc` context imports the person's VPC and subnets instead.

**To change a stack**, edit its file under `infra/lib/`, run `make synth`, and commit. `make synth` needs Node 22.18
or later, installs `infra/node_modules` when it is missing, and runs jest before it writes `bootstrap.yaml`. Never
edit `bootstrap.yaml` by hand: `make test-infra` fails until it is `infra/`'s synth again.

**How to write a construct.**

- Use high-level constructs with their defaults, as the maintainer's production stacks do. Set only what gpubox's
  rules need, and write CDK calls inline. No one-line alias helpers.
- One construct per concern under `infra/lib/`: `network.ts`, `cluster-eks.ts`, `ssm-host.ts`, `cache.ts`,
  `observability.ts`, `hyperpod.ts`, `pod-identity.ts`, `bucket.ts`. `cluster.ts` composes them.
- Use L1 (`Cfn*`) only where aws-cdk-lib has no stable L2: the ElastiCache Serverless cache, the Prometheus
  workspace, the Pod Identity association.
- The template stays free of assets, custom resources, Lambdas and kubectl. No kubectl provider, manifests or Helm
  charts, and no `autoDeleteObjects` or `LogRetention`. Jest refuses them.
- CDK names the cluster stack's logical IDs. `overrideLogicalId` pins only the bootstrap stack's named resources, so
  tests find the rest by type. The Python side reads the stack's outputs and resource types, with `PrivateSubnets` a
  comma-joined list.

The unit tests run the real synth with placeholder accounts. Run the stack tier (`make test-stack`) or `make
test-aws`, whose shared stack is the bootstrap stack, when a change needs AWS's own word on it.

## Parallelism

- **Unit and integration/local** run under pytest-xdist on 80% of the CPUs (`PYTEST_XDIST_AUTO_NUM_WORKERS`
  overrides). Their tests must share no state across workers: use `tmp_path`, `monkeypatch` and ephemeral ports.
  Plain `uv run pytest` stays serial and coverage-free.
- **Integration/hub** runs serially, so parallel workers cannot rate-limit the real Hub.
- **Integration/aws** runs in parallel on `GPUBOX_AWS_WORKERS` workers (`0` for serial). Each test tags its own
  resources. A readers-writer lock (`t2.lock`) lets ordinary tests share the account, tests marked `aws_exclusive`
  run alone at the end, and `aws_gpu` tests run one at a time (`docs/verification.md`, The locks that serialize paid runs). The spikes stay serial.

## Install, as a person gets it

A person installs the published distribution, `gpubox-cli`, and gets the command `gpubox` (`README.md`, step 1). A
contributor installs the clone: `uv tool install <path-to-clone>`. Every test here runs from the source tree, where
`resources.files("gpubox")` finds `src/gpubox` whatever the packaging says. A data file dropped
from the wheel would break every install while the whole suite stayed green. Two checks guard it:

- `make test` builds the real wheel and reads its member list (`tests/integration/local/test_wheel.py`). Every file
  and directory a command reads must be in that list, and the tests, `frontend/` and any `node_modules` must not be.
  It is offline and takes about a second.
- `make install-check` (`scripts/install_check.sh`) does what a person does: it installs the clone with `uv tool
  install`, then runs `--version`, `doctor`, `init` and `plan` from the installed command. It installs into
  `build/install-check/` with a HOME of its own, so it never touches `~/.local/bin` or the person's `~/.gpubox`. It
  needs no AWS credentials and costs nothing, but it reads the Hub once for `init`. Run it before a release, and
  after any change to pyproject's packaging or to a file gpubox reads at runtime.

## Version

The first release is 0.1.0. The skill names no version. An install older than the skill refuses a command, option or
key the skill names, and the skill's first step then tells the agent to ask for an update.

## Hooks

`make hooks` points `core.hooksPath` at `hooks/`. `hooks/pre-commit` runs `make lint`: it only checks, and it never
rewrites a file during a commit. Run `make format` first.

The other four hooks are Git LFS's own, because one file in the repo is stored in LFS: the demo video under
`examples/ai-video-pipeline/demo/`. `pre-push` sends the LFS object, and `post-checkout`, `post-commit` and
`post-merge` replace a pointer file in your working tree with the video itself. You need `git-lfs` on your path and
`git lfs install` once in the clone.

## GitHub Actions

`.github/workflows/ci.yml` runs on every pull request and on a push to `main`. One job installs the dependencies
(`uv sync --all-groups` and both `npm ci`), then runs `make lint`, `make test-frontend` and `make test-unit`. Every
action is pinned by commit, and the job gets `contents: read` and no credentials in the checkout.

The paid tiers never run there. `make test-aws`, `test-cluster*`, `test-hyperpod*` and `test-stack` create real AWS
resources and cost money, so a person runs them. `make test-local` stays out too, because it drives a real browser
and a local Ray. The coverage gate reads the unit and local tiers together, so it stays a local gate as well.

## Releasing

A tag publishes. `.github/workflows/release.yml` runs on a tag that starts with `v`, and nothing else runs it, so
every published version is a tag in the history.

The job refuses a tag that disagrees with `__version__` in `src/gpubox/__init__.py`. Then it builds the wheel and
the sdist with `make build`, uploads them to PyPI, and creates the GitHub release with both files attached. PyPI
comes first, so a failed upload leaves no release pointing at a version nobody can install.

It does not run the gates again. `ci.yml` ran them on the pull request that put the commit on `main`, and a tag
adds no code. The version step is the one check a tag needs.

PyPI takes the upload through **trusted publishing**: the job signs it with its own OIDC token, and the repository
holds no PyPI token. The publisher on PyPI must name this repository, the workflow file `release.yml` and the
environment `pypi`. A mismatch in any of the three is refused at the upload step.

To cut a release:

1. Set the new version in `src/gpubox/__init__.py`, in its own pull request, and merge it.
2. `git tag v<version>` on the merge commit, then `git push origin v<version>`.
3. Watch the run. Nothing else is needed, and nothing local is published.

The distribution is `gpubox-cli` and the command is `gpubox`, because another project holds `gpubox` on PyPI.

## No account info

The rule is in `docs/working-rules.md`. The values live in the git-ignored `.env`, which `tests/conftest.py` and the
reaper load with python-dotenv, and `.env.example` is the committed template.

`tests/unit/test_no_account_info.py` enforces it, in `make test` and in `make lint`, so the pre-commit hook refuses
such a commit. It fails on four things:

1. a 12-digit number in a tracked text file that `tests/data/allowed_account_ids.txt` doesn't list (AWS-owned
   accounts and placeholders, each with its reason);
2. with a `.env` present, any of its `GPUBOX_AWS_*` or `GPUBOX_TEST_*` values in a tracked file (the two AWS file
   locations are exempt, because they are paths);
3. this machine's home path or user name;
4. a tracked `.env`.

Its messages name the file, line and variable, never the value. To fix a failure, write the placeholder. Add a number
to the allowlist only when it is AWS-owned or a placeholder, with the reason.

## No mocks

Tests use the real Hub, local Ray and k3d, and real AWS in the test account. Never add moto, pytest-mock,
`unittest.mock` or botocore Stubber (`docs/working-rules.md`).

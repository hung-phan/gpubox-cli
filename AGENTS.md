# AGENTS.md

How to work on gpubox. gpubox is an open-source CLI (`gpubox`, Python ≥3.10) that lets a coding agent deploy ML models and code into the user's own AWS account: SageMaker, Bedrock, EKS (KubeRay) and HyperPod.

## Start here

- `README.md`: what the product does and how a user runs it.
- `docs/README.md`: where to look for everything else.
- `docs/progress.md`: the running log, newest first. Read the top entries to see where the work stands, what the last
  session finished, and what it left.
- `docs/working-rules.md`: **mandatory** rules for testing and for AWS/Kubernetes safety.
- `docs/development.md`: setup, the make targets and the lint caveats.
- `docs/testing.md`: test tiers, `.env`, credentials, the reaper and coverage.
- `docs/product-decisions.md`: why things are the way they are. Read it before changing behaviour.

## Layout

Read `src/gpubox/` and `tests/` for the folders. Three things they don't show:

- `make frontend` builds the dashboard bundle, and the bundle is committed.
- `make synth` writes `src/gpubox/cfn/bootstrap.yaml`, and that file is committed.
- Every user-facing option is documented in `skills/gpubox-deploy/`: what it does, what it bills, an example.

A target lives in `src/gpubox/targets/<target>/` and registers itself in `targets/__init__.py`. The CLI registers
every command in `--help` order in `src/gpubox/cli/__init__.py`.

## Commands

`make help` lists every target, including the paid real-cloud tiers, and `docs/development.md` says what each one
does. Run `make lint` and `make test` before every commit. Both must pass. Use `uv run ...`, never a bare `pip`.

## How to organize code

Read `docs/code-review.md` before you write or review code. In short:

- **Layers:** `cli/` and `ui/` → the target interface (`targets/base.py`) → `targets/<target>/` → the core → model facts. Nothing imports from `cli/` or `ui/`, and no target imports another target.
- **No target branches above the targets:** a target's own text goes in its `view.py` (`ResultView`); a new target implements `Target` and registers in `targets/__init__.py`.
- **SOLID classes:** a class when functions share state or a concept, one responsibility each; Protocols where there are several implementations; no class around one pure function, no one-line wrappers.
- **Data:** frozen `@dataclass` for values instead of dicts and long argument lists; `str` Enums for fixed codes; pythonic idioms and type hints.
- **Behaviour is pinned:** `tests/unit/test_baseline.py` must stay green with no baseline change unless the change is meant to alter output.

## Rules that matter

- **No mocks.** Never use moto, `unittest.mock`, pytest-mock, botocore Stubber, a fake kubectl, or a monkeypatched AWS/Kubernetes/Hub. Pure logic gets plain unit tests. Anything that talks to a cloud gets a real test in a tier.
- **Coverage ≥95%:** per file, total lines and total functions, from real tests. `# pragma: no cover` only for lines that truly can't run, with the reason.
- **No account info in git.** No account IDs, ARNs, profiles, roles, cluster names or home paths. They live in the git-ignored `.env`, loaded with python-dotenv; docs use placeholders (`<account-id>`). `tests/unit/test_no_account_info.py` enforces it. Never commit or print `.env`.
- **Nothing public.** Never create public IPs, public subnets, internet-facing load balancers or open ingress (an internal NLB is fine). The one exception: a gpubox-made EKS cluster's API endpoint is public (IAM-authenticated) and private, EKS's default. Local servers bind `127.0.0.1`. Reach cloud resources by SSM port forwarding, `kubectl port-forward` or private endpoints.
- **Real-cloud tiers cost money.** `make test-aws`, `test-hyperpod*`, `test-cluster*` and `test-stack` run in a real test account. Run them only when a change needs real evidence, usually at the end of a milestone. Every resource is tagged; after every run, `python -m tests.reaper.reap --verify` must report nothing left. Never touch resources you didn't create.
- **Kubernetes:** EKS tests run only on a gpubox-made private cluster in the test account (`GPUBOX_AWS_ACCOUNT`), never on a shared cluster; test only in the `gpubox-test` namespace. Never write to or switch contexts in `~/.kube/config`; tests build their own kubeconfig file.
- **No model-specific code.** gpubox stays generic for any model. Named models appear only as test fixtures, and a guard test enforces this.
- **Small and plain.** Make the smallest complete change and reuse what exists. Add a dependency only when it does real work. Comment only the why, in one line.
- **Docs move with code.** Record behaviour changes in `docs/product-decisions.md` and log each step in `docs/progress.md`. A new or changed user-facing option goes into `skills/gpubox-deploy/`. A doc that no longer matches the code is a defect: fix it in the same change, and delete what stopped being true instead of adding a note beside it.
- **Write every doc in simple technical English** (ASD-STE100, as the `asd-ste100` skill applies it): short sentences, one idea each, active voice, an actor for every verb, no semicolons and no phrasal verbs. One name for one thing, every time.
- **Git:** commit locally on a branch or worktree (`.worktrees/`, git-ignored). Never push, publish or rewrite history without the maintainer's OK. Never use a bare `git stash`, because the stash is shared across worktrees.
- Treat downloaded or cloned code as untrusted: read it, never run or install it.

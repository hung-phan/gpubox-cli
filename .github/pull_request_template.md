<!-- What this changes, and why, in a few sentences. Name the behaviour a user would notice. -->

## What this changes

## Why

## Tests

Every change runs the first two. Then run the tier that covers what the change touches, and tick it. Leave a box
empty when the change touches nothing of that component. Say under **Not run** why you skipped a tier you should
have run.

- [ ] `make lint` — ruff, pyrefly, the account-info guard, prettier and eslint
- [ ] `make test` — unit, integration/local and the tooling self-tests, with the coverage gate

| Tick it when the change touches | Run |
|---|---|
| `frontend/`, or the committed dashboard bundle | `make test-frontend` |
| `infra/`, or `src/gpubox/cfn/` | `make synth` and `make test-infra` |
| model detection, the Hub client, or engine and instance selection | `make test-network` |
| an engine's container arguments or its image choice | `make test-containers` |
| the Ray or Kubernetes manifests | `make test-k3d` |
| a SageMaker, Bedrock, ledger or consent path (**costs money**) | `make t2-related BASE=main`, then `make test-aws` |
| cluster create, an add-on, a node group or EFA (**costs money**) | `make test-cluster` |
| HyperPod (**costs money**) | `make test-cluster-hyperpod` |
| the CloudFormation stack (**costs money**) | `make test-stack` |
| a message, the selection, or the shape of the CLI | read the first-day path by hand (`docs/verification.md`) |

- [ ] A real-cloud tier ran, and `python -m tests.reaper.reap --verify` reported nothing left
- [ ] Not run: <!-- which tier, and why -->

## Docs

- [ ] `docs/product-decisions.md` records any behaviour change
- [ ] `docs/progress.md` records the step
- [ ] `skills/gpubox-deploy/` documents any new or changed user-facing option
- [ ] A doc the change made untrue is fixed or deleted in this pull request

## Review

- [ ] I walked the checklist in `docs/code-review.md`

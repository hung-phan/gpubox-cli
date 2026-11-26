# How to organize code, and how to review it

This file holds every code rule, and `AGENTS.md` points here instead of repeating them. `docs/working-rules.md`
holds the rules for testing and for AWS and Kubernetes safety.

Follow SOLID principles, so the code is easy to understand. Use classes instead of ad-hoc functions. Make the code
pythonic, and use dataclasses. `docs/plans/2026-11-11-refactor.md` describes this shape in full. Keep new code in
this shape.

## Layers

A module imports only from its own layer or the layers below it.

1. **Surfaces:** `cli/` (one module per command group, registered in `cli/__init__.py` in `--help` order) and `ui/`.
   Nothing imports from `cli/` or `ui/`.
2. **Target interface:** `targets/base.py` (`Target`, `LogSource`, `ResultView`, `PlanContext`, `PlanOptions`,
   `TargetPlan`, `Command`, `ApprovalCheck`) and the registry in `targets/__init__.py` (`get`, `VIEWS`).
3. **Targets:** `targets/<target>/` (sagemaker, bedrock, eks, cluster). A target does not import another target. Code
   that two targets share goes down one layer (for example `targets/deployed.py`, `targets/prepare.py`,
   `targets/training_view.py`).
4. **Core:** `plan.py`, `consent.py`, `card/`, `ledger.py`, `state.py`, `events.py`, `phases.py`, `views.py`,
   `invoke/` (shared request types), `instances.py`.
5. **Model facts:** `config.py`, `contracts/`, `detect/`, `engines/`, `ids.py`, `errors.py`.

## Where new code goes

- **Something only one target does:** in that target's folder. Its printed result text goes in its
  `targets/<target>/view.py` (`ResultView`), not in `cli/`.
- **A new target:** a new folder that implements `Target`, a `ResultView` and, if it has logs, a `LogSource`.
  Register it in `targets/__init__.py`. No `if target == ...` in `cli/`, `ui/` or the core.
- **A new EKS app kind:** a new `Workload` in `targets/eks/` (see `workload.py`, `rayservice.py`, `sglang.py`), not a
  new branch in the deploy flow.
- **A new engine:** its limits and defaults as methods on the engine (`engines/`), its selection rules in
  `contracts/select/`.
- **A new command:** in the `cli/` module of its group, as a thin function that parses flags and calls a target or
  the core.

## Classes, dataclasses and enums

- **Use a class** when functions share state or a concept. The same 3 or more arguments passed to several functions
  become fields, and the functions become methods. One responsibility per class.
- **Do not use a class** for one pure function. Do not add one-line wrappers or aliases.
- **Use a Protocol** where several implementations exist (targets, views, log sources, workloads). Callers depend on
  the Protocol, not on a concrete module.
- **Use `@dataclass(frozen=True)`** for values and records (`DeployedRecord`, `LedgerView`, `InvokeRequest`,
  `PendingRecord`, `PlanOptions`, `ResourceNames`), not loose dicts or long argument lists. Keep the on-disk JSON shape
  unchanged when a dict becomes a dataclass.
- **Use a `str` Enum** for a fixed set of codes (`TargetName`, `Command`, `RecordStatus`). It must print as its bare
  value, so text and plan hashes do not change.
- **Pythonic:** `pathlib`, context managers, comprehensions, type hints on every public function.

## How small, and what a comment says

- **Make the smallest change that fully solves the task**, and reuse what the repo already has. Finish every place
  the change reaches: the callers, the tests, the fixtures and the docs.
- **Write no code nobody asked for.** No wrapper, no alias, no option and no flag for a case the task does not have.
  Add a dependency only when it does real work.
- **A comment says the why** that the code cannot show, in one line. Write it so it stays true while the code around
  it changes.
- **Keep bookkeeping out of comments.** No dates, no review rounds, no trial or run numbers, no "the maintainer asked
  for this". A measurement that justifies a value may stay, with the hardware it was measured on. Everything else
  belongs in `docs/product-decisions.md` (why a behaviour is what it is) or `docs/progress.md` (what a session did).
- **A shortcut with a known limit** gets one comment in this form: `shortcut: <the limit>, <when to upgrade>`.

## Tests move with the code

- A moved function takes its tests with it, and each file keeps 95% line and function coverage over all tiers.
- `tests/unit/test_baseline.py` pins the CLI help, plan hashes, plan cards and result text. A refactor must keep it
  green with no baseline change. A behaviour change updates the baseline on purpose, in its own commit, with the
  reason.
- No mocks. No tests that read source as text.

## Review checklist

1. **Behaviour:** the same CLI text, plan hashes, rendered requests and manifests, error codes and on-disk JSON. The
   exception is a change meant to alter them, where `docs/product-decisions.md` says so.
2. **Layers:** no import from `cli/` or `ui/`. No target imports another target. No new `if target ==` above the
   targets.
3. **Shape:** classes earn their place. Values are frozen dataclasses. Fixed codes are enums. No wrappers or aliases.
   No dead code. Nothing the task did not ask for.
4. **Comments:** each one says a why the code cannot show, and carries no date, no review round and no session
   history.
5. **Tests:** moved with the code. Coverage holds. The baseline is green. `make lint` and `make test` pass.
6. **Rules:** no model-specific code, no account info, nothing public (see `docs/working-rules.md`).
7. **Docs:** a user-facing option is in `skills/gpubox-deploy/`. A behaviour change is in `product-decisions.md`.
   The step is in `progress.md`.

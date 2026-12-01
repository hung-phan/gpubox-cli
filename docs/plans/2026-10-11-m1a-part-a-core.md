# M1a Part A: gpubox Core Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the target-independent gpubox core, which doesn't wait on M0. Part B adds the SageMaker target to it. The core covers:
- the package, config files, IDs and names
- the event contract and the write-ahead ledger
- plans and their hash, and the consent hand-off
- Hub detection
- the full CLI surface, with `init`, `plan`, `ls`, `events` and `ui` wired
- the loopback `gpubox ui` security shell with its consent endpoint

**Architecture:** small, single-purpose modules under `src/gpubox/`, which follow spec section 3. A JSON Schema in `events.py` checks every on-disk format and every `--json` document. A `Target` protocol and a registry hold the targets, and the registry is empty in Part A. So `plan` runs every target-independent check (Hub revision, gated repo, template, allowlist). Then it stops with `preflight`/`target-unavailable` until Part B registers SageMaker. Part A implements consent in full: pending plans, hash checks, expiry, supersede, the TTY prompt, the UI endpoint and the apply lock.

**Tech Stack:**
- Python 3.10+, built with hatchling and uv
- typer 0.27 (Click 8), rich 15
- jsonschema 4.26 (Draft 2020-12)
- huggingface_hub 2.2
- starlette 1.7 and uvicorn 0.54, tested with httpx 0.28
- tomli (Python 3.10 only) and tomli-w
- pytest 9

**Spec:**
- `docs/specs/2026-10-11-gpubox-design.md`:
  - sections 3 (modules), 4 (event contract, plan)
  - section 6 (UI)
  - section 7 (consent gate and hand-off)
  - sections 8 (errors), 9.1 (tests)
  - section 11 (layout and dependencies)
  - section 12 (M1a)
- `docs/specs/2026-10-11-gpubox-interfaces.md` is the contract. This plan copies the names, fields, exit codes and phase IDs below from it.

**Part B (written after M0) connects here:**
- `targets.register(SageMakerTarget())`, which implements `targets.base.Target` (`plan`, `apply`, `status`, `teardown`)
- the `deploy`, `invoke`, `status`, `logs`, `stop`, `start`, `down` and `bootstrap` commands, which replace their Part A stubs in `cli.py`
- the app renders in `templates/`, and `gpubox_runtime`
- the hero's playground view and the SigV4 proxy routes in `ui/server.py`
- `skills/gpubox-deploy/SKILL.md`

The UI consent endpoint already calls `Target.apply` under the apply lock once a target exists.

## Global Constraints

- **Python and dependencies:**
  - `requires-python = ">=3.10"`. Use `tomllib` on 3.11+, and `tomli` on 3.10.
  - Floors: `typer>=0.27`, `rich>=15`, `boto3>=1.43`, `huggingface_hub>=2.2`, `jinja2>=3.1`, `httpx>=0.28`, `starlette>=1.7`, `uvicorn>=0.54`, `jsonschema>=4.26`, `keyring>=25.7`, `tomli>=2.5` (Python < 3.11 only), `tomli-w>=1.2`.
  - M2 adds the OpenAI SDK with the providers.
- **Bootstrap contract (human change, 2026-10-11):** one CloudFormation stack `gpubox` with the bucket and two IAM roles.
  - `gpubox` (operator): the CLI assumes this role to deploy, update, observe, invoke and scale. A human, or an agent behind CLI consent, drives the CLI. Output `RoleArn`.
  - `gpubox-runtime`: the SageMaker execution role only. It pulls images, reads the bucket, and writes logs and metrics. Output `RuntimeRoleArn`. The operator may PassRole only this role.
  - Other outputs: `BucketName`, `BootstrapVersion`.
  - `~/.gpubox/config.toml` `[aws]` has exactly `profile`, `region`, `stack` (default `"gpubox"`) and `mfa_serial` (optional, default `""`, for the operator role).
  - Agents use the operator role. There are no separate observe, invoke or stager identities, and no agent observe-only profile.
  - Consent stays CLI-side: the plan hash, `needs-approval` exit 3, and approval on a TTY or in `gpubox ui`.
  - Part A makes no AWS calls. It touches this contract only through `[aws]` and the `Target` docstrings.
  - Where the spec and interfaces doc still say `iam_stack`/`bucket_stack` or more roles, this plan follows the human's change. The coordinator is updating those docs.
- **Exit codes** (interfaces section 2):

  | Code | Meaning |
  |---|---|
  | 0 | ok |
  | 1 | internal (a traceback ID, never secrets) |
  | 2 | usage |
  | 3 | `needs-approval` |
  | 10 | `preflight` |
  | 11 | `capacity` |
  | 12 | `container` |
  | 13 | `health` |
  | 14 | `model-load` |
  | 15 | `invoke` |
  | 16 | `teardown` |
  | 17 | `ship` |

- **Events** (interfaces section 4):
  - The envelope is `{v, ts, deployment, phase, status, detail, error?}`, with `v` = 1.
  - `ts` is RFC 3339 UTC with milliseconds.
  - `status` is one of `started|succeeded|failed|needs-approval`. `error` appears only on `failed`, as `{class, code, cause, fix, logs_tail}`.
  - The `state` phase carries `detail.state` (`scaled-to-zero|waking|serving|updating`) and status `succeeded` only.
  - `result` is the last stdout line with `--json`. gpubox never writes it to the file.
- **Writers:** an exclusive `flock`, whole lines, never rewriting earlier lines. The ledger fsyncs every line.
- **IDs and names** (interfaces 5.7):
  - The ID is `<slug ≤24>-<6 hex>`, at most 31 characters.
  - SageMaker endpoint and IC: `gpubox-<id>`. Model and endpoint config: `gpubox-<id>-<hash8>`.
  - Tags: `gpubox:app`, `gpubox:deployment`, `gpubox:version`.
  - Labels: `app.kubernetes.io/managed-by: gpubox`, `gpubox/app`, `gpubox/deployment`.
- **State:**
  - `~/.gpubox/` and every directory under it are mode 0700, and state files are 0600.
  - A pending plan lives 30 minutes (hard-coded).
  - `gpubox.toml` and `config.toml` reject unknown keys, so neither can hold consent, credential or key fields.
- **Consent:** no flag, env var or config file skips it. `--yes` doesn't exist.
  - Library tests approve through the `approve_plan` pytest fixture, which calls `gpubox.consent` in-process.
  - CLI tests answer a real TTY prompt through a pty.
- **UI:**
  - It binds `127.0.0.1` only, with a per-launch token cookie (HttpOnly, SameSite=Strict).
  - Every request gets Host (with the port), Origin and Sec-Fetch-Site checks.
  - POST requests also need double-submit CSRF.
  - Every HTML response carries a CSP nonce, and the page loads no remote assets.
  - The browser sees deployment IDs, account and region (or context, cluster ARN and namespace), resource kinds and actions. It never sees resource names or request bodies.
- **Tests, no mocks** (working-rules, 2026-10-11):
  - Never use moto, botocore Stubber, `unittest.mock` or fake Hub, AWS or Kubernetes responses.
  - Part A makes no AWS calls at all.
  - Hub tests call the real Hub with fixture models pinned to commit shas. They carry the `network` mark (T1).
  - Concurrency and crash tests use real processes. UI tests use real uvicorn and httpx.
- **Commits:** only the main session commits, one commit per task, locally only (working-rules).

## Review Focus

1. **Two processes (CLI and UI server) append to one `events.ndjson` at once.** Expected: no interleaved or torn lines, and every writer's sequence complete. `test_concurrent_appenders_never_interleave` in Task 6 pins this.
2. **SIGKILL stops a process mid-append and leaves a torn ledger tail.** Expected: replay ignores the fragment, and the next append heals the file. `test_sigkill_mid_append_then_heal` in Task 7 pins this.
3. **Another local web page, or a DNS-rebinding host, posts to the consent endpoint.** Expected: the Host, Origin and CSRF checks refuse it before any consent code runs. `test_rebinding_host_refused` and `test_cross_origin_post_refused` in Task 13 pin this.
4. **An agent re-runs a gated command while a plan is pending, after it changed, or after expiry.** Expected:
   - the same hash re-emits the same pending plan
   - a changed hash supersedes the old plan, with an event
   - an expired plan isn't approvable

   `test_rerun_same_hash_reemits_and_changed_hash_supersedes` and `test_expired_plan_is_not_approvable` in Task 9 pin this.
5. **A hand-edited `gpubox.toml` gains `token = ...`, `approved = true`, or an instance type outside the allowlist.** Expected: a `preflight`/`bad-config` error. gpubox never ignores such a key in silence. `test_unknown_key_rejected` and `test_instance_outside_allowlist_rejected` in Task 4 pin this.

---

## File Structure

```
gpubox/
  pyproject.toml                         # hatchling; deps; console script; groups spike + dev
  src/gpubox/__init__.py                 # __version__
  src/gpubox/__main__.py                 # python -m gpubox
  src/gpubox/errors.py                   # error classes, exit codes, redaction
  src/gpubox/ids.py                      # IDs, names, hashes, tags, labels
  src/gpubox/config.py                   # gpubox.toml and ~/.gpubox/config.toml
  src/gpubox/state.py                    # ~/.gpubox layout, index, deployment resolution
  src/gpubox/ndjson.py                   # locked whole-line appends with tail healing
  src/gpubox/events.py                   # event + --json schemas, Emitter, readers
  src/gpubox/ledger.py                   # write-ahead ledger and replay
  src/gpubox/plan.py                     # plan documents and the plan hash
  src/gpubox/consent.py                  # consent gate, pending plans, apply lock
  src/gpubox/targets/__init__.py         # target registry
  src/gpubox/targets/base.py             # Target protocol, PlanContext, TargetPlan
  src/gpubox/targets/sagemaker/__init__.py
  src/gpubox/targets/sagemaker/allowlist.py
  src/gpubox/targets/sagemaker/instances.json
  src/gpubox/templates/__init__.py       # template IDs -> view, accelerator
  src/gpubox/templates/playground.py     # playground.json per template + schema
  src/gpubox/detect/__init__.py          # detect() -> Detection
  src/gpubox/detect/hub.py               # Hub metadata with retries
  src/gpubox/detect/rules.py             # metadata -> template
  src/gpubox/cli.py                      # Typer app
  src/gpubox/ui/__init__.py
  src/gpubox/ui/server.py                # loopback server, guard, consent routes
  src/gpubox/ui/static/consent.html      # placeholder consent page (no remote assets)
  tests/conftest.py                      # gpubox_home, approve_plan
  tests/helpers.py                       # sample_doc()
  tests/unit/__init__.py, tests/local/__init__.py
  tests/unit/test_*.py, tests/unit/events_child.py, tests/unit/ledger_child.py
  tests/local/test_*.py, tests/local/consent_child.py
  docs/verification.md                        # Part A tiers and consent-in-tests section
```

---

### Task 1: Package scaffold

**Files:**
- Modify: `pyproject.toml` (replace the whole file, but keep the M0 `spike` group)
- Create: `src/gpubox/__init__.py`, `src/gpubox/__main__.py`, `src/gpubox/cli.py` (minimal, and Task 11 replaces it), `tests/unit/__init__.py`, `tests/unit/test_package.py`

**Interfaces:**
- Produces:
  - `gpubox.__version__ == "0.1.0.dev0"`
  - the console script `gpubox = "gpubox.cli:main"`, and `python -m gpubox`
  - pytest markers `aws` and `network`

- [ ] **Step 1: Write the failing test `tests/unit/test_package.py`** (also create an empty `tests/unit/__init__.py`)

```python
import subprocess
import sys
from importlib.metadata import entry_points

import gpubox


def test_version_constant():
    assert gpubox.__version__ == "0.1.0.dev0"


def test_console_script_is_registered():
    eps = {ep.name: ep.value for ep in entry_points(group="console_scripts")}
    assert eps["gpubox"] == "gpubox.cli:main"


def test_module_entry_prints_version():
    out = subprocess.run([sys.executable, "-m", "gpubox", "--version"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "gpubox 0.1.0.dev0"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_package.py -v`
Expected: an ERROR during collection (`ModuleNotFoundError: No module named 'gpubox'`), or a uv error about the missing `dev` group.

- [ ] **Step 3: Replace `pyproject.toml`**

```toml
[build-system]
requires = ["hatchling>=1.32"]
build-backend = "hatchling.build"

[project]
name = "gpubox"
dynamic = ["version"]
description = "Agent-driven ML deploys into your own AWS account"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
  "typer>=0.27",
  "rich>=15",
  "boto3>=1.43",
  "huggingface_hub>=2.2",
  "jinja2>=3.1",
  "httpx>=0.28",
  "starlette>=1.7",
  "uvicorn>=0.54",
  "jsonschema>=4.26",
  "keyring>=25.7",
  "tomli>=2.5; python_version < '3.11'",
  "tomli-w>=1.2",
]

[project.scripts]
gpubox = "gpubox.cli:main"

[tool.hatch.version]
path = "src/gpubox/__init__.py"

[tool.hatch.build.targets.wheel]
packages = ["src/gpubox"]

[dependency-groups]
spike = [
  "boto3>=1.43",
  "huggingface_hub>=1.0",
  "pytest>=8",
  "cfn-lint>=1",
]
dev = [
  "pytest>=8",
]

[tool.pytest.ini_options]
markers = [
  "aws: runs against the real AWS test account (needs GPUBOX_SPIKE=1)",
  "network: calls the real Hugging Face Hub (T1)",
]
testpaths = ["tests"]
```

- [ ] **Step 4: Write the package files**

```python
# src/gpubox/__init__.py
"""gpubox: deploy Hugging Face models and your own code into your own cloud account, driven by a coding agent."""
__version__ = "0.1.0.dev0"
```

```python
# src/gpubox/__main__.py
from gpubox.cli import main

main()
```

```python
# src/gpubox/cli.py  (minimal; Task 11 replaces this file)
from typing import Annotated

import typer

from gpubox import __version__

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"gpubox {__version__}")
        raise typer.Exit()


@app.callback()
def root(version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False) -> None:
    """gpubox: private, scale-to-zero ML deploys in your own cloud account."""


def main() -> None:
    app()
```

- [ ] **Step 5: Sync and run the tests to see them pass**

Run: `uv sync --group dev --group spike && uv run --group dev pytest tests/unit/test_package.py -v`
Expected: 3 passed.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock src/gpubox/__init__.py src/gpubox/__main__.py src/gpubox/cli.py tests/unit/__init__.py tests/unit/test_package.py
git commit -m "M1a-A: package scaffold, console script and test markers"
```

---

### Task 2: Error classes, exit codes and redaction

**Files:**
- Create: `src/gpubox/errors.py`, `tests/unit/test_errors.py`

**Interfaces:**
- Produces:
  - `EXIT: dict[str, int]`
  - `EXIT_INTERNAL = 1`, `EXIT_USAGE = 2`, `EXIT_NEEDS_APPROVAL = 3`
  - `GpuboxError(cls: str, code: str, cause: str, fix: str = "", logs_tail: str = "")`, with `.cls .code .cause .fix .logs_tail`, `.exit_code -> int` and `.to_dict() -> {"class","code","cause","fix","logs_tail"}` (redacted)
  - `UsageError(Exception)` with `exit_code = 2`
  - `NeedsApproval(result: dict)` with `exit_code = 3` and `.result`
  - `internal_error(exc) -> tuple[str, dict]` (a 12-hex traceback ID and an error object of class `internal`)
  - `redact(text: str) -> str`

- [ ] **Step 1: Write the failing test `tests/unit/test_errors.py`**

```python
import pytest

from gpubox.errors import EXIT, GpuboxError, NeedsApproval, UsageError, internal_error, redact


def test_exit_codes_match_the_interfaces_doc():
    assert EXIT == {"preflight": 10, "capacity": 11, "container": 12, "health": 13,
                    "model-load": 14, "invoke": 15, "teardown": 16, "ship": 17}
    assert UsageError.exit_code == 2 and NeedsApproval.exit_code == 3


def test_error_object_shape():
    e = GpuboxError("invoke", "zero-copies", "the deployment is at 0 copies", "run `gpubox start` (needs consent)")
    assert e.exit_code == 15
    assert e.to_dict() == {"class": "invoke", "code": "zero-copies", "cause": "the deployment is at 0 copies",
                           "fix": "run `gpubox start` (needs consent)", "logs_tail": ""}


def test_unknown_class_is_a_bug():
    with pytest.raises(ValueError):
        GpuboxError("network", "x", "y")


def test_secrets_are_redacted():
    text = ("token hf_abcdefghijklmnopqrstuvwxyz0123456789 key AKIAABCDEFGHIJKLMNOP "
            "aws_secret_access_key=abcd1234efgh5678")
    out = redact(text)
    assert "hf_abc" not in out and "AKIAABCD" not in out and "abcd1234efgh5678" not in out
    assert "aws_secret_access_key=[redacted]" in out
    assert GpuboxError("ship", "hub", text).to_dict()["cause"] == out


def test_internal_error_carries_a_traceback_id_and_no_message():
    tb_id, err = internal_error(RuntimeError("secret hf_abcdefghijklmnopqrstuvwxyz0123456789"))
    assert len(tb_id) == 12 and err["class"] == "internal" and err["code"] == "internal-error"
    assert err["cause"] == "RuntimeError" and tb_id in err["fix"]
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_errors.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.errors'`.

- [ ] **Step 3: Write `src/gpubox/errors.py`**

```python
"""Error classes and exit codes (interfaces doc section 2). Provider key patterns are added with the providers (M2)."""
from __future__ import annotations

import re
import secrets

EXIT = {"preflight": 10, "capacity": 11, "container": 12, "health": 13,
        "model-load": 14, "invoke": 15, "teardown": 16, "ship": 17}
EXIT_INTERNAL, EXIT_USAGE, EXIT_NEEDS_APPROVAL = 1, 2, 3

_TOKENS = [re.compile(r"hf_[A-Za-z0-9]{30,}"), re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")]
_ASSIGNED = re.compile(r"(?i)((?:aws_secret_access_key|secret|token|password|api[_-]?key)[\"']?\s*[:=]\s*[\"']?)[^\s\"',]{8,}")


def redact(text: str) -> str:
    for pattern in _TOKENS:
        text = pattern.sub("[redacted]", text)
    return _ASSIGNED.sub(r"\1[redacted]", text)


class GpuboxError(Exception):
    """One failure, reported as one structured event and one exit code."""

    def __init__(self, cls: str, code: str, cause: str, fix: str = "", logs_tail: str = ""):
        if cls not in EXIT:
            raise ValueError(f"unknown error class {cls!r}")
        super().__init__(f"{cls}/{code}: {cause}")
        self.cls, self.code, self.cause, self.fix, self.logs_tail = cls, code, cause, fix, logs_tail

    @property
    def exit_code(self) -> int:
        return EXIT[self.cls]

    def to_dict(self) -> dict:
        return {"class": self.cls, "code": self.code, "cause": redact(self.cause),
                "fix": redact(self.fix), "logs_tail": redact(self.logs_tail)}


class UsageError(Exception):
    """Bad arguments or an ambiguous deployment (exit 2)."""

    exit_code = EXIT_USAGE


class NeedsApproval(Exception):
    """A consent-gated command ran without a TTY and left a pending plan (exit 3)."""

    exit_code = EXIT_NEEDS_APPROVAL

    def __init__(self, result: dict):
        super().__init__("needs-approval")
        self.result = result


def internal_error(exc: BaseException) -> tuple[str, dict]:
    tb_id = secrets.token_hex(6)
    return tb_id, {"class": "internal", "code": "internal-error", "cause": type(exc).__name__,
                   "fix": f"report a bug with traceback ID {tb_id}", "logs_tail": ""}
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_errors.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/errors.py tests/unit/test_errors.py
git commit -m "M1a-A: error classes, exit codes and secret redaction"
```

---

### Task 3: IDs, names, hashes, tags and labels

**Files:**
- Create: `src/gpubox/ids.py`, `tests/unit/test_ids.py`

**Interfaces:**
- Produces:
  - **Constants:** `SLUG_MAX = 24`, `ID_RE`, `MODEL_ID_RE`
  - **IDs:** `slugify(name) -> str`, `new_id(app) -> str`, `is_id(value) -> bool`
  - **Hashing:** `canonical_json(obj) -> str`, `content_hash(obj) -> str` (64 hex), `hash8(request: dict) -> str`
  - **App names:** `app_name(model_id) -> str`, `app_dir_name(model_id) -> str`
  - **Resource names:** `endpoint_name(dep)`, `ic_name(dep)`, `model_name(dep, request)`, `endpoint_config_name(dep, request)`, `eks_names(dep) -> dict`
  - **Tags and labels:** `aws_tags(app, dep) -> list[dict]`, `k8s_labels(app, dep) -> dict`

- [ ] **Step 1: Write the failing test `tests/unit/test_ids.py`**

```python
from gpubox import ids


def test_slugify_follows_the_interfaces_rule():
    assert ids.slugify("GLiNER2 base v1!!") == "gliner2-base-v1"
    assert ids.slugify("a" * 30) == "a" * 24
    assert ids.slugify("x" * 23 + "-yz") == "x" * 23   # the cut leaves a trailing dash, which is stripped
    assert ids.slugify("!!!") == "app"


def test_new_id_format_and_length():
    dep = ids.new_id("gliner2-base-v1")
    assert ids.is_id(dep) and dep.startswith("gliner2-base-v1-") and len(dep) <= 31
    assert len(ids.new_id("z" * 40)) == 31
    assert not ids.is_id("Not-An-Id") and not ids.is_id("gliner2-3fa9c")


def test_names_stay_under_sagemaker_limits():
    dep = ids.new_id("z" * 40)
    req = {"ModelName": "m", "PrimaryContainer": {"Image": "i"}}
    assert ids.endpoint_name(dep) == ids.ic_name(dep) == f"gpubox-{dep}"
    assert ids.model_name(dep, req) == ids.endpoint_config_name(dep, req) == f"gpubox-{dep}-{ids.hash8(req)}"
    assert len(ids.model_name(dep, req)) == 47


def test_hash8_ignores_key_order():
    assert ids.hash8({"a": 1, "b": [1, 2]}) == ids.hash8({"b": [1, 2], "a": 1})
    assert ids.hash8({"a": 1}) != ids.hash8({"a": 2})
    assert len(ids.content_hash({"a": 1})) == 64


def test_tags_and_labels():
    assert ids.aws_tags("gliner2-base-v1", "gliner2-base-v1-3fa9c2") == [
        {"Key": "gpubox:app", "Value": "gliner2-base-v1"},
        {"Key": "gpubox:deployment", "Value": "gliner2-base-v1-3fa9c2"},
        {"Key": "gpubox:version", "Value": "0.1.0.dev0"},
    ]
    assert ids.k8s_labels("a", "a-3fa9c2") == {"app.kubernetes.io/managed-by": "gpubox",
                                                "gpubox/app": "a", "gpubox/deployment": "a-3fa9c2"}
    assert ids.eks_names("a-3fa9c2") == {"rayservice": "gpubox-a-3fa9c2", "gate_secret": "gpubox-a-3fa9c2-gate",
                                         "runtime_configmap": "gpubox-a-3fa9c2-runtime",
                                         "code_configmap": "gpubox-a-3fa9c2-code"}


def test_model_id_helpers():
    assert ids.MODEL_ID_RE.match("fastino/gliner2-base-v1") and not ids.MODEL_ID_RE.match("gliner2")
    assert ids.app_dir_name("fastino/gliner2-base-v1") == "fastino--gliner2-base-v1"
    assert ids.app_name("fastino/gliner2-base-v1") == "gliner2-base-v1"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_ids.py -v`
Expected: FAIL with `ImportError: cannot import name 'ids'`.

- [ ] **Step 3: Write `src/gpubox/ids.py`**

```python
"""Deployment IDs, resource names, content hashes, tags and labels (interfaces doc section 5.7)."""
from __future__ import annotations

import hashlib
import json
import re
import secrets

from gpubox import __version__

SLUG_MAX = 24
ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,22}[a-z0-9])?-[0-9a-f]{6}$")
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:SLUG_MAX].strip("-")
    return slug or "app"


def new_id(app: str) -> str:
    return f"{slugify(app)}-{secrets.token_hex(3)}"


def is_id(value: str) -> bool:
    return bool(ID_RE.match(value))


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def hash8(request: dict) -> str:
    return content_hash(request)[:8]


def app_name(model_id: str) -> str:
    return model_id.split("/", 1)[1]


def app_dir_name(model_id: str) -> str:
    org, name = model_id.split("/", 1)
    return f"{org}--{name}"


def endpoint_name(dep: str) -> str:
    return f"gpubox-{dep}"


def ic_name(dep: str) -> str:
    return f"gpubox-{dep}"


def model_name(dep: str, request: dict) -> str:
    return f"gpubox-{dep}-{hash8(request)}"


def endpoint_config_name(dep: str, request: dict) -> str:
    return f"gpubox-{dep}-{hash8(request)}"


def eks_names(dep: str) -> dict[str, str]:
    return {"rayservice": f"gpubox-{dep}", "gate_secret": f"gpubox-{dep}-gate",
            "runtime_configmap": f"gpubox-{dep}-runtime", "code_configmap": f"gpubox-{dep}-code"}


def aws_tags(app: str, dep: str) -> list[dict]:
    return [{"Key": "gpubox:app", "Value": app}, {"Key": "gpubox:deployment", "Value": dep},
            {"Key": "gpubox:version", "Value": __version__}]


def k8s_labels(app: str, dep: str) -> dict[str, str]:
    return {"app.kubernetes.io/managed-by": "gpubox", "gpubox/app": app, "gpubox/deployment": dep}
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_ids.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/ids.py tests/unit/test_ids.py
git commit -m "M1a-A: deployment IDs, names, content hashes, tags and labels"
```

---
### Task 4: Config files and the instance allowlist

**Files:**
- Create:
  - `src/gpubox/config.py`
  - `src/gpubox/targets/__init__.py` (docstring only, and Task 8 adds the registry)
  - `src/gpubox/targets/sagemaker/__init__.py` (empty)
  - `src/gpubox/targets/sagemaker/allowlist.py`, `src/gpubox/targets/sagemaker/instances.json`
  - `tests/unit/test_config.py`

**Interfaces:**
- Consumes: `ids.is_id`, `GpuboxError`
- Produces:
  - **Constants:** `config.APP_FILE = "gpubox.toml"`, and `config.TARGETS = ("sagemaker", "eks", "together", "fireworks", "groq", "bedrock")`
  - **Dataclasses:**
    - `AppConfig(deployment, app, model, revision, template, target, region=None, instance_type=None, idle="on", eks=None)`
    - `EksConfig(context, namespace, ship=None, node_selector={}, tolerations=[])`
    - `AwsConfig(profile=None, region=None, stack="gpubox", mfa_serial="")`
    - `UserConfig(aws=AwsConfig(), eks_context="")`
  - **Functions:**
    - `load_app(path) -> AppConfig`, `dump_app(cfg) -> str`, `write_app(path, cfg)`
    - `user_config_path() -> Path`, `load_user(path=None) -> UserConfig`
    - `resolve_region(cli, app, user) -> str | None`
    - every bad file raises `GpuboxError("preflight", "bad-config", ...)`
  - **Allowlist:**
    - `allowlist.Instance(type, arch, vcpu, memory_gib, gpu, usd_per_hour)`
    - `allowlist.load() -> dict[str, Instance]`
    - `allowlist.price(type) -> {"usd", "source", "as_of"}`

- [ ] **Step 1: Write the failing test `tests/unit/test_config.py`**

```python
import pytest

from gpubox.config import EksConfig, load_app, load_user, resolve_region, write_app
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist

DEP = "gliner2-base-v1-3fa9c2"
GOOD = f'''v = 1
deployment = "{DEP}"
app = "gliner2-base-v1"
model = "fastino/gliner2-base-v1"
revision = "main"
template = "gliner2"
target = "sagemaker"
region = "us-east-1"
instance_type = "ml.c7i.xlarge"
idle = "on"
'''


def _write(tmp_path, text):
    p = tmp_path / "gpubox.toml"
    p.write_text(text)
    return p


def test_round_trip(tmp_path):
    cfg = load_app(_write(tmp_path, GOOD))
    assert cfg.instance_type == "ml.c7i.xlarge" and cfg.eks is None
    write_app(tmp_path / "again.toml", cfg)
    assert load_app(tmp_path / "again.toml") == cfg


@pytest.mark.parametrize("extra", ['token = "hf_x"', 'aws_secret_access_key = "x"', "approved = true"])
def test_unknown_key_rejected(tmp_path, extra):
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, GOOD + extra + "\n"))
    assert e.value.code == "bad-config" and e.value.exit_code == 10


def test_instance_outside_allowlist_rejected(tmp_path):
    with pytest.raises(GpuboxError, match="allowlist"):
        load_app(_write(tmp_path, GOOD.replace("ml.c7i.xlarge", "ml.p5.48xlarge")))


def test_eks_needs_its_table(tmp_path):
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c7i.xlarge"\n', "")
    with pytest.raises(GpuboxError, match=r"\[eks\]"):
        load_app(_write(tmp_path, text))
    cfg = load_app(_write(tmp_path, text + '\n[eks]\ncontext = "c"\nnamespace = "ml-apps"\nship = "configmap"\n'))
    assert cfg.eks == EksConfig(context="c", namespace="ml-apps", ship="configmap")


def test_eks_table_only_with_target_eks(tmp_path):
    with pytest.raises(GpuboxError, match="only for target eks"):
        load_app(_write(tmp_path, GOOD + '\n[eks]\ncontext = "c"\nnamespace = "n"\n'))


def test_bad_deployment_id(tmp_path):
    with pytest.raises(GpuboxError, match="not a gpubox ID"):
        load_app(_write(tmp_path, GOOD.replace(DEP, "Not An Id")))


def test_missing_file_points_to_init(tmp_path):
    with pytest.raises(GpuboxError, match="gpubox init"):
        load_app(tmp_path / "gpubox.toml")


def test_user_config_defaults_and_keys(tmp_path):
    assert load_user(tmp_path / "missing.toml").aws.stack == "gpubox"
    p = tmp_path / "config.toml"
    p.write_text('[aws]\nprofile = "dev"\nregion = "us-west-2"\nmfa_serial = ""\n')
    u = load_user(p)
    assert (u.aws.profile, u.aws.region, u.aws.stack, u.aws.mfa_serial) == ("dev", "us-west-2", "gpubox", "")
    p.write_text('[aws]\niam_stack = "gpubox-iam"\n')   # the old two-stack keys are gone (human change 2026-10-11)
    with pytest.raises(GpuboxError, match="iam_stack"):
        load_user(p)


def test_region_precedence(tmp_path):
    cfg = load_app(_write(tmp_path, GOOD))
    p = tmp_path / "c.toml"
    p.write_text('[aws]\nregion = "eu-west-1"\n')
    u = load_user(p)
    assert resolve_region("ap-south-1", cfg, u) == "ap-south-1"
    assert resolve_region(None, cfg, u) == "us-east-1"
    assert resolve_region(None, None, u) == "eu-west-1"


def test_allowlist_matches_the_interfaces_doc():
    a = allowlist.load()
    assert sorted(a) == ["ml.c7i.xlarge", "ml.g6.xlarge"]
    assert a["ml.c7i.xlarge"].usd_per_hour == 0.214 and a["ml.c7i.xlarge"].gpu is None
    assert a["ml.g6.xlarge"].gpu == {"count": 1, "model": "L4", "memory_gb": 24}
    assert allowlist.price("ml.g6.xlarge") == {"usd": 1.1267, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.config'`.

- [ ] **Step 3: Write the allowlist** (interfaces 5.8, static rates dated 2026-10-11)

```json
{
  "v": 1,
  "region": "us-east-1",
  "as_of": "2026-10-11",
  "instances": [
    {"type": "ml.c7i.xlarge", "arch": "amd64", "vcpu": 4, "memory_gib": 8, "gpu": null,
     "usd_per_hour": 0.214, "used_by": ["CPU templates", "fault tests"]},
    {"type": "ml.g6.xlarge", "arch": "amd64", "vcpu": 4, "memory_gib": 16,
     "gpu": {"count": 1, "model": "L4", "memory_gb": 24},
     "usd_per_hour": 1.1267, "used_by": ["vLLM", "Ray CUDA", "TEI on GPU"]}
  ]
}
```

```python
# src/gpubox/targets/sagemaker/allowlist.py
"""The SageMaker instance allowlist that ships in the wheel (interfaces doc 5.8). Users can't add types in v1."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class Instance:
    type: str
    arch: str
    vcpu: int
    memory_gib: int
    gpu: dict | None
    usd_per_hour: float


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(resources.files("gpubox.targets.sagemaker").joinpath("instances.json").read_text())


def load() -> dict[str, Instance]:
    keys = ("type", "arch", "vcpu", "memory_gib", "gpu", "usd_per_hour")
    return {i["type"]: Instance(**{k: i[k] for k in keys}) for i in _data()["instances"]}


def price(instance_type: str) -> dict:
    d = _data()
    return {"usd": load()[instance_type].usd_per_hour, "source": f"static {d['region']} rate", "as_of": d["as_of"]}
```

```python
# src/gpubox/targets/__init__.py
"""Deploy targets. Task 8 adds the registry; M1a part B registers SageMaker."""
```

- [ ] **Step 4: Write `src/gpubox/config.py`**

```python
"""gpubox.toml (per app) and ~/.gpubox/config.toml (user defaults), interfaces doc 5.2 and 5.3.

Both reject unknown keys, so neither file can carry consent, credentials or keys.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import tomli_w

from gpubox import ids
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist

APP_FILE = "gpubox.toml"
TARGETS = ("sagemaker", "eks", "together", "fireworks", "groq", "bedrock")
APP_KEYS = {"v", "deployment", "app", "model", "revision", "template", "target", "region", "instance_type", "idle", "eks"}
EKS_KEYS = {"context", "namespace", "ship", "node_selector", "tolerations"}
AWS_KEYS = {"profile", "region", "stack", "mfa_serial"}   # one stack `gpubox`: operator + runtime roles (human, 2026-10-11)
USER_EKS_KEYS = {"context"}


@dataclass
class EksConfig:
    context: str
    namespace: str
    ship: str | None = None
    node_selector: dict[str, str] = field(default_factory=dict)
    tolerations: list[dict] = field(default_factory=list)


@dataclass
class AppConfig:
    deployment: str
    app: str
    model: str
    revision: str
    template: str
    target: str
    region: str | None = None
    instance_type: str | None = None
    idle: str = "on"
    eks: EksConfig | None = None


@dataclass
class AwsConfig:
    profile: str | None = None
    region: str | None = None
    stack: str = "gpubox"
    mfa_serial: str = ""


@dataclass
class UserConfig:
    aws: AwsConfig = field(default_factory=AwsConfig)
    eks_context: str = ""


def _bad(path: Path, msg: str) -> GpuboxError:
    return GpuboxError("preflight", "bad-config", f"{path}: {msg}", f"edit {path}")


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise _bad(path, f"not valid TOML ({e})") from e


def _str(path: Path, data: dict, key: str, *, required: bool = True, empty_ok: bool = False) -> str | None:
    value = data.get(key)
    if value is None:
        if required:
            raise _bad(path, f"missing `{key}`")
        return None
    if not isinstance(value, str) or (not value and not empty_ok):
        raise _bad(path, f"`{key}` must be a {'string' if empty_ok else 'non-empty string'}")
    return value


def _unknown(path: Path, data: dict, allowed: set[str], where: str) -> None:
    extra = sorted(set(data) - allowed)
    if extra:
        raise _bad(path, f"unknown keys {extra} in {where}")


def _eks(path: Path, raw, target: str) -> EksConfig | None:
    if target != "eks":
        if raw is not None:
            raise _bad(path, "[eks] is only for target eks")
        return None
    if not isinstance(raw, dict):
        raise _bad(path, "target eks needs an [eks] table with context and namespace")
    _unknown(path, raw, EKS_KEYS, "[eks]")
    ship = raw.get("ship")
    if ship not in (None, "s3", "configmap"):
        raise _bad(path, "`eks.ship` must be s3 or configmap")
    selector = raw.get("node_selector", {})
    if not isinstance(selector, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in selector.items()):
        raise _bad(path, "`eks.node_selector` must map strings to strings")
    tolerations = raw.get("tolerations", [])
    if not isinstance(tolerations, list) or not all(isinstance(t, dict) for t in tolerations):
        raise _bad(path, "`eks.tolerations` must be a list of tables")
    return EksConfig(context=_str(path, raw, "context"), namespace=_str(path, raw, "namespace"),
                     ship=ship, node_selector=selector, tolerations=tolerations)


def load_app(path: Path) -> AppConfig:
    if not path.exists():
        raise GpuboxError("preflight", "bad-config", f"{path} not found",
                          "run gpubox init <model-id>, or pass --dir or -d")
    data = _read(path)
    _unknown(path, data, APP_KEYS, APP_FILE)
    if data.get("v") != 1:
        raise _bad(path, "`v` must be 1")
    dep = _str(path, data, "deployment")
    if not ids.is_id(dep):
        raise _bad(path, f"`deployment` {dep!r} is not a gpubox ID")
    target = _str(path, data, "target")
    if target not in TARGETS:
        raise _bad(path, f"`target` must be one of {', '.join(TARGETS)}")
    idle = data.get("idle", "on")
    if idle not in ("on", "off"):
        raise _bad(path, "`idle` must be on or off")
    itype = _str(path, data, "instance_type", required=False)
    if itype is not None:
        if target != "sagemaker":
            raise _bad(path, "`instance_type` applies only to target sagemaker")
        if itype not in allowlist.load():
            raise _bad(path, f"instance type {itype!r} is not in the allowlist ({', '.join(allowlist.load())})")
    return AppConfig(
        deployment=dep, app=_str(path, data, "app"), model=_str(path, data, "model", empty_ok=True),
        revision=_str(path, data, "revision", empty_ok=True), template=_str(path, data, "template"), target=target,
        region=_str(path, data, "region", required=False), instance_type=itype, idle=idle,
        eks=_eks(path, data.get("eks"), target),
    )


def dump_app(cfg: AppConfig) -> str:
    d: dict = {"v": 1, "deployment": cfg.deployment, "app": cfg.app, "model": cfg.model,
               "revision": cfg.revision, "template": cfg.template, "target": cfg.target}
    if cfg.region:
        d["region"] = cfg.region
    if cfg.instance_type:
        d["instance_type"] = cfg.instance_type
    d["idle"] = cfg.idle
    if cfg.eks:
        eks: dict = {"context": cfg.eks.context, "namespace": cfg.eks.namespace}
        if cfg.eks.ship:
            eks["ship"] = cfg.eks.ship
        eks["node_selector"] = cfg.eks.node_selector
        eks["tolerations"] = cfg.eks.tolerations
        d["eks"] = eks
    return tomli_w.dumps(d)


def write_app(path: Path, cfg: AppConfig) -> None:
    path.write_text(dump_app(cfg))


def user_config_path() -> Path:
    return Path.home() / ".gpubox" / "config.toml"


def load_user(path: Path | None = None) -> UserConfig:
    path = path or user_config_path()
    if not path.exists():
        return UserConfig()
    data = _read(path)
    _unknown(path, data, {"aws", "eks"}, "config.toml (it never holds keys or tokens)")
    aws, eks = data.get("aws", {}), data.get("eks", {})
    if not isinstance(aws, dict) or not isinstance(eks, dict):
        raise _bad(path, "[aws] and [eks] must be tables")
    _unknown(path, aws, AWS_KEYS, "[aws]")
    _unknown(path, eks, USER_EKS_KEYS, "[eks]")
    return UserConfig(
        aws=AwsConfig(profile=_str(path, aws, "profile", required=False),
                      region=_str(path, aws, "region", required=False),
                      stack=_str(path, aws, "stack", required=False) or "gpubox",
                      mfa_serial=_str(path, aws, "mfa_serial", required=False, empty_ok=True) or ""),
        eks_context=_str(path, eks, "context", required=False, empty_ok=True) or "",
    )


def resolve_region(cli: str | None, app: AppConfig | None, user: UserConfig) -> str | None:
    return cli or (app.region if app else None) or user.aws.region
```

- [ ] **Step 5: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_config.py -v`
Expected: 12 passed.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/config.py src/gpubox/targets tests/unit/test_config.py
git commit -m "M1a-A: gpubox.toml and config.toml loaders, SageMaker instance allowlist"
```

---

### Task 5: State directory, deployments index and deployment resolution

**Files:**
- Create: `src/gpubox/state.py`, `tests/conftest.py`, `tests/unit/test_state.py`

**Interfaces:**
- Consumes: `config.APP_FILE`, `config.load_app`, `UsageError`
- Produces:
  - **Paths:**
    - `state.root() -> Path` (`~/.gpubox`), `ensure_root()`, `dep_dir(dep)`
    - `events_path(dep)`, `ledger_path(dep)`, `pending_dir(dep)`, `lock_path(dep)`
    - these functions create every directory 0700
  - **Writes:** `atomic_write_json(path, obj)` (mode 0600), and `dir_lock(path)`, a context manager taking a flock on a directory fd
  - **Index:** `load_index() -> {"v": 1, "deployments": {id: entry}}`, `update_index(fn)`, `put_deployment(dep, entry)`, `get_deployment(dep)`
  - **Resolution:** `Resolved(deployment: str, app_dir: Path | None)`, and `resolve_deployment(deployment, directory, *, gated: bool) -> Resolved`
  - **Fixture:** `gpubox_home` (in `tests/conftest.py`), which points `HOME` at a temporary directory

- [ ] **Step 1: Write `tests/conftest.py` and the failing test `tests/unit/test_state.py`**

```python
# tests/conftest.py
import pytest


@pytest.fixture
def gpubox_home(tmp_path, monkeypatch):
    """A private HOME, so ~/.gpubox is per test. Path.home() reads $HOME on POSIX."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    return home
```

```python
# tests/unit/test_state.py
import os
import stat
import subprocess
import sys

import pytest

from gpubox import state
from gpubox.config import AppConfig, write_app
from gpubox.errors import UsageError

DEP = "gliner2-base-v1-3fa9c2"


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def _seed(*deps):
    for d in deps:
        state.put_deployment(d, {"target": "sagemaker", "state": "initialized", "app_dir": ""})


def test_state_dirs_are_private(gpubox_home):
    d = state.dep_dir(DEP)
    assert _mode(gpubox_home / ".gpubox") == 0o700
    assert _mode(gpubox_home / ".gpubox" / "deployments") == 0o700
    assert _mode(d) == 0o700 and _mode(state.pending_dir(DEP)) == 0o700


def test_atomic_write_is_0600(gpubox_home):
    p = state.ensure_root() / "x.json"
    state.atomic_write_json(p, {"a": 1})
    assert _mode(p) == 0o600 and p.read_text().strip() == '{\n  "a": 1\n}'


def test_concurrent_index_updates_keep_every_entry(gpubox_home):
    code = ("import sys; from gpubox import state; "
            "state.put_deployment(sys.argv[1], {'target': 'sagemaker', 'state': 'initialized'})")
    procs = [subprocess.Popen([sys.executable, "-c", code, f"app{i}-00000{i}"],
                              env={**os.environ, "HOME": str(gpubox_home)}) for i in range(8)]
    assert all(p.wait(60) == 0 for p in procs)
    assert sorted(state.load_index()["deployments"]) == [f"app{i}-00000{i}" for i in range(8)]


def test_resolution_rules(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(UsageError, match="no deployments"):
        state.resolve_deployment(None, None, gated=False)
    _seed("a-111111")
    assert state.resolve_deployment(None, None, gated=False).deployment == "a-111111"
    with pytest.raises(UsageError, match="consent-gated"):
        state.resolve_deployment(None, None, gated=True)        # gated commands never guess
    _seed("b-222222")
    with pytest.raises(UsageError, match="a-111111, b-222222"):
        state.resolve_deployment(None, None, gated=False)
    assert state.resolve_deployment("b-222222", None, gated=True).deployment == "b-222222"
    with pytest.raises(UsageError, match="unknown deployment"):
        state.resolve_deployment("c-333333", None, gated=False)


def test_gpubox_toml_wins(gpubox_home, tmp_path):
    _seed("a-111111", "b-222222")
    write_app(tmp_path / "gpubox.toml", AppConfig(deployment="b-222222", app="b", model="", revision="",
                                                  template="custom", target="sagemaker"))
    r = state.resolve_deployment(None, tmp_path, gated=True)
    assert r.deployment == "b-222222" and r.app_dir == tmp_path
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_state.py -v`
Expected: FAIL with `ImportError: cannot import name 'state'`.

- [ ] **Step 3: Write `src/gpubox/state.py`**

```python
"""~/.gpubox/ (interfaces doc 5.4): private directories, the deployments index, deployment resolution."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from gpubox.config import APP_FILE, load_app
from gpubox.errors import UsageError


def root() -> Path:
    return Path.home() / ".gpubox"


def _private_dir(p: Path) -> Path:
    p.mkdir(mode=0o700, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def ensure_root() -> Path:
    return _private_dir(root())


def dep_dir(dep: str) -> Path:
    deployments = _private_dir(ensure_root() / "deployments")
    return _private_dir(deployments / dep)


def events_path(dep: str) -> Path:
    return dep_dir(dep) / "events.ndjson"


def ledger_path(dep: str) -> Path:
    return dep_dir(dep) / "ledger.ndjson"


def pending_dir(dep: str) -> Path:
    return _private_dir(dep_dir(dep) / "pending")


def lock_path(dep: str) -> Path:
    return dep_dir(dep) / "lock"


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def dir_lock(path: Path) -> Iterator[None]:
    """An exclusive flock on a directory fd. It serializes read-modify-write of the files in it."""
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def load_index() -> dict:
    p = root() / "index.json"
    if not p.exists():
        return {"v": 1, "deployments": {}}
    return json.loads(p.read_text())


def update_index(fn: Callable[[dict], None]) -> dict:
    r = ensure_root()
    with dir_lock(r):
        idx = load_index()
        fn(idx)
        atomic_write_json(r / "index.json", idx)
    return idx


def put_deployment(dep: str, entry: dict) -> None:
    def put(idx: dict) -> None:
        idx["deployments"][dep] = entry
    update_index(put)


def get_deployment(dep: str) -> dict | None:
    return load_index()["deployments"].get(dep)


@dataclass(frozen=True)
class Resolved:
    deployment: str
    app_dir: Path | None


def resolve_deployment(deployment: str | None, directory: Path | None, *, gated: bool) -> Resolved:
    """Interfaces doc section 1: -d, then gpubox.toml in --dir or the cwd, then (read-only only) the only deployment."""
    if deployment:
        entry = get_deployment(deployment)
        if entry is None:
            raise UsageError(f"unknown deployment {deployment}; see gpubox ls")
        return Resolved(deployment, Path(entry["app_dir"]) if entry.get("app_dir") else None)
    toml = (directory or Path.cwd()) / APP_FILE
    if toml.exists():
        return Resolved(load_app(toml).deployment, toml.parent)
    if gated:
        raise UsageError("consent-gated commands need -d <id> or a gpubox.toml in --dir or the current directory")
    known = sorted(load_index()["deployments"])
    if len(known) == 1:
        entry = get_deployment(known[0])
        return Resolved(known[0], Path(entry["app_dir"]) if entry.get("app_dir") else None)
    if not known:
        raise UsageError("no deployments yet; run gpubox init <model-id>")
    raise UsageError("several deployments; pass -d with one of: " + ", ".join(known))
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_state.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/state.py tests/conftest.py tests/unit/test_state.py
git commit -m "M1a-A: private state dir, locked deployments index, deployment resolution"
```

---
### Task 6: NDJSON files and the event contract

**Files:**
- Create: `src/gpubox/ndjson.py`, `src/gpubox/events.py`, `tests/unit/events_child.py`, `tests/unit/test_events.py`

**Interfaces:**
- Consumes: `ids.ID_RE`, `config.TARGETS`, `GpuboxError`, `UsageError`
- Produces:
  - **`ndjson`:**
    - `ndjson.read(path) -> list[dict]` ignores a torn last line and raises `ndjson.NdjsonCorrupt` on a bad middle line.
    - `ndjson.append(path, record_or_build, *, fsync=False) -> dict`, under an exclusive flock. It heals a torn tail first. With a callable, it calls `build(existing_records)` and appends the result.
  - **`events` constants:** `V`, `STATUSES`, `STATES`, `ERROR_CLASSES`, `FLOWS`, `PHASES`, `TERMINAL_PHASE`
  - **Schemas and checks:**
    - `EVENT_SCHEMA`, `DETAIL_SCHEMAS`, `DOC_SCHEMAS` (`plan`, `needs-approval`, `ls`, `init`, `error`)
    - `SchemaError(ValueError)`, `validate_event(e)`, `validate_doc(kind, doc)`
  - **Time:** `now_ts(now=None) -> str`, `parse_ts(ts) -> datetime`
  - **Emitter:**
    - `Emitter(deployment, *, path, json_out, echo=True, out=None, console=None)`
    - `.emit(phase, status, detail=None, error=None) -> dict`
    - `.result(detail, *, status="succeeded", error=None) -> dict`, which goes to stdout with `--json` only
  - **Readers:**
    - `render(e) -> str`
    - `read_events(path, since=None) -> list[dict]`
    - `follow(path, since=None, *, poll_s=0.5, until=None, timeout_s=None) -> Iterator[dict]`, where `follow` applies `until` only to events appended after it started
    - `until_terminal() -> Callable[[dict], bool]`
    - `parse_since(s, now=None) -> datetime`

- [ ] **Step 1: Write the writer process `tests/unit/events_child.py` and the failing test `tests/unit/test_events.py`**

```python
# tests/unit/events_child.py
"""Writer process for the concurrent-append test: python -m tests.unit.events_child <path> <writer> <count>."""
import sys
from pathlib import Path

from gpubox.events import Emitter

path, writer, count = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
em = Emitter("gliner2-base-v1-3fa9c2", path=path, json_out=False, echo=False)
for seq in range(count):
    em.emit("plan", "started", {"command": "deploy", "writer": writer, "seq": seq, "pad": "x" * 2000})
```

```python
# tests/unit/test_events.py
import io
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gpubox import ndjson
from gpubox.errors import GpuboxError
from gpubox.events import (Emitter, SchemaError, follow, parse_since, read_events, until_terminal,
                           validate_doc, validate_event)

DEP = "gliner2-base-v1-3fa9c2"
REPO = Path(__file__).resolve().parents[2]


def ev(**kw):
    base = {"v": 1, "ts": "2026-10-11T09:30:12.345Z", "deployment": DEP, "phase": "plan",
            "status": "started", "detail": {"command": "deploy"}}
    base.update(kw)
    return base


def test_valid_events_pass():
    validate_event(ev())
    validate_event(ev(phase="state", status="succeeded", detail={"state": "scaled-to-zero"}))
    validate_event(ev(phase="create-ic", status="failed", detail={},
                      error={"class": "capacity", "code": "ResourceLimitExceeded", "cause": "c", "fix": "f", "logs_tail": ""}))


@pytest.mark.parametrize("bad", [
    ev(status="failed"),                                                                   # failed needs an error
    ev(error={"class": "preflight", "code": "x", "cause": "", "fix": "", "logs_tail": ""}),  # error only on failed
    ev(ts="2026-10-11T09:30:12Z"),                                                         # milliseconds required
    ev(phase="warm-up"),                                                                   # unknown phase
    ev(phase="state", status="started", detail={"state": "serving"}),
    ev(phase="state", status="succeeded", detail={"state": "hot"}),
    ev(detail={}),                                                                         # plan detail needs command
    ev(v=2),
    ev(deployment="Not-An-Id"),
])
def test_invalid_events_fail(bad):
    with pytest.raises(SchemaError):
        validate_event(bad)


def test_emitter_writes_file_and_mirrors_json(tmp_path):
    out, path = io.StringIO(), tmp_path / "events.ndjson"
    em = Emitter(DEP, path=path, json_out=True, out=out)
    em.emit("plan", "started", {"command": "deploy"})
    em.emit("plan", "failed", {"command": "deploy"}, error=GpuboxError("preflight", "quota", "no quota", "file an increase"))
    em.result({"command": "deploy"}, status="failed", error=GpuboxError("preflight", "quota", "no quota"))
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [e["phase"] for e in lines] == ["plan", "plan", "result"]
    assert [e["phase"] for e in read_events(path)] == ["plan", "plan"]      # result never goes to the file
    assert lines[0]["ts"].endswith("Z") and len(lines[0]["ts"]) == 24


def test_concurrent_appenders_never_interleave(tmp_path):
    path = tmp_path / "events.ndjson"
    procs = [subprocess.Popen([sys.executable, "-m", "tests.unit.events_child", str(path), str(w), "200"], cwd=REPO)
             for w in range(6)]
    assert all(p.wait(120) == 0 for p in procs)
    evs = read_events(path)
    assert len(evs) == 1200
    for w in range(6):
        assert sorted(e["detail"]["seq"] for e in evs if e["detail"]["writer"] == w) == list(range(200))


def test_torn_tail_is_healed_by_the_next_append(tmp_path):
    path = tmp_path / "f.ndjson"
    ndjson.append(path, {"a": 1})
    with open(path, "ab") as fh:
        fh.write(b'{"a":')                     # what a writer killed mid-write leaves behind
    assert ndjson.read(path) == [{"a": 1}]
    ndjson.append(path, {"a": 2})
    assert ndjson.read(path) == [{"a": 1}, {"a": 2}]


def test_corrupt_middle_line_is_an_error(tmp_path):
    path = tmp_path / "f.ndjson"
    path.write_bytes(b'{"a":1}\nnot json\n{"a":2}\n')
    with pytest.raises(ndjson.NdjsonCorrupt, match=":2:"):
        ndjson.read(path)


def test_follow_stops_at_the_terminal_phase(tmp_path):
    path = tmp_path / "events.ndjson"
    em = Emitter(DEP, path=path, json_out=False, echo=False)
    em.emit("consent", "needs-approval", {"plan_hash": "a" * 64})       # history: never ends this follow

    def later():
        time.sleep(0.5)
        em.emit("plan", "started", {"command": "stop"})
        em.emit("consent", "succeeded", {"plan_hash": "b" * 64, "via": "ui"})
        em.emit("stop", "succeeded", {})

    threading.Thread(target=later).start()
    seen = [e["phase"] for e in follow(path, until=until_terminal(), poll_s=0.1, timeout_s=20)]
    assert seen == ["consent", "plan", "consent", "stop"]


def test_parse_since():
    now = datetime(2026, 10, 11, 10, 0, tzinfo=timezone.utc)
    assert parse_since("10m", now) == datetime(2026, 10, 11, 9, 50, tzinfo=timezone.utc)
    assert parse_since("2026-10-11T09:30:12.345Z") == datetime(2026, 10, 11, 9, 30, 12, 345000, tzinfo=timezone.utc)


def test_needs_approval_doc_never_carries_the_ui_token():
    doc = {"v": 1, "command": "deploy", "deployment": DEP, "plan_hash": "a" * 64,
           "expires_at": "2026-10-11T10:00:00.000Z", "approve_at": ["tty", "gpubox ui"]}
    validate_doc("needs-approval", doc)
    with pytest.raises(SchemaError):
        validate_doc("needs-approval", {**doc, "ui_url": "http://127.0.0.1:1/?token=x"})
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_events.py -v`
Expected: FAIL with `ImportError: cannot import name 'ndjson'`.

- [ ] **Step 3: Write `src/gpubox/ndjson.py`**

```python
"""Append-only NDJSON files shared by events and the ledger: one flock, whole lines, a healed torn tail."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Callable, Union


class NdjsonCorrupt(Exception):
    """A complete line in the middle of the file isn't valid JSON."""


def _read_fd(fd: int) -> bytes:
    size, chunks, off = os.fstat(fd).st_size, [], 0
    while off < size:
        chunk = os.pread(fd, min(1 << 20, size - off), off)
        if not chunk:
            break
        chunks.append(chunk)
        off += len(chunk)
    return b"".join(chunks)


def _heal_tail(fd: int) -> None:
    """Drop a torn final line left by a writer that died mid-write."""
    size = os.fstat(fd).st_size
    if size == 0 or os.pread(fd, 1, size - 1) == b"\n":
        return
    os.ftruncate(fd, _read_fd(fd).rfind(b"\n") + 1)


def parse(data: bytes, path: Path) -> list[dict]:
    lines = data.split(b"\n")
    lines.pop()  # b"" after the final newline, or a torn tail, which is ignored
    out = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise NdjsonCorrupt(f"{path}:{n}: {e}") from e
    return out


def read(path: Path) -> list[dict]:
    try:
        return parse(path.read_bytes(), path)
    except FileNotFoundError:
        return []


def append(path: Path, record: Union[dict, Callable[[list[dict]], dict]], *, fsync: bool = False) -> dict:
    """Append one whole line under an exclusive flock. With a callable, build the record from the current lines."""
    created = not path.exists()
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _heal_tail(fd)
        rec = record(parse(_read_fd(fd), path)) if callable(record) else record
        view = memoryview((json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n").encode())
        while view:
            view = view[os.write(fd, view):]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)
    if fsync and created:
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    return rec
```

- [ ] **Step 4: Write `src/gpubox/events.py`**

```python
"""Event contract v1 (interfaces doc section 4) and the --json document schemas (section 3).

The skills' events.md and cli.md references are generated from these schemas (M3).
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator, TextIO

from jsonschema import Draft202012Validator
from rich.console import Console

from gpubox import ndjson
from gpubox.config import TARGETS
from gpubox.errors import GpuboxError, UsageError
from gpubox.ids import ID_RE

V = 1
STATUSES = ["started", "succeeded", "failed", "needs-approval"]
STATES = ["scaled-to-zero", "waking", "serving", "updating"]
ERROR_CLASSES = ["preflight", "ship", "capacity", "container", "health", "model-load", "invoke", "teardown", "internal"]
FLOWS = {
    "sagemaker-deploy": ["plan", "consent", "stage-weights", "bundle", "create-model", "create-endpoint-config",
                         "create-endpoint", "create-ic", "container-start", "model-load", "ic-in-service", "smoke",
                         "scaling-armed", "ready"],
    "eks-deploy": ["preflight", "render", "diff", "consent", "stage-weights", "bundle", "apply-check", "apply",
                   "operator-reconcile", "pods-scheduled", "image-pull", "serve-deploy", "smoke", "ready"],
    "provider-deploy": ["validate-key", "validate-access", "smoke", "ready"],
    "sagemaker-redeploy-swap": ["plan", "consent", "bundle", "create-model", "scaling-suspended", "drain", "swap",
                                "wake", "smoke", "scaling-resumed", "ready"],
    "eks-code-redeploy": ["preflight", "render", "diff", "consent", "bundle", "apply-check", "apply", "serve-deploy",
                          "smoke", "ready"],
    "stop": ["plan", "consent", "stop"],
    "start": ["plan", "consent", "start", "smoke"],
    "idle": ["plan", "consent", "idle"],
    "down": ["plan", "consent", "down-stop-billing", "down-delete", "down-sweep", "receipt"],
    "key-rotate": ["plan", "consent", "key-rotate"],
}
PHASES = sorted({p for flow in FLOWS.values() for p in flow} | {"state", "result"})
TERMINAL_PHASE = {"deploy": "ready", "stop": "stop", "start": "smoke", "idle": "idle", "down": "receipt",
                  "key rotate": "key-rotate"}
TS_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"
HASH_PATTERN = r"^[0-9a-f]{64}$"
ID_PATTERN = ID_RE.pattern

ERROR_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["class", "code", "cause", "fix", "logs_tail"],
    "properties": {"class": {"enum": ERROR_CLASSES}, "code": {"type": "string", "minLength": 1},
                   "cause": {"type": "string"}, "fix": {"type": "string"}, "logs_tail": {"type": "string"}},
}
DETAIL_SCHEMAS = {
    "plan": {"type": "object", "required": ["command"],
             "properties": {"command": {"type": "string"}, "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
                            "resources": {"type": "integer", "minimum": 0}}},
    "consent": {"type": "object", "required": ["plan_hash"],
                "properties": {"plan_hash": {"type": "string", "pattern": HASH_PATTERN},
                               "via": {"enum": ["tty", "ui", "fixture"]}, "expires_at": {"type": "string"},
                               "approve_at": {"type": "array", "items": {"enum": ["tty", "gpubox ui"]}}}},
    "state": {"type": "object", "required": ["state"], "properties": {"state": {"enum": STATES}}},
    "result": {"type": "object"},
}
EVENT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["v", "ts", "deployment", "phase", "status", "detail"],
    "properties": {"v": {"const": V}, "ts": {"type": "string", "pattern": TS_PATTERN},
                   "deployment": {"type": "string", "pattern": ID_PATTERN}, "phase": {"enum": PHASES},
                   "status": {"enum": STATUSES}, "detail": {"type": "object"}, "error": ERROR_SCHEMA},
    "allOf": [
        {"if": {"properties": {"status": {"const": "failed"}}},
         "then": {"required": ["error"]}, "else": {"not": {"required": ["error"]}}},
        {"if": {"properties": {"phase": {"const": "state"}}}, "then": {"properties": {"status": {"const": "succeeded"}}}},
    ],
}
PRICE_SCHEMA = {"oneOf": [{"const": "unknown"},
                          {"type": "object", "required": ["usd", "source", "as_of"],
                           "properties": {"usd": {"type": "number"}, "source": {"type": "string"},
                                          "as_of": {"type": "string"}}}]}
IDLE_TAIL_SCHEMA = {"oneOf": [{"const": "unknown"},
                              {"type": "object", "required": ["to_zero_copies_s", "to_zero_instances_s"],
                               "properties": {"to_zero_copies_s": {"type": "number"},
                                              "to_zero_instances_s": {"type": "number"}}}]}
PLAN_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "command", "target"],
    "properties": {
        "v": {"const": V}, "deployment": {"type": "string", "pattern": ID_PATTERN}, "command": {"type": "string"},
        "plan_hash": {"type": "string", "pattern": HASH_PATTERN}, "target": {"enum": list(TARGETS)},
        "account": {"type": "string"}, "region": {"type": "string"}, "context": {"type": "string"},
        "cluster_arn": {"type": "string"}, "namespace": {"type": "string"}, "ship_mode": {"enum": ["s3", "configmap"]},
        "model": {"type": "string"}, "revision": {"type": "string"}, "template": {"type": "string"},
        "resources": {"type": "array", "items": {"type": "object", "required": ["kind", "name", "action"],
                                                 "properties": {"kind": {"type": "string"}, "name": {"type": "string"},
                                                                "action": {"enum": ["create", "update", "delete", "none"]}}}},
        "instance_type": {"type": ["string", "null"]}, "price_per_hour": PRICE_SCHEMA, "idle_tail": IDLE_TAIL_SCHEMA,
        "quota_checks": {"type": "array", "items": {"type": "object", "required": [
            "quota_code", "name", "needed", "available", "ok", "request_url"]}},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
        "error": ERROR_SCHEMA,
    },
    "if": {"not": {"required": ["error"]}},
    "then": {"required": ["plan_hash", "resources", "price_per_hour", "idle_tail", "quota_checks", "warnings"]},
}
NEEDS_APPROVAL_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["v", "command", "deployment", "plan_hash", "expires_at", "approve_at"],
    "properties": {"v": {"const": V}, "command": {"type": "string"},
                   "deployment": {"type": "string", "pattern": ID_PATTERN},
                   "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
                   "expires_at": {"type": "string", "pattern": TS_PATTERN},
                   "approve_at": {"const": ["tty", "gpubox ui"]}},
}
LS_DOC_SCHEMA = {
    "type": "object", "required": ["v", "deployments"],
    "properties": {"v": {"const": V}, "deployments": {"type": "array", "items": {
        "type": "object", "required": ["id", "target", "state"],
        "properties": {"id": {"type": "string", "pattern": ID_PATTERN}, "target": {"enum": list(TARGETS)},
                       "state": {"type": "string"}}}}},
}
INIT_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "app_dir", "model", "revision", "template", "target", "gated", "warnings"],
    "properties": {"v": {"const": V}, "deployment": {"type": "string", "pattern": ID_PATTERN},
                   "app_dir": {"type": "string"}, "model": {"type": "string"}, "revision": {"type": "string"},
                   "template": {"type": "string"}, "target": {"enum": list(TARGETS)}, "gated": {"type": "boolean"},
                   "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}}},
}
ERROR_DOC_SCHEMA = {
    "type": "object", "required": ["v", "command", "error"],
    "properties": {"v": {"const": V}, "command": {"type": "string"},
                   "deployment": {"type": "string", "pattern": ID_PATTERN}, "error": ERROR_SCHEMA},
}
DOC_SCHEMAS = {"plan": PLAN_DOC_SCHEMA, "needs-approval": NEEDS_APPROVAL_SCHEMA, "ls": LS_DOC_SCHEMA,
               "init": INIT_DOC_SCHEMA, "error": ERROR_DOC_SCHEMA}


def _validator(schema: dict) -> Draft202012Validator:
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


_EVENT = _validator(EVENT_SCHEMA)
_DETAILS = {phase: _validator(s) for phase, s in DETAIL_SCHEMAS.items()}
_DOCS = {kind: _validator(s) for kind, s in DOC_SCHEMAS.items()}


class SchemaError(ValueError):
    """An event or document doesn't match its schema (a gpubox bug, or a hand-edited file)."""


def _check(validator: Draft202012Validator, obj, what: str) -> None:
    errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        raise SchemaError(f"{what}: " + "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors))


def validate_event(e: dict) -> None:
    _check(_EVENT, e, "event")
    detail = _DETAILS.get(e["phase"])
    if detail is not None:
        _check(detail, e["detail"], f"{e['phase']} detail")


def validate_doc(kind: str, doc: dict) -> None:
    _check(_DOCS[kind], doc, f"{kind} document")


def now_ts(now: datetime | None = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def render(e: dict) -> str:
    line = f"{e['ts'][11:23]}  {e['phase']:<24} {e['status']}"
    if e["phase"] == "state":
        line += f"  {e['detail'].get('state')}"
    if "error" in e:
        err = e["error"]
        line += f"\n    {err['class']}/{err['code']}: {err['cause']}"
        if err["fix"]:
            line += f"\n    fix: {err['fix']}"
    return line


class Emitter:
    """Appends validated events to one deployment's events.ndjson and shows them (JSON lines or Rich)."""

    def __init__(self, deployment: str, *, path: Path | None, json_out: bool, echo: bool = True,
                 out: TextIO | None = None, console: Console | None = None):
        self.deployment, self.path, self.json_out, self.echo = deployment, path, json_out, echo
        self.out = out or sys.stdout
        self.console = console or Console(highlight=False)

    def _event(self, phase: str, status: str, detail: dict | None, error) -> dict:
        e = {"v": V, "ts": now_ts(), "deployment": self.deployment, "phase": phase, "status": status,
             "detail": detail or {}}
        if error is not None:
            e["error"] = error.to_dict() if isinstance(error, GpuboxError) else error
        validate_event(e)
        return e

    def _write_json(self, e: dict) -> None:
        self.out.write(json.dumps(e, separators=(",", ":"), ensure_ascii=False) + "\n")
        self.out.flush()

    def emit(self, phase: str, status: str, detail: dict | None = None, error=None) -> dict:
        e = self._event(phase, status, detail, error)
        if self.path is not None:
            ndjson.append(self.path, e)
        if self.echo:
            if self.json_out:
                self._write_json(e)
            else:
                self.console.print(render(e), markup=False)
        return e

    def result(self, detail: dict, *, status: str = "succeeded", error=None) -> dict:
        """The terminal `result` line: stdout only with --json, never written to the file."""
        e = self._event("result", status, detail, error)
        if self.json_out:
            self._write_json(e)
        return e


def read_events(path: Path, since: datetime | None = None) -> list[dict]:
    return [e for e in ndjson.read(path) if since is None or parse_ts(e["ts"]) >= since]


def follow(path: Path, since: datetime | None = None, *, poll_s: float = 0.5,
           until: Callable[[dict], bool] | None = None, timeout_s: float | None = None) -> Iterator[dict]:
    """Yield events as they're appended. `until` is checked only for lines written after follow started."""
    start = path.stat().st_size if path.exists() else 0
    offset, t0 = 0, time.monotonic()
    while True:
        chunk = b""
        if path.exists():
            with open(path, "rb") as fh:
                fh.seek(offset)
                chunk = fh.read()
        end = chunk.rfind(b"\n") + 1          # consume complete lines only; a torn tail is re-read later
        pos = offset
        for line in chunk[:end].split(b"\n")[:-1]:
            line_start, pos = pos, pos + len(line) + 1
            if not line.strip():
                continue
            e = json.loads(line)
            if since is None or parse_ts(e["ts"]) >= since:
                yield e
                if until is not None and line_start >= start and until(e):
                    return
        offset += end
        if timeout_s is not None and time.monotonic() - t0 > timeout_s:
            return
        time.sleep(poll_s)


def until_terminal() -> Callable[[dict], bool]:
    """True on a failure, a new needs-approval, or the last phase of the command the latest plan event names."""
    current: dict = {"command": None}

    def check(e: dict) -> bool:
        if e["phase"] == "plan" and e["status"] == "started":
            current["command"] = e["detail"].get("command")
        if e["status"] in ("failed", "needs-approval"):
            return True
        return e["status"] == "succeeded" and e["phase"] == TERMINAL_PHASE.get(current["command"])

    return check


_DURATION = re.compile(r"^(\d+)([smhd])$")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def parse_since(s: str, now: datetime | None = None) -> datetime:
    m = _DURATION.match(s)
    if m:
        return (now or datetime.now(timezone.utc)) - timedelta(**{_UNITS[m[2]]: int(m[1])})
    try:
        dt = parse_ts(s)
    except ValueError:
        dt = None
    if dt is None or dt.tzinfo is None:
        raise UsageError(f"--since takes a duration like 10m or an RFC 3339 time with a zone, not {s!r}")
    return dt
```

- [ ] **Step 5: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_events.py -v`
Expected: 17 passed.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/ndjson.py src/gpubox/events.py tests/unit/events_child.py tests/unit/test_events.py
git commit -m "M1a-A: locked NDJSON appends, event contract v1 and --json schemas"
```

---
### Task 7: The write-ahead ledger

**Files:**
- Create: `src/gpubox/ledger.py`, `tests/unit/ledger_child.py`, `tests/unit/test_ledger.py`

**Interfaces:**
- Consumes: `ndjson.append`, `ndjson.read`, `events.now_ts`
- Produces:
  - **Constants:** `ledger.KINDS = ("header", "plan", "intent", "created", "deleted", "blob", "setting")`
  - **Classes:**
    - `LedgerError(Exception)`
    - `Resource(resource_kind, name, status, ref)`, where `status` is `intent|created|deleted` and `ref` holds `arn`, `uid` or `k8s_name`
    - `LedgerState(header, plans, resources: dict[(kind, name), Resource], blobs, settings)` with `.live() -> list[Resource]`
    - `Ledger(path)` with `.records() -> list[dict]`, `.replay() -> LedgerState` and `.append(kind, **fields) -> dict` (always fsynced)
  - **Function:** `fold(records) -> LedgerState`
  - **Record fields:**

    | Kind | Fields |
    |---|---|
    | header | `deployment`, `target`, `plan_hash`, plus `account`, `region` (sagemaker) or `context`, `cluster_arn`, `namespace` (eks) |
    | plan | `plan_hash`, `command` |
    | intent, created, deleted | `resource_kind`, `name`. `created` adds `arn`, or `k8s_name`/`uid` |
    | blob | `bucket`, `prefix`, `content_hash` |
    | setting | `key`, `value` |

  - **Ordering rules:**
    - The header comes first and appears once.
    - `created` needs a prior `intent`.
    - `deleted` needs a live record.
    - The ledger refuses a new `intent` while the resource is `created`.
    - Providers have no ledger.

- [ ] **Step 1: Write the crash child `tests/unit/ledger_child.py` and the failing test `tests/unit/test_ledger.py`**

```python
# tests/unit/ledger_child.py
"""Appends intent/created pairs until killed: python -m tests.unit.ledger_child <path>."""
import sys
from pathlib import Path

from gpubox.ledger import Ledger

DEP = "gliner2-base-v1-3fa9c2"
led = Ledger(Path(sys.argv[1]))
led.append("header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="a" * 64)
i = 0
while True:
    name = f"gpubox-{DEP}-{i:08x}"
    led.append("intent", resource_kind="model", name=name)
    led.append("created", resource_kind="model", name=name, arn=f"arn:aws:sagemaker:us-east-1:123456789012:model/{name}")
    i += 1
```

```python
# tests/unit/test_ledger.py
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from gpubox.ledger import Ledger, LedgerError

DEP = "gliner2-base-v1-3fa9c2"
REPO = Path(__file__).resolve().parents[2]
HEADER = dict(deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="a" * 64)
ARN = f"arn:aws:sagemaker:us-east-1:123456789012:endpoint/gpubox-{DEP}"


def test_first_line_must_be_a_header(tmp_path):
    with pytest.raises(LedgerError, match="header"):
        Ledger(tmp_path / "l").append("intent", resource_kind="model", name="m")


def test_header_needs_its_target_fields(tmp_path):
    with pytest.raises(LedgerError, match="account"):
        Ledger(tmp_path / "l").append("header", deployment=DEP, target="sagemaker", plan_hash="a" * 64)
    with pytest.raises(LedgerError, match="no ledger"):
        Ledger(tmp_path / "l").append("header", deployment=DEP, target="groq", plan_hash="a" * 64)


def test_only_one_header(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    with pytest.raises(LedgerError, match="already has a header"):
        led.append("header", **HEADER)


def test_lifecycle_replay_and_ordering(tmp_path):
    led = Ledger(tmp_path / "l")
    led.append("header", **HEADER)
    led.append("plan", plan_hash="a" * 64, command="deploy")
    with pytest.raises(LedgerError, match="without an intent"):
        led.append("created", resource_kind="endpoint", name=f"gpubox-{DEP}", arn=ARN)
    led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("created", resource_kind="endpoint", name=f"gpubox-{DEP}", arn=ARN)
    led.append("intent", resource_kind="inference-component", name=f"gpubox-{DEP}")
    led.append("blob", bucket="gpubox-123456789012-us-east-1", prefix="weights/fastino--gliner2-base-v1/f963/",
               content_hash="b" * 64)
    led.append("setting", key="idle", value="on")
    st = led.replay()
    assert {(r.resource_kind, r.status) for r in st.live()} == {("endpoint", "created"), ("inference-component", "intent")}
    assert st.resources[("endpoint", f"gpubox-{DEP}")].ref == {"arn": ARN}
    assert st.settings == {"idle": "on"} and len(st.blobs) == 1 and st.plans[0]["command"] == "deploy"
    with pytest.raises(LedgerError, match="is live"):
        led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("deleted", resource_kind="endpoint", name=f"gpubox-{DEP}")
    with pytest.raises(LedgerError, match="without a live record"):
        led.append("deleted", resource_kind="endpoint", name=f"gpubox-{DEP}")
    led.append("intent", resource_kind="endpoint", name=f"gpubox-{DEP}")      # recreate after a delete is allowed
    assert led.replay().resources[("endpoint", f"gpubox-{DEP}")].status == "intent"


def test_torn_tail_is_ignored_and_healed(tmp_path):
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append("header", **HEADER)
    with open(led.path, "ab") as fh:
        fh.write(b'{"v":1,"kind":"inte')
    assert [r["kind"] for r in led.records()] == ["header"]
    led.append("intent", resource_kind="model", name=f"gpubox-{DEP}-0a1b2c3d")
    assert [r["kind"] for r in led.records()] == ["header", "intent"]
    assert led.path.read_bytes().count(b"\n") == 2


def test_sigkill_mid_append_then_heal(tmp_path):
    path = tmp_path / "ledger.ndjson"
    p = subprocess.Popen([sys.executable, "-m", "tests.unit.ledger_child", str(path)], cwd=REPO)
    deadline = time.time() + 60
    while (not path.exists() or path.read_bytes().count(b"\n") < 60) and time.time() < deadline:
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL)
    p.wait(10)
    led = Ledger(path)
    recs = led.records()
    assert recs[0]["kind"] == "header" and len(recs) >= 60
    assert all(r.status in ("intent", "created") for r in led.replay().resources.values())
    led.append("setting", key="idle", value="on")
    assert len(led.records()) == len(recs) + 1 and led.replay().settings == {"idle": "on"}
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_ledger.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.ledger'`.

- [ ] **Step 3: Write `src/gpubox/ledger.py`**

```python
"""Write-ahead ledger (interfaces doc 5.6). Each resource is recorded before its Create call, and every line is fsynced."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from gpubox import ndjson
from gpubox.events import now_ts

KINDS = ("header", "plan", "intent", "created", "deleted", "blob", "setting")
REQUIRED = {
    "header": ("deployment", "target", "plan_hash"),
    "plan": ("plan_hash", "command"),
    "intent": ("resource_kind", "name"),
    "created": ("resource_kind", "name"),
    "deleted": ("resource_kind", "name"),
    "blob": ("bucket", "prefix", "content_hash"),
    "setting": ("key", "value"),
}
HEADER_TARGET_FIELDS = {"sagemaker": ("account", "region"), "eks": ("context", "cluster_arn", "namespace")}
REF_KEYS = ("arn", "uid", "k8s_name")


class LedgerError(Exception):
    """An append that would break the ledger's rules. Nothing was written."""


@dataclass
class Resource:
    resource_kind: str
    name: str
    status: str
    ref: dict = field(default_factory=dict)


@dataclass
class LedgerState:
    header: dict | None = None
    plans: list[dict] = field(default_factory=list)
    resources: dict[tuple[str, str], Resource] = field(default_factory=dict)
    blobs: list[dict] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def live(self) -> list[Resource]:
        return [r for r in self.resources.values() if r.status != "deleted"]


def fold(records: list[dict]) -> LedgerState:
    st = LedgerState()
    for r in records:
        kind = r["kind"]
        if kind == "header":
            st.header = r
        elif kind == "plan":
            st.plans.append(r)
        elif kind in ("intent", "created", "deleted"):
            key = (r["resource_kind"], r["name"])
            res = st.resources.setdefault(key, Resource(r["resource_kind"], r["name"], kind))
            res.status = kind
            if kind == "intent":
                res.ref = {}
            elif kind == "created":
                res.ref = {k: r[k] for k in REF_KEYS if k in r}
        elif kind == "blob":
            st.blobs.append(r)
        elif kind == "setting":
            st.settings[r["key"]] = r["value"]
    return st


def _check(existing: list[dict], rec: dict) -> None:
    kind = rec["kind"]
    if not existing and kind != "header":
        raise LedgerError("the first ledger line must be a header")
    if existing and kind == "header":
        raise LedgerError("the ledger already has a header")
    if kind in ("intent", "created", "deleted"):
        cur = fold(existing).resources.get((rec["resource_kind"], rec["name"]))
        status = cur.status if cur else None
        if kind == "intent" and status == "created":
            raise LedgerError(f"{rec['name']} is live; record its deletion before a new intent")
        if kind == "created" and status != "intent":
            raise LedgerError(f"created without an intent for {rec['name']}")
        if kind == "deleted" and status not in ("intent", "created"):
            raise LedgerError(f"deleted without a live record for {rec['name']}")


class Ledger:
    def __init__(self, path: Path):
        self.path = path

    def records(self) -> list[dict]:
        return ndjson.read(self.path)

    def replay(self) -> LedgerState:
        return fold(self.records())

    def append(self, kind: str, **fields) -> dict:
        if kind not in KINDS:
            raise LedgerError(f"unknown ledger kind {kind!r}")
        missing = [f for f in REQUIRED[kind] if f not in fields]
        if kind == "header":
            if fields.get("target") not in HEADER_TARGET_FIELDS:
                raise LedgerError("only sagemaker and eks deployments have a ledger; providers have no ledger")
            missing += [f for f in HEADER_TARGET_FIELDS[fields["target"]] if f not in fields]
        if missing:
            raise LedgerError(f"{kind} needs {missing}")
        rec = {"v": 1, "kind": kind, "ts": now_ts(), **fields}

        def build(existing: list[dict]) -> dict:
            _check(existing, rec)
            return rec

        return ndjson.append(self.path, build, fsync=True)
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_ledger.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/ledger.py tests/unit/ledger_child.py tests/unit/test_ledger.py
git commit -m "M1a-A: write-ahead ledger with ordering rules and crash-safe replay"
```

---

### Task 8: Plan documents, the plan hash and the Target protocol

**Files:**
- Create: `src/gpubox/plan.py`, `src/gpubox/targets/base.py`, `tests/helpers.py`, `tests/unit/test_plan.py`
- Modify: `src/gpubox/targets/__init__.py` (add the registry)

**Interfaces:**
- Consumes: `ids.content_hash`, `config.AppConfig`, `GpuboxError`
- Produces:
  - **Constants:**
    - `plan.HASHED`, the fields the hash covers: `v`, `deployment`, `command`, `target`, the target fields, `model`, `revision`, `template`, `instance_type`, `price_per_hour` and `requests`. The hash does not cover the advisory fields `warnings`, `quota_checks` and `idle_tail`.
    - `plan.ACTIONS`, `plan.TARGET_FIELDS`
  - **Plan functions:**
    - `plan_hash(doc) -> str`
    - `build_plan(*, command, app, revision_sha, tp) -> dict`, the full doc including `requests` and `plan_hash`
    - `public_view(doc)`, the `--json` doc without `requests`
    - `browser_view(doc)`, which has no names or requests
  - **`targets.base`:**
    - `PlanContext(command, app, user, region, detection, profile=None, context=None, namespace=None)`
    - `TargetPlan(target_fields, requests, instance_type, price_per_hour, idle_tail, quota_checks=[], warnings=[])`
    - `Target` protocol: `name`, `plan(ctx) -> TargetPlan`, `apply(plan, approval, emit) -> dict`, `status(deployment) -> dict`, `teardown(plan, approval, emit) -> dict`
  - **Registry:**
    - `targets.register(target)`
    - `targets.get(name) -> Target`, which raises `GpuboxError("preflight", "target-unavailable", ...)` with the target's milestone in `fix`
    - `targets.MILESTONE`
  - **Test helper:** `tests.helpers.sample_doc(**overrides) -> dict` and `tests.helpers.DEP`

- [ ] **Step 1: Write `tests/helpers.py` and the failing test `tests/unit/test_plan.py`**

```python
# tests/helpers.py
"""A real plan document built with the real builder (pure data; no target, no AWS)."""
from gpubox.config import AppConfig
from gpubox.plan import build_plan
from gpubox.targets.base import TargetPlan

DEP = "gliner2-base-v1-3fa9c2"
SHA = "f9634218e53580c56edf0de97ca1a7d3f1c2354e"


def sample_doc(*, deployment: str = DEP, command: str = "deploy", instance_type: str = "ml.c7i.xlarge",
               endpoint_request: dict | None = None, requests: list[dict] | None = None,
               quota_checks: list[dict] | None = None) -> dict:
    app = AppConfig(deployment=deployment, app="gliner2-base-v1", model="fastino/gliner2-base-v1", revision="main",
                    template="gliner2", target="sagemaker", region="us-east-1")
    req = endpoint_request or {"EndpointName": f"gpubox-{deployment}", "EndpointConfigName": f"gpubox-{deployment}-0a1b2c3d"}
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=requests or [{"kind": "endpoint", "name": f"gpubox-{deployment}", "action": "create", "request": req}],
        instance_type=instance_type,
        price_per_hour={"usd": 0.214, "source": "static us-east-1 rate", "as_of": "2026-10-11"},
        idle_tail="unknown",
        quota_checks=quota_checks or [],
    )
    return build_plan(command=command, app=app, revision_sha=SHA, tp=tp)
```

```python
# tests/unit/test_plan.py
import pytest

from gpubox import targets
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.plan import browser_view, plan_hash, public_view
from tests.helpers import sample_doc


def test_plan_doc_validates_and_the_hash_is_stable():
    a, b = sample_doc(), sample_doc()
    assert a["plan_hash"] == b["plan_hash"] and len(a["plan_hash"]) == 64
    assert plan_hash(a) == a["plan_hash"]
    validate_doc("plan", public_view(a))
    assert "requests" not in public_view(a) and "requests" in a


def test_hash_covers_the_request_set_instance_and_command():
    base = sample_doc()["plan_hash"]
    assert sample_doc(endpoint_request={"EndpointName": "gpubox-other-111111"})["plan_hash"] != base
    assert sample_doc(instance_type="ml.g6.xlarge")["plan_hash"] != base
    assert sample_doc(command="down")["plan_hash"] != base


def test_hash_ignores_advisory_fields():
    quota = [{"quota_code": "L-1", "name": "ml.c7i.xlarge for endpoint usage", "needed": 1, "available": 2,
              "ok": True, "request_url": "https://console.aws.amazon.com/servicequotas/"}]
    doc = sample_doc(quota_checks=quota)
    assert doc["plan_hash"] == sample_doc()["plan_hash"]
    assert plan_hash({**doc, "warnings": [{"code": "w", "message": "m"}]}) == doc["plan_hash"]


def test_malformed_requests_are_a_bug():
    with pytest.raises(ValueError, match="malformed"):
        sample_doc(requests=[{"kind": "endpoint", "name": "x", "action": "replace", "request": {}}])


def test_browser_view_has_no_names_or_requests():
    v = browser_view(sample_doc())
    assert v["account"] == "123456789012" and v["region"] == "us-east-1"
    assert all(set(r) == {"kind", "action"} for r in v["resources"]) and "requests" not in v


def test_unregistered_target_is_a_preflight_error():
    with pytest.raises(GpuboxError) as e:
        targets.get("sagemaker")
    assert e.value.code == "target-unavailable" and e.value.exit_code == 10 and "M1a part B" in e.value.fix
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_plan.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.plan'`.

- [ ] **Step 3: Write `src/gpubox/plan.py`**

```python
"""Plan documents and the plan hash (spec section 4 `plan`, interfaces doc section 3).

The hash covers exactly what consent approves: the target, the full request set, the instance type and the price.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox.ids import content_hash

if TYPE_CHECKING:
    from gpubox.config import AppConfig
    from gpubox.targets.base import TargetPlan

TARGET_FIELDS = ("account", "region", "context", "cluster_arn", "namespace", "ship_mode")
HASHED = ("v", "deployment", "command", "target", *TARGET_FIELDS, "model", "revision", "template",
          "instance_type", "price_per_hour", "requests")
ACTIONS = ("create", "update", "delete", "none")
BROWSER_FIELDS = ("deployment", "command", "plan_hash", "target", "account", "region", "context", "cluster_arn",
                  "namespace", "instance_type", "price_per_hour", "idle_tail", "warnings")


def plan_hash(doc: dict) -> str:
    return content_hash({k: doc[k] for k in HASHED if k in doc})


def build_plan(*, command: str, app: AppConfig, revision_sha: str, tp: TargetPlan) -> dict:
    bad = [r for r in tp.requests if r.get("action") not in ACTIONS or not r.get("kind") or not r.get("name")]
    if bad:
        raise ValueError(f"malformed requests: {bad}")
    extra = set(tp.target_fields) - set(TARGET_FIELDS)
    if extra:
        raise ValueError(f"unknown target fields: {sorted(extra)}")
    doc = {
        "v": 1, "deployment": app.deployment, "command": command, "target": app.target, **tp.target_fields,
        "model": app.model, "revision": revision_sha, "template": app.template,
        "resources": [{"kind": r["kind"], "name": r["name"], "action": r["action"]} for r in tp.requests],
        "instance_type": tp.instance_type, "price_per_hour": tp.price_per_hour, "idle_tail": tp.idle_tail,
        "quota_checks": list(tp.quota_checks), "warnings": list(tp.warnings), "requests": list(tp.requests),
    }
    doc["plan_hash"] = plan_hash(doc)
    return doc


def public_view(doc: dict) -> dict:
    """The `plan --json` document: everything but the raw request bodies (those live in the pending plan)."""
    return {k: v for k, v in doc.items() if k != "requests"}


def browser_view(doc: dict) -> dict:
    """What the consent page may show (spec section 6): where, what kind, what it costs. No names, no requests."""
    out = {k: doc[k] for k in BROWSER_FIELDS if k in doc}
    out["resources"] = [{"kind": r["kind"], "action": r["action"]} for r in doc["resources"]]
    return out
```

- [ ] **Step 4: Write `src/gpubox/targets/base.py` and the registry in `src/gpubox/targets/__init__.py`**

```python
# src/gpubox/targets/base.py
"""The target protocol. M1a part B registers SageMaker here; providers follow in M2 and EKS in M4."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from gpubox.config import AppConfig, UserConfig
    from gpubox.consent import Approval
    from gpubox.detect import Detection
    from gpubox.events import Emitter


@dataclass
class PlanContext:
    command: str
    app: AppConfig
    user: UserConfig
    region: str | None
    detection: Detection | None
    profile: str | None = None
    context: str | None = None
    namespace: str | None = None


@dataclass
class TargetPlan:
    target_fields: dict            # sagemaker: account, region; eks: context, cluster_arn, namespace, ship_mode
    requests: list[dict]           # [{"kind", "name", "action", "request"}], the exact request set consent covers
    instance_type: str | None
    price_per_hour: dict | str     # {"usd", "source", "as_of"} or "unknown"
    idle_tail: dict | str          # {"to_zero_copies_s", "to_zero_instances_s"} or "unknown"
    quota_checks: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)


class Target(Protocol):
    name: str

    def plan(self, ctx: PlanContext) -> TargetPlan:
        """Read-only. Makes no write calls under any identity."""

    def apply(self, plan: dict, approval: Approval, emit: Emitter) -> dict:
        """Runs after consent only. Re-renders and refuses a changed hash, pins the identity, assumes the
        `gpubox` operator role (with the MFA code when `mfa_serial` is set), writes the ledger before each create,
        emits the flow's phases, and returns the result detail."""

    def status(self, deployment: str) -> dict:
        """Read-only status for `gpubox status` and the UI."""

    def teardown(self, plan: dict, approval: Approval, emit: Emitter) -> dict:
        """Runs after consent only. Stops billing first, deletes from the ledger, runs the verify sweep."""
```

```python
# src/gpubox/targets/__init__.py
"""Deploy targets and their registry. Part A ships none; M1a part B registers SageMaker."""
from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from gpubox.targets.base import Target

MILESTONE = {"sagemaker": "M1a part B", "together": "M2", "fireworks": "M2", "groq": "M2", "bedrock": "M2", "eks": "M4"}
_REGISTRY: dict[str, "Target"] = {}


def register(target: "Target") -> None:
    _REGISTRY[target.name] = target


def get(name: str) -> "Target":
    try:
        return _REGISTRY[name]
    except KeyError:
        raise GpuboxError("preflight", "target-unavailable", f"this gpubox build has no {name} target yet",
                          f"it lands in {MILESTONE.get(name, 'a later milestone')}; until then init, plan checks, "
                          "ls, events and ui work") from None
```

- [ ] **Step 5: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_plan.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/plan.py src/gpubox/targets/__init__.py src/gpubox/targets/base.py tests/helpers.py tests/unit/test_plan.py
git commit -m "M1a-A: plan documents, plan hash, Target protocol and registry"
```

---
### Task 9: The consent gate and the pending-plan hand-off

**Files:**
- Create: `src/gpubox/consent.py`, `tests/unit/test_consent.py`, `tests/local/__init__.py`, `tests/local/consent_child.py`, `tests/local/test_consent_tty.py`
- Modify: `tests/conftest.py` (add the `approve_plan` fixture)

**Interfaces:**
- Consumes: `state.pending_dir`, `state.events_path`, `state.lock_path`, `state.dir_lock`, `state.atomic_write_json`, `state.load_index`, `state.root`, `events.Emitter`, `events.now_ts`, `events.parse_ts`, `plan.plan_hash`
- Produces:
  - **Constants:** `consent.TTL = timedelta(minutes=30)`, `consent.APPROVE_AT = ["tty", "gpubox ui"]`
  - **Approval:** `Approval(deployment, plan_hash, via, at)`, where `via` is `tty|ui|fixture`
  - **Pending plans:**
    - `pending_path(dep, h) -> Path`, `effective_status(rec, now=None) -> str`, `intact(rec) -> bool`
    - `write_pending(doc, now=None) -> dict`: the same hash returns the existing record. A changed hash supersedes the old pending plan for that command and emits `consent`/`failed`/`superseded`
    - `load_pending(dep, h) -> tuple[Path, dict]` (`no-pending-plan`), and `list_pending(now=None) -> list[dict]`
  - **Decisions:**
    - `approve(dep, h, *, via, now=None) -> Approval` raises `expired`, `superseded` or `plan-changed`
    - `refuse(dep, h, *, via)` deletes the pending plan and emits `consent`/`failed`/`refused`
    - `consume(dep, h)`
  - **The gate:**
    - `summary(doc) -> str`
    - `gate(doc, *, emitter, interactive=None, stdin=None, stderr=None, now=None) -> Approval`. Without a TTY it writes the pending plan, emits `consent`/`needs-approval` and raises `NeedsApproval(result)`. On a TTY it prompts for `yes` on stderr.
  - **The apply lock:** `ApplyLock(dep)`, which is non-blocking and raises `preflight`/`applying`, with `.acquire()`, `.release()` and context-manager use
  - **Fixture:** `approve_plan(doc) -> Approval` in `tests/conftest.py`

- [ ] **Step 1: Add the fixture to `tests/conftest.py`**

```python
# append to tests/conftest.py
@pytest.fixture
def approve_plan(gpubox_home):
    """In-process approval for library-level tests (spec 9.1). No gpubox command, flag, env var or config file reaches it."""
    from gpubox import consent

    def _approve(doc):
        consent.write_pending(doc)
        return consent.approve(doc["deployment"], doc["plan_hash"], via="fixture")

    return _approve
```

- [ ] **Step 2: Write the failing test `tests/unit/test_consent.py`**

```python
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from gpubox import consent, state
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter, read_events, validate_doc
from tests.helpers import DEP, sample_doc

NOW = datetime(2026, 10, 11, 9, 0, tzinfo=timezone.utc)


def _gate_no_tty(doc, now=NOW):
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(NeedsApproval) as n:
        consent.gate(doc, emitter=em, interactive=False, now=now)
    return n.value.result


def _failed_codes():
    return [e["error"]["code"] for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]


def test_no_tty_writes_pending_and_needs_approval(gpubox_home):
    doc = sample_doc()
    result = _gate_no_tty(doc)
    validate_doc("needs-approval", result)
    assert result["plan_hash"] == doc["plan_hash"] and result["expires_at"] == "2026-10-11T09:30:00.000Z"
    rec = json.loads(consent.pending_path(DEP, doc["plan_hash"]).read_text())
    assert rec["status"] == "pending" and rec["plan"] == doc and rec["account"] == "123456789012"
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(DEP))] == [("consent", "needs-approval")]


def test_rerun_same_hash_reemits_and_changed_hash_supersedes(gpubox_home):
    first = _gate_no_tty(sample_doc())
    assert _gate_no_tty(sample_doc(), now=NOW + timedelta(minutes=5)) == first   # same hash: same plan, same expiry
    _gate_no_tty(sample_doc(instance_type="ml.g6.xlarge"), now=NOW + timedelta(minutes=6))
    assert json.loads(consent.pending_path(DEP, first["plan_hash"]).read_text())["status"] == "superseded"
    with pytest.raises(GpuboxError) as e:
        consent.approve(DEP, first["plan_hash"], via="ui", now=NOW + timedelta(minutes=7))
    assert e.value.code == "superseded"
    assert _failed_codes() == ["superseded"]


def test_expired_plan_is_not_approvable(gpubox_home):
    doc = sample_doc()
    _gate_no_tty(doc)
    with pytest.raises(GpuboxError) as e:
        consent.approve(DEP, doc["plan_hash"], via="ui", now=NOW + timedelta(minutes=31))
    assert e.value.code == "expired"
    assert json.loads(consent.pending_path(DEP, doc["plan_hash"]).read_text())["status"] == "expired"
    assert _failed_codes() == ["expired"]
    again = _gate_no_tty(doc, now=NOW + timedelta(minutes=32))         # re-running makes a fresh pending plan
    assert again["expires_at"] == "2026-10-11T10:02:00.000Z"


def test_tampered_plan_is_refused_as_changed(gpubox_home):
    doc = sample_doc()
    _gate_no_tty(doc)
    path = consent.pending_path(DEP, doc["plan_hash"])
    rec = json.loads(path.read_text())
    rec["plan"]["requests"][0]["request"]["EndpointName"] = "gpubox-someone-else-111111"
    path.write_text(json.dumps(rec))
    with pytest.raises(GpuboxError) as e:
        consent.approve(DEP, doc["plan_hash"], via="ui", now=NOW)
    assert e.value.code == "plan-changed"


def test_fixture_approval(approve_plan):
    doc = sample_doc()
    a = approve_plan(doc)
    assert (a.deployment, a.plan_hash, a.via) == (DEP, doc["plan_hash"], "fixture")


def test_refuse_deletes_pending_and_emits_refused(gpubox_home):
    doc = sample_doc()
    _gate_no_tty(doc)
    consent.refuse(DEP, doc["plan_hash"], via="ui")
    assert not consent.pending_path(DEP, doc["plan_hash"]).exists()
    last = read_events(state.events_path(DEP))[-1]
    assert (last["phase"], last["status"], last["error"]["code"], last["detail"]["via"]) == ("consent", "failed", "refused", "ui")


def test_list_pending_reads_the_index(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    doc = sample_doc()
    _gate_no_tty(doc)
    assert [r["plan_hash"] for r in consent.list_pending(NOW)] == [doc["plan_hash"]]


def test_apply_lock_is_exclusive(gpubox_home):
    with consent.ApplyLock(DEP):
        with pytest.raises(GpuboxError) as e:
            consent.ApplyLock(DEP).acquire()
        assert e.value.code == "applying" and "events --follow" in e.value.fix
    consent.ApplyLock(DEP).acquire().release()


def test_apply_lock_across_processes(gpubox_home):
    code = ("import sys, time; from gpubox.consent import ApplyLock; "
            "ApplyLock(sys.argv[1]).acquire(); print('held', flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code, DEP], env={**os.environ, "HOME": str(gpubox_home)},
                         stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(GpuboxError, match="already running"):
            consent.ApplyLock(DEP).acquire()
    finally:
        p.kill()
        p.wait(10)
    consent.ApplyLock(DEP).acquire().release()
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_consent.py -v`
Expected: FAIL with `ImportError: cannot import name 'consent'`.

- [ ] **Step 4: Write `src/gpubox/consent.py`**

```python
"""The consent gate and the pending-plan hand-off (spec section 7). No flag, env var or config file skips it.

Without a TTY a gated command leaves a pending plan and exits needs-approval. The human approves on their own
TTY (by re-running the command) or in `gpubox ui`. The agent never applies.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from gpubox import state
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter, now_ts, parse_ts
from gpubox.plan import plan_hash as compute_hash

TTL = timedelta(minutes=30)          # hard-coded in M1a (spec section 7)
APPROVE_AT = ["tty", "gpubox ui"]
TARGET_FIELDS = ("account", "region", "context", "cluster_arn", "namespace")
FRESH_PLAN = "re-run the command to make a fresh plan"


@dataclass(frozen=True)
class Approval:
    deployment: str
    plan_hash: str
    via: str          # tty | ui | fixture
    at: str


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


def pending_path(dep: str, h: str) -> Path:
    return state.pending_dir(dep) / f"{h}.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def effective_status(rec: dict, now: datetime | None = None) -> str:
    if rec["status"] == "pending" and _now(now) >= parse_ts(rec["expires_at"]):
        return "expired"
    return rec["status"]


def intact(rec: dict) -> bool:
    return rec["plan"].get("plan_hash") == rec["plan_hash"] == compute_hash(rec["plan"])


def _emit_failed(dep: str, h: str, code: str, cause: str, fix: str, via: str | None = None) -> GpuboxError:
    err = GpuboxError("preflight", code, cause, fix)
    detail = {"plan_hash": h, **({"via": via} if via else {})}
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("consent", "failed", detail, error=err)
    return err


def _mark(path: Path, rec: dict, status: str, cause: str) -> GpuboxError:
    rec["status"] = status
    state.atomic_write_json(path, rec)
    return _emit_failed(rec["deployment"], rec["plan_hash"], status, cause, FRESH_PLAN)


def write_pending(doc: dict, now: datetime | None = None) -> dict:
    now, dep = _now(now), doc["deployment"]
    pdir = state.pending_dir(dep)
    with state.dir_lock(pdir):
        for other_path in sorted(pdir.glob("*.json")):
            other = _load(other_path)
            if other["plan_hash"] == doc["plan_hash"] or other["command"] != doc["command"]:
                continue
            if effective_status(other, now) == "pending":
                _mark(other_path, other, "superseded", f"plan {other['plan_hash'][:12]} was replaced by a newer plan")
        path = pdir / f"{doc['plan_hash']}.json"
        if path.exists():
            rec = _load(path)
            status = effective_status(rec, now)
            if status == "pending":
                return rec                    # same hash while pending: re-emit it, keep its expiry
            if status == "expired" and rec["status"] == "pending":
                _mark(path, rec, "expired", f"plan {rec['plan_hash'][:12]} expired after 30 minutes")
        rec = {"v": 1, "deployment": dep, "command": doc["command"], "plan_hash": doc["plan_hash"],
               "created_at": now_ts(now), "expires_at": now_ts(now + TTL), "status": "pending",
               "target": doc["target"], **{k: doc[k] for k in TARGET_FIELDS if k in doc},
               "price_per_hour": doc["price_per_hour"], "plan": doc}
        state.atomic_write_json(path, rec)
        return rec


def load_pending(dep: str, h: str) -> tuple[Path, dict]:
    path = pending_path(dep, h)
    if not path.exists():
        raise GpuboxError("preflight", "no-pending-plan", f"no pending plan {h[:12]} for {dep}", FRESH_PLAN)
    return path, _load(path)


def approve(dep: str, h: str, *, via: str, now: datetime | None = None) -> Approval:
    with state.dir_lock(state.pending_dir(dep)):
        path, rec = load_pending(dep, h)
        status = effective_status(rec, now)
        if status == "expired":
            if rec["status"] == "pending":
                raise _mark(path, rec, "expired", f"plan {h[:12]} expired after 30 minutes")
            raise GpuboxError("preflight", "expired", f"plan {h[:12]} expired", FRESH_PLAN)
        if status == "superseded":
            raise GpuboxError("preflight", "superseded", f"plan {h[:12]} was replaced by a newer plan",
                              "approve the newest plan instead")
        if not intact(rec):
            raise _emit_failed(dep, h, "plan-changed", f"pending plan {h[:12]} no longer matches its hash", FRESH_PLAN)
        return Approval(dep, h, via, now_ts(_now(now)))


def refuse(dep: str, h: str, *, via: str) -> None:
    path, _ = load_pending(dep, h)
    path.unlink()
    _emit_failed(dep, h, "refused", f"plan {h[:12]} was refused in {via}",
                 "nothing changed; re-run the command to plan again", via=via)


def consume(dep: str, h: str) -> None:
    pending_path(dep, h).unlink(missing_ok=True)


def list_pending(now: datetime | None = None) -> list[dict]:
    out = []
    for dep in state.load_index()["deployments"]:
        pdir = state.root() / "deployments" / dep / "pending"
        if pdir.is_dir():
            out += [_load(p) for p in sorted(pdir.glob("*.json"))]
    return sorted(out, key=lambda r: r["created_at"])


def summary(doc: dict) -> str:
    if "account" in doc:
        where = f"account {doc['account']}, region {doc['region']}"
    else:
        where = f"context {doc.get('context')}, cluster {doc.get('cluster_arn')}, namespace {doc.get('namespace')}"
    price = doc["price_per_hour"]
    cost = f"${price['usd']}/h ({price['source']}, {price['as_of']})" if isinstance(price, dict) else f"$/h {price}"
    lines = [f"gpubox {doc['command']} {doc['deployment']}", f"  where:    {where}",
             f"  instance: {doc.get('instance_type') or 'none'}   price: {cost}", "  resources:"]
    lines += [f"    {r['action']:<7} {r['kind']:<24} {r['name']}" for r in doc["resources"]]
    lines.append(f"  plan:     {doc['plan_hash']}")
    return "\n".join(lines) + "\n"


def _isatty() -> bool:
    return sys.stdin.isatty() and sys.stderr.isatty()


def gate(doc: dict, *, emitter: Emitter, interactive: bool | None = None, stdin: TextIO | None = None,
         stderr: TextIO | None = None, now: datetime | None = None) -> Approval:
    interactive = _isatty() if interactive is None else interactive
    if not interactive:
        rec = write_pending(doc, now)
        emitter.emit("consent", "needs-approval",
                     {"plan_hash": doc["plan_hash"], "expires_at": rec["expires_at"], "approve_at": list(APPROVE_AT)})
        raise NeedsApproval({"v": 1, "command": doc["command"], "deployment": doc["deployment"],
                             "plan_hash": doc["plan_hash"], "expires_at": rec["expires_at"],
                             "approve_at": list(APPROVE_AT)})
    stdin, stderr = stdin or sys.stdin, stderr or sys.stderr
    stderr.write(summary(doc))
    stderr.write('Type "yes" to apply this plan: ')
    stderr.flush()
    if stdin.readline().strip() != "yes":
        err = GpuboxError("preflight", "refused", "the plan was not approved",
                          "nothing changed; re-run the command to plan again")
        emitter.emit("consent", "failed", {"plan_hash": doc["plan_hash"], "via": "tty"}, error=err)
        raise err
    consume(doc["deployment"], doc["plan_hash"])
    emitter.emit("consent", "succeeded", {"plan_hash": doc["plan_hash"], "via": "tty"})
    return Approval(doc["deployment"], doc["plan_hash"], "tty", now_ts(_now(now)))


class ApplyLock:
    """The per-deployment apply lock (flock on deployments/<id>/lock). It's non-blocking: a held lock means `applying`."""

    def __init__(self, dep: str):
        self.dep, self.fd = dep, None

    def acquire(self) -> "ApplyLock":
        fd = os.open(state.lock_path(self.dep), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise GpuboxError("preflight", "applying", f"an apply for {self.dep} is already running",
                              f"follow it with: gpubox events --follow -d {self.dep}") from None
        self.fd = fd
        return self

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self) -> "ApplyLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
```

- [ ] **Step 5: Run the unit tests to see them pass**

Run: `uv run --group dev pytest tests/unit/test_consent.py -v`
Expected: 9 passed.

- [ ] **Step 6: Write the TTY child `tests/local/consent_child.py` and the pty test `tests/local/test_consent_tty.py`.** Also create an empty `tests/local/__init__.py`.

```python
# tests/local/consent_child.py
"""Runs the real consent gate on whatever stdin it gets: python -m tests.local.consent_child."""
import json
import sys

from gpubox import consent, state
from gpubox.errors import GpuboxError, NeedsApproval
from gpubox.events import Emitter
from tests.helpers import DEP, sample_doc

doc = sample_doc()
em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
try:
    a = consent.gate(doc, emitter=em)
    print("APPROVED", a.plan_hash, a.via, flush=True)
except NeedsApproval as n:
    print("NEEDS", json.dumps(n.result), flush=True)
    sys.exit(n.exit_code)
except GpuboxError as e:
    print("REFUSED", e.code, flush=True)
    sys.exit(e.exit_code)
```

```python
# tests/local/test_consent_tty.py
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path

from gpubox import consent
from tests.helpers import DEP, sample_doc

REPO = Path(__file__).resolve().parents[2]
CHILD = [sys.executable, "-m", "tests.local.consent_child"]


def _in_pty(home: Path, answer: bytes) -> tuple[int, bytes]:
    master, slave = os.openpty()
    p = subprocess.Popen(CHILD, stdin=slave, stdout=slave, stderr=slave, cwd=REPO,
                         env={**os.environ, "HOME": str(home)}, close_fds=True)
    os.close(slave)
    buf, deadline, answered = b"", time.time() + 60, False
    while time.time() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:          # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
        if not answered and b'Type "yes"' in buf:
            os.write(master, answer)
            answered = True
        if p.poll() is not None and not ready:
            break
    os.close(master)
    return p.wait(10), buf


def test_tty_yes_approves(gpubox_home):
    code, out = _in_pty(gpubox_home, b"yes\n")
    assert code == 0, out.decode(errors="replace")
    assert f"APPROVED {sample_doc()['plan_hash']} tty".encode() in out
    assert b"account 123456789012, region us-east-1" in out       # the prompt shows where it will apply


def test_tty_anything_else_refuses(gpubox_home):
    code, out = _in_pty(gpubox_home, b"y\n")
    assert code == 10 and b"REFUSED refused" in out


def test_no_tty_exits_3_and_leaves_a_pending_plan(gpubox_home):
    p = subprocess.run(CHILD, stdin=subprocess.DEVNULL, capture_output=True, cwd=REPO,
                       env={**os.environ, "HOME": str(gpubox_home)}, timeout=60)
    assert p.returncode == 3, p.stderr
    result = json.loads(p.stdout.decode().split("NEEDS ", 1)[1])
    assert result["approve_at"] == ["tty", "gpubox ui"]
    assert consent.pending_path(DEP, result["plan_hash"]).exists()
```

- [ ] **Step 7: Run the pty tests**

Run: `uv run --group dev pytest tests/local/test_consent_tty.py -v`
Expected: 3 passed.

- [ ] **Step 8: Commit**

```bash
git add src/gpubox/consent.py tests/conftest.py tests/unit/test_consent.py tests/local/__init__.py tests/local/consent_child.py tests/local/test_consent_tty.py
git commit -m "M1a-A: consent gate, pending plans with expiry and supersede, apply lock, pty tests"
```

---
### Task 10: Templates, `playground.json` and Hub detection

**Files:**
- Create:
  - `src/gpubox/templates/__init__.py`, `src/gpubox/templates/playground.py`
  - `src/gpubox/detect/__init__.py`, `src/gpubox/detect/hub.py`, `src/gpubox/detect/rules.py`
  - `tests/unit/test_playground.py`, `tests/unit/test_detect_rules.py`, `tests/unit/test_detect_hub.py`

**Interfaces:**
- Consumes: `GpuboxError`
- Produces:
  - **Templates:**
    - `templates.TEMPLATES: dict[str, tuple[view, accelerator]]`, with the IDs `gliner2`, `ner`, `classifier`, `embeddings`, `reranker`, `llm`, `generative-reranker`, `text-to-image`, `text-to-audio` and `custom`
    - `templates.VIEWS`
  - **Playground:** `templates.playground.playground(template) -> dict` (interfaces 6.1), `PLAYGROUND_SCHEMA`, and `validate_playground(doc)`, which also checks each example against `input_schema`
  - **Hub:**
    - `detect.hub.HubMeta(repo, sha, library_name, pipeline_tag, architectures, tags, gated, weights_bytes)`
    - `detect.hub.fetch(repo, revision="main", *, tries=3) -> HubMeta`, with errors `model-not-found`, `revision-not-found` and `hub-unavailable` (all `preflight`). It retries 429, 5xx and transport errors.
    - `detect.hub.weights_bytes(files) -> int`
  - **Rules:** `detect.rules.choose_template(meta) -> str`, which raises `preflight`/`unsupported-model`
  - **Detection:** `detect.Detection(meta, template, view, accelerator)`, and `detect.detect(repo, revision="main", *, template=None) -> Detection`, which raises `unknown-template` for a bad `--template`

Detection order (spec section 3):
1. `library_name`
2. then `pipeline_tag`
3. then `config.architectures`
4. then tags

The rules look for rerankers before embedders. The rules support these libraries only: `transformers`, `sentence-transformers`, `gliner2` and `diffusers`. For example, GLiNER v1's `gliner` library is not GLiNER2's API.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_playground.py
import pytest

from gpubox.templates import TEMPLATES
from gpubox.templates.playground import playground, validate_playground


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_every_template_has_a_valid_playground(template):
    doc = playground(template)
    validate_playground(doc)
    assert doc["template"] == template and doc["view"] == TEMPLATES[template][0]


def test_gliner2_matches_the_interfaces_example():
    doc = playground("gliner2")
    assert doc["route"] == "/predict" and doc["view"] == "ner"
    assert doc["input_schema"]["required"] == ["text", "labels"]
    assert doc["examples"] == [{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}]


def test_bad_example_is_rejected():
    doc = playground("gliner2")
    doc["examples"] = [{"text": "no labels"}]
    with pytest.raises(ValueError, match="example 0"):
        validate_playground(doc)
```

```python
# tests/unit/test_detect_rules.py
"""Rules on metadata read from the real Hub on 2026-10-11 (the T1 test re-reads it live)."""
import pytest

from gpubox.detect.hub import HubMeta, weights_bytes
from gpubox.detect.rules import choose_template
from gpubox.errors import GpuboxError


def meta(lib, tag, arch=(), tags=()):
    return HubMeta(repo="o/m", sha="0" * 40, library_name=lib, pipeline_tag=tag, architectures=tuple(arch),
                   tags=tuple(tags), gated=False, weights_bytes=0)


@pytest.mark.parametrize("m,expected", [
    (meta("gliner2", None, tags=["gliner2"]), "gliner2"),                                                   # fastino/gliner2-base-v1
    (meta("sentence-transformers", "sentence-similarity", ["XLMRobertaModel"]), "embeddings"),              # BAAI/bge-m3
    (meta("sentence-transformers", "text-classification", ["XLMRobertaForSequenceClassification"]), "reranker"),  # bge-reranker-v2-m3
    (meta("transformers", "text-generation", ["Qwen3ForCausalLM"]), "llm"),                                 # Qwen/Qwen3-0.6B
    (meta("transformers", "text-ranking", ["Qwen3ForCausalLM"], ["sentence-transformers"]), "generative-reranker"),
    (meta("transformers", "token-classification", ["BertForTokenClassification"]), "ner"),                  # dslim/bert-base-NER
    (meta("transformers", "text-classification", ["RobertaForSequenceClassification"]), "classifier"),      # go_emotions
    (meta("diffusers", "text-to-image"), "text-to-image"),                                                  # stable-diffusion-v1-5
    (meta("diffusers", "text-to-audio"), "text-to-audio"),                                                  # riffusion
    (meta("sentence-transformers", "feature-extraction", ["BertModel"]), "embeddings"),                     # bge-small-en-v1.5
    (meta(None, None, tags=["sentence-transformers"]), "embeddings"),
])
def test_choose_template(m, expected):
    assert choose_template(m) == expected


@pytest.mark.parametrize("m", [meta("gliner", "token-classification"), meta("diffusers", "image-to-image"),
                               meta("transformers", "automatic-speech-recognition")])
def test_unsupported_models_stop_in_preflight(m):
    with pytest.raises(GpuboxError) as e:
        choose_template(m)
    assert e.value.code == "unsupported-model" and "--template" in e.value.fix


def test_weights_bytes_prefers_safetensors_and_skips_exports():
    files = [("model.safetensors", 100), ("pytorch_model.bin", 90), ("onnx/model.onnx", 80), ("onnx/model.safetensors", 70)]
    assert weights_bytes(files) == 100
    assert weights_bytes([("pytorch_model.bin", 90), ("config.json", 1)]) == 90
```

```python
# tests/unit/test_detect_hub.py
"""T1: the real Hugging Face Hub, with each fixture model pinned to the commit sha read on 2026-10-11."""
import pytest

from gpubox.detect import detect
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError

pytestmark = pytest.mark.network

FIXTURES = [
    ("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e", "gliner2"),
    ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "embeddings"),
    ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "reranker"),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "llm"),
    ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473", "generative-reranker"),
    ("dslim/bert-base-NER", "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc", "ner"),
    ("SamLowe/roberta-base-go_emotions", "d75048347613a25d77de8cf6412eaae9fa7b26be", "classifier"),
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14", "text-to-image"),
    ("riffusion/riffusion-model-v1", "8f2e752c74e8316c6eb4fdaa6598a46ce1d88af5", "text-to-audio"),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "embeddings"),
]


@pytest.mark.parametrize("repo,sha,template", FIXTURES)
def test_detect_pinned_models(repo, sha, template):
    d = detect(repo, sha)
    assert d.meta.sha == sha and d.template == template and not d.meta.gated


def test_main_resolves_to_a_commit_sha():
    m = fetch("BAAI/bge-small-en-v1.5", "main")
    assert len(m.sha) == 40 and m.weights_bytes > 0


def test_gated_repo_is_flagged():
    assert fetch("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08").gated


def test_missing_repo_and_revision():
    with pytest.raises(GpuboxError) as e:
        fetch("does-not-exist-zz/nope-zz")
    assert e.value.code == "model-not-found"
    with pytest.raises(GpuboxError) as e:
        fetch("BAAI/bge-small-en-v1.5", "not-a-branch-zz")
    assert e.value.code == "revision-not-found"


def test_template_override_is_checked():
    assert detect("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", template="custom").template == "custom"
    with pytest.raises(GpuboxError) as e:
        detect("BAAI/bge-small-en-v1.5", "main", template="tgi")
    assert e.value.code == "unknown-template"
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run --group dev pytest tests/unit/test_playground.py tests/unit/test_detect_rules.py tests/unit/test_detect_hub.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.templates'`.

- [ ] **Step 3: Write the templates**

```python
# src/gpubox/templates/__init__.py
"""Template IDs, each with its playground view and accelerator. M1a part B adds the app renders (Jinja)."""

VIEWS = ("chat", "ner", "image", "audio", "embed", "rerank", "classify", "form")
TEMPLATES: dict[str, tuple[str, str]] = {
    "gliner2": ("ner", "cpu"),
    "ner": ("ner", "cpu"),
    "classifier": ("classify", "cpu"),
    "embeddings": ("embed", "cpu"),
    "reranker": ("rerank", "cpu"),
    "llm": ("chat", "gpu"),
    "generative-reranker": ("rerank", "gpu"),
    "text-to-image": ("image", "gpu"),
    "text-to-audio": ("audio", "gpu"),
    "custom": ("form", "cpu"),
}
```

```python
# src/gpubox/templates/playground.py
"""playground.json v1 per template (interfaces doc 6.1 and 6.2)."""
from __future__ import annotations

import copy

from jsonschema import Draft202012Validator

from gpubox.templates import TEMPLATES, VIEWS

_STR = {"type": "string"}
_STRS = {"type": "array", "items": _STR}
_ENTITIES = {"type": "json", "schema": {"type": "object", "required": ["entities"],
                                        "properties": {"entities": {"type": "array"}}}}
_SPECS: dict[str, dict] = {
    "gliner2": {"route": "/predict",
                "input_schema": {"type": "object", "required": ["text", "labels"],
                                 "properties": {"text": _STR, "labels": _STRS, "threshold": {"type": "number"}}},
                "output": _ENTITIES,
                "examples": [{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}]},
    "ner": {"route": "/predict",
            "input_schema": {"type": "object", "required": ["inputs"], "properties": {"inputs": _STR}},
            "output": _ENTITIES,
            "examples": [{"inputs": "Ada Lovelace joined Acme in London."}]},
    "classifier": {"route": "/predict",
                   "input_schema": {"type": "object", "required": ["inputs"], "properties": {"inputs": _STR}},
                   "output": {"type": "json", "schema": {"type": "array", "items": {
                       "type": "object", "required": ["label", "score"]}}},
                   "examples": [{"inputs": "I love this!"}]},
    "embeddings": {"route": "/embed",
                   "input_schema": {"type": "object", "required": ["inputs"],
                                    "properties": {"inputs": {"anyOf": [_STR, _STRS]}, "normalize": {"type": "boolean"}}},
                   "output": {"type": "json", "schema": {"type": "array"}},
                   "examples": [{"inputs": "hello world"}]},
    "reranker": {"route": "/rerank",
                 "input_schema": {"type": "object", "required": ["query", "texts"],
                                  "properties": {"query": _STR, "texts": _STRS}},
                 "output": {"type": "json", "schema": {"type": "array", "items": {
                     "type": "object", "required": ["index", "score"]}}},
                 "examples": [{"query": "capital of France", "texts": ["Paris is the capital.", "Berlin is big."]}]},
    "llm": {"route": "/v1/chat/completions",
            "input_schema": {"type": "object", "required": ["messages"],
                             "properties": {"messages": {"type": "array", "items": {
                                 "type": "object", "required": ["role", "content"]}},
                                 "max_tokens": {"type": "integer"}, "stream": {"type": "boolean"}}},
            "output": {"type": "sse"},
            "examples": [{"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 32, "stream": True}]},
    "generative-reranker": {"route": "/v1/completions",
                            "input_schema": {"type": "object", "required": ["prompt"],
                                             "properties": {"prompt": _STR, "max_tokens": {"type": "integer"},
                                                            "logprobs": {"type": "integer"}}},
                            "output": {"type": "json", "schema": {"type": "object"}},
                            "examples": [{"prompt": "Query: capital of France\nDocument: Paris is the capital.\nRelevant:",
                                          "max_tokens": 1, "logprobs": 5}]},
    "text-to-image": {"route": "/predict",
                      "input_schema": {"type": "object", "required": ["inputs"],
                                       "properties": {"inputs": _STR, "parameters": {"type": "object"}}},
                      "output": {"type": "image/png"},
                      "examples": [{"inputs": "a lighthouse at dusk, watercolor"}]},
    "text-to-audio": {"route": "/predict",
                      "input_schema": {"type": "object", "required": ["inputs"],
                                       "properties": {"inputs": _STR, "parameters": {"type": "object"}}},
                      "output": {"type": "audio/wav"},
                      "examples": [{"inputs": "jazzy piano riff"}]},
    "custom": {"route": "/predict",
               "input_schema": {"type": "object"},
               "output": {"type": "json", "schema": {"type": "object"}},
               "examples": [{}]},
}

PLAYGROUND_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["v", "template", "view", "route", "input_schema", "output", "examples"],
    "properties": {
        "v": {"const": 1}, "template": {"enum": list(TEMPLATES)}, "view": {"enum": list(VIEWS)},
        "route": {"type": "string", "pattern": "^/"}, "input_schema": {"type": "object"},
        "output": {"type": "object", "required": ["type"],
                   "properties": {"type": {"enum": ["json", "image/png", "audio/wav", "sse"]},
                                  "schema": {"type": "object"}}},
        "examples": {"type": "array", "items": {"type": "object"}},
    },
}
_VALIDATOR = Draft202012Validator(PLAYGROUND_SCHEMA)


def playground(template: str) -> dict:
    view, _ = TEMPLATES[template]
    return {"v": 1, "template": template, "view": view, **copy.deepcopy(_SPECS[template])}


def validate_playground(doc: dict) -> None:
    errors = list(_VALIDATOR.iter_errors(doc))
    if errors:
        raise ValueError("playground.json: " + "; ".join(e.message for e in errors))
    Draft202012Validator.check_schema(doc["input_schema"])
    inputs = Draft202012Validator(doc["input_schema"])
    for n, example in enumerate(doc["examples"]):
        bad = list(inputs.iter_errors(example))
        if bad:
            raise ValueError(f"playground.json example {n}: " + "; ".join(e.message for e in bad))
```

- [ ] **Step 4: Write the detection modules**

```python
# src/gpubox/detect/hub.py
"""Hugging Face Hub metadata for detection and planning. Rate limits, 5xx and transport errors are retried."""
from __future__ import annotations

import time
from dataclasses import dataclass

import httpx
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

from gpubox.errors import GpuboxError

SKIP_PREFIXES = ("onnx/", "openvino/", "coreml/")
FALLBACK_EXT = (".bin", ".pt", ".pth", ".ckpt")


@dataclass(frozen=True)
class HubMeta:
    repo: str
    sha: str
    library_name: str | None
    pipeline_tag: str | None
    architectures: tuple[str, ...]
    tags: tuple[str, ...]
    gated: bool
    weights_bytes: int


def weights_bytes(files: list[tuple[str, int]]) -> int:
    """Safetensors weights if any, else pickled weights; export folders don't count. Part B's fit check refines variants."""
    keep = [(n, s) for n, s in files if not n.startswith(SKIP_PREFIXES)]
    safetensors = [s for n, s in keep if n.endswith(".safetensors")]
    return sum(safetensors) if safetensors else sum(s for n, s in keep if n.endswith(FALLBACK_EXT))


def fetch(repo: str, revision: str = "main", *, tries: int = 3) -> HubMeta:
    api = HfApi()
    for attempt in range(tries):
        try:
            info = api.model_info(repo, revision=revision, files_metadata=True)
            break
        except GatedRepoError as e:
            raise GpuboxError("preflight", "gated-repo", f"{repo} is gated", "gated repos need the stager (M2)") from e
        except RepositoryNotFoundError as e:
            raise GpuboxError("preflight", "model-not-found", f"{repo} is not a public model on the Hugging Face Hub",
                              "check the model ID") from e
        except RevisionNotFoundError as e:
            raise GpuboxError("preflight", "revision-not-found", f"{repo} has no revision {revision!r}",
                              "use a branch, tag or commit sha that exists") from e
        except (HfHubHTTPError, httpx.TransportError, OSError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            retryable = status is None or status == 429 or status >= 500
            if retryable and attempt + 1 < tries:
                time.sleep(2 ** attempt)
                continue
            raise GpuboxError("preflight", "hub-unavailable", f"the Hugging Face Hub failed for {repo} ({status or e})",
                              "retry in a minute") from e
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    return HubMeta(repo=repo, sha=info.sha, library_name=info.library_name, pipeline_tag=info.pipeline_tag,
                   architectures=tuple((info.config or {}).get("architectures") or ()), tags=tuple(info.tags or ()),
                   gated=bool(info.gated), weights_bytes=weights_bytes(files))
```

```python
# src/gpubox/detect/rules.py
"""Hub metadata to template: library_name, then pipeline_tag, then config.architectures, then tags; rerankers before embedders."""
from __future__ import annotations

from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError
from gpubox.templates import TEMPLATES

SUPPORTED_LIBRARIES = (None, "transformers", "sentence-transformers", "gliner2", "diffusers")


def _unsupported(m: HubMeta, what: str) -> GpuboxError:
    choices = ", ".join(t for t in TEMPLATES if t != "custom")
    return GpuboxError("preflight", "unsupported-model", f"{m.repo}: no template for {what}",
                       f"pass --template with one of: {choices}; or use gpubox init --blank and write the app yourself")


def choose_template(m: HubMeta) -> str:
    lib = m.library_name or ("sentence-transformers" if "sentence-transformers" in m.tags else None)
    if lib not in SUPPORTED_LIBRARIES:
        raise _unsupported(m, f"library {lib!r}")
    causal = any(a.endswith("ForCausalLM") for a in m.architectures)
    seq_cls = any(a.endswith("ForSequenceClassification") for a in m.architectures)
    pt = m.pipeline_tag
    if lib == "gliner2":
        return "gliner2"
    if lib == "diffusers":
        if pt in ("text-to-image", "text-to-audio"):
            return pt
        raise _unsupported(m, f"diffusers pipeline {pt!r}")
    if pt == "text-ranking":
        return "generative-reranker" if causal else "reranker"
    if lib == "sentence-transformers":
        return "reranker" if seq_cls else "embeddings"
    if pt == "text-generation" or (pt is None and causal):
        return "llm"
    if pt == "token-classification":
        return "ner"
    if pt == "text-classification":
        return "classifier"
    if pt in ("feature-extraction", "sentence-similarity"):
        return "embeddings"
    raise _unsupported(m, f"pipeline {pt!r}")
```

```python
# src/gpubox/detect/__init__.py
"""Detect the template for a Hub model (spec section 3, `detect/`)."""
from __future__ import annotations

from dataclasses import dataclass

from gpubox.detect.hub import HubMeta, fetch
from gpubox.detect.rules import choose_template
from gpubox.errors import GpuboxError
from gpubox.templates import TEMPLATES


@dataclass(frozen=True)
class Detection:
    meta: HubMeta
    template: str
    view: str
    accelerator: str


def detect(repo: str, revision: str = "main", *, template: str | None = None) -> Detection:
    if template is not None and template not in TEMPLATES:
        raise GpuboxError("preflight", "unknown-template", f"no template named {template!r}",
                          f"use one of: {', '.join(TEMPLATES)}")
    meta = fetch(repo, revision)
    chosen = template or choose_template(meta)
    view, accelerator = TEMPLATES[chosen]
    return Detection(meta=meta, template=chosen, view=view, accelerator=accelerator)
```

- [ ] **Step 5: Run the T0 tests, then the T1 tests**

Run: `uv run --group dev pytest tests/unit/test_playground.py tests/unit/test_detect_rules.py -v`
Expected: 27 passed (12 playground, 15 rules).

Run: `uv run --group dev pytest tests/unit/test_detect_hub.py -v -m network`
Expected: 14 passed.

If a fixture's Hub metadata changed since 2026-10-11 (a re-tagged card), the failure names the repo:
- Read the live metadata with `HfApi().model_info(repo, revision=sha)`.
- If the rule is wrong, fix it. Otherwise update the T0 table and record why in `docs/progress.md`.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/templates src/gpubox/detect tests/unit/test_playground.py tests/unit/test_detect_rules.py tests/unit/test_detect_hub.py
git commit -m "M1a-A: templates and playground.json, Hub detection with pinned real-Hub tests"
```

---
### Task 11: The CLI scaffold (every command, global flags, deployment resolution, exit codes)

**Files:**
- Modify: `src/gpubox/cli.py` (replace the Task 1 file)
- Create: `tests/local/test_cli_scaffold.py`

**Interfaces:**
- Consumes: `state.resolve_deployment`, `state.load_index`, `errors.*`, `events.Emitter`, `events.validate_doc`
- Produces:
  - **App:** `cli.app` (Typer), `cli.main()`
  - **Globals:**
    - `cli.Globals(json_out, dir, deployment, profile, region, context, namespace, no_color)`
    - `cli.with_globals(fn)`. It adds the global flags to a command. The flags parse before or after the command: `gpubox --json ls` and `gpubox ls --json` both work
  - **Error handling:** `cli.handle(g, command)`, a context manager. It maps `UsageError` to 2, `NeedsApproval` to 3, and `GpuboxError` to its class code. It maps anything else to 1 with a traceback ID
  - **Command sets:** `cli.MUTATING`, `cli.MILESTONE`
  - **Commands** (interfaces section 1):
    - top level: `init`, `plan`, `deploy`, `invoke`, `ls`, `status`, `logs`, `events`, `stop`, `start`, `down`, `ui`, `doctor`, `help`
    - groups: `bootstrap print|status`, `idle on|off`, `skills install`, `key rotate`
  - **Wiring:**
    - This task wires `ls`. Task 12 wires `init`, `plan` and `events`. `ui` is a stub until Task 13.
    - Gated commands (`deploy`, `stop`, `start`, `down` without `--plan`, `idle on|off`, `key rotate`) resolve with `gated=True` and never guess.
    - Each unbuilt command raises `preflight`/`not-implemented` and names its milestone.
- With `--json`, failures print:
  - for a mutating command, a final `result` event with status `failed`
  - otherwise an `error` document `{v, command, deployment?, error}`

- [ ] **Step 1: Write the failing test `tests/local/test_cli_scaffold.py`**

```python
import json
import re

import pytest
import typer
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.events import validate_doc, validate_event

runner = CliRunner()
DEP, OTHER = "gliner2-base-v1-3fa9c2", "bge-m3-0a1b2c"
COMMANDS = ["init", "plan", "deploy", "invoke", "ls", "status", "logs", "events", "stop", "start", "down", "ui",
            "bootstrap print", "bootstrap status", "idle on", "idle off", "doctor", "skills install", "help",
            "key rotate"]
GATED = ["deploy", "stop", "start", "down", "idle on", "idle off", "key rotate"]


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def seed(*deps):
    for d in deps:
        state.put_deployment(d, {"target": "sagemaker", "app": "x", "state": "initialized", "app_dir": ""})


def test_version(gpubox_home):
    r = run(gpubox_home, "--version")
    assert r.exit_code == 0 and r.stdout.strip() == "gpubox 0.1.0.dev0"


def test_every_interfaces_command_exists():
    root = typer.main.get_command(app)
    for name in COMMANDS:
        cmd = root
        for part in name.split():
            cmd = cmd.commands[part]
        assert cmd is not None, name


@pytest.mark.parametrize("command", GATED)
def test_gated_commands_never_guess(gpubox_home, tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    seed(DEP)                                  # exactly one deployment, and still no guessing
    r = run(gpubox_home, *command.split())
    assert r.exit_code == 2 and "consent-gated" in r.stderr


@pytest.mark.parametrize("command", GATED)
def test_gated_commands_have_no_yes_flag(gpubox_home, command):
    seed(DEP)
    r = run(gpubox_home, *command.split(), "-d", DEP, "--yes")
    assert r.exit_code == 2 and "No such option" in r.stderr


def test_read_only_command_uses_the_only_deployment(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "status", "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["deployment"] == DEP and doc["error"]["code"] == "not-implemented" and "M1a part B" in doc["error"]["fix"]


def test_read_only_command_with_several_deployments_lists_them(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP, OTHER)
    r = run(gpubox_home, "status")
    assert r.exit_code == 2 and DEP in r.stderr and OTHER in r.stderr


def test_mutating_stub_ends_with_a_result_event(gpubox_home):
    seed(DEP)
    r = run(gpubox_home, "stop", "-d", DEP, "--json")
    assert r.exit_code == 10
    last = json.loads(r.stdout.strip().splitlines()[-1])
    validate_event(last)
    assert (last["phase"], last["status"], last["error"]["code"]) == ("result", "failed", "not-implemented")


def test_down_plan_is_not_gated(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "down", "--plan", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["deployment"] == DEP


def test_global_flags_before_or_after_the_command(gpubox_home):
    seed(DEP)
    a, b = run(gpubox_home, "--json", "ls"), run(gpubox_home, "ls", "--json")
    assert a.exit_code == b.exit_code == 0 and a.stdout == b.stdout
    validate_doc("ls", json.loads(a.stdout))


def test_internal_error_exits_1_with_a_traceback_id(gpubox_home):
    state.ensure_root()
    (gpubox_home / ".gpubox" / "index.json").write_text("{not json")
    r = run(gpubox_home, "ls", "--json")
    assert r.exit_code == 1
    assert re.search(r"internal error [0-9a-f]{12}", r.stderr)
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["error"]["class"] == "internal"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/local/test_cli_scaffold.py -v`
Expected: FAIL, with `test_every_interfaces_command_exists` raising `KeyError: 'init'` and the others failing on exit codes.

- [ ] **Step 3: Write `src/gpubox/cli.py`.** It has no `from __future__ import annotations`, because Typer reads these annotations at runtime.

```python
"""The gpubox CLI (interfaces doc section 1).

Every command maps errors to the interfaces doc's exit codes. Part A wires init, plan, ls, events and ui. The
others resolve their deployment exactly as they will (consent-gated ones never guess), then exit
preflight/not-implemented, naming the milestone that ships them.
"""
import contextlib
import functools
import inspect
import json
import sys
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Iterator, Optional

import click
import typer
from rich.console import Console
from rich.table import Table

from gpubox import __version__, state
from gpubox.errors import EXIT_INTERNAL, GpuboxError, NeedsApproval, UsageError, internal_error, redact
from gpubox.events import Emitter, validate_doc

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Deploy Hugging Face models and your own code into your own AWS account.")
bootstrap_app = typer.Typer(no_args_is_help=True, help="Print or check the one-time account bootstrap.")
idle_app = typer.Typer(no_args_is_help=True, help="Scale to zero when idle (on) or keep a warm copy (off).")
skills_app = typer.Typer(no_args_is_help=True, help="Install the agent skill pack.")
key_app = typer.Typer(no_args_is_help=True, help="EKS Serve gate keys.")
app.add_typer(bootstrap_app, name="bootstrap")
app.add_typer(idle_app, name="idle")
app.add_typer(skills_app, name="skills")
app.add_typer(key_app, name="key")


class On(str, Enum):
    sagemaker = "sagemaker"
    eks = "eks"
    together = "together"
    fireworks = "fireworks"
    groq = "groq"
    bedrock = "bedrock"


MUTATING = {"deploy", "start", "stop", "idle on", "idle off", "down", "key rotate"}
MILESTONE = {"init": "M1a part A task 12", "plan": "M1a part A task 12", "events": "M1a part A task 12",
             "deploy": "M1a part B", "invoke": "M1a part B", "status": "M1a part B", "logs": "M1a part B",
             "stop": "M1a part B", "start": "M1a part B", "down": "M1a part B", "bootstrap print": "M1a part B",
             "bootstrap status": "M1a part B", "ui": "M1a part A task 13", "idle on": "M1b", "idle off": "M1b",
             "doctor": "M1b", "skills install": "M3", "help": "M3", "key rotate": "M4"}


@dataclass
class Globals:
    json_out: bool = False
    dir: Optional[Path] = None
    deployment: Optional[str] = None
    profile: Optional[str] = None
    region: Optional[str] = None
    context: Optional[str] = None
    namespace: Optional[str] = None
    no_color: bool = False

    def console(self, stderr: bool = False) -> Console:
        return Console(no_color=self.no_color, highlight=False, stderr=stderr)


_KW = inspect.Parameter.KEYWORD_ONLY
GLOBAL_PARAMS = [
    inspect.Parameter("json_out", _KW, default=False, annotation=Annotated[bool, typer.Option(
        "--json", help="Machine-readable output (interfaces doc section 3).")]),
    inspect.Parameter("dir", _KW, default=None, annotation=Annotated[Optional[Path], typer.Option(
        "--dir", help="App directory (it holds gpubox.toml).")]),
    inspect.Parameter("deployment", _KW, default=None, annotation=Annotated[Optional[str], typer.Option(
        "-d", "--deployment", help="Deployment ID.")]),
    inspect.Parameter("profile", _KW, default=None, annotation=Annotated[Optional[str], typer.Option(
        "--profile", help="AWS profile (overrides config.toml).")]),
    inspect.Parameter("region", _KW, default=None, annotation=Annotated[Optional[str], typer.Option(
        "--region", help="AWS region (overrides config.toml).")]),
    inspect.Parameter("context", _KW, default=None, annotation=Annotated[Optional[str], typer.Option(
        "--context", help="Kube context (EKS).")]),
    inspect.Parameter("namespace", _KW, default=None, annotation=Annotated[Optional[str], typer.Option(
        "-n", "--namespace", help="Namespace (EKS).")]),
    inspect.Parameter("no_color", _KW, default=False, annotation=Annotated[bool, typer.Option(
        "--no-color", help="Plain output.")]),
]
_GLOBAL_NAMES = [p.name for p in GLOBAL_PARAMS]


def with_globals(fn):
    """Add the global flags to a command, so they parse before or after it. The command-level value wins."""
    sig = inspect.signature(fn)
    own = [p for p in sig.parameters.values() if p.name != "g"]

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        given = {name: kwargs.pop(name) for name in _GLOBAL_NAMES}
        root = click.get_current_context().find_root().obj
        merged = {name: given[name] if given[name] not in (None, False) or not isinstance(root, Globals)
                  else getattr(root, name) for name in _GLOBAL_NAMES}
        return fn(*args, g=Globals(**merged), **kwargs)

    wrapper.__signature__ = sig.replace(parameters=own + GLOBAL_PARAMS)
    wrapper.__annotations__ = {**{k: v for k, v in fn.__annotations__.items() if k != "g"},
                               **{p.name: p.annotation for p in GLOBAL_PARAMS}}
    return wrapper


def _version(value: bool) -> None:
    if value:
        typer.echo(f"gpubox {__version__}")
        raise typer.Exit()


@app.callback()
@with_globals
def root(ctx: typer.Context,
         version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True,
                                               help="Show the version.")] = False,
         *, g: Globals) -> None:
    """gpubox: private, scale-to-zero ML deploys in your own cloud account."""
    ctx.obj = g


@dataclass
class Run:
    g: Globals
    command: str
    deployment: Optional[str] = None


def print_json(obj) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":"), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _report(run: Run, err: dict) -> None:
    g = run.g
    if g.json_out:
        if run.command in MUTATING and run.deployment:
            Emitter(run.deployment, path=None, json_out=True).result({"command": run.command}, status="failed", error=err)
        else:
            doc = {"v": 1, "command": run.command, "error": err}
            if run.deployment:
                doc["deployment"] = run.deployment
            print_json(doc)
    else:
        text = f"{err['class']}/{err['code']}: {err['cause']}" + (f"\nfix: {err['fix']}" if err["fix"] else "")
        g.console(stderr=True).print(text, markup=False)


@contextlib.contextmanager
def handle(g: Globals, command: str) -> Iterator[Run]:
    run = Run(g, command)
    err_console = g.console(stderr=True)
    try:
        yield run
    except (click.exceptions.Exit, click.exceptions.Abort, click.ClickException):
        raise
    except UsageError as e:
        err_console.print(f"error: {e}", markup=False)
        raise typer.Exit(UsageError.exit_code)
    except NeedsApproval as n:
        r = n.result
        if g.json_out:
            Emitter(r["deployment"], path=None, json_out=True).result(r, status="needs-approval")
        else:
            err_console.print(f"Needs approval: plan {r['plan_hash'][:12]} for {r['deployment']} waits until "
                              f"{r['expires_at']}. Approve it by re-running `gpubox {command}` in your own "
                              "terminal, or in `gpubox ui`.", markup=False)
        raise typer.Exit(NeedsApproval.exit_code)
    except GpuboxError as e:
        _report(run, e.to_dict())
        raise typer.Exit(e.exit_code)
    except Exception as e:  # a bug: exit 1 with a traceback ID, and never secrets
        tb_id, err = internal_error(e)
        err_console.print(f"internal error {tb_id}:\n{redact(traceback.format_exc())}", markup=False)
        _report(run, err)
        raise typer.Exit(EXIT_INTERNAL)


def not_built(command: str) -> GpuboxError:
    return GpuboxError("preflight", "not-implemented", f"`gpubox {command}` is not in this build yet",
                       f"it lands in {MILESTONE[command]}")


def stub(g: Globals, command: str, *, gated: Optional[bool]) -> None:
    """Resolve the deployment as the real command will (gated: never guess), then stop. None: no deployment."""
    with handle(g, command) as run:
        if gated is not None:
            run.deployment = state.resolve_deployment(g.deployment, g.dir, gated=gated).deployment
        raise not_built(command)


# ---- wired in Part A ---------------------------------------------------------------------------------------

LS_FIELDS = ("target", "app", "model", "template", "state", "app_dir", "account", "region", "context", "namespace")


def ls_doc() -> dict:
    idx = state.load_index()
    return {"v": 1, "deployments": [{"id": dep, **{k: e[k] for k in LS_FIELDS if e.get(k) not in (None, "")}}
                                    for dep, e in sorted(idx["deployments"].items())]}


@app.command("ls")
@with_globals
def ls_cmd(*, g: Globals) -> None:
    """List deployments (read-only)."""
    with handle(g, "ls"):
        doc = ls_doc()
        validate_doc("ls", doc)
        if g.json_out:
            print_json(doc)
            return
        table = Table("ID", "TARGET", "APP", "STATE", "DIR", box=None)
        for d in doc["deployments"]:
            table.add_row(d["id"], d["target"], d.get("app", ""), d["state"], d.get("app_dir", ""))
        g.console().print(table)


# ---- stubs until Task 12 or a later milestone -------------------------------------------------------------

@app.command()
@with_globals
def init(model_id: Annotated[Optional[str], typer.Argument(help="Hugging Face model ID, org/name.")] = None,
         blank: Annotated[bool, typer.Option("--blank", help="An own-code skeleton instead of a model.")] = False,
         template: Annotated[Optional[str], typer.Option("--template", help="Skip detection; use this template.")] = None,
         on: Annotated[On, typer.Option("--on", help="Target.")] = On.sagemaker, *, g: Globals) -> None:
    """Detect the template and write ./<org>--<name>/ (app/, gpubox.toml, playground.json)."""
    stub(g, "init", gated=None)


@app.command()
@with_globals
def plan(on: Annotated[Optional[On], typer.Option("--on", help="Target.")] = None,
         instance_type: Annotated[Optional[str], typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
         *, g: Globals) -> None:
    """Resources, instance type, $/h, quota checks and the idle tail. No writes."""
    stub(g, "plan", gated=False)


@app.command()
@with_globals
def events(follow_: Annotated[bool, typer.Option("--follow", help="Keep printing until a terminal phase.")] = False,
           since: Annotated[Optional[str], typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
           *, g: Globals) -> None:
    """Print the deployment's events (read-only)."""
    stub(g, "events", gated=False)


@app.command()
@with_globals
def deploy(model_id: Annotated[Optional[str], typer.Argument(help="Run init for this model ID first.")] = None,
           on: Annotated[Optional[On], typer.Option("--on", help="Target.")] = None,
           instance_type: Annotated[Optional[str], typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
           *, g: Globals) -> None:
    """Plan, consent (TTY prompt or gpubox ui), then apply. Consent-gated."""
    stub(g, "deploy", gated=None if model_id else True)


@app.command()
@with_globals
def invoke(data: Annotated[Optional[str], typer.Option("--data", help="A JSON request body.")] = None,
           file: Annotated[Optional[Path], typer.Option("--file", help="Read the request body from a file.")] = None,
           route: Annotated[Optional[str], typer.Option("--route", help="Override the playground route.")] = None,
           *, g: Globals) -> None:
    """A private, signed call to the deployment. Never wakes one at 0 copies."""
    stub(g, "invoke", gated=False)


@app.command()
@with_globals
def status(*, g: Globals) -> None:
    """Deployment state (read-only)."""
    stub(g, "status", gated=False)


@app.command()
@with_globals
def logs(follow_: Annotated[bool, typer.Option("--follow", help="Keep printing new lines.")] = False,
         since: Annotated[Optional[str], typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
         *, g: Globals) -> None:
    """Container logs (read-only)."""
    stub(g, "logs", gated=False)


@app.command()
@with_globals
def stop(*, g: Globals) -> None:
    """Scale to zero now. Consent-gated."""
    stub(g, "stop", gated=True)


@app.command()
@with_globals
def start(*, g: Globals) -> None:
    """Warm up one copy, for example before a demo. Consent-gated."""
    stub(g, "start", gated=True)


@app.command()
@with_globals
def down(plan_only: Annotated[bool, typer.Option("--plan", help="List what would be deleted (read-only).")] = False,
         *, g: Globals) -> None:
    """Ordered teardown, verify sweep and cost receipt. Consent-gated, except --plan."""
    stub(g, "down", gated=not plan_only)


@app.command()
@with_globals
def ui(port: Annotated[int, typer.Option("--port", help="Loopback port; 0 picks a free one.")] = 0,
       *, g: Globals) -> None:
    """The local dashboard and consent page, on 127.0.0.1 only."""
    stub(g, "ui", gated=None)


@bootstrap_app.command("print")
@with_globals
def bootstrap_print(eks: Annotated[bool, typer.Option("--eks", help="Print the EKS access entries and Roles.")] = False,
                    *, g: Globals) -> None:
    """Print the CloudFormation command for the one `gpubox` stack, and the quota requests."""
    stub(g, "bootstrap print", gated=None)


@bootstrap_app.command("status")
@with_globals
def bootstrap_status(*, g: Globals) -> None:
    """Check the `gpubox` stack and its outputs (read-only)."""
    stub(g, "bootstrap status", gated=None)


@idle_app.command("on")
@with_globals
def idle_on(*, g: Globals) -> None:
    """Scale to zero when idle. Consent-gated."""
    stub(g, "idle on", gated=True)


@idle_app.command("off")
@with_globals
def idle_off(*, g: Globals) -> None:
    """Keep one warm copy. Consent-gated."""
    stub(g, "idle off", gated=True)


@app.command()
@with_globals
def doctor(*, g: Globals) -> None:
    """Check credentials, the stack, quotas and MFA (read-only)."""
    stub(g, "doctor", gated=None)


@skills_app.command("install")
@with_globals
def skills_install(scope: Annotated[Optional[str], typer.Option("--scope", help="Install scope.")] = None,
                   *, g: Globals) -> None:
    """Install the gpubox agent skills."""
    stub(g, "skills install", gated=None)


@app.command("help")
@with_globals
def help_cmd(*, g: Globals) -> None:
    """The command reference (with --json, for the skills)."""
    stub(g, "help", gated=None)


@key_app.command("rotate")
@with_globals
def key_rotate(*, g: Globals) -> None:
    """Rotate the EKS Serve gate key. Consent-gated."""
    stub(g, "key rotate", gated=True)


def main() -> None:
    app()
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/local/test_cli_scaffold.py tests/unit/test_package.py -v`
Expected: 22 passed in `test_cli_scaffold.py` and 3 in `test_package.py`.

If Typer rejects the generated signature (for example "Parameter ... has no default"), check two things. Each own parameter of each command keeps a default. `g` is keyword-only. We checked this pattern against typer 0.27.3 on 2026-10-11.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/cli.py tests/local/test_cli_scaffold.py
git commit -m "M1a-A: CLI surface, global flags anywhere, deployment resolution, exit-code mapping"
```

---
### Task 12: Wire `init`, `plan` and `events`

**Files:**
- Modify: `src/gpubox/cli.py`. Add the new imports, replace the `init`, `plan` and `events` stubs, and drop their three `MILESTONE` entries.
- Create: `tests/local/test_cli_core.py`

**Interfaces:**
- Consumes: `detect.detect`, `templates.TEMPLATES`, `templates.playground.playground`, `config.*`, `state.*`, `targets.get`, `plan.build_plan`, `plan.public_view`, `targets.base.PlanContext`, `allowlist.load`, and the `events` readers
- Produces:
  - **`gpubox init <model-id>` / `init --blank --dir <path>`:**
    - It writes `<dir>/gpubox.toml`, `<dir>/playground.json` and an empty `<dir>/app/`. Part B renders the app.
    - It adds an index entry `{target, app, model, template, state: "initialized", app_dir, created_at}`.
    - It prints the `init` document.
    - Errors: `app-dir-exists` and `unknown-template` (both 10), and bad arguments (2). A gated repo is a warning here.
  - **`gpubox plan [--on] [--instance-type]`:**
    - It appends `plan` events to the deployment's `events.ndjson` and never writes the ledger.
    - It runs, in order: the Hub revision to a sha, the gated check (`gated-repo`), the allowlist check (`instance-not-allowed`), then `targets.get(target)`. In Part A that last step always stops with `target-unavailable`.
    - With `--json` it prints one plan document. On failure the document has `error`.
  - **`gpubox events [--follow] [--since]`:** it prints the file (NDJSON with `--json`, Rich otherwise). `--follow` exits 0 at the terminal phase of the command that it follows. It also exits 0 on a failure or on a new needs-approval.

- [ ] **Step 1: Write the failing test `tests/local/test_cli_core.py`**

```python
import json
import os
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.config import load_app
from gpubox.events import Emitter, read_events, validate_doc
from gpubox.templates.playground import playground

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def blank(home, tmp_path, name="my-app"):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / name), "--json")
    assert r.exit_code == 0, r.stderr
    return json.loads(r.stdout)["deployment"]


@pytest.mark.network
def test_init_detects_gliner2_and_writes_the_app_dir(gpubox_home, tmp_path):
    d = tmp_path / "fastino--gliner2-base-v1"
    r = run(gpubox_home, "init", "fastino/gliner2-base-v1", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("init", doc)
    assert doc["template"] == "gliner2" and doc["deployment"].startswith("gliner2-base-v1-") and not doc["gated"]
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.deployment, cfg.model, cfg.revision, cfg.target) == (doc["deployment"], "fastino/gliner2-base-v1", "main", "sagemaker")
    assert json.loads((d / "playground.json").read_text()) == playground("gliner2")
    assert (d / "app").is_dir()
    assert state.get_deployment(doc["deployment"])["state"] == "initialized"
    again = run(gpubox_home, "init", "fastino/gliner2-base-v1", "--dir", str(d), "--json")
    assert again.exit_code == 10 and json.loads(again.stdout)["error"]["code"] == "app-dir-exists"


@pytest.mark.network
def test_plan_stops_on_a_gated_repo(gpubox_home, tmp_path):
    d = tmp_path / "llama"
    r = run(gpubox_home, "init", "meta-llama/Llama-3.2-1B", "--dir", str(d), "--json")
    assert r.exit_code == 0 and json.loads(r.stdout)["warnings"][0]["code"] == "gated-repo"
    p = run(gpubox_home, "plan", "--dir", str(d), "--json")
    assert p.exit_code == 10 and json.loads(p.stdout)["error"]["code"] == "gated-repo"


def test_init_blank_needs_a_dir_and_a_valid_model_id(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run(gpubox_home, "init", "--blank").exit_code == 2
    assert run(gpubox_home, "init", "gliner2").exit_code == 2           # not org/name
    assert run(gpubox_home, "init").exit_code == 2


def test_init_blank_writes_a_custom_app(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    cfg = load_app(tmp_path / "my-app" / "gpubox.toml")
    assert cfg.template == "custom" and cfg.model == "" and dep.startswith("my-app-")


def test_init_on_eks_needs_context_and_namespace(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "--blank", "--dir", str(tmp_path / "e"), "--on", "eks")
    assert r.exit_code == 2 and "--context" in r.stderr
    ok = run(gpubox_home, "init", "--blank", "--dir", str(tmp_path / "e"), "--on", "eks",
             "--context", "my-cluster", "-n", "ml-apps", "--json")
    assert ok.exit_code == 0
    assert load_app(tmp_path / "e" / "gpubox.toml").eks.namespace == "ml-apps"


def test_plan_without_a_target_stops_in_preflight(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert doc["error"]["code"] == "target-unavailable" and doc["deployment"] == dep
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(dep))] == [("plan", "started"), ("plan", "failed")]
    assert not state.ledger_path(dep).exists()                           # plan never writes the ledger


def test_plan_rejects_an_unlisted_instance_type(gpubox_home, tmp_path):
    blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--instance-type", "ml.p5.48xlarge", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "instance-not-allowed"


def test_ls_lists_deployments(gpubox_home, tmp_path):
    a, b = blank(gpubox_home, tmp_path, "one"), blank(gpubox_home, tmp_path, "two")
    doc = json.loads(run(gpubox_home, "ls", "--json").stdout)
    validate_doc("ls", doc)
    assert [d["id"] for d in doc["deployments"]] == sorted([a, b])


def test_events_prints_the_file_and_filters_by_time(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    r = run(gpubox_home, "events", "-d", dep, "--json", "--since", "1h")
    assert r.exit_code == 0 and [json.loads(l)["phase"] for l in r.stdout.splitlines()] == ["plan"]
    later = run(gpubox_home, "events", "-d", dep, "--json", "--since", "2030-01-01T00:00:00.000Z")
    assert later.exit_code == 0 and later.stdout == ""
    assert run(gpubox_home, "events", "-d", dep, "--since", "yesterday").exit_code == 2


def test_events_follow_stops_at_the_terminal_phase(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    p = subprocess.Popen([sys.executable, "-m", "gpubox", "events", "-d", dep, "--follow", "--json"],
                         env={**os.environ, "HOME": str(gpubox_home)}, stdout=subprocess.PIPE, text=True)
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    deadline = time.time() + 30
    while p.poll() is None and time.time() < deadline:      # repeat until the follower has seen a fresh triple
        em.emit("plan", "started", {"command": "stop"})
        em.emit("consent", "succeeded", {"plan_hash": "b" * 64, "via": "ui"})
        em.emit("stop", "succeeded", {})
        time.sleep(1)
    out, _ = p.communicate(timeout=10)
    assert p.returncode == 0
    assert json.loads(out.splitlines()[-1])["phase"] == "stop"
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/local/test_cli_core.py -v -m "not network"`
Expected: FAIL. The stubs exit 10 with `not-implemented`.

- [ ] **Step 3: Add the imports to `src/gpubox/cli.py`** (under the existing imports)

```python
from gpubox import ids, targets
from gpubox.config import APP_FILE, AppConfig, EksConfig, load_app, load_user, resolve_region, write_app
from gpubox.detect import detect
from gpubox.events import follow, now_ts, parse_since, read_events, render, until_terminal
from gpubox.plan import build_plan, public_view
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import allowlist
from gpubox.templates import TEMPLATES
from gpubox.templates.playground import playground
```

Delete `"init"`, `"plan"` and `"events"` from `MILESTONE`.

- [ ] **Step 4: Replace the `init`, `plan` and `events` stub functions in `src/gpubox/cli.py` with:**

```python
def _init(run: Run, model_id: Optional[str], blank: bool, template: Optional[str], target: str) -> dict:
    g = run.g
    user = load_user()                                    # a bad config.toml stops here
    warnings: list[dict] = []
    if blank:
        if model_id:
            raise UsageError("init takes a model ID or --blank, not both")
        if g.dir is None:
            raise UsageError("init --blank needs --dir <path> for the new app")
        app_dir, app_name, model, revision, tmpl, gated = g.dir.resolve(), ids.slugify(g.dir.name), "", "", template or "custom", False
    else:
        if not model_id or not ids.MODEL_ID_RE.match(model_id):
            raise UsageError("init needs a Hugging Face model ID like fastino/gliner2-base-v1, or --blank --dir <path>")
        found = detect(model_id, "main", template=template)
        app_dir = (g.dir or Path.cwd() / ids.app_dir_name(model_id)).resolve()
        app_name, model, revision, tmpl, gated = ids.app_name(model_id), model_id, "main", found.template, found.meta.gated
        if gated:
            warnings.append({"code": "gated-repo", "message": "gated repos need the stager (M2); gpubox plan will stop"})
    if tmpl not in TEMPLATES:
        raise GpuboxError("preflight", "unknown-template", f"no template named {tmpl!r}", f"use one of: {', '.join(TEMPLATES)}")
    if (app_dir / APP_FILE).exists():
        raise GpuboxError("preflight", "app-dir-exists", f"{app_dir} already holds a gpubox.toml",
                          "pass --dir with a new directory, or use -d <id> for the existing deployment")
    eks = None
    if target == "eks":
        if not (g.context and g.namespace):
            raise UsageError("--on eks needs --context <ctx> and -n <namespace>")
        eks = EksConfig(context=g.context, namespace=g.namespace)
    dep = ids.new_id(app_name)
    cfg = AppConfig(deployment=dep, app=app_name, model=model, revision=revision, template=tmpl, target=target,
                    region=resolve_region(g.region, None, user) if target in ("sagemaker", "bedrock") else None, eks=eks)
    (app_dir / "app").mkdir(parents=True, exist_ok=True)
    write_app(app_dir / APP_FILE, cfg)
    (app_dir / "playground.json").write_text(json.dumps(playground(tmpl), indent=2) + "\n")
    state.put_deployment(dep, {"target": target, "app": app_name, "model": model, "template": tmpl,
                               "state": "initialized", "app_dir": str(app_dir), "created_at": now_ts()})
    run.deployment = dep
    return {"v": 1, "deployment": dep, "app_dir": str(app_dir), "model": model, "revision": revision,
            "template": tmpl, "target": target, "gated": gated, "warnings": warnings}


@app.command()
@with_globals
def init(model_id: Annotated[Optional[str], typer.Argument(help="Hugging Face model ID, org/name.")] = None,
         blank: Annotated[bool, typer.Option("--blank", help="An own-code skeleton instead of a model.")] = False,
         template: Annotated[Optional[str], typer.Option("--template", help="Skip detection; use this template.")] = None,
         on: Annotated[On, typer.Option("--on", help="Target.")] = On.sagemaker, *, g: Globals) -> None:
    """Detect the template and write ./<org>--<name>/ (app/, gpubox.toml, playground.json)."""
    with handle(g, "init") as run:
        doc = _init(run, model_id, blank, template, on.value)
        validate_doc("init", doc)
        if g.json_out:
            print_json(doc)
            return
        out = g.console()
        out.print(f"Initialized {doc['deployment']} in {doc['app_dir']} (template {doc['template']}). Next: gpubox plan",
                  markup=False)
        for w in doc["warnings"]:
            out.print(f"warning {w['code']}: {w['message']}", markup=False)


def _plan(run: Run, on: Optional[str], instance_type: Optional[str]) -> dict:
    g = run.g
    res = state.resolve_deployment(g.deployment, g.dir, gated=False)
    run.deployment = res.deployment
    if res.app_dir is None:
        raise GpuboxError("preflight", "bad-config", f"{res.deployment} has no app directory in the index",
                          "re-run gpubox init")
    cfg = load_app(res.app_dir / APP_FILE)
    if cfg.deployment != res.deployment:
        raise GpuboxError("preflight", "bad-config", f"{res.app_dir / APP_FILE} belongs to {cfg.deployment}, not {res.deployment}",
                          "pass the matching -d or --dir")
    if on is not None and on != cfg.target:
        raise UsageError(f"{cfg.deployment} targets {cfg.target}; edit gpubox.toml or init a new deployment for --on {on}")
    em = Emitter(cfg.deployment, path=state.events_path(cfg.deployment), json_out=g.json_out, echo=not g.json_out,
                 console=g.console())
    em.emit("plan", "started", {"command": "deploy"})
    try:
        if instance_type is not None:
            if cfg.target != "sagemaker" or instance_type not in allowlist.load():
                raise GpuboxError("preflight", "instance-not-allowed",
                                  f"{instance_type} is not an allowlisted {cfg.target} instance type",
                                  f"use one of: {', '.join(allowlist.load())}")
            cfg.instance_type = instance_type
        found, sha = None, ""
        if cfg.model:
            found = detect(cfg.model, cfg.revision, template=cfg.template)
            sha = found.meta.sha
            if found.meta.gated:
                raise GpuboxError("preflight", "gated-repo", f"{cfg.model} is a gated repo", "gated repos need the stager (M2)")
        target = targets.get(cfg.target)
        user = load_user()
        tp = target.plan(PlanContext(command="deploy", app=cfg, user=user, region=resolve_region(g.region, cfg, user),
                                     detection=found, profile=g.profile, context=g.context, namespace=g.namespace))
        doc = build_plan(command="deploy", app=cfg, revision_sha=sha, tp=tp)
    except GpuboxError as e:
        em.emit("plan", "failed", {"command": "deploy"}, error=e)
        failed = {"v": 1, "deployment": cfg.deployment, "command": "deploy", "target": cfg.target, "error": e.to_dict()}
        validate_doc("plan", failed)
        if g.json_out:
            print_json(failed)
        raise typer.Exit(e.exit_code)
    em.emit("plan", "succeeded", {"command": "deploy", "plan_hash": doc["plan_hash"], "resources": len(doc["resources"])})
    return public_view(doc)


@app.command()
@with_globals
def plan(on: Annotated[Optional[On], typer.Option("--on", help="Target.")] = None,
         instance_type: Annotated[Optional[str], typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
         *, g: Globals) -> None:
    """Resources, instance type, $/h, quota checks and the idle tail. No writes."""
    with handle(g, "plan") as run:
        doc = _plan(run, on.value if on else None, instance_type)
        validate_doc("plan", doc)
        if g.json_out:
            print_json(doc)
            return
        out = g.console()
        price = doc["price_per_hour"]
        out.print(f"plan {doc['plan_hash'][:12]} for {doc['deployment']} ({doc['target']}): "
                  f"{doc.get('instance_type') or 'no instance'}, "
                  f"{'$' + str(price['usd']) + '/h' if isinstance(price, dict) else '$/h unknown'}", markup=False)
        for r in doc["resources"]:
            out.print(f"  {r['action']:<7} {r['kind']:<24} {r['name']}", markup=False)
        for w in doc["warnings"]:
            out.print(f"warning {w['code']}: {w['message']}", markup=False)


@app.command()
@with_globals
def events(follow_: Annotated[bool, typer.Option("--follow", help="Keep printing until a terminal phase.")] = False,
           since: Annotated[Optional[str], typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
           *, g: Globals) -> None:
    """Print the deployment's events (read-only)."""
    with handle(g, "events") as run:
        res = state.resolve_deployment(g.deployment, g.dir, gated=False)
        run.deployment = res.deployment
        start_at = parse_since(since) if since else None
        path = state.events_path(res.deployment)
        out = g.console()
        stream = follow(path, start_at, until=until_terminal()) if follow_ else read_events(path, start_at)
        for e in stream:
            if g.json_out:
                print_json(e)
            else:
                out.print(render(e), markup=False)
```

- [ ] **Step 5: Run the tests to see them pass**

Run: `uv run --group dev pytest tests/local/test_cli_core.py tests/local/test_cli_scaffold.py -v`
Expected: 10 passed in `test_cli_core.py` (2 of them `network`), and 22 in `test_cli_scaffold.py`.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/cli.py tests/local/test_cli_core.py
git commit -m "M1a-A: wire init, plan (target-independent checks) and events"
```

---
### Task 13: The `gpubox ui` security shell and the consent endpoint

**Files:**
- Create: `src/gpubox/ui/__init__.py`, `src/gpubox/ui/server.py`, `src/gpubox/ui/static/consent.html`, `tests/local/test_ui.py`
- Modify: `src/gpubox/cli.py`. Replace the `ui` stub and drop `"ui"` from `MILESTONE`.

**Interfaces:**
- Consumes: `consent.list_pending`, `consent.effective_status`, `consent.intact`, `consent.approve`, `consent.refuse`, `consent.load_pending`, `consent.consume`, `consent.ApplyLock`, `plan.browser_view`, `targets.get`, `ids.is_id`
- Produces:
  - **Names:** `ui.server.LOOPBACK`, `TOKEN_COOKIE`, `CSRF_COOKIE`, `CSRF_HEADER`, `Launch(port, token, csrf)` with `.url()`, and `csp(nonce)`
  - **Guard:** `Guard`, a pure ASGI middleware
  - **App:** `build_app(launch) -> Starlette`
  - **Server:** `bind_loopback(port) -> socket`, and `UiServer(port=0)` with `.launch`, `.sock`, `.run()`, `.start_in_thread() -> UiServer` and `.stop()`
  - **Routes** (interfaces 6.3):
    - `GET /`: with `?token=`, it exchanges the token for cookies and returns a 303. Without it, it serves the consent page.
    - `GET /api/consent`: `{v, pending: [browser_view + created_at, expires_at, status, approvable]}`
    - `POST /api/consent/<id>/<plan-hash>`, with body `{approve, mfa_code?}`:
      - 200 refused
      - 202 applying, once a target exists (Part B)
      - 400 bad body, 404 no pending plan
      - 409 for `expired`, `superseded`, `plan-changed` or `applying`
      - 503 `target-unavailable`
  - **Command:** `gpubox ui --port N` prints the tokenized loopback link to stderr, opens the browser, and serves until Ctrl-C (exit 0)

- [ ] **Step 1: Write the failing test `tests/local/test_ui.py`**

```python
import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from gpubox import consent, state
from gpubox.events import read_events
from gpubox.ui.server import CSRF_COOKIE, CSRF_HEADER, TOKEN_COOKIE, UiServer
from tests.helpers import DEP, sample_doc

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(gpubox_home):
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def client(srv, login=True) -> httpx.Client:
    c = httpx.Client(base_url=f"http://127.0.0.1:{srv.launch.port}", timeout=10)
    if login:
        assert c.get(f"/?token={srv.launch.token}").status_code == 303
    return c


def post(c, srv, path, body, **headers):
    h = {"origin": f"http://127.0.0.1:{srv.launch.port}", CSRF_HEADER: srv.launch.csrf, **headers}
    return c.post(path, json=body, headers=h)


def pending(now=None, **kw):
    doc = sample_doc(**kw)
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    consent.write_pending(doc, now=now)
    return doc


def test_binds_loopback_only(server):
    assert server.sock.getsockname()[0] == "127.0.0.1"


def test_no_cookie_and_a_bad_token_are_401(server):
    c = client(server, login=False)
    assert c.get("/api/consent").status_code == 401
    assert c.get("/?token=wrong").status_code == 401


def test_token_exchange_sets_strict_cookies(server):
    r = client(server, login=False).get(f"/?token={server.launch.token}")
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookies = r.headers.get_list("set-cookie")
    token = next(x for x in cookies if x.startswith(TOKEN_COOKIE))
    assert "httponly" in token.lower() and "samesite=strict" in token.lower()
    assert any(x.startswith(CSRF_COOKIE) for x in cookies)


def test_rebinding_host_refused(server):
    r = client(server).get("/api/consent", headers={"host": f"evil.example:{server.launch.port}"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "bad-host"


def test_cross_origin_post_refused(server):
    doc = pending()
    c, path = client(server), f"/api/consent/{DEP}/{doc['plan_hash']}"
    assert post(c, server, path, {"approve": True}, origin="http://evil.example").json()["error"]["code"] == "bad-origin"
    no_origin = c.post(path, json={"approve": True}, headers={CSRF_HEADER: server.launch.csrf})
    assert no_origin.json()["error"]["code"] == "origin-required"
    assert post(c, server, path, {"approve": True}, **{CSRF_HEADER: "wrong"}).json()["error"]["code"] == "csrf"
    assert post(c, server, path, {"approve": True}, **{"sec-fetch-site": "cross-site"}).json()["error"]["code"] == "cross-site"
    assert consent.pending_path(DEP, doc["plan_hash"]).exists()       # nothing reached the consent code


def test_page_has_a_csp_nonce_and_no_remote_assets(server):
    r = client(server).get("/")
    assert r.status_code == 200
    nonce = re.search(r"script-src 'nonce-([^']+)'", r.headers["content-security-policy"])[1]
    assert f'<script nonce="{nonce}">' in r.text and "http://" not in r.text and "https://" not in r.text
    assert r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"


def test_consent_list_shows_where_and_what_but_no_names(server):
    doc = pending()
    items = client(server).get("/api/consent").json()["pending"]
    assert len(items) == 1
    item = items[0]
    assert (item["deployment"], item["plan_hash"], item["account"], item["region"], item["approvable"]) == (
        DEP, doc["plan_hash"], "123456789012", "us-east-1", True)
    assert item["resources"] == [{"kind": "endpoint", "action": "create"}] and "requests" not in item


def test_stale_changed_and_expired_plans_are_refused(server):
    old = pending(now=datetime.now(timezone.utc) - timedelta(minutes=31))
    c = client(server)
    r = post(c, server, f"/api/consent/{DEP}/{old['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "expired"
    first = pending(instance_type="ml.g6.xlarge")
    pending()                                                          # supersedes `first`
    r = post(c, server, f"/api/consent/{DEP}/{first['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "superseded"
    cur = sample_doc()
    path = consent.pending_path(DEP, cur["plan_hash"])
    rec = json.loads(path.read_text())
    rec["plan"]["instance_type"] = "ml.g6.xlarge"
    path.write_text(json.dumps(rec))
    r = post(c, server, f"/api/consent/{DEP}/{cur['plan_hash']}", {"approve": True})
    assert r.status_code == 409 and r.json()["error"]["code"] == "plan-changed"


def test_approving_without_a_target_keeps_the_plan(server):
    doc = pending()
    r = post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert r.status_code == 503 and r.json()["error"]["code"] == "target-unavailable"
    assert consent.pending_path(DEP, doc["plan_hash"]).exists()
    consent.ApplyLock(DEP).acquire().release()                         # the lock was never taken


def test_refusing_in_the_ui(server):
    doc = pending()
    r = post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": False})
    assert r.status_code == 200 and r.json()["status"] == "refused"
    assert not consent.pending_path(DEP, doc["plan_hash"]).exists()
    assert read_events(state.events_path(DEP))[-1]["error"]["code"] == "refused"


def test_bad_bodies_and_paths(server):
    c = client(server)
    assert post(c, server, f"/api/consent/{DEP}/{'a' * 64}", {"approve": "yes"}).status_code == 400
    assert post(c, server, f"/api/consent/{DEP}/not-a-hash", {"approve": True}).status_code == 404
    assert post(c, server, f"/api/consent/{DEP}/{'a' * 64}", {"approve": True}).status_code == 404


def test_cli_ui_prints_a_loopback_link_and_serves_it(gpubox_home):
    p = subprocess.Popen([sys.executable, "-m", "gpubox", "ui", "--port", "0"], cwd=REPO,
                         env={**os.environ, "HOME": str(gpubox_home), "BROWSER": "true"},
                         stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    try:
        link = None
        for _ in range(50):
            link = re.search(r"(http://127\.0\.0\.1:\d+)/\?token=(\S+)", p.stderr.readline())
            if link:
                break
        assert link, "gpubox ui printed no link"
        with httpx.Client(base_url=link[1], timeout=10) as c:
            assert c.get(f"/?token={link[2]}").status_code == 303
            assert c.get("/api/consent").json() == {"v": 1, "pending": []}
    finally:
        p.send_signal(signal.SIGINT)
        assert p.wait(15) == 0
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/local/test_ui.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gpubox.ui'`.

- [ ] **Step 3: Write `src/gpubox/ui/__init__.py` and `src/gpubox/ui/server.py`**

```python
# src/gpubox/ui/__init__.py
"""The local `gpubox ui` server (loopback only)."""
```

```python
# src/gpubox/ui/server.py
"""`gpubox ui`, loopback only (spec section 6). Part A ships the security shell and the consent endpoint.

Part B adds the SigV4 proxy routes and the hero's view, and M2 the dashboard. Every request passes the Guard first:
Host (with the port), Origin and Sec-Fetch-Site checks, the per-launch token cookie, and double-submit CSRF on POST.
"""
from __future__ import annotations

import hmac
import re
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import resources

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from gpubox import consent, ids, state, targets
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.plan import browser_view

LOOPBACK = "127.0.0.1"
TOKEN_COOKIE, CSRF_COOKIE, CSRF_HEADER = "gpubox_token", "gpubox_csrf", "x-gpubox-csrf"
SAFE_METHODS = {"GET", "HEAD"}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
SECURITY_HEADERS = [(b"x-frame-options", b"DENY"), (b"referrer-policy", b"no-referrer"), (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"), (b"cross-origin-opener-policy", b"same-origin"),
                    (b"cross-origin-resource-policy", b"same-origin")]
ERROR_STATUS = {"no-pending-plan": 404, "expired": 409, "superseded": 409, "plan-changed": 409, "applying": 409,
                "target-unavailable": 503}


def _same(a: str | None, b: str) -> bool:
    return a is not None and hmac.compare_digest(a.encode(), b.encode())


def _deny(status: int, code: str, cause: str, fix: str = "open the link that gpubox ui printed") -> JSONResponse:
    return JSONResponse({"error": {"class": "preflight", "code": code, "cause": cause, "fix": fix, "logs_tail": ""}},
                        status_code=status)


@dataclass
class Launch:
    port: int
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))

    @property
    def hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    @property
    def origins(self) -> set[str]:
        return {f"http://{h}" for h in self.hosts}

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?token={self.token}"


def csp(nonce: str) -> str:
    return (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; img-src 'self' data:; "
            "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


class Guard:
    """Pure ASGI middleware that runs before every route."""

    def __init__(self, app, launch: Launch):
        self.app, self.launch = app, launch

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":                  # no websockets in Part A
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + SECURITY_HEADERS
            await send(message)

        denial = self.check(Request(scope))
        await (denial or self.app)(scope, receive, send_with_headers)

    def check(self, req: Request) -> Response | None:
        launch = self.launch
        if req.headers.get("host") not in launch.hosts:
            return _deny(403, "bad-host", "this server answers only 127.0.0.1 or localhost on its own port")
        origin = req.headers.get("origin")
        if origin is not None and origin not in launch.origins:
            return _deny(403, "bad-origin", "cross-origin requests are refused")
        site = req.headers.get("sec-fetch-site")
        if site is not None and site not in ("same-origin", "none"):
            return _deny(403, "cross-site", "cross-site requests are refused")
        exchanging = req.url.path == "/" and "token" in req.query_params
        if not exchanging and not _same(req.cookies.get(TOKEN_COOKIE), launch.token):
            return _deny(401, "no-session", "no valid session cookie")
        if req.method not in SAFE_METHODS:
            if origin is None:
                return _deny(403, "origin-required", "state-changing requests need an Origin header")
            if not (_same(req.headers.get(CSRF_HEADER), launch.csrf) and _same(req.cookies.get(CSRF_COOKIE), launch.csrf)):
                return _deny(403, "csrf", "missing or wrong CSRF token")
        return None


def _run_apply(target, rec: dict, approval: consent.Approval, lock: consent.ApplyLock) -> None:
    """Runs in the UI process after approval. The target re-renders and refuses a changed hash, pins the identity,
    and holds the operator-role session only for this apply. First exercised by Part B's T2 consent test."""
    dep = rec["deployment"]
    try:
        target.apply(rec["plan"], approval, Emitter(dep, path=state.events_path(dep), json_out=False, echo=False))
        consent.consume(dep, rec["plan_hash"])
    finally:
        lock.release()


def build_app(launch: Launch) -> Starlette:
    page = resources.files("gpubox.ui").joinpath("static/consent.html").read_text()

    async def index(request: Request) -> Response:
        token = request.query_params.get("token")
        if token is not None:
            if not _same(token, launch.token):
                return _deny(401, "bad-token", "that link is from another gpubox ui launch")
            r = RedirectResponse("/", status_code=303)
            r.set_cookie(TOKEN_COOKIE, launch.token, httponly=True, samesite="strict", path="/")
            r.set_cookie(CSRF_COOKIE, launch.csrf, httponly=False, samesite="strict", path="/")
            return r
        nonce = secrets.token_urlsafe(16)
        return HTMLResponse(page.replace("{{nonce}}", nonce), headers={"content-security-policy": csp(nonce)})

    async def list_consent(request: Request) -> Response:
        now = datetime.now(timezone.utc)
        items = []
        for rec in consent.list_pending(now):
            status = consent.effective_status(rec, now)
            items.append({**browser_view(rec["plan"]), "created_at": rec["created_at"], "expires_at": rec["expires_at"],
                          "status": status, "approvable": status == "pending" and consent.intact(rec)})
        return JSONResponse({"v": 1, "pending": items})

    async def decide(request: Request) -> Response:
        dep, h = request.path_params["deployment"], request.path_params["plan_hash"]
        if not (ids.is_id(dep) and HASH_RE.match(h)):
            return _deny(404, "no-pending-plan", "no such pending plan", "re-run the command to make a plan")
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("approve"), bool):
            return _deny(400, "bad-request", 'the body must be {"approve": true|false, "mfa_code"?: "..."}', "")
        try:
            if not body["approve"]:
                consent.refuse(dep, h, via="ui")
                return JSONResponse({"v": 1, "status": "refused", "deployment": dep, "plan_hash": h})
            approval = consent.approve(dep, h, via="ui")
            _, rec = consent.load_pending(dep, h)
            target = targets.get(rec["target"])
            lock = consent.ApplyLock(dep).acquire()
        except GpuboxError as e:
            return JSONResponse({"error": e.to_dict()}, status_code=ERROR_STATUS.get(e.code, 400))
        threading.Thread(target=_run_apply, args=(target, rec, approval, lock), name=f"apply-{dep}", daemon=True).start()
        return JSONResponse({"v": 1, "status": "applying", "deployment": dep, "plan_hash": h}, status_code=202)

    routes = [Route("/", index, methods=["GET"]),
              Route("/api/consent", list_consent, methods=["GET"]),
              Route("/api/consent/{deployment}/{plan_hash}", decide, methods=["POST"])]
    return Starlette(routes=routes, middleware=[Middleware(Guard, launch=launch)])


def bind_loopback(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((LOOPBACK, port))
    return sock


class UiServer:
    def __init__(self, port: int = 0):
        self.sock = bind_loopback(port)
        self.launch = Launch(port=self.sock.getsockname()[1])
        self.server = uvicorn.Server(uvicorn.Config(build_app(self.launch), log_level="warning", lifespan="off",
                                                    access_log=False, server_header=False))
        self._thread: threading.Thread | None = None

    def run(self) -> None:
        self.server.run(sockets=[self.sock])

    def start_in_thread(self, timeout_s: float = 10) -> "UiServer":
        self._thread = threading.Thread(target=self.run, name="gpubox-ui", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("gpubox ui didn't start")
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        if self._thread is not None:
            self._thread.join(10)
```

- [ ] **Step 4: Write `src/gpubox/ui/static/consent.html`** (a placeholder page until the bundled JS app lands, with no remote assets)

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>gpubox: pending plans</title>
<style nonce="{{nonce}}">
  body { font: 14px/1.5 system-ui, sans-serif; margin: 2rem; color: #1b1f24; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; padding: .4rem .6rem; border-bottom: 1px solid #d0d7de; vertical-align: top; }
  .muted { color: #57606a; }
  button { margin-right: .4rem; }
</style>
</head>
<body>
<h1>Pending plans</h1>
<p class="muted">Approving runs exactly this plan. Plans expire after 30 minutes.</p>
<table>
  <thead><tr><th>Deployment</th><th>Command</th><th>Where</th><th>Price</th><th>Resources</th><th>Status</th><th></th></tr></thead>
  <tbody id="rows"></tbody>
</table>
<p id="msg" class="muted"></p>
<script nonce="{{nonce}}">
const csrf = ((document.cookie.split("; ").find(c => c.startsWith("gpubox_csrf=")) || "").split("=")[1]) || "";
function cell(row, text) { const td = document.createElement("td"); td.textContent = text; row.appendChild(td); return td; }
async function decide(p, approve) {
  const r = await fetch(`/api/consent/${encodeURIComponent(p.deployment)}/${encodeURIComponent(p.plan_hash)}`, {
    method: "POST", headers: {"content-type": "application/json", "x-gpubox-csrf": csrf}, body: JSON.stringify({approve})});
  const body = await r.json();
  document.getElementById("msg").textContent = r.ok ? `${p.deployment}: ${body.status}` : `${p.deployment}: ${body.error.code}: ${body.error.cause}`;
  load();
}
async function load() {
  const data = await (await fetch("/api/consent")).json();
  const rows = document.getElementById("rows");
  rows.replaceChildren();
  for (const p of data.pending) {
    const tr = document.createElement("tr");
    cell(tr, p.deployment);
    cell(tr, p.command);
    cell(tr, p.account ? `${p.account} / ${p.region}` : `${p.context} / ${p.namespace}`);
    cell(tr, typeof p.price_per_hour === "object" ? `$${p.price_per_hour.usd}/h` : `$/h ${p.price_per_hour}`);
    cell(tr, p.resources.map(x => `${x.action} ${x.kind}`).join(", "));
    cell(tr, p.status);
    const td = cell(tr, "");
    if (p.approvable) {
      for (const [label, ok] of [["Approve", true], ["Refuse", false]]) {
        const b = document.createElement("button");
        b.textContent = label;
        b.addEventListener("click", () => decide(p, ok));
        td.appendChild(b);
      }
    }
    rows.appendChild(tr);
  }
}
load();
</script>
</body>
</html>
```

- [ ] **Step 5: Replace the `ui` stub in `src/gpubox/cli.py`**

```python
@app.command()
@with_globals
def ui(port: Annotated[int, typer.Option("--port", help="Loopback port; 0 picks a free one.")] = 0,
       *, g: Globals) -> None:
    """The local dashboard and consent page, on 127.0.0.1 only."""
    import webbrowser

    from gpubox.ui.server import UiServer

    with handle(g, "ui"):
        srv = UiServer(port)
        url = srv.launch.url()
        typer.echo(f"gpubox ui is listening on 127.0.0.1:{srv.launch.port} only. Open this link "
                   "(it holds this launch's token; don't share it):", err=True)
        typer.echo(url, err=True)
        webbrowser.open(url)
        try:
            srv.run()
        except KeyboardInterrupt:
            pass
```

Delete `"ui"` from `MILESTONE`.

- [ ] **Step 6: Run the UI tests, then the scaffold tests again**

Run: `uv run --group dev pytest tests/local/test_ui.py tests/local/test_cli_scaffold.py -v`
Expected: 12 passed in `test_ui.py`, and 22 in `test_cli_scaffold.py` (`ui` is still in the command list).

- [ ] **Step 7: Commit**

```bash
git add src/gpubox/ui src/gpubox/cli.py tests/local/test_ui.py
git commit -m "M1a-A: gpubox ui loopback security shell, consent page and consent endpoint"
```

---
### Task 14: Docs, then the full Part A run

**Files:**
- Modify: `docs/verification.md` (append the Part A sections), `docs/README.md` (plans list), `docs/progress.md` (log entry)

**Interfaces:**
- Consumes: everything above
- Produces: a green T0 and T1 suite, and the docs that M1a part B builds on

- [ ] **Step 1: Run the whole Part A suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: every test passes (T0, including the real local processes, pty and uvicorn tests).

Run: `uv run --group dev pytest -m network -q`
Expected: 16 passed (14 detection tests and 2 CLI tests against the real Hub).

- [ ] **Step 2: Append to `docs/verification.md`**

```markdown
## Part A tiers in practice (M1a)
- **T0:** `uv run --group dev pytest -m "not aws and not network"`. It covers:
  - the unit tests
  - real subprocess writers for the concurrency and SIGKILL tests
  - a real pty for the consent prompt
  - real uvicorn on 127.0.0.1 with httpx for `gpubox ui`
  - the CLI in-process (Click's runner) and as subprocesses
- **T1:** `uv run --group dev pytest -m network`. These are real Hugging Face Hub calls, with fixture models pinned to commit shas read on 2026-10-11. `detect.hub.fetch` retries 429, 5xx and transport errors.
- No moto, botocore Stubber, `unittest.mock`, or fake Hub, AWS or Kubernetes responses anywhere. Part A makes no AWS calls.

## Consent in tests
- **Library tests** approve through the `approve_plan` fixture (`tests/conftest.py`), which calls `gpubox.consent` in-process. No gpubox command, flag, env var or config file reaches it.
- **CLI tests** answer the real TTY prompt through a pty (`tests/local/test_consent_tty.py`).
  - A missing TTY must exit 3 and leave `pending/<plan-hash>.json`.
  - Any answer but `yes` exits `preflight`/`refused`.
- **The consent endpoint** must refuse stale (`superseded`), changed (`plan-changed`) and expired plans, plus cross-origin, rebinding-host and missing-CSRF requests (`tests/local/test_ui.py`).
```

- [ ] **Step 3: Update `docs/README.md` and `docs/progress.md`**
  - In `docs/README.md`, under "Plans (`docs/plans/`)", list `2026-10-11-m0-sagemaker-spike.md` and `2026-10-11-m1a-part-a-core.md`. Note that Part B (the SageMaker target) follows the M0 results.
  - In `docs/progress.md`, add a dated entry at the top: M1a Part A done, with the test counts from Step 1 and the commit range.

- [ ] **Step 4: Commit**

```bash
git add docs/verification.md docs/README.md docs/progress.md
git commit -m "M1a-A: testing docs for Part A, plans index, progress log"
```

---

## Self-review

- **Spec and interfaces coverage:**

  | Item | Task |
  |---|---|
  | Repo layout and dependencies (spec 11) | 1 |
  | Exit codes and error classes (interfaces 2), and redaction (spec 7, Secrets) | 2 |
  | IDs, names, tags and labels (5.7) | 3 |
  | `gpubox.toml` (5.2), `config.toml` (5.3, with the human's one-stack contract) and the allowlist (5.8) | 4 |
  | `~/.gpubox` layout (5.4) and deployment resolution (interfaces 1) | 5 |
  | Event contract, phase IDs, `--json` schemas (sections 3 and 4), flock writers, `events --follow` | 6, 12 |
  | Ledger kinds and ordering (5.6), crash safety | 7 |
  | Plan hash, `plan --json` fields (section 3), Target protocol | 8 |
  | Consent hand-off steps 1 to 6 (spec 7), pending plan (5.5), apply lock, test approval rules (spec 9.1) | 9 |
  | Detection rules (spec 3, `detect/`) and `playground.json` v1 with the 6.2 bodies | 10 |
  | Every CLI command and the global flags (interfaces 1). Consent-gated commands never guess. No `--yes` | 11 |
  | `init`, `plan`, `ls`, `events` wired | 11, 12 |
  | UI loopback shell, token cookie, Host and Origin checks, CSP nonce, no remote assets, consent endpoint (spec 6, interfaces 6.3) | 13 |
  | `docs/verification.md` | 14 |

- **Deferred to Part B or later, by design:**
  - the SageMaker target and its `plan`, `apply`, `status` and `teardown`
  - the bootstrap commands, and app renders under `app/`
  - `gpubox_runtime`, the SigV4 proxy and invoke routes
  - the hero view, and MFA prompting with `mfa_serial`
  - `skills/gpubox-deploy/SKILL.md`
  - the per-phase `detail` schemas for the deploy phases, which Part B adds to `DETAIL_SCHEMAS` as it emits them
  - the OpenAI SDK dependency, with the providers in M2
- **Placeholders:** none. Every code step holds the full code. Every run step has its command and expected result. Unbuilt commands are real stubs. They exit `preflight`/`not-implemented` and name their milestone, and tests cover them.
- **Names that must match across tasks:**
  - `GpuboxError.to_dict`, `Emitter.emit` and `Emitter.result`, `validate_doc` kinds (`plan`, `needs-approval`, `ls`, `init`, `error`)
  - `state.resolve_deployment(..., gated=)`
  - `consent.write_pending`, `approve`, `refuse`, `consume`, `list_pending`, `effective_status`, `intact`, `gate`, `ApplyLock`
  - `plan.build_plan`, `public_view`, `browser_view`
  - `targets.get` and `register`, `targets.base.PlanContext`, `TargetPlan` and `Target`
  - `detect.detect`, `detect.hub.fetch` and `HubMeta`
  - `templates.TEMPLATES`, `templates.playground.playground`
- **Review Focus pins:**

  | Focus | Test | Task |
  |---|---|---|
  | 1 | `test_concurrent_appenders_never_interleave` | 6 |
  | 2 | `test_sigkill_mid_append_then_heal` | 7 |
  | 3 | `test_rebinding_host_refused`, `test_cross_origin_post_refused` | 13 |
  | 4 | `test_rerun_same_hash_reemits_and_changed_hash_supersedes`, `test_expired_plan_is_not_approvable` | 9 |
  | 5 | `test_unknown_key_rejected`, `test_instance_outside_allowlist_rejected` | 4 |

- **Judgement calls to confirm in review:**
  - **Template IDs:** the spec only fixes `gliner2`. The others come from spec section 5.
  - **Routes for templates that aren't OpenAI-shaped:** `/predict`, with `/embed` and `/rerank` for TEI.
  - **What the plan hash leaves out:** advisory fields (`warnings`, `quota_checks`, `idle_tail`). It does cover the price.
  - **A ledger field name:** `resource_kind`, so it doesn't collide with the record's `kind`.
  - **The `internal` error class:** added for exit 1.
  - **`init --blank` needs `--dir`.**
  - **Consent page fields:** it shows account and region (or context, cluster ARN and namespace) and resource kinds, but not resource names.

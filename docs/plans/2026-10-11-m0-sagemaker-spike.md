# M0 SageMaker Spike Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer the spec's M0 questions (step 0 and (a) to (h)) with real runs in the SageMaker test account. Leave behind a standalone reaper, one draft bootstrap stack deployed as a tagged fixture, and evidence in `docs/spikes/`, with nothing billable left in the account.

**Architecture:** plain boto3 spike tests under `tests/spike/` share one helper module, `tests/spike/sm.py`, which pins the account. Every test tags what it creates. Each test tears down in `finally` through the standalone reaper (`tests/reaper/reap.py`), using the spec's delete order. The test fails if the reaper still finds anything for that run. The single draft CloudFormation stack (the bucket, the `gpubox` operator role and the `gpubox-runtime` role) becomes a fixture that later milestones reuse. Results are JSON plus one summary markdown. They decide M1a's hero template.

**Tech Stack:**
- Python 3.12 via uv: boto3/botocore 1.43+, huggingface_hub, pytest, cfn-lint
- AWS: CloudFormation, SageMaker real-time endpoints with inference components (ICs), Application Auto Scaling, CloudWatch, S3
- AWS DLCs:
  - `ray:serve-ml-sagemaker-cpu-v1` / `-cuda-v1` (Ray 2.59, the CUDA one is cu129)
  - `huggingface-vllm` 0.30.0 (cu130)
  - `tei-cpu` 1.9.4

**Spec:** `docs/specs/2026-10-11-gpubox-design.md` (section 12, "M0 questions") and `docs/specs/2026-10-11-gpubox-interfaces.md`. Rules: `docs/working-rules.md`.

## Global Constraints

- **Account and profiles:**
  - Account `<retired-account>`, region `us-east-1`.
  - Profiles: `<retired admin profile>` (admin, `credential_process`) and `<retired read-only profile>` (read-only).
  - Never use or switch the `default` profile. Every session checks `sts get-caller-identity` and refuses any other account.
- **Tags on every create:** `gpubox:app=test-<run_id>`, `gpubox:deployment=<run_id>`, `gpubox:version=spike`.
  - Fixtures (the `gpubox` stack, the `weights/` cache) are tagged `gpubox:app=test-fixtures` and kept until M0 ends.
- **Names:** `gpubox-<run_id>` or `gpubox-<run_id>-<suffix>`, at most 63 characters. `run_id` is `m0<item>-<6 hex>`, for example `m0a-3fa9c2`.
- **Nothing public.**
  - Never create VPCs, public IPs, load balancers, tunnels or bucket policies that grant access.
  - Endpoints are called only with SigV4. The bucket blocks public access and enforces TLS.
- **No mocks.** Every test runs against the real account and real images.
  - Spike code is plain boto3 and imports nothing from `gpubox`.
  - The reaper imports nothing from `tests/spike` or `gpubox`.
  - IAM's policy simulator is a real AWS API, so it's allowed.
- **Instances:**
  - `sm.CPU_INSTANCE` = `ml.c6i.xlarge` ($0.204/h) for CPU items. Step 0 found the `ml.c7i.xlarge` endpoint quota at 0 and `ml.c6i.xlarge` at 8, with the same 4 vCPU / 8 GiB amd64 shape.
  - `sm.GPU_INSTANCE` = `ml.g6.xlarge` ($1.1267/h, quota 1) only for (c) and (e).
- **AMIs:**
  - CPU images get no `InferenceAmiVersion`.
  - Ray CUDA (cu129) gets `al2-ami-sagemaker-inference-gpu-3-1`.
  - vLLM cu130 gets `al2023-ami-sagemaker-inference-gpu-4-1` first, then gpu-3-1 as the fallback (c) checks.
- **Delete order** (spec section 4), each waiting for "not found", up to 15 min per item:
  1. scalable targets (their policies and scheduled actions first)
  2. alarms
  3. the IC
  4. the endpoint
  5. the endpoint config
  6. models
  7. log groups
  8. S3 objects under `spike/<run_id>/`
- **Quota increases:** only the human files them, never an agent.
- **Parallel runs:** different spike items may run in parallel, since each has a unique `run_id` and is reaped by it. The same module never runs twice at once (a per-module lock in `~/.gpubox-spike-locks/`). `reap --all-test --apply` runs only when no spike test is running.
- **Spend:** stop and ask the human before any single test is expected to pass $5 of instance time.
- **This machine:** read the `aws` CLI's JSON output as the CLI prints it.

## Review Focus

1. **A test dies mid-run** (exception, Ctrl-C) after creating an endpoint. Expected: the `finally` teardown removes everything, and the reaper finds nothing. Pinned by `test_teardown_runs_on_failure` in Task 5.
2. **Admin credentials point at the wrong account**, because the `default` profile was switched to EKS. Expected: refused before any write. Pinned by `test_identity_pin_refuses_other_account` in Task 1.
3. **An IC stays `Creating` past its deadline** (crash loop). Expected: the wait raises with `FailureReason` and the log tail, and teardown still removes everything. Pinned by Task 10 (f).
4. **The Resource Groups Tagging API lags or misses a SageMaker resource type.** Expected: the reaper's name sweep still finds `gpubox-<run_id>*` resources, confirmed by their tags before deletion. Pinned by `test_reaper_name_sweep_finds_untagged_lag` in Task 5.
5. **Credentials expire during an hour-long wait.** Expected: the `credential_process` profile refreshes them, and polling continues. Pinned by `test_session_credentials_are_refreshable` in Task 1.

---

## File Structure

```
gpubox/
  pyproject.toml                            # uv project; dependency group "spike"
  tests/__init__.py, tests/spike/__init__.py, tests/reaper/__init__.py
  tests/spike/conftest.py                   # aws marker gating, one-at-a-time lock
  tests/spike/sm.py                         # plain-boto3 helpers: session pin, Run, stacks, create/wait/invoke, staging, logs, teardown
  tests/spike/images.json                   # DLC images pinned by digest (Task 6)
  tests/spike/apps/gliner2/                 # Ray Serve app bundle for (a), (d), (h)
  tests/spike/apps/sd15/                    # Ray Serve app bundle for (e)
  tests/spike/test_pin.py                   # Task 1
  tests/spike/test_step0_quotas.py          # Task 2
  tests/spike/test_bootstrap.py             # Task 4
  tests/spike/test_reaper.py                # Task 5
  tests/spike/test_images.py                # Task 6
  tests/spike/test_a_ray_cpu_ic.py          # Task 7
  tests/spike/test_b_scale_to_zero.py       # Task 8
  tests/spike/test_d_additional_sources.py  # Task 9
  tests/spike/test_f_stuck_ic.py            # Task 10
  tests/spike/test_g_model_swap.py          # Task 11
  tests/spike/test_h_scoped_roles.py        # Task 12
  tests/spike/test_c_vllm_ami.py            # Task 13
  tests/spike/test_e_sd15_cuda.py           # Task 13
  tests/reaper/reap.py                      # standalone reaper (Task 5)
  src/gpubox/bootstrap/gpubox.yaml          # one draft stack: bucket, gpubox operator role, gpubox-runtime role (Task 4)
  docs/verification.md                           # tiers, credentials, account pin, reaper
  docs/spikes/m0/*.json, docs/spikes/2026-10-11-m0-results.md
```

---

### Task 1: Spike harness, test-account profiles and the identity pin

**Files:**
- Create: `pyproject.toml`, `tests/__init__.py`, `tests/spike/__init__.py`, `tests/spike/conftest.py`, `tests/spike/sm.py`, `tests/spike/test_pin.py`, `docs/verification.md`
- Modify: `~/.aws/config` (outside the repo), `.gitignore`. The human approved per-account profiles on 2026-10-11.

**Interfaces:**
- Produces:
  - `sm.ACCOUNT: str`, `sm.REGION: str`
  - `sm.session(read_only: bool = False, profile: str | None = None) -> boto3.Session`. Raises `RuntimeError("identity pin failed ...")` on any other account.
  - `sm.Run(run_id: str, session: boto3.Session | None, created: list[tuple[str, str]] = [])`:
    - properties `.app -> str` and `.prefix -> str` (`spike/<run_id>/`)
    - methods `.tags() -> list[dict]`, `.name(suffix: str = "") -> str` and `.record(kind: str, name: str) -> None`
  - `sm.new_run(item: str, read_only: bool = False) -> sm.Run`
  - Pytest marker `aws`: such tests run only when `GPUBOX_SPIKE=1`.

- [ ] **Step 1: Add the AWS profiles** to `~/.gpubox-test/aws-config`, a test-only file. `~/.aws/config` stays untouched, because writing it was declined on 2026-10-11. The file holds `<retired admin profile>`, `<retired read-only profile>` (read-only) and `<EKS test profile>`, each as `credential_process = <your credential helper> --account=<id> --role=<admin-role> --format=json` with `region = us-east-1`.

Run: `export AWS_CONFIG_FILE=~/.gpubox-test/aws-config; for p in <retired admin profile> <retired read-only profile> <EKS test profile>; do aws sts get-caller-identity --profile $p --query Arn --output text; done`
Expected: two ARNs in <retired-account>, then one in <eks-test-account>. `sm._boto()` loads the same file through botocore's `config_file` variable (path override: `GPUBOX_TEST_AWS_CONFIG`). The reaper does the same.

- [ ] **Step 2: Create `pyproject.toml` and ignore the venv**

```toml
[project]
name = "gpubox"
version = "0.0.0"
description = "Agent-driven ML deploys into your own AWS account"
requires-python = ">=3.10"
dependencies = []

[dependency-groups]
spike = [
  "boto3>=1.43",
  "huggingface_hub>=1.0",
  "pytest>=8",
  "cfn-lint>=1",
]

[tool.pytest.ini_options]
markers = ["aws: runs against the real AWS test account (needs GPUBOX_SPIKE=1)"]
testpaths = ["tests"]
```

Run: `grep -qx '.venv/' .gitignore || echo '.venv/' >> .gitignore; uv sync --group spike`
Expected: it resolves and creates `.venv/`.

- [ ] **Step 3: Write the failing test `tests/spike/test_pin.py`.** Also create empty `tests/__init__.py` and `tests/spike/__init__.py`.

```python
import pytest

from tests.spike import sm


@pytest.mark.aws
def test_session_pins_test_account():
    s = sm.session()
    assert s.client("sts").get_caller_identity()["Account"] == sm.ACCOUNT
    assert s.region_name == sm.REGION


@pytest.mark.aws
def test_identity_pin_refuses_other_account():
    with pytest.raises(RuntimeError, match="identity pin failed"):
        sm.session(profile="<EKS test profile>")


@pytest.mark.aws
def test_session_credentials_are_refreshable():
    creds = sm.session()._session.get_credentials()
    assert type(creds).__name__ == "RefreshableCredentials"


def test_run_names_fit_sagemaker_limits():
    run = sm.Run(run_id="m0a-3fa9c2", session=None)
    assert run.app == "test-m0a-3fa9c2"
    assert run.name("endpoint-config-x") == "gpubox-m0a-3fa9c2-endpoint-config-x"
    assert {"Key": "gpubox:app", "Value": "test-m0a-3fa9c2"} in run.tags()
    assert run.prefix == "spike/m0a-3fa9c2/"
    with pytest.raises(ValueError):
        run.name("x" * 60)
```

- [ ] **Step 4: Run it to see it fail**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_pin.py -v`
Expected: FAIL with `ImportError` for `tests.spike.sm`.

- [ ] **Step 5: Write `tests/spike/conftest.py` and `tests/spike/sm.py`**

```python
# tests/spike/conftest.py
import fcntl
import os
from pathlib import Path

import pytest

LOCK = Path.home() / ".gpubox-spike.lock"


def pytest_collection_modifyitems(config, items):
    if os.environ.get("GPUBOX_SPIKE") == "1":
        return
    skip = pytest.mark.skip(reason="real AWS test: set GPUBOX_SPIKE=1")
    for item in items:
        if "aws" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def aws_lock(request):
    """Run real AWS tests one at a time across processes."""
    if "aws" not in request.keywords:
        yield
        return
    with open(LOCK, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
```

```python
# tests/spike/sm.py
"""Plain-boto3 helpers for the M0 spike. Imports nothing from gpubox."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import boto3

ACCOUNT = "<retired-account>"
REGION = "us-east-1"
ADMIN_PROFILE = "<retired admin profile>"
RO_PROFILE = "<retired read-only profile>"


def session(read_only: bool = False, profile: str | None = None) -> boto3.Session:
    name = profile or (RO_PROFILE if read_only else ADMIN_PROFILE)
    s = boto3.Session(profile_name=name, region_name=REGION)
    account = s.client("sts").get_caller_identity()["Account"]
    if account != ACCOUNT:
        raise RuntimeError(f"identity pin failed: profile {name} is account {account}, want {ACCOUNT}")
    return s


@dataclass
class Run:
    run_id: str
    session: boto3.Session | None
    created: list[tuple[str, str]] = field(default_factory=list)

    @property
    def app(self) -> str:
        return f"test-{self.run_id}"

    @property
    def prefix(self) -> str:
        return f"spike/{self.run_id}/"

    def tags(self) -> list[dict]:
        return [
            {"Key": "gpubox:app", "Value": self.app},
            {"Key": "gpubox:deployment", "Value": self.run_id},
            {"Key": "gpubox:version", "Value": "spike"},
        ]

    def name(self, suffix: str = "") -> str:
        n = f"gpubox-{self.run_id}" + (f"-{suffix}" if suffix else "")
        if len(n) > 63:
            raise ValueError(f"name too long for SageMaker: {n}")
        return n

    def record(self, kind: str, name: str) -> None:
        self.created.append((kind, name))


def new_run(item: str, read_only: bool = False) -> Run:
    return Run(run_id=f"m0{item}-{secrets.token_hex(3)}", session=session(read_only=read_only))
```

- [ ] **Step 6: Run it to see it pass**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_pin.py -v`
Expected: 4 passed.

- [ ] **Step 7: Write `docs/verification.md` (tiers, credentials, account pin)**

```markdown
# Testing

Real systems only: no mocks, no moto, no botocore Stubber (working-rules, 2026-10-11).

## Tiers
- **T0 offline:** pure logic (renderers, hashing, schemas). Run with `uv run pytest -m "not aws"`.
- **T1 network, no AWS:** real Hugging Face Hub calls, local Ray Serve, local k3d.
- **T2 desktop with your credential helper:** real AWS tests, marked `aws`. Run with `GPUBOX_SPIKE=1` (M0) or `GPUBOX_T2=1` (later milestones).

## Credentials and the account pin
- **Profiles** in `~/.aws/config` are `credential_process` profiles that refresh on their own (human-approved 2026-10-11):
  - `<retired admin profile>` (admin) and `<retired read-only profile>` (read-only) for <retired-account>
  - `<EKS test profile>` for <eks-test-account>

  Tests never use or switch the `default` profile.
- **Account pin:** every session checks `sts get-caller-identity` and refuses any other account before its first call.
- **One at a time:** real AWS tests run one at a time behind `~/.gpubox-spike.lock`.
```

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml uv.lock .gitignore tests/__init__.py tests/spike/__init__.py tests/spike/conftest.py tests/spike/sm.py tests/spike/test_pin.py docs/verification.md
git commit -m "M0: spike harness, test-account profiles and identity pin"
```

---

### Task 2: Step 0, the read-only quota check

**Files:**
- Create: `tests/spike/test_step0_quotas.py`, `docs/spikes/m0/step0-quotas.json`

**Interfaces:**
- Consumes: `sm.session(read_only=True)`
- Produces: `docs/spikes/m0/step0-quotas.json`, shaped `{"checked_at", "account", "region", "quotas": {"<instance>": {"quota_code", "name", "value", "in_use", "source"}}}`. Task 13 reads it.

- [ ] **Step 1: Write the test**

```python
import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/step0-quotas.json")
TYPES = ["ml.c7i.xlarge", "ml.c6i.xlarge", "ml.g6.xlarge"]


def _quota(sq, instance: str) -> dict:
    want = f"{instance} for endpoint usage"
    for op, source in (("list_service_quotas", "applied"), ("list_aws_default_service_quotas", "default")):
        for page in sq.get_paginator(op).paginate(ServiceCode="sagemaker"):
            for q in page["Quotas"]:
                if q["QuotaName"] == want:
                    return {"quota_code": q["QuotaCode"], "name": want, "value": q["Value"], "source": source}
    return {"quota_code": None, "name": want, "value": None, "source": None}


def _in_use(smc, instance: str) -> int:
    n = 0
    for page in smc.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            d = smc.describe_endpoint(EndpointName=ep["EndpointName"])
            cfg = smc.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            types = {pv["VariantName"]: pv.get("InstanceType") for pv in cfg["ProductionVariants"]}
            for v in d.get("ProductionVariants", []):
                if types.get(v["VariantName"]) == instance:
                    n += v.get("CurrentInstanceCount", 0)
    return n


@pytest.mark.aws
def test_step0_quotas():
    s = sm.session(read_only=True)
    sq, smc = s.client("service-quotas"), s.client("sagemaker")
    result = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "account": sm.ACCOUNT, "region": sm.REGION, "quotas": {}}
    for t in TYPES:
        result["quotas"][t] = {**_quota(sq, t), "in_use": _in_use(smc, t)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    assert all(q["quota_code"] for q in result["quotas"].values()), result
```

- [ ] **Step 2: Run it**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_step0_quotas.py -v`
Expected: PASS, with both quotas written to `docs/spikes/m0/step0-quotas.json`.

- [ ] **Step 3: Act on the values.** If any quota's `value - in_use` is below 1:
  - Tell the human now. Give the quota code and the link `https://console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas/<quota_code>`.
  - If `ml.g6.xlarge` is short, mark (c) and (e) "blocked: quota".
  - If `ml.c7i.xlarge` is short, mark every CPU item blocked.
  - Never file the increase yourself.

- [ ] **Step 4: Commit**

```bash
git add tests/spike/test_step0_quotas.py docs/spikes/m0/step0-quotas.json
git commit -m "M0 step 0: record SageMaker endpoint quotas"
```

---

### Task 3: (removed)

The human dropped the budget on 2026-10-11 ("aws should already have alerting, it is redundant"). No budgets, emails or notifications are created by tests.

---

### Task 4: One draft bootstrap stack (bucket, operator role, runtime role), linted and deployed as a fixture

The human simplified this on 2026-10-11. The first instruction was "simplify it more for role to operate like deploy, observe, pull image, s3 etc can just be 1". The second was "avoid multiple cloudformation if it is unnecessary". So there's one stack. The human later clarified operation vs runtime roles: "agent should be able to trigger script to deploy or update model. but when the model is running in aws, it should have right role". So the stack holds two roles: `gpubox` (the operator) and `gpubox-runtime`.

**Files:**
- Create: `src/gpubox/bootstrap/gpubox.yaml`, `tests/spike/test_bootstrap.py`
- Modify: `tests/spike/sm.py` (add `STACK`, `stack_outputs`)

**Interfaces:**
- Consumes: `sm.session()`
- Produces:
  - Stack `gpubox`, holding:
    - the bucket `gpubox-<acct>-<region>`: private, TLS-only, with a 2-day expiry on `spike/`
    - `gpubox`, the operator role: trusted by `DeployPrincipals` (optional MFA). Humans and agents use it through the CLI, behind consent, to deploy, update, observe, invoke and scale. Writes are scoped to `gpubox-*` names and the `gpubox:app` tag. It may PassRole only `gpubox-runtime`.
    - `gpubox-runtime`, the SageMaker execution role: trusted by `sagemaker.amazonaws.com` only. It reads the bucket, pulls DLC images, and writes logs and metrics. Nothing else.
  - Params `DeployPrincipals`, `RequireMfa`, `AllowedRegions`, `BedrockModelArns`. Outputs `RoleArn`, `RuntimeRoleArn`, `BucketName`, `BootstrapVersion`.
  - `sm.STACK = "gpubox"` and `sm.stack_outputs(s: boto3.Session) -> dict[str, str]`.

- [ ] **Step 1: Write `src/gpubox/bootstrap/gpubox.yaml`.** It's in the repo as built. It contains the bucket and bucket policy from above, plus `RuntimeRole` (`gpubox-runtime`: `ReadArtifacts`, `PullImages`, `PullDlcImages`, `Logs`, `Metrics`) and `Role` (`gpubox`, the operator), whose statements are:
  - `CreateOnlyNamedAndTagged`
  - `TagOnlyOwnNames`
  - `ChangeOnlyOwnNamedTagged` (deletes, updates, invoke)
  - `Reads`
  - `PassOnlyRuntimeRole`
  - `AutoscalingServiceLinkedRole`
  - `Scaling`
  - `AlarmsOwnNames`
  - `LogsOwnNames`
  - `Artifacts` (this bucket only)
  - an optional `Bedrock`

- [ ] **Step 2: Lint**

Run: `uv run --group spike cfn-lint src/gpubox/bootstrap/gpubox.yaml`
Expected: exit 0. Don't use YAML aliases, because CloudFormation rejects them (W1101).

- [ ] **Step 3: Write the failing test `tests/spike/test_bootstrap.py`**

```python
import pytest

from tests.spike import sm


@pytest.mark.aws
def test_bootstrap_stack_exists_with_outputs():
    out = sm.stack_outputs(sm.session(read_only=True))
    for k in ("RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion"):
        assert out.get(k), f"missing output {k}"
    assert out["BucketName"] == f"gpubox-{sm.ACCOUNT}-{sm.REGION}"
    assert out["RoleArn"] == f"arn:aws:iam::{sm.ACCOUNT}:role/gpubox"
    assert out["RuntimeRoleArn"] == f"arn:aws:iam::{sm.ACCOUNT}:role/gpubox-runtime"


@pytest.mark.aws
def test_bucket_is_private():
    s = sm.session(read_only=True)
    bucket = sm.stack_outputs(s)["BucketName"]
    pab = s.client("s3").get_public_access_block(Bucket=bucket)["PublicAccessBlockConfiguration"]
    assert all(pab.values()), pab
```

```python
# tests/spike/sm.py
STACK = "gpubox"  # one stack: the bucket and the single gpubox role


def stack_outputs(s: boto3.Session) -> dict[str, str]:
    stack = s.client("cloudformation").describe_stacks(StackName=STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}
```

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_bootstrap.py -v`
Expected: FAIL with `Stack with id gpubox does not exist`.

- [ ] **Step 4: Check that the role name is free, then deploy as a tagged fixture (admin)**

```bash
export AWS_CONFIG_FILE=~/.gpubox-test/aws-config AWS_PROFILE=<retired admin profile> AWS_REGION=us-east-1
aws iam get-role --role-name gpubox   # expect NoSuchEntity; if it exists, stop and ask
aws cloudformation deploy --stack-name gpubox --template-file src/gpubox/bootstrap/gpubox.yaml \
  --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides DeployPrincipals=arn:aws:iam::<account-id>:role/<admin-role> \
  --tags gpubox:app=test-fixtures gpubox:version=spike
```

(In zsh, use env vars, not a `$P` string of flags, because zsh doesn't word-split variables.)
Expected: `Successfully created/updated stack - gpubox`.

- [ ] **Step 5: Run the tests to see them pass, then commit**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_bootstrap.py -v`
Expected: 2 passed.

```bash
git add src/gpubox/bootstrap/gpubox.yaml tests/spike/test_bootstrap.py tests/spike/sm.py
git commit -m "M0: one draft bootstrap stack (bucket + single gpubox role) as a fixture"
```

---

### Task 5: Standalone reaper, SageMaker helpers and the reaper doc

**Files:**
- Create: `tests/reaper/__init__.py` (empty), `tests/reaper/reap.py`, `tests/spike/test_reaper.py`
- Modify: `tests/spike/sm.py` (create, wait, invoke, staging, logs and teardown helpers), `docs/verification.md` (reaper section)

**Interfaces:**
- Consumes: `sm.session()`, `sm.Run`, `sm.stack_outputs()`
- Produces:
  - **Reaper:**
    - `reap.ORDER: list[str]`
    - `reap.find(s: boto3.Session, run_id: str | None, include_fixtures: bool = False) -> list[dict]`, returning items shaped `{"kind", "name", "arn"}`, sorted by `ORDER`
    - `reap.reap(s, items: list[dict], apply: bool) -> list[dict]`, returning the items still present (empty means clean)
    - CLI: `python -m tests.reaper.reap (--run ID | --all-test) [--include-fixtures] [--apply]`. It only lists unless given `--apply`.
  - **Image:** `sm.image(key: str) -> str`
  - **Create:**
    - `sm.create_model(run, suffix, image_uri, env=None, data=None, extra=None, role_arn=None) -> str`
    - `sm.create_endpoint_config(run, instance_type, ami=None, suffix="cfg") -> str`
    - `sm.create_endpoint(run, config) -> str`
    - `sm.create_ic(run, endpoint, model, cpus, memory_mb, gpus=0, copies=1, startup_s=1800, suffix="") -> str`
  - **Wait:**
    - `sm.wait_endpoint(run, name, deadline_s=1800) -> float`
    - `sm.wait_ic(run, name, deadline_s) -> dict` (`{"seconds", "copies"}`)
    - `sm.ic_copies(run, ic) -> int`
  - **Invoke:** `sm.invoke(run, endpoint, ic, body, content_type="application/json", attrs=None) -> tuple[int, bytes, dict]`
  - **Staging:**
    - `sm.stage(run, repo, revision, allow=None) -> str` (an `s3://` prefix under the `weights/` fixture cache)
    - `sm.upload_bundle(run, app_dir) -> str` (an `s3://` object URI under `spike/<run_id>/`)
  - **Logs:** `sm.tail_logs(run, ic, lines=50) -> str`
  - **Teardown:** `sm.teardown(run) -> list[dict]`, which merges the reaper's findings with `run.created`, reaps them, and returns the leftovers

- [ ] **Step 1: Write the reaper `tests/reaper/reap.py`.** It's standalone: no imports from `tests.spike` or `gpubox`.

```python
"""Standalone reaper for gpubox test resources. Imports nothing from gpubox or tests.spike.

Finds resources tagged gpubox:app=test-* in the pinned test account (by the tagging API, then by
a gpubox-<run> name sweep confirmed by tags), deletes them in the spec's teardown order, and
verifies each is gone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import boto3
import botocore.session
from botocore.exceptions import ClientError

ACCOUNT, REGION, PROFILE = "<retired-account>", "us-east-1", "<retired admin profile>"
ORDER = ["scalable-target", "alarm", "inference-component", "endpoint", "endpoint-config", "model", "log-group", "s3-prefix"]
DIM = "sagemaker:inference-component:DesiredCopyCount"
DEADLINE_S = 900
LISTS = [
    ("inference-component", "list_inference_components", "InferenceComponents", "InferenceComponentName", "InferenceComponentArn"),
    ("endpoint", "list_endpoints", "Endpoints", "EndpointName", "EndpointArn"),
    ("endpoint-config", "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName", "EndpointConfigArn"),
    ("model", "list_models", "Models", "ModelName", "ModelArn"),
]


AWS_CONFIG = Path(os.environ.get("GPUBOX_TEST_AWS_CONFIG", Path.home() / ".gpubox-test" / "aws-config"))


def _session() -> boto3.Session:
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(AWS_CONFIG))
    s = boto3.Session(botocore_session=bs, profile_name=PROFILE, region_name=REGION)
    acct = s.client("sts").get_caller_identity()["Account"]
    if acct != ACCOUNT:
        raise SystemExit(f"identity pin failed: {acct} != {ACCOUNT}")
    return s


def _wanted(app: str, run_id: str | None, include_fixtures: bool) -> bool:
    if not app.startswith("test-"):
        return False
    if app == "test-fixtures":
        return include_fixtures
    return run_id is None or app == f"test-{run_id}"


def _classify(arn: str) -> tuple[str | None, str]:
    if ":sagemaker:" in arn:
        kind, _, name = arn.split(":", 5)[5].partition("/")
        return (kind if kind in ("inference-component", "endpoint", "endpoint-config", "model") else None), name
    if ":cloudwatch:" in arn and ":alarm:" in arn:
        return "alarm", arn.split(":alarm:", 1)[1]
    return None, arn


def _by_tags(s, run_id, include_fixtures) -> list[dict]:
    items = []
    tagging = s.client("resourcegroupstaggingapi")
    for page in tagging.get_paginator("get_resources").paginate(TagFilters=[{"Key": "gpubox:app"}]):
        for r in page["ResourceTagMappingList"]:
            tags = {t["Key"]: t["Value"] for t in r["Tags"]}
            if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
                kind, name = _classify(r["ResourceARN"])
                if kind:
                    items.append({"kind": kind, "name": name, "arn": r["ResourceARN"]})
    return items


def _by_name(s, run_id, include_fixtures) -> list[dict]:
    smc, cw = s.client("sagemaker"), s.client("cloudwatch")
    needle = f"gpubox-{run_id}" if run_id else "gpubox-"
    items = []
    for kind, op, key, name_key, arn_key in LISTS:
        for page in smc.get_paginator(op).paginate(NameContains=needle):
            for r in page[key]:
                if not r[name_key].startswith(needle):
                    continue
                tags = {t["Key"]: t["Value"] for t in smc.list_tags(ResourceArn=r[arn_key]).get("Tags", [])}
                if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
                    items.append({"kind": kind, "name": r[name_key], "arn": r[arn_key]})
    for page in cw.get_paginator("describe_alarms").paginate(AlarmNamePrefix=needle):
        for a in page["MetricAlarms"]:
            tags = {t["Key"]: t["Value"] for t in cw.list_tags_for_resource(ResourceARN=a["AlarmArn"])["Tags"]}
            if _wanted(tags.get("gpubox:app", ""), run_id, include_fixtures):
                items.append({"kind": "alarm", "name": a["AlarmName"], "arn": a["AlarmArn"]})
    return items


def find(s: boto3.Session, run_id: str | None, include_fixtures: bool = False) -> list[dict]:
    items = _by_tags(s, run_id, include_fixtures) + _by_name(s, run_id, include_fixtures)
    names = {i["name"] for i in items if i["kind"] in ("inference-component", "endpoint")}
    aas = s.client("application-autoscaling")
    for page in aas.get_paginator("describe_scalable_targets").paginate(ServiceNamespace="sagemaker"):
        for t in page["ScalableTargets"]:
            rid = t["ResourceId"]
            if rid.startswith("inference-component/") and rid.split("/", 1)[1] in names:
                items.append({"kind": "scalable-target", "name": rid, "arn": t.get("ScalableTargetARN", rid)})
    logs = s.client("logs")
    for prefix in ("/aws/sagemaker/Endpoints/gpubox-", "/aws/sagemaker/InferenceComponents/gpubox-"):
        for page in logs.get_paginator("describe_log_groups").paginate(logGroupNamePrefix=prefix):
            for g in page["logGroups"]:
                if g["logGroupName"].rsplit("/", 1)[1] in names:
                    items.append({"kind": "log-group", "name": g["logGroupName"], "arn": g["arn"]})
    bucket = f"gpubox-{ACCOUNT}-{REGION}"
    prefixes = [f"spike/{run_id}/" if run_id else "spike/"] + (["weights/"] if include_fixtures and not run_id else [])
    for prefix in prefixes:
        try:
            if s.client("s3").list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("KeyCount"):
                items.append({"kind": "s3-prefix", "name": f"s3://{bucket}/{prefix}", "arn": f"arn:aws:s3:::{bucket}/{prefix}"})
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchBucket":
                raise
    unique = {(i["kind"], i["name"]): i for i in items}
    return sorted(unique.values(), key=lambda i: ORDER.index(i["kind"]))


def _delete(s: boto3.Session, item: dict) -> None:
    k, n = item["kind"], item["name"]
    smc = s.client("sagemaker")
    if k == "scalable-target":
        aas = s.client("application-autoscaling")
        for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=n)["ScalingPolicies"]:
            aas.delete_scaling_policy(PolicyName=p["PolicyName"], ServiceNamespace="sagemaker", ResourceId=n,
                                      ScalableDimension=p["ScalableDimension"])
        for a in aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=n)["ScheduledActions"]:
            aas.delete_scheduled_action(ServiceNamespace="sagemaker", ScheduledActionName=a["ScheduledActionName"],
                                        ResourceId=n, ScalableDimension=a["ScalableDimension"])
        aas.deregister_scalable_target(ServiceNamespace="sagemaker", ResourceId=n, ScalableDimension=DIM)
    elif k == "alarm":
        s.client("cloudwatch").delete_alarms(AlarmNames=[n])
    elif k == "inference-component":
        smc.delete_inference_component(InferenceComponentName=n)
    elif k == "endpoint":
        smc.delete_endpoint(EndpointName=n)
    elif k == "endpoint-config":
        smc.delete_endpoint_config(EndpointConfigName=n)
    elif k == "model":
        smc.delete_model(ModelName=n)
    elif k == "log-group":
        s.client("logs").delete_log_group(logGroupName=n)
    elif k == "s3-prefix":
        bucket, prefix = n[5:].split("/", 1)
        s3 = s.client("s3")
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": keys, "Quiet": True})


def _gone(s: boto3.Session, item: dict) -> bool:
    k, n = item["kind"], item["name"]
    smc = s.client("sagemaker")
    if k == "alarm":
        return not s.client("cloudwatch").describe_alarms(AlarmNames=[n])["MetricAlarms"]
    if k == "scalable-target":
        return not s.client("application-autoscaling").describe_scalable_targets(
            ServiceNamespace="sagemaker", ResourceIds=[n])["ScalableTargets"]
    if k == "log-group":
        groups = s.client("logs").describe_log_groups(logGroupNamePrefix=n)["logGroups"]
        return not any(g["logGroupName"] == n for g in groups)
    if k == "s3-prefix":
        bucket, prefix = n[5:].split("/", 1)
        return not s.client("s3").list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("KeyCount")
    describe = {"inference-component": ("describe_inference_component", "InferenceComponentName"),
                "endpoint": ("describe_endpoint", "EndpointName"),
                "endpoint-config": ("describe_endpoint_config", "EndpointConfigName"),
                "model": ("describe_model", "ModelName")}[k]
    try:
        getattr(smc, describe[0])(**{describe[1]: n})
        return False
    except ClientError as e:
        return "Could not find" in e.response["Error"].get("Message", "")


def reap(s: boto3.Session, items: list[dict], apply: bool) -> list[dict]:
    if not apply:
        return items
    for item in items:
        t0 = time.time()
        while time.time() - t0 < DEADLINE_S and not _gone(s, item):
            try:
                _delete(s, item)
            except ClientError as e:  # e.g. endpoint still Updating; retried next poll
                item["delete_error"] = f'{e.response["Error"]["Code"]}: {e.response["Error"].get("Message", "")[:200]}'
            time.sleep(15)
    return [i for i in items if not _gone(s, i)]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--all-test", action="store_true")
    ap.add_argument("--include-fixtures", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    s = _session()
    items = find(s, a.run, a.include_fixtures)
    left = reap(s, items, a.apply)
    print(json.dumps({"found": items, "left": left if a.apply else None}, indent=2, default=str))
    return 1 if (a.apply and left) else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Write the failing `tests/spike/test_reaper.py`.** A Model, an alarm and an S3 object are free resources.

```python
import pytest

from tests.reaper import reap
from tests.spike import sm

RAY_CPU_TAG = "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray:serve-ml-sagemaker-cpu-v1"


def test_reaper_never_touches_non_test_apps():
    assert reap._wanted("test-m0a-123456", None, False)
    assert not reap._wanted("test-fixtures", None, False)
    assert reap._wanted("test-fixtures", None, True)
    assert not reap._wanted("gliner2-base-v1", None, False)
    assert not reap._wanted("test-m0a-123456", "m0b-999999", False)


@pytest.mark.aws
def test_reaper_deletes_tagged_model_alarm_and_prefix():
    run = sm.new_run("r")
    bucket = sm.stack_outputs(run.session)["BucketName"]
    run.session.client("s3").put_object(Bucket=bucket, Key=run.prefix + "x.txt", Body=b"x")
    sm.create_model(run, "model", RAY_CPU_TAG,
                    data={"S3Uri": f"s3://{bucket}/{run.prefix}", "S3DataType": "S3Prefix", "CompressionType": "None"})
    run.session.client("cloudwatch").put_metric_alarm(
        AlarmName=run.name("alarm"), MetricName="NoCapacityInvocationFailures", Namespace="AWS/SageMaker",
        Statistic="Maximum", Period=60, EvaluationPeriods=1, Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold", Tags=run.tags())
    found = reap.find(run.session, run.run_id)
    assert {i["kind"] for i in found} >= {"model", "alarm", "s3-prefix"}, found
    assert reap.reap(run.session, found, apply=True) == []
    assert reap.find(run.session, run.run_id) == []


@pytest.mark.aws
def test_reaper_name_sweep_finds_untagged_lag():
    run = sm.new_run("r")
    sm.create_model(run, "model", RAY_CPU_TAG)
    swept = reap._by_name(run.session, run.run_id, False)
    assert [(i["kind"], i["name"]) for i in swept] == [("model", run.name("model"))]
    assert sm.teardown(run) == []


@pytest.mark.aws
def test_teardown_runs_on_failure():
    run = sm.new_run("r")
    with pytest.raises(RuntimeError):
        try:
            sm.create_model(run, "model", RAY_CPU_TAG)
            raise RuntimeError("simulated test failure after a create")
        finally:
            left = sm.teardown(run)
    assert left == []
    assert reap.find(run.session, run.run_id) == []
```

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_reaper.py -v`
Expected: the T0 test passes. The AWS tests FAIL with `AttributeError: module 'tests.spike.sm' has no attribute 'create_model'`.

- [ ] **Step 3: Add the helpers to `tests/spike/sm.py`.** Every create records into `run.created`, and `teardown` reaps the union of the reaper's findings and `run.created`.

```python
# append to tests/spike/sm.py
import io
import json
import tarfile
import tempfile
import time
from pathlib import Path

from botocore.exceptions import ClientError

IMAGES = Path(__file__).with_name("images.json")


def image(key: str) -> str:
    return json.loads(IMAGES.read_text())[key]["uri"]


def _bucket(run: Run) -> str:
    return stack_outputs(run.session)["BucketName"]


def create_model(run: Run, suffix: str, image_uri: str, env: dict | None = None, data: dict | None = None,
                 extra: list[dict] | None = None, role_arn: str | None = None) -> str:
    name = run.name(suffix)
    container: dict = {"Image": image_uri, "Environment": env or {}}
    if data:
        container["ModelDataSource"] = {"S3DataSource": data}
    if extra:
        container["AdditionalModelDataSources"] = extra
    run.session.client("sagemaker").create_model(
        ModelName=name, ExecutionRoleArn=role_arn or stack_outputs(run.session)["RoleArn"],
        PrimaryContainer=container, Tags=run.tags())
    run.record("model", name)
    return name


def create_endpoint_config(run: Run, instance_type: str, ami: str | None = None, suffix: str = "cfg") -> str:
    name = run.name(suffix)
    variant = {
        "VariantName": "AllTraffic", "InstanceType": instance_type, "InitialInstanceCount": 1,
        "ManagedInstanceScaling": {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 1,
                                   "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"}},
        "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
    }
    if ami:
        variant["InferenceAmiVersion"] = ami
    run.session.client("sagemaker").create_endpoint_config(
        EndpointConfigName=name, ExecutionRoleArn=stack_outputs(run.session)["RoleArn"],
        ProductionVariants=[variant], Tags=run.tags())
    run.record("endpoint-config", name)
    return name


def create_endpoint(run: Run, config: str) -> str:
    name = run.name()
    run.session.client("sagemaker").create_endpoint(EndpointName=name, EndpointConfigName=config, Tags=run.tags())
    run.record("endpoint", name)
    return name


def wait_endpoint(run: Run, name: str, deadline_s: int = 1800) -> float:
    smc, t0 = run.session.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_endpoint(EndpointName=name)
        if d["EndpointStatus"] == "InService":
            return round(time.time() - t0, 1)
        if d["EndpointStatus"] == "Failed":
            raise RuntimeError(f"endpoint failed: {d.get('FailureReason')}")
        time.sleep(15)
    raise TimeoutError(f"endpoint {name} not InService after {deadline_s}s")


def create_ic(run: Run, endpoint: str, model: str, cpus: float, memory_mb: int, gpus: int = 0,
              copies: int = 1, startup_s: int = 1800, suffix: str = "") -> str:
    name = run.name(suffix)
    req = {"NumberOfCpuCoresRequired": cpus, "MinMemoryRequiredInMb": memory_mb}
    if gpus:
        req["NumberOfAcceleratorDevicesRequired"] = gpus
    run.session.client("sagemaker").create_inference_component(
        InferenceComponentName=name, EndpointName=endpoint, VariantName="AllTraffic",
        Specification={"ModelName": model, "ComputeResourceRequirements": req,
                       "StartupParameters": {"ModelDataDownloadTimeoutInSeconds": startup_s,
                                             "ContainerStartupHealthCheckTimeoutInSeconds": startup_s}},
        RuntimeConfig={"CopyCount": copies}, Tags=run.tags())
    run.record("inference-component", name)
    return name


def wait_ic(run: Run, name: str, deadline_s: int) -> dict:
    smc, t0 = run.session.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_inference_component(InferenceComponentName=name)
        if d["InferenceComponentStatus"] == "InService":
            return {"seconds": round(time.time() - t0, 1), "copies": d["RuntimeConfig"]["CurrentCopyCount"]}
        if d["InferenceComponentStatus"] == "Failed":
            raise RuntimeError(f"IC failed: {d.get('FailureReason')}\n{tail_logs(run, name)}")
        time.sleep(15)
    raise TimeoutError(f"IC {name} not InService after {deadline_s}s\n{tail_logs(run, name)}")


def ic_copies(run: Run, ic: str) -> int:
    d = run.session.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
    return d["RuntimeConfig"]["CurrentCopyCount"]


def invoke(run: Run, endpoint: str, ic: str, body, content_type: str = "application/json",
           attrs: str | None = None) -> tuple[int, bytes, dict]:
    rt = run.session.client("sagemaker-runtime")
    payload = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    kw = {"EndpointName": endpoint, "InferenceComponentName": ic, "Body": payload, "ContentType": content_type}
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
        return 200, r["Body"].read(), {k: v for k, v in r.items() if k != "Body"}
    except ClientError as e:
        err = e.response["Error"]
        return e.response["ResponseMetadata"]["HTTPStatusCode"], err.get("Message", "").encode(), err


def stage(run: Run, repo: str, revision: str, allow: list[str] | None = None) -> str:
    """Stage HF weights into the content-addressed weights/ fixture cache; the manifest is written last."""
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(repo, revision=revision).sha
    bucket, s3 = _bucket(run), run.session.client("s3")
    prefix = f"weights/{repo.replace('/', '--')}/{sha}/"
    try:
        s3.head_object(Bucket=bucket, Key=prefix + "gpubox-manifest.json")
        return f"s3://{bucket}/{prefix}"
    except ClientError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(snapshot_download(repo, revision=sha, local_dir=tmp, allow_patterns=allow))
        files = [p for p in local.rglob("*") if p.is_file() and ".cache" not in p.parts]
        for p in files:
            s3.upload_file(str(p), bucket, prefix + p.relative_to(local).as_posix(),
                           ExtraArgs={"Tagging": "gpubox:app=test-fixtures"})
        manifest = {"repo": repo, "sha": sha, "files": sorted(p.relative_to(local).as_posix() for p in files)}
        s3.put_object(Bucket=bucket, Key=prefix + "gpubox-manifest.json", Body=json.dumps(manifest).encode(),
                      Tagging="gpubox:app=test-fixtures")
    return f"s3://{bucket}/{prefix}"


def upload_bundle(run: Run, app_dir: Path) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(Path(app_dir).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p, arcname=p.relative_to(app_dir).as_posix())
    bucket, key = _bucket(run), run.prefix + "bundle.tar.gz"
    run.session.client("s3").put_object(Bucket=bucket, Key=key, Body=buf.getvalue())
    run.record("s3-prefix", f"s3://{bucket}/{run.prefix}")
    return f"s3://{bucket}/{key}"


def tail_logs(run: Run, ic: str, lines: int = 50) -> str:
    logs, out = run.session.client("logs"), []
    for group in (f"/aws/sagemaker/InferenceComponents/{ic}", f"/aws/sagemaker/Endpoints/{run.name()}"):
        try:
            out += [f"[{group}] {e['message'].rstrip()}" for e in logs.filter_log_events(logGroupName=group, limit=lines)["events"]]
        except ClientError:
            continue
    return "\n".join(out[-lines:])


def teardown(run: Run) -> list[dict]:
    """Reap everything this run created (reaper findings plus run.created), in the spec's order."""
    from tests.reaper import reap as reaper
    items = reaper.find(run.session, run.run_id)
    seen = {(i["kind"], i["name"]) for i in items}
    items += [{"kind": k, "name": n, "arn": n} for k, n in run.created if (k, n) not in seen]
    items.sort(key=lambda i: reaper.ORDER.index(i["kind"]))
    return reaper.reap(run.session, items, apply=True)
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_reaper.py -v`
Expected: 4 passed.

If `CreateModel` without `ModelDataSource` is rejected for this image, pass the first test's `data=` in the other two as well (upload an `x.txt` first), and re-run.

- [ ] **Step 5: Add the reaper section to `docs/verification.md`**

```markdown
## Reaper
- **Commands:**
  - `python -m tests.reaper.reap --run <run_id>` lists what a run left. Add `--apply` to delete it and verify.
  - `--all-test` covers every `gpubox:app=test-*` resource except `test-fixtures`.
  - `--include-fixtures` adds the fixtures, and is used only when a milestone ends.
- **Standalone:** it imports nothing from `gpubox` or `tests/spike`, and it pins account <retired-account> and us-east-1 before any call.
- **Finding:** it uses the Resource Groups Tagging API, plus a name sweep (`gpubox-<run>*` models, endpoint configs, endpoints, ICs and alarms). A name match is deleted only when its tags confirm `gpubox:app=test-*`. Scalable targets and log groups are matched to the IC and endpoint names it found.
- **Delete order** (spec section 4):
  1. scalable targets (their policies and scheduled actions first)
  2. alarms
  3. inference components
  4. endpoints
  5. endpoint configs
  6. models
  7. log groups
  8. `spike/<run>/` S3 objects
- **Verify:** it retries each delete on every poll until Describe says "Could not find", for up to 15 minutes.
- **In every spike test:** the test calls `sm.teardown(run)` in `finally`, and fails if anything is left.
- **Backstop:** the bucket expires `spike/` objects after 2 days.
- **Fixtures** (`gpubox:app=test-fixtures`) stay until a milestone ends (human-approved, 2026-10-11): the `weights/` cache and the `gpubox` stack.
```

- [ ] **Step 6: Commit**

```bash
git add tests/reaper tests/spike/sm.py tests/spike/test_reaper.py docs/verification.md
git commit -m "M0: standalone reaper and spike create/wait/teardown helpers"
```

---

### Task 6: Pin the DLC images by digest

**Files:**
- Create: `tests/spike/test_images.py`, `tests/spike/images.json`

**Interfaces:**
- Consumes: `sm.session()`
- Produces: `tests/spike/images.json`, which maps `ray-cpu`, `ray-cuda`, `vllm` and `tei-cpu` to `{"uri", "digest", "tag", "catalog"}`. `uri` is digest-pinned (`<registry>/<repo>@sha256:...`), and `sm.image(key)` reads it.

Tags were read from the DLC catalog on 2026-10-11 (`aws/deep-learning-containers` `docs/src/data/`):
- `ray/2.59-cpu-sagemaker.yml`: `serve-ml-sagemaker-cpu-v1`
- `ray/2.59-gpu-sagemaker.yml`: `serve-ml-sagemaker-cuda-v1` (cu129)
- `huggingface-vllm/0.30.0-gpu-sagemaker.yml`: `0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04`
- `huggingface-tei/1.9.4-cpu-sagemaker.yml`: `2.0.1-tei1.9.4-cpu-py310-ubuntu24.04` (repo `tei-cpu`, account 683313688378 in us-east-1, per `docs/reference/region_availability.md`)

- [ ] **Step 1: Check whether a newer catalog file exists**

Run: `for d in ray huggingface-vllm huggingface-tei; do curl -s https://api.github.com/repos/aws/deep-learning-containers/contents/docs/src/data/$d | python3 -c 'import json,sys;print(sorted(x["name"] for x in json.load(sys.stdin) if "sagemaker" in x["name"])[-2:])'; done`
Expected: the newest files are the ones listed above. If a newer file exists, read its `tags:` with `curl -s https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/<dir>/<file>`, and use that tag in Step 2.

- [ ] **Step 2: Write `tests/spike/test_images.py`**

```python
import json
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path(__file__).with_name("images.json")
DLC, TEI = "763104351884", "683313688378"
WANT = {
    "ray-cpu": (DLC, "ray", "serve-ml-sagemaker-cpu-v1", "ray/2.59-cpu-sagemaker.yml"),
    "ray-cuda": (DLC, "ray", "serve-ml-sagemaker-cuda-v1", "ray/2.59-gpu-sagemaker.yml"),
    "vllm": (DLC, "huggingface-vllm", "0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04",
             "huggingface-vllm/0.30.0-gpu-sagemaker.yml"),
    "tei-cpu": (TEI, "tei-cpu", "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04", "huggingface-tei/1.9.4-cpu-sagemaker.yml"),
}
MEDIA = ["application/vnd.docker.distribution.manifest.v2+json", "application/vnd.oci.image.index.v1+json",
         "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json"]


@pytest.mark.aws
def test_resolve_images_to_digests():
    ecr = sm.session().client("ecr")
    out = {}
    for key, (registry, repo, tag, catalog) in WANT.items():
        r = ecr.batch_get_image(registryId=registry, repositoryName=repo, imageIds=[{"imageTag": tag}],
                                acceptedMediaTypes=MEDIA)
        assert r["images"], (key, r.get("failures"))
        digest = r["images"][0]["imageId"]["imageDigest"]
        out[key] = {"uri": f"{registry}.dkr.ecr.{sm.REGION}.amazonaws.com/{repo}@{digest}",
                    "digest": digest, "tag": tag, "catalog": catalog}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
```

- [ ] **Step 3: Run it**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_images.py -v`
Expected: PASS, with four digests in `images.json`. If `batch_get_image` is denied cross-account, use `docker manifest inspect` after `aws ecr get-login-password --profile <retired admin profile> | docker login --username AWS --password-stdin <registry>.dkr.ecr.us-east-1.amazonaws.com`, and record that fallback in the test as a second path.

- [ ] **Step 4: Commit**

```bash
git add tests/spike/test_images.py tests/spike/images.json
git commit -m "M0: pin DLC images by digest"
```

---

### Task 7: (a) Ray Serve SageMaker DLC on an IC with GLiNER2 on CPU, including the 503 "loading" state

**Files:**
- Create: `tests/spike/apps/gliner2/config.yaml`, `tests/spike/apps/gliner2/deployment.py`, `tests/spike/apps/gliner2/code/requirements.txt`, `tests/spike/test_a_ray_cpu_ic.py`, `docs/spikes/m0/a.json`

**Interfaces:**
- Consumes: from Task 5, `sm.new_run`, `sm.upload_bundle`, `sm.create_model`, `sm.create_endpoint_config`, `sm.create_endpoint`, `sm.wait_endpoint`, `sm.create_ic`, `sm.wait_ic`, `sm.invoke` and `sm.teardown`. Also `sm.image("ray-cpu")`.
- Produces:
  - `docs/spikes/m0/a.json`, shaped `{passed, endpoint_s, ic_s, first_ok_s, loading_503_seen, custom_attributes_forwarded, sample, attempts, error, leftovers}`
  - The GLiNER2 bundle, which Tasks 9 and 12 reuse. It answers `{"probe": "aws", ...}` even while loading.

- [ ] **Step 1: Write the app bundle.** The DLC extracts the tarball to `/opt/ml/model/`, reads `config.yaml` there, and pip-installs `code/requirements.txt` at start (DLC docs `docs/ray/deployment/sagemaker.md`).

```yaml
# tests/spike/apps/gliner2/config.yaml
applications:
  - name: gliner2
    route_prefix: /
    import_path: deployment:app
```

```text
# tests/spike/apps/gliner2/code/requirements.txt
gliner2[local]==2.1.0
```

```python
# tests/spike/apps/gliner2/deployment.py
import os
import threading
import time

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "fastino/gliner2-base-v1")
REVISION = os.environ.get("GPUBOX_REVISION", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class Gliner2:
    def __init__(self):
        self.model, self.error, self.t0, self.loaded_at = None, None, time.time(), None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from gliner2 import GLiNER2
            path = WEIGHTS
            if not path:
                from huggingface_hub import snapshot_download
                path = snapshot_download(MODEL_ID, revision=REVISION)
            self.model = GLiNER2.from_pretrained(path)
            self.loaded_at = time.time()
        except Exception as e:  # surfaced through the 503 body
            self.error = repr(e)

    async def __call__(self, request: Request):
        attrs = request.headers.get("x-amzn-sagemaker-custom-attributes", "")
        body = await request.json()
        if body.get("probe") == "aws":
            return JSONResponse(_aws_probe(body))
        if self.model is None:
            return JSONResponse({"error": "loading", "detail": self.error, "custom_attributes": attrs}, status_code=503)
        out = self.model.extract_entities(body["text"], body["labels"], include_confidence=True, include_spans=True)
        entities = [{"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
                    for label, items in out["entities"].items() for e in items]
        return JSONResponse({"entities": entities, "custom_attributes": attrs,
                             "load_seconds": round(self.loaded_at - self.t0, 1)})


def _aws_probe(body: dict) -> dict:
    """Spike-only (h): report what the execution role may do from inside the container."""
    res = {}
    try:
        import boto3
        boto3.client("secretsmanager").get_secret_value(SecretId=body["secret_id"])
        res["get_secret_value"] = "allowed"
    except Exception as e:
        res["get_secret_value"] = f"{type(e).__name__}: {str(e)[:200]}"
    try:
        import boto3
        boto3.client("s3").put_object(Bucket=body["bucket"], Key=body["key"], Body=b"x")
        res["put_object"] = "allowed"
    except Exception as e:
        res["put_object"] = f"{type(e).__name__}: {str(e)[:200]}"
    return res


app = Gliner2.bind()
```

- [ ] **Step 2: Write `tests/spike/test_a_ray_cpu_ic.py`**

```python
import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "gliner2"
OUT = Path("docs/spikes/m0/a.json")
BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}


@pytest.mark.aws
def test_a_ray_dlc_on_ic_gliner2_cpu():
    run, result = sm.new_run("a"), {"passed": False, "run_id": None}
    result["run_id"] = run.run_id
    try:
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(run, "model", sm.image("ray-cpu"),
                                data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"})
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        t0, seen_503, code, body = time.time(), False, 0, b""
        while time.time() - t0 < 900:
            code, body, _ = sm.invoke(run, ep, ic, BODY, attrs="route=/predict")
            if code == 200:
                break
            seen_503 = seen_503 or b"loading" in body
            time.sleep(10)
        assert code == 200, body[:500]
        out = json.loads(body)
        result.update(first_ok_s=round(time.time() - t0, 1), loading_503_seen=seen_503,
                      custom_attributes_forwarded=out.get("custom_attributes") == "route=/predict",
                      sample=out["entities"][:3])
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in out["entities"]), out
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 3: Run it.** It takes about 30 to 45 minutes and costs under $0.50.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_a_ray_cpu_ic.py -v -s`
Expected: PASS. `a.json` records the timings, whether the 503 "loading" state was seen, and whether `CustomAttributes` reached the app.

On failure:
- `a.json` holds the error and log tail. Fix the bundle from the logs, for example by pinning `torch`/`transformers` in `requirements.txt` to versions the DLC's py313 supports. Re-run.
- Append each attempt to `a.json` under `attempts`.
- Mark (a) failed only after 3 distinct fixes still don't serve.

- [ ] **Step 4: Confirm nothing is left**

Run: `uv run --group spike python -m tests.reaper.reap --all-test`
Expected: `"found": []`.

- [ ] **Step 5: Commit**

```bash
git add tests/spike/apps/gliner2 tests/spike/test_a_ray_cpu_ic.py docs/spikes/m0/a.json
git commit -m "M0 (a): Ray Serve DLC on an inference component with GLiNER2 on CPU"
```

---

### Task 8: (b) A CPU IC scales to zero and wakes on one request

**Files:**
- Create: `tests/spike/test_b_scale_to_zero.py`, `docs/spikes/m0/b.json`
- Modify: `tests/spike/sm.py` (add `arm_scale_to_zero`)

**Interfaces:**
- Consumes: the Task 5 helpers and `sm.stage`
- Produces:
  - `sm.arm_scale_to_zero(run, ic, max_copies=1, target=5.0) -> dict` returns `{"policy_tt", "policy_step", "alarm"}`, and records the scalable target and the alarm.
  - `docs/spikes/m0/b.json`, shaped `{passed, idle_to_zero_copies_s, idle_to_zero_instances_s, no_capacity_status, no_capacity_message, wake_s, error, leftovers}`.

- [ ] **Step 1: Add `arm_scale_to_zero` to `sm.py`.** It's the four-piece wiring from the HF `deploy_ic.py` and AWS's scale-to-zero sample.

```python
DIM = "sagemaker:inference-component:DesiredCopyCount"


def arm_scale_to_zero(run: Run, ic: str, max_copies: int = 1, target: float = 5.0) -> dict:
    aas, cw = run.session.client("application-autoscaling"), run.session.client("cloudwatch")
    rid = f"inference-component/{ic}"
    aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM,
                                 MinCapacity=0, MaxCapacity=max_copies,
                                 Tags={t["Key"]: t["Value"] for t in run.tags()})
    run.record("scalable-target", rid)
    tt = aas.put_scaling_policy(
        PolicyName=run.name("tt"), ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM,
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": target, "ScaleInCooldown": 300, "ScaleOutCooldown": 60,
            "PredefinedMetricSpecification": {
                "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"}})
    step = aas.put_scaling_policy(
        PolicyName=run.name("wake"), ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=DIM,
        PolicyType="StepScaling",
        StepScalingPolicyConfiguration={"AdjustmentType": "ChangeInCapacity", "MetricAggregationType": "Maximum",
                                        "Cooldown": 60,
                                        "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}]})
    alarm = run.name("wake-alarm")
    cw.put_metric_alarm(
        AlarmName=alarm, MetricName="NoCapacityInvocationFailures", Namespace="AWS/SageMaker",
        Dimensions=[{"Name": "InferenceComponentName", "Value": ic}], Statistic="Sum", Period=60,
        EvaluationPeriods=1, Threshold=1, ComparisonOperator="GreaterThanOrEqualToThreshold",
        TreatMissingData="missing", AlarmActions=[step["PolicyARN"]], Tags=run.tags())
    run.record("alarm", alarm)
    return {"policy_tt": tt["PolicyARN"], "policy_step": step["PolicyARN"], "alarm": alarm}
```

- [ ] **Step 2: Write the test.** It uses tei-cpu with bge-small, so it measures the scaling behaviour apart from the Ray question.

```python
import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/b.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


def _instances(run, ep):
    v = run.session.client("sagemaker").describe_endpoint(EndpointName=ep)["ProductionVariants"][0]
    return v.get("CurrentInstanceCount", 0)


@pytest.mark.aws
def test_b_cpu_ic_scales_to_zero_and_wakes():
    run, result = sm.new_run("b"), {"passed": False}
    try:
        weights = sm.stage(run, *BGE)
        model = sm.create_model(run, "model", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model"},
                                data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"})
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=900)
        sm.wait_ic(run, ic, deadline_s=1500)
        assert sm.invoke(run, ep, ic, {"inputs": "hello"})[0] == 200
        sm.arm_scale_to_zero(run, ic)
        t0 = time.time()
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 3600:
            time.sleep(30)
        result["idle_to_zero_copies_s"] = round(time.time() - t0, 1)
        assert sm.ic_copies(run, ic) == 0, "copies never reached 0 within 60 min"
        while _instances(run, ep) > 0 and time.time() - t0 < 5400:
            time.sleep(30)
        result["idle_to_zero_instances_s"] = round(time.time() - t0, 1)
        code, body, _ = sm.invoke(run, ep, ic, {"inputs": "wake up"})
        result.update(no_capacity_status=code, no_capacity_message=body.decode(errors="replace")[:300])
        t1 = time.time()
        while time.time() - t1 < 1800:
            code, body, _ = sm.invoke(run, ep, ic, {"inputs": "are you awake"})
            if code == 200:
                break
            time.sleep(30)
        assert code == 200, body[:300]
        result["wake_s"] = round(time.time() - t1, 1)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 3: Run it.** It takes about 60 to 90 minutes and costs under $0.50.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_b_scale_to_zero.py -v -s`
Expected: PASS. `b.json` records the idle tail and the wake time, which replace the spec's estimates in Task 14.

- [ ] **Step 4: Commit**

```bash
git add tests/spike/sm.py tests/spike/test_b_scale_to_zero.py docs/spikes/m0/b.json
git commit -m "M0 (b): CPU inference component scale-to-zero and wake timings"
```

---

### Task 9: (d) AdditionalModelDataSources on an IC

**Files:**
- Create: `tests/spike/test_d_additional_sources.py`, `docs/spikes/m0/d.json`

**Interfaces:**
- Consumes: the GLiNER2 bundle (Task 7), `sm.stage`, and the Task 5 helpers
- Produces: `docs/spikes/m0/d.json`, shaped `{passed, mount_path_used, ic_s, error, leftovers}`

- [ ] **Step 1: Write the test.**
  - The test stages the weights once to the fixture cache and mounts them on channel `weights`.
  - The app reads them through `GPUBOX_WEIGHTS`, so there's no Hub download in the container.
  - Running it requires (a) to have passed. Otherwise it records `blocked: (a) failed` and skips.

```python
import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "gliner2"
OUT = Path("docs/spikes/m0/d.json")
A_JSON = Path("docs/spikes/m0/a.json")
MOUNT = "/opt/ml/additional-model-data-sources/weights"


@pytest.mark.aws
def test_d_additional_model_data_sources_on_ic():
    if not (A_JSON.exists() and json.loads(A_JSON.read_text()).get("passed")):
        OUT.write_text(json.dumps({"status": "blocked", "reason": "(a) did not pass"}) + "\n")
        pytest.skip("blocked: (a) did not pass")
    run, result = sm.new_run("d"), {"passed": False, "mount_path_used": MOUNT}
    try:
        weights = sm.stage(run, "fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(
            run, "model", sm.image("ray-cpu"), env={"GPUBOX_WEIGHTS": MOUNT},
            data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
            extra=[{"ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}}])
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=4096, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        code, body = 0, b""
        for _ in range(60):
            code, body, _ = sm.invoke(run, ep, ic, {"text": "Grace Hopper worked at IBM.", "labels": ["person", "company"]})
            if code == 200:
                break
            time.sleep(10)
        assert code == 200, body[:500]
        assert json.loads(body)["entities"], body[:500]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 2: Run it.** It takes about 30 to 40 minutes and costs under $0.50.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_d_additional_sources.py -v -s`
Expected: PASS.

If CreateModel or the IC rejects `AdditionalModelDataSources`, or the mount path differs:
- Record the exact error, or the real path from the logs, in `d.json`.
- If it's rejected, the spec falls back to putting the weights inside the code bundle for ICs (Task 14).

- [ ] **Step 3: Commit**

```bash
git add tests/spike/test_d_additional_sources.py docs/spikes/m0/d.json
git commit -m "M0 (d): AdditionalModelDataSources on an inference component"
```

---

### Task 10: (f) A stuck IC (crash loop) and its teardown

**Files:**
- Create: `tests/spike/test_f_stuck_ic.py`, `docs/spikes/m0/f.json`

**Interfaces:**
- Consumes: the Task 5 helpers
- Produces: `docs/spikes/m0/f.json`, shaped `{passed, ic_status_while_looping, scheduled_action_on_creating, delete_ic_while_creating, delete_endpoint_while_creating, teardown_s, orphans, error, leftovers}`

- [ ] **Step 1: Write the test.** The test points tei-cpu at a model path that doesn't exist, so the container exits repeatedly while the IC is `Creating`.

```python
import json
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.reaper import reap
from tests.spike import sm

OUT = Path("docs/spikes/m0/f.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


def _err(e: ClientError) -> str:
    return e.response["Error"]["Code"] + ": " + e.response["Error"].get("Message", "")[:300]


@pytest.mark.aws
def test_f_stuck_ic_teardown():
    run, result = sm.new_run("f"), {"passed": False}
    smc, aas = run.session.client("sagemaker"), run.session.client("application-autoscaling")
    try:
        weights = sm.stage(run, *BGE)
        model = sm.create_model(run, "model", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model/does-not-exist"},
                                data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"})
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=2048, startup_s=600)
        time.sleep(300)
        result["ic_status_while_looping"] = smc.describe_inference_component(
            InferenceComponentName=ic)["InferenceComponentStatus"]
        rid = f"inference-component/{ic}"
        try:
            aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM,
                                         MinCapacity=0, MaxCapacity=1)
            run.record("scalable-target", rid)
            aas.put_scheduled_action(ServiceNamespace="sagemaker", ScheduledActionName=run.name("zero"),
                                     ResourceId=rid, ScalableDimension=sm.DIM, Schedule="rate(1 minute)",
                                     ScalableTargetAction={"MinCapacity": 0, "MaxCapacity": 0})
            time.sleep(180)
            d = smc.describe_inference_component(InferenceComponentName=ic)
            result["scheduled_action_on_creating"] = {"status": d["InferenceComponentStatus"],
                                                      "desired": d["RuntimeConfig"].get("DesiredCopyCount"),
                                                      "current": d["RuntimeConfig"].get("CurrentCopyCount")}
        except ClientError as e:
            result["scheduled_action_on_creating"] = _err(e)
        t0 = time.time()
        try:
            smc.delete_inference_component(InferenceComponentName=ic)
            result["delete_ic_while_creating"] = "accepted"
        except ClientError as e:
            result["delete_ic_while_creating"] = _err(e)
            try:
                smc.delete_endpoint(EndpointName=ep)
                result["delete_endpoint_while_creating"] = "accepted"
            except ClientError as e2:
                result["delete_endpoint_while_creating"] = _err(e2)
        left = sm.teardown(run)
        result["teardown_s"] = round(time.time() - t0, 1)
        result["orphans"] = reap.find(run.session, run.run_id)
        assert left == [] and result["orphans"] == []
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 2: Run it.** It takes about 30 minutes and costs under $0.30.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_f_stuck_ic.py -v -s`
Expected: PASS. `f.json` records how SageMaker treats deletes and scheduled actions on a Creating IC.

If the reaper can't remove the stuck IC within 15 minutes:
- Re-run `uv run --group spike python -m tests.reaper.reap --run <run_id> --apply` every 5 minutes, until 5 minutes past the IC's startup timeout (600 s).
- Record the total time in `f.json`. It becomes the spec's stuck-IC teardown rule.

- [ ] **Step 3: Commit**

```bash
git add tests/spike/test_f_stuck_ic.py docs/spikes/m0/f.json
git commit -m "M0 (f): stuck inference component teardown behaviour"
```

---

### Task 11: (g) Swap the Model on a warm 1-copy IC at 0 copies, then wake

**Files:**
- Create: `tests/spike/test_g_model_swap.py`, `docs/spikes/m0/g.json`

**Interfaces:**
- Consumes: the Task 5 helpers
- Produces: `docs/spikes/m0/g.json`, shaped `{passed, to_zero_s, swap_s, wake_s, model_after, error, leftovers}`

- [ ] **Step 1: Write the test.** The two Models wrap the same weights and differ only in an env value. The swap shows up in `DescribeInferenceComponent`.

```python
import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/g.json")
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])


@pytest.mark.aws
def test_g_swap_model_at_zero_copies():
    run, result = sm.new_run("g"), {"passed": False}
    smc = run.session.client("sagemaker")
    try:
        data = {"S3Uri": sm.stage(run, *BGE), "S3DataType": "S3Prefix", "CompressionType": "None"}
        m1 = sm.create_model(run, "m1", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model"}, data=data)
        m2 = sm.create_model(run, "m2", sm.image("tei-cpu"),
                             env={"HF_MODEL_ID": "/opt/ml/model", "MAX_BATCH_TOKENS": "8192"}, data=data)
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, m1, cpus=2, memory_mb=2048, startup_s=900)
        sm.wait_ic(run, ic, deadline_s=1500)
        t0 = time.time()
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 1800:
            time.sleep(20)
        result["to_zero_s"] = round(time.time() - t0, 1)
        t1 = time.time()
        smc.update_inference_component(InferenceComponentName=ic, Specification={
            "ModelName": m2, "ComputeResourceRequirements": {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 2048}})
        while smc.describe_inference_component(InferenceComponentName=ic)["InferenceComponentStatus"] != "InService" \
                and time.time() - t1 < 1800:
            time.sleep(20)
        result["swap_s"] = round(time.time() - t1, 1)
        result["model_after"] = smc.describe_inference_component(InferenceComponentName=ic)["Specification"]["ModelName"]
        assert result["model_after"] == m2
        t2, code, body = time.time(), 0, b""
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        while time.time() - t2 < 1800:
            code, body, _ = sm.invoke(run, ep, ic, {"inputs": "after swap"})
            if code == 200:
                break
            time.sleep(20)
        assert code == 200, body[:300]
        result["wake_s"] = round(time.time() - t2, 1)
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 2: Run it.** It takes about 40 minutes and costs under $0.40.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_g_model_swap.py -v -s`
Expected: PASS. If the API refuses `CopyCount` 0 or refuses the swap at 0 copies, record the exact error, because it decides how M2's drain-then-swap works.

- [ ] **Step 3: Commit**

```bash
git add tests/spike/test_g_model_swap.py docs/spikes/m0/g.json
git commit -m "M0 (g): model swap on an inference component at zero copies"
```

---

### Task 12: (h) The lifecycle under the draft operator and runtime roles

**Files:**
- Create: `tests/spike/test_h_scoped_roles.py`, `docs/spikes/m0/h.json`
- Modify: `tests/spike/sm.py` (add `assume`), and `src/gpubox/bootstrap/gpubox.yaml` for whatever (h) finds

**Interfaces:**
- Consumes:
  - `sm.stack_outputs`, `sm.arm_scale_to_zero`, and the Task 5 helpers
  - the GLiNER2 bundle and `a.json` (Task 7)
- Produces:
  - `sm.assume(s: boto3.Session, role_arn: str, name: str) -> boto3.Session`
  - `docs/spikes/m0/h.json`, shaped `{passed, app, deploy_lifecycle, stop_s, start_s, foreign_add_tags, foreign_delete, exec_role_probe, exec_role_simulated, require_mfa_with_ada, iam_changes, error, leftovers}`

Spec (h) asks for four checks:
1. Scale to zero, `stop` and `start` as the `gpubox` operator role, with tagging at registration.
2. From inside the container (`gpubox-runtime`), GetSecretValue and PutObject are denied.
3. The operator can't tag or delete resources it doesn't own, write other buckets or pass other roles.
4. Whether `RequireMfa` can work with a role-session source.

- [ ] **Step 1: Add `assume` to `sm.py`**

```python
def assume(s: boto3.Session, role_arn: str, name: str) -> boto3.Session:
    c = s.client("sts").assume_role(RoleArn=role_arn, RoleSessionName=name, DurationSeconds=3600)["Credentials"]
    out = boto3.Session(aws_access_key_id=c["AccessKeyId"], aws_secret_access_key=c["SecretAccessKey"],
                        aws_session_token=c["SessionToken"], region_name=REGION)
    if out.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise RuntimeError("identity pin failed after assume")
    return out
```

- [ ] **Step 2: Write the test.**
  - Lifecycle: it runs as `gpubox-deploy`. That's the GLiNER2 Ray app when (a) passed, otherwise tei-cpu.
  - Foreign-resource denials use an untagged Model, not named `gpubox-*`, created and deleted by admin.
  - The test checks the execution role from inside the container with the app's probe, which only works when (a) passed. It also checks the role through IAM's policy simulator every time.
  - Teardown runs as admin.

```python
import json
import secrets
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm

OUT = Path("docs/spikes/m0/h.json")
A_JSON = Path("docs/spikes/m0/a.json")
APP = Path(__file__).with_name("apps") / "gliner2"
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
FAKE_SECRET = f"arn:aws:secretsmanager:{sm.REGION}:{sm.ACCOUNT}:secret:gpubox-spike-nonexistent"


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _ready(run, ep, ic, body, deadline_s=900) -> tuple[int, bytes]:
    t0, code, out = time.time(), 0, b""
    while time.time() - t0 < deadline_s:
        code, out, _ = sm.invoke(run, ep, ic, body)
        if code == 200:
            break
        time.sleep(15)
    return code, out


@pytest.mark.aws
def test_h_lifecycle_under_scoped_roles():
    admin = sm.session()
    out = sm.stack_outputs(admin)
    run_id = f"m0h-{secrets.token_hex(3)}"
    run = sm.Run(run_id=run_id, session=sm.assume(admin, out["RoleArn"], f"gpubox-spike-{run_id}"))
    use_ray = A_JSON.exists() and json.loads(A_JSON.read_text()).get("passed")
    result, foreign = {"passed": False, "app": "gliner2-ray" if use_ray else "tei-cpu", "iam_changes": []}, f"spikeforeign-{run_id}"
    smc = run.session.client("sagemaker")
    try:
        if use_ray:
            bundle = sm.upload_bundle(run, APP)
            model = sm.create_model(run, "model", sm.image("ray-cpu"),
                                    data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"})
            body, cpus, mem = {"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}, 2, 4096
        else:
            weights = sm.stage(sm.Run(run_id=run_id, session=admin), *BGE)
            model = sm.create_model(run, "model", sm.image("tei-cpu"), env={"HF_MODEL_ID": "/opt/ml/model"},
                                    data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"})
            body, cpus, mem = {"inputs": "hello"}, 2, 2048
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=cpus, memory_mb=mem, startup_s=1800)
        sm.wait_ic(run, ic, deadline_s=2400)
        assert _ready(run, ep, ic, body)[0] == 200
        sm.arm_scale_to_zero(run, ic)
        aas, rid = run.session.client("application-autoscaling"), f"inference-component/{ic}"
        t0 = time.time()  # stop: cap at 0, then drain
        aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM,
                                     MinCapacity=0, MaxCapacity=0)
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 1800:
            time.sleep(20)
        result["stop_s"] = round(time.time() - t0, 1)
        t1 = time.time()  # start: lift the cap, then ask for one copy
        aas.register_scalable_target(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM,
                                     MinCapacity=0, MaxCapacity=1)
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        assert _ready(run, ep, ic, body, deadline_s=1800)[0] == 200
        result["start_s"] = round(time.time() - t1, 1)
        result["deploy_lifecycle"] = "ok"
        if use_ray:
            code, probe = sm.invoke(run, ep, ic, {"probe": "aws", "secret_id": FAKE_SECRET,
                                                  "bucket": out["BucketName"], "key": run.prefix + "probe.txt"})[:2]
            result["exec_role_probe"] = json.loads(probe) if code == 200 else {"status": code, "body": probe[:300].decode()}
        admin.client("sagemaker").create_model(ModelName=foreign, ExecutionRoleArn=out["RuntimeRoleArn"],
                                               PrimaryContainer={"Image": sm.image("tei-cpu")})
        arn = f"arn:aws:sagemaker:{sm.REGION}:{sm.ACCOUNT}:model/{foreign}"
        result["foreign_add_tags"] = _code(lambda: smc.add_tags(ResourceArn=arn, Tags=run.tags()))
        result["foreign_delete"] = _code(lambda: smc.delete_model(ModelName=foreign))
        iam = admin.client("iam")
        result["exec_role_simulated"] = {
            name: iam.simulate_principal_policy(PolicySourceArn=out["RoleArn"], ActionNames=[action],
                                                ResourceArns=[res])["EvaluationResults"][0]["EvalDecision"]
            for name, action, res in [
                ("get_secret_value", "secretsmanager:GetSecretValue", FAKE_SECRET),
                ("put_other_bucket", "s3:PutObject", "arn:aws:s3:::not-gpubox-bucket/x"),
                ("delete_foreign_model", "sagemaker:DeleteModel", arn),
            ]}
        ident = admin.client("sts").get_caller_identity()["Arn"]
        result["require_mfa_with_ada"] = {"caller": ident,
                                          "get_session_token": _code(lambda: admin.client("sts").get_session_token(DurationSeconds=900))}
        assert result["foreign_add_tags"].startswith("AccessDenied")
        assert result["foreign_delete"].startswith("AccessDenied")
        assert set(result["exec_role_simulated"].values()) <= {"implicitDeny", "explicitDeny"}, result["exec_role_simulated"]
        if use_ray:
            assert "AccessDenied" in result["exec_role_probe"]["get_secret_value"]
            assert "AccessDenied" in result["exec_role_probe"]["put_object"]  # runtime role is read-only
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        try:
            admin.client("sagemaker").delete_model(ModelName=foreign)
        except ClientError:
            pass
        run.session = admin  # teardown and the reaper run as admin (spec section 9.3)
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 3: Run it.** It takes about 45 to 60 minutes and costs under $0.40.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_h_scoped_roles.py -v -s`
Expected: PASS.

If an `AccessDenied` blocks the lifecycle, the draft is missing a permission. For each one:
- Add the narrowest statement to `gpubox.yaml`.
- Re-lint and redeploy the `gpubox` stack (Task 4, Steps 2 and 4).
- Append the change to `iam_changes` in `h.json`, and re-run until PASS.

We expect `require_mfa_with_ada.get_session_token` to be `AccessDenied`, since role sessions can't call GetSessionToken. That confirms the spec's `doctor` warning that `RequireMfa` needs an IAM-user source.

- [ ] **Step 4: Commit**

```bash
git add tests/spike/sm.py tests/spike/test_h_scoped_roles.py docs/spikes/m0/h.json src/gpubox/bootstrap/gpubox.yaml
git commit -m "M0 (h): lifecycle under draft scoped roles, IAM draft fixes"
```

---

### Task 13: (c) the vLLM AMI and (e) SD 1.5 on Ray CUDA (GPU, quota-gated)

**Files:**
- Create: `tests/spike/apps/sd15/config.yaml`, `tests/spike/apps/sd15/deployment.py`, `tests/spike/apps/sd15/code/requirements.txt`, `tests/spike/test_c_vllm_ami.py`, `tests/spike/test_e_sd15_cuda.py`, `docs/spikes/m0/c.json`, `docs/spikes/m0/e.json`
- Modify: `tests/spike/sm.py` (add `gpu_quota_ok`)

**Interfaces:**
- Consumes:
  - `docs/spikes/m0/step0-quotas.json`
  - the Task 5 helpers
  - `sm.image("vllm")` and `sm.image("ray-cuda")`
- Produces:
  - `c.json`, shaped `{status: passed|failed|blocked, ami_used, attempts}`
  - `e.json`, shaped `{status, ami_used, ic_s, png_bytes, error, leftovers}`

- [ ] **Step 1: Add the quota gate to `sm.py`**

```python
def gpu_quota_ok() -> bool:
    q = json.loads(Path("docs/spikes/m0/step0-quotas.json").read_text())["quotas"]["ml.g6.xlarge"]
    return (q["value"] or 0) - (q["in_use"] or 0) >= 1
```

- [ ] **Step 2: Write `tests/spike/test_c_vllm_ami.py`.** The test stages Qwen3-0.6B. It tries gpu-4-1 (CUDA 13) first, then gpu-3-1.

```python
import json
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/c.json")
AMIS = ["al2023-ami-sagemaker-inference-gpu-4-1", "al2-ami-sagemaker-inference-gpu-3-1"]
QWEN = ("Qwen/Qwen3-0.6B", "main", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])


@pytest.mark.aws
def test_c_vllm_ami_choice():
    if not sm.gpu_quota_ok():
        OUT.write_text(json.dumps({"status": "blocked", "reason": "ml.g6.xlarge endpoint quota"}) + "\n")
        pytest.skip("blocked: ml.g6.xlarge quota")
    result = {"status": "failed", "ami_used": None, "attempts": []}
    try:
        for ami in AMIS:
            run, attempt = sm.new_run("c"), {"ami": ami}
            try:
                weights = sm.stage(run, *QWEN)
                model = sm.create_model(run, "model", sm.image("vllm"), env={
                    "SM_VLLM_MODEL": "/opt/ml/model", "SM_VLLM_HOST": "0.0.0.0", "SM_VLLM_MAX_MODEL_LEN": "8192",
                    "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0.6b"},
                    data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"})
                ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami=ami))
                sm.wait_endpoint(run, ep)
                ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=8192, gpus=1, startup_s=1800)
                attempt["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
                req = {"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}
                code, resp, _ = sm.invoke(run, ep, ic, req)
                attempt["invoke"] = code
                assert code == 200, resp[:300]
                result.update(status="passed", ami_used=ami)
                break
            except Exception as e:
                attempt["error"] = f"{type(e).__name__}: {e}"[:1500]
            finally:
                attempt["leftovers"] = sm.teardown(run)
                result["attempts"].append(attempt)
    finally:
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert all(a["leftovers"] == [] for a in result["attempts"])
    assert result["status"] == "passed", result
```

- [ ] **Step 3: Write the SD 1.5 app** (diffusers 0.41.0 was the newest release on 2026-10-11) **and `tests/spike/test_e_sd15_cuda.py`**

```yaml
# tests/spike/apps/sd15/config.yaml
applications:
  - name: sd15
    route_prefix: /
    import_path: deployment:app
```

```text
# tests/spike/apps/sd15/code/requirements.txt
diffusers==0.41.0
```

```python
# tests/spike/apps/sd15/deployment.py
import io
import os

from ray import serve
from starlette.requests import Request
from starlette.responses import Response

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "/opt/ml/additional-model-data-sources/weights")


@serve.deployment(num_replicas=1, ray_actor_options={"num_gpus": 1})
class SD15:
    def __init__(self):
        import torch
        from diffusers import StableDiffusionPipeline
        self.pipe = StableDiffusionPipeline.from_pretrained(WEIGHTS, torch_dtype=torch.float16, variant="fp16").to("cuda")

    async def __call__(self, request: Request):
        body = await request.json()
        img = self.pipe(body["inputs"], num_inference_steps=int(body.get("steps", 20))).images[0]
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")


app = SD15.bind()
```

```python
import json
from pathlib import Path

import pytest

from tests.spike import sm

APP = Path(__file__).with_name("apps") / "sd15"
OUT = Path("docs/spikes/m0/e.json")
SD15 = ("stable-diffusion-v1-5/stable-diffusion-v1-5", "main",
        ["model_index.json", "*/config.json", "*/*.fp16.safetensors", "tokenizer/*", "scheduler/*", "feature_extractor/*"])
AMI = "al2-ami-sagemaker-inference-gpu-3-1"


@pytest.mark.aws
def test_e_sd15_on_ray_cuda_gpu31():
    if not sm.gpu_quota_ok():
        OUT.write_text(json.dumps({"status": "blocked", "reason": "ml.g6.xlarge endpoint quota"}) + "\n")
        pytest.skip("blocked: ml.g6.xlarge quota")
    run, result = sm.new_run("e"), {"status": "failed", "ami_used": AMI}
    try:
        weights = sm.stage(run, *SD15)
        bundle = sm.upload_bundle(run, APP)
        model = sm.create_model(run, "model", sm.image("ray-cuda"),
                                data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
                                extra=[{"ChannelName": "weights", "S3DataSource": {
                                    "S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}}])
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.GPU_INSTANCE, ami=AMI))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=12288, gpus=1, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        code, body, _ = sm.invoke(run, ep, ic, {"inputs": "a lighthouse at dusk, watercolor", "steps": 15})
        assert code == 200 and body[:8] == b"\x89PNG\r\n\x1a\n", body[:300]
        result.update(status="passed", png_bytes=len(body))
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 4: Run both.** They need GPU quota. Each takes about 30 to 45 minutes, at about $1.13/h of GPU time.

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_c_vllm_ami.py tests/spike/test_e_sd15_cuda.py -v -s`
Expected: PASS, or SKIP with `blocked: ml.g6.xlarge quota`. A blocked item counts as blocked, not failed (spec section 12).

If (e) fails on a missing package, add it to `requirements.txt` from the log (for example `transformers` or `accelerate`), with the version that works on py313. Re-run, up to 3 attempts.

- [ ] **Step 5: Commit**

```bash
git add tests/spike/sm.py tests/spike/apps/sd15 tests/spike/test_c_vllm_ami.py tests/spike/test_e_sd15_cuda.py docs/spikes/m0/c.json docs/spikes/m0/e.json
git commit -m "M0 (c, e): GPU items, vLLM AMI choice and SD 1.5 on Ray CUDA, or blocked on quota"
```

---

### Task 14: Results, the hero decision and the final clean check

**Files:**
- Create: `docs/spikes/2026-10-11-m0-results.md`
- Modify:
  - `docs/specs/2026-10-11-gpubox-design.md` (sections 4, 12 and 13)
  - `docs/product-decisions.md` (the Alpha line)
  - `docs/progress.md`, `docs/README.md` (the spikes link)

**Interfaces:**
- Consumes: every `docs/spikes/m0/*.json`
- Produces: the M1a hero decision: GLiNER2 on Ray CPU if (a) passed, else bge-m3 on tei-cpu. It goes into the results doc and `product-decisions.md`, and M1a part B depends on it.

- [ ] **Step 1: Re-run the cheap checks, then sweep**

Run: `GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/test_pin.py tests/spike/test_bootstrap.py tests/spike/test_reaper.py -v`
then: `uv run --group spike python -m tests.reaper.reap --all-test`
Expected: all pass, and the reaper reports `"found": []`. Only `test-fixtures` remain: the `gpubox` stack and `weights/`.

- [ ] **Step 2: Write `docs/spikes/2026-10-11-m0-results.md`.**
  - One section per item, step 0 and (a) to (h). Each gives:
    - the question from spec section 12
    - the result: passed, failed or blocked (with the quota code)
    - the measured timings and the exact errors
    - what changes in the spec
  - End with:
    - **Decision:** the M1a hero.
    - **Measured values** that replace estimates: the idle tail to 0 copies and to 0 instances, the wake time, and the stuck-IC teardown time.
    - **Every `gpubox.yaml` change** from (h).

- [ ] **Step 3: Update the spec and product decisions with the measured facts**
  - **Spec section 4:** replace the estimates "about 11 min to 0 copies, then about 12 min" and "about 9.5 minutes" with the numbers in `b.json`. Add the stuck-IC rule from `f.json`.
  - **Spec section 4, AMIs:** record the vLLM AMI from `c.json`, or "unverified, blocked on quota".
  - **Spec section 12:** mark each M0 question passed, failed or blocked, linking the results doc.
  - **Spec section 13:** if (a) passed, remove "Ray on an IC is unproven". Otherwise keep it, with the evidence.
  - **`product-decisions.md` Alpha line:** the outcome and the hero.

- [ ] **Step 4: Log and commit**

```bash
git add docs/spikes docs/specs/2026-10-11-gpubox-design.md docs/product-decisions.md docs/progress.md docs/README.md
git commit -m "M0: results, hero decision and measured values"
```

---

## Self-review

- **Spec coverage** (section 12 M0 questions and section 13's M0 docs):

  | Item | Task |
  |---|---|
  | Step 0 | 2 |
  | (a) | 7 |
  | (b) | 8 |
  | (c) and (e) | 13 |
  | (d) | 9 |
  | (f) | 10 |
  | (g) | 11 |
  | (h), with stop/start as deploy, the in-container deny and the RequireMfa check | 12 |
  | Reaper and the reaper section of `docs/verification.md` | 5 |
  | Draft IAM and bucket stacks | 4 |
  | `tests/spike/` | 1 to 13 |
  | Human answers: profiles | 1 |
    | Human answers: fixtures | 4, 5 |

  Section 13 also wants a draft S4 policy-statement list in part 2. `gpubox.yaml` is that draft, and Task 14 copies its final statements into part 2 S4.
- **Placeholders:** none. Image tags were read from the catalog on 2026-10-11, and the diffusers version from PyPI.
- **Name consistency:** these are spelled the same everywhere:
  - `sm.Run`, `sm.session`, `sm.new_run`, `sm.stack_outputs`, `sm.image`, `sm.DIM`
  - `create_*`, `wait_*`, `ic_copies`, `invoke`, `stage`, `upload_bundle`, `tail_logs`, `teardown`
  - `arm_scale_to_zero`, `assume`, `gpu_quota_ok`
  - `reap.ORDER`, `reap.find`, `reap._by_name`, `reap.reap`
- **Cost:** CPU items are each under $0.50. GPU items run only with quota and cost about $1 each.

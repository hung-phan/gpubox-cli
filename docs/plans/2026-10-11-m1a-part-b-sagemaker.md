# M1a Part B: the SageMaker Target Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Plug the SageMaker target into the Part A core, so the M1a hero runs end to end in the user's own account. Part B covers:
- `SageMakerTarget`, which implements `targets.base.Target`. Part B registers it as a built-in:
  - `plan`: read-only. It gives the exact request set, the static dated $/h, Service Quotas checks, the measured idle tail, and the fit check
  - `apply` (deploy, stop, start): after consent only. It re-renders and refuses a changed hash. It assumes the `gpubox` operator role, passes `gpubox-runtime`, writes the ledger before each create, and emits the SageMaker deploy phases
  - `status`, and `teardown`: billing stops first. The deletes follow the ledger in the M0 order with the stuck-IC rule. Then come the verify sweep and the cost receipt
- the GLiNER2 template render: `app/` from the proven M0 bundle. Also the weights staged from the CLI host to the content-addressed `weights/` prefix, and the DLC digest pinned by hand
- `deploy`, `invoke`, `status`, `logs`, `stop`, `start`, `down` and `bootstrap print`/`status` wired in `cli.py`. Gated commands go through `consent.gate`. `invoke` never wakes a deployment at 0 copies
- the minimal `gpubox ui` additions: the SigV4 proxy route `/api/d/<id>/invoke` and the GLiNER2 playground view, behind the Part A guard
- a hand-written `skills/gpubox-deploy/SKILL.md`, vLLM Qwen3-0.6B as a conditional task, and the T2 section of `docs/verification.md`. M0 spike (i) already answers the two-instance question. Task 14 records the rule

**Architecture:**
- **Small modules under `src/gpubox/targets/sagemaker/`**, one job each:
  - `images` (pins) and `allowlist` (types, quotas, fit)
  - `render` (pure: requests, names, lint, botocore validation) and `aws` (sessions and the identity pin)
  - `resources` (Describe by name) and `preflight` (read-only checks)
  - `phases` (events), `apply` (deploy), `lifecycle` (stop, start), `teardown`, `receipt`, `status`, `logs`, `bootstrap`
  - `target` (the protocol object)
- **Shared pieces outside the target:** `ship/` (bundles and weights) and `invoke/` (the zero-copy check and the classifier). The CLI, the smoke request and the UI proxy use them.
- **Every request is data:** `{kind, name, action, api, request}`, where `request` is the exact boto3 call. The plan hash covers it, apply walks it in order, and `down` builds its own list from the ledger. The M0 helpers in `tests/spike/sm.py` and `tests/reaper/reap.py` are the proven patterns. The code follows their call order and wait rules.

**Tech Stack:** Part B uses Part A's stack (Python 3.10+, hatchling and uv, typer 0.27, rich 15, jsonschema 4.26, huggingface_hub 2.2, starlette 1.7, uvicorn 0.54, httpx 0.28, pytest 9). It adds boto3 and botocore 1.43. They drive SageMaker, Application Auto Scaling, CloudWatch, CloudWatch Logs, S3, STS, Service Quotas, CloudFormation and the Resource Groups Tagging API directly. There is no SageMaker SDK. Part B pins the SageMaker DLCs (Ray Serve CPU, HF vLLM) by digest.

**Spec:**
- `docs/specs/2026-10-11-gpubox-design.md`:
  - sections 3 (modules) and 4 (the SageMaker deploy, idle and teardown lifecycle)
  - section 5 (templates, GPU IC sizing) and section 6 (UI, proxy)
  - section 7 (identities, credentials, identity pin, consent hand-off)
  - section 9 (tests) and section 12 (the M1a row)
- `docs/specs/2026-10-11-gpubox-interfaces.md` is the contract: exit codes, `--json`, phase IDs, files, ledger, names and tags, the allowlist, wait deadlines, routes, and the bootstrap stack. This plan copies the names, fields, codes and phase IDs below from it.
- `docs/spikes/2026-10-11-m0-results.md` and `docs/spikes/m0/*.json` hold the measured values used here.

**Part A interfaces reused by exact name:**
- **Consent:** `consent.gate`, `consent.write_pending`, `consent.approve`, `consent.begin_apply`, `consent.ApplyLock`, `consent.Approval`, and the `approve_plan` fixture
- **Plans and targets:** `plan.build_plan`, `plan.public_view`, `plan.browser_view`, `targets.register`, `targets.get`, `targets.unregister`, `targets.MILESTONE`, `targets.base.PlanContext`, `TargetPlan`, `Target`
- **Events:** `events.Emitter.emit` and `.result`, `events.FLOWS`, `events.TERMINAL_PHASE`, `events.DETAIL_SCHEMAS`, `events.DOC_SCHEMAS`, `validate_doc`, `validate_event`, `read_events`
- **Ledger and state:** `ledger.Ledger.append`, `ledger.Ledger.replay` (`header`, `live()`, `blobs`), `state.resolve_deployment(..., gated=)`, `state.events_path`, `state.ledger_path`, `state.atomic_write_json`
- **Names and config:** `ids.endpoint_name`, `ids.ic_name`, `ids.model_name`, `ids.aws_tags`, `ids.app_dir_name`, `config.load_app`, `config.load_user`, `config.AwsConfig` (`profile`, `region`, `stack`, `mfa_serial`)
- **Detection and templates:** `detect.detect`, `detect.hub.fetch`, `templates.playground.playground`
- **UI:** `ui.server.Guard`, `ui.server.UiServer`, `ui.server._run_apply`
- **CLI:** `cli.handle`, `cli.with_globals`, `cli._init`, `cli.stub`

## Global Constraints

- **Part A's constraints still hold:**
  - exit codes 0 to 17
  - the event envelope v1, flock writers and stdout-only `result`
  - IDs and names (interfaces 5.7) and the private `~/.gpubox` state
  - consent with no bypass (no `--yes`, flag, env var or config key)
  - the UI's loopback guard
  - one commit per task, by the main session, locally only
- **Identities (interfaces 7):**
  - gpubox reads the `gpubox` stack with the human's source profile (`[aws] profile`, or the boto3 chain). Then it assumes the stack's `RoleArn` (the operator) for every SageMaker, S3, CloudWatch, Logs and Auto Scaling call.
  - Containers run as `RuntimeRoleArn`, the only role the operator may pass.
  - The role session lives in the process's memory only. It re-assumes itself before it expires. An MFA code works once, so an MFA-backed session renews only with a fresh code (below).
  - M1a proves the operator-role deletes, M0 did not: M0 (h) deleted everything as admin. Task 8's T2 deploy test runs the first DeleteInferenceComponent as the operator, before Task 9 relies on it. Task 8 Step 20 holds the bootstrap fallback.
  - Bootstrap 0.6-draft tag-scopes the Application Auto Scaling writes (Task 8 Steps 21 to 24, spec 9.7). RegisterScalableTarget and TagResource need `gpubox:app` in the request's tags. Every other scaling write needs it on the target. TagResource stays for one reason: AWS authorizes a RegisterScalableTarget that sends Tags as RegisterScalableTarget plus TagResource (Service Authorization Reference, Application Auto Scaling). gpubox always registers with its tags. In 0.5-draft the policy allowed every write on `"*"` with only `service-namespace=sagemaker`. A mistyped `stop` or `down` could therefore change a foreign scalable target (part 2 S2). Tag-scoping blocks that accident on an untagged foreign target. It does not block a deliberate request that sends `gpubox:app`. TagResource can tag a foreign target into scope, and a later call can then change it. A tagged registration can also set a foreign target's bounds. Both stay the recorded residual (Task 16, spec 9.7, interfaces 7). This plan does not claim them closed.
- **MFA:**
  - With `mfa_serial` set, read-only commands (`plan`, `status`, `logs`, `down --plan`) read as the source identity.
  - Gated commands take the code after consent: from the TTY prompt, or as `mfa_code` in the consent POST.
  - A renewal needs a fresh code. A TTY apply asks for one when botocore refreshes the session. `gpubox ui`'s apply thread cannot ask. It therefore refuses an apply whose waits could outlast one session, before any write (`mfa-session-too-short`).
  - The consent page shows a 6-digit MFA field when `mfa_serial` is set. gpubox refuses an approval without the code with 400 `mfa-required`, and the plan stays pending.
  - `invoke` asks for it on a TTY. The UI's invoke proxy cannot ask for a code in M1a, so under MFA it answers 412 `mfa-required` and names `gpubox invoke`.
  - Gated commands refuse `--profile`, so a `gpubox ui` approval applies as the same identity.
- **Region:** M1a supports us-east-1 only, where the static prices and the image pins live. Another region stops `plan` with `preflight`/`region-unsupported`. Image accounts differ by region. 763104351884 serves only the 16 core regions, and TEI has its own map. The per-region image-account map therefore arrives with multi-region support, not in M1a. M1a holds no code for it (research change 24).
- **When writes happen:**
  - `plan` makes only Get, List and Describe calls, and builds the bundle locally.
  - Writes happen only inside an approved apply. They happen after a fresh render matched the approved hash, and after the identity pin passed: account and region equal the plan's.
  - A refusal at that point is a `consent` event with status `failed`.
  - A botocore error on a read-only path (`plan`, `status`, `logs`, the re-render before an apply) is `preflight` with the AWS error code (`aws.reads`), never an internal error.
- **One terminal failure per apply (spec 8.2):**
  - gpubox marks a failure that a phase event (or a `consent` `failed` event) already carries as `emitted`. It does not write that failure again.
  - Any other failure of an apply appends one terminal `failed` event to `events.ndjson`: an internal error (with its traceback ID) or Ctrl-C (`interrupted`). This holds on the CLI path and the UI path, so `gpubox events --follow` always ends.
- **Billing after a failure:**
  - Once the endpoint exists, a failed deploy's fix says the endpoint still bills, with its rate, and names `gpubox down`.
  - A smoke failure still arms scale to zero, so scale to zero releases a broken but InService copy once it is idle.
  - A `down` that stops early says in the cause what still bills, and whether scale to zero is still armed.
- **The ledger comes first (interfaces 5.6):**
  - `intent` (fsynced) goes before each create, and `created` (with its ARN) after it.
  - gpubox writes `deleted` only after Describe says "not found" under the pinned identity.
  - gpubox writes `blob` before each weights prefix or bundle upload, and before it reuses one.
- **M0 rules in the code:**
  - CPU IC: 2 cores + 4096 MB (a).
  - GPU IC: 1 core + 512 MB + the GPU. gpubox retries only placement errors, with backoff (sizing probe).
  - AMIs per digest: vLLM `al2023-ami-sagemaker-inference-gpu-4-1` (c), Ray CUDA `al2-ami-sagemaker-inference-gpu-3-1` (e). A cu130 image runs only on gpu-4-1: gpu-3-1 is no fallback for it (research changes 5 and 15).
  - Staged weights mount at `/opt/ml/additional-model-data-sources/weights` (d).
  - 424 with `{"error":"loading"}` means still loading, and 400 "has no capacity" means zero copies (b, d).
  - Wait for InService before every IC update (g).
  - To remove a Creating IC, delete the endpoint (f). The same holds for an Updating IC: an IC in `UPDATE_RC_IN_PROGRESS` refuses further calls until it settles (h, attempt 4).
  - A recreated IC keeps its name `gpubox-<id>` (interfaces 5.7). gpubox reuses the name only after Describe confirms the old IC is gone (`create_ic_placed` waited for "not found" too).
  - A g6 endpoint can take 27 min to start (e).
  - The idle tail is 883 s to 0 copies and 1644 s to 0 instances (b).
  - `CreateInferenceComponent` sends tags but has no tag condition, and the `AutoScalingCallerCheck` broadening stays as it is (h). So the linter is the only guard that an IC carries its `gpubox:*` tags, which `ChangeOnlyOwnNamedTagged` needs for its delete.
- **Deadlines (interfaces 5.9, with M0 (e)):**

  | Wait | Deadline |
  |---|---|
  | Endpoint InService | 60 min |
  | IC InService | 35 min (the 1800 s startup timeouts plus 5 min) |
  | Each delete | 15 min |
  | A stuck IC | 35 min |
  | `stop` | 15 min |
  | `start` | 60 min |
  | Smoke | 3 tries |

  Long waits print a progress line every 2 minutes on a TTY.
- **Event details:** counts and timings only (`events.PHASE_DETAIL`). The M2 dashboard streams events to the browser, which never sees names. Names and ARNs go to the `result` line, the ledger and `plan.json`.
- **S3:**
  - There are no object tags, because the operator role has no `s3:PutObjectTagging`.
  - Bundles go to `bundles/<sha256>.tar.gz`, and weights to `weights/<org>--<name>/<sha>/`, with `gpubox-manifest.json` written last and `IfNoneMatch`.
  - `down` deletes a blob only when no other `gpubox-*` Model in the account and region references it.
- **Tests, no mocks** (working-rules):
  - No moto, botocore Stubber, `unittest.mock`, or fake AWS, Hub or Kubernetes responses.
  - T0: pure logic, request shapes checked offline with `botocore.validate`, plus real local processes, ptys and uvicorn.
  - T1: the real Hub.
  - T2 tests:
    - Marked `aws`, they run only with `GPUBOX_T2=1`, against <test-account> with `<admin test profile>` from `~/.gpubox-test/aws-config`. Every AWS test runs there (working-rules, `8b72823`). <retired-account> is retired.
    - The `gpubox` stack exists only while a test session runs. The `t2` fixture shares the spike's `aws_stack` session fixture. The last session out reaps everything and deletes the stack.
    - Each test app carries the tag `gpubox:app=test-<deployment id>`. Each test deletes everything in `finally`. The reaper must find nothing.
    - The per-test reaper never deletes the shared, content-addressed `weights/` prefix. Only the session-end `aws_stack` sweep does. gpubox's own `down` still removes an unreferenced one, and the tests check that.
    - Consent comes through `approve_plan` (library), a pty (CLI) and the real consent endpoint (UI).
- **Cost:**
  - CPU T2 tests run on ml.c6i.xlarge at $0.204/h, and the GPU test on ml.g6.xlarge at $1.1267/h. Each test states its estimate (Task 16 lists them all).
  - The whole T2 suite is about $1.50. The two-instance check belongs to M0 (i) and is not part of it. The IAM scaling check is $0.
  - No budgets, email or notifications (working-rules).
- **Concurrency with M0:** T2 runs one test at a time (`~/.gpubox-spike-locks/t2.lock`). Don't run it while a spike test runs: they share quotas (the stack locks already keep a parallel session's stack alive).

## Review Focus

1. **A teardown starts while the IC is still Creating**, for example after `deploy` was killed mid-apply. Expected: gpubox does not attempt DeleteInferenceComponent, because the IC refuses a delete while Creating (M0 (f)). gpubox deletes the endpoint directly, re-checks the IC until it is gone, finds nothing in the sweep, and writes the receipt. The same rule covers an IC stuck in Updating (M0 (h) attempt 4). `test_down_while_ic_creating_deletes_the_endpoint_directly` (T2) and `test_an_ic_that_refuses_deletes_goes_with_its_endpoint` (T0) in Task 9 pin this.
2. **Something in the request set changes between approval and apply**, here `app/`, which moves the bundle hash. Expected: the re-render's hash differs, so the apply stops with `plan-changed`. It writes no ledger, and it creates and uploads nothing. `test_apply_refuses_a_changed_plan` in Task 8 pins this.
3. **`invoke` runs at 0 copies while scale to zero is armed** (min 0, max 1). This is the state after an idle scale-in. A stray InvokeEndpoint there would wake the deployment and start billing (M0 (b)). After `stop` (max 0, where no wake can happen anyway) the test re-arms that state as admin. Expected: gpubox reads CurrentCopyCount and fails `invoke`/`zero-copies` without a call to InvokeEndpoint. 5 minutes later desired copies are still 0, the wake alarm's history has no transition to ALARM, and `NoCapacityInvocationFailures` has no datapoint above 0. A raw InvokeEndpoint then gets 400 "has no capacity". The wake alarm brings a copy back, and `start` serves again. `test_stop_refuses_invoke_without_waking_then_start_serves` in Task 10 pins this.
4. **Two deployments share a content-addressed weights prefix, and one is taken down.** Expected: `down` keeps every object another `gpubox-*` Model still references, and deletes the rest. `test_blobs_are_kept_while_another_model_references_them` in Task 9 pins this.
5. **A render breaks the private, tagged, pinned rules:** a GPU type without `InferenceAmiVersion`, or a secret-looking name or value in the container environment. A create without the three `gpubox:*` tags also breaks them: an IC with no `Tags`, or a scalable target missing `gpubox:deployment`. So does a name outside `gpubox-*`. Expected: `render.lint` raises `preflight`/`lint`. `plan` calls it before it returns, so gpubox writes nothing. `test_linter_rejects_gpu_without_ami_and_secrets_in_env` in Task 3 pins this.

---

## File Structure

```
gpubox/
  src/gpubox/engines.lock.json                 # DLC digests (+ AMI per GPU digest) and the template -> engine map
  src/gpubox/templates/render.py               # app/ renders for init (GLiNER2 in M1a)
  src/gpubox/templates/apps/gliner2/           # config.yaml, deployment.py, code/requirements.txt (from M0)
  src/gpubox/ship/__init__.py
  src/gpubox/ship/bundle.py                    # deterministic tar.gz, secret scan, write-once upload
  src/gpubox/ship/weights.py                   # file selection, staging from the CLI host, manifest last
  src/gpubox/invoke/__init__.py
  src/gpubox/invoke/sagemaker.py               # zero-copy check, classifier, invoke_deployment, smoke
  src/gpubox/targets/__init__.py               # (modified) built-in targets on first use, make_plan
  src/gpubox/targets/sagemaker/allowlist.py    # (modified) quota codes, of_accelerator, fit
  src/gpubox/targets/sagemaker/instances.json  # (modified) endpoint quota codes
  src/gpubox/targets/sagemaker/images.py       # Engine, for_template
  src/gpubox/targets/sagemaker/render.py       # requests, names, reconcile, lint, validate (pure)
  src/gpubox/targets/sagemaker/aws.py          # source session, stack outputs, operator role, identity pin
  src/gpubox/targets/sagemaker/resources.py    # Describe by name
  src/gpubox/targets/sagemaker/preflight.py    # quotas, usage, choose, live state (read-only)
  src/gpubox/targets/sagemaker/phases.py       # phase events, progress lines, state on change
  src/gpubox/targets/sagemaker/apply.py        # the deploy flow
  src/gpubox/targets/sagemaker/lifecycle.py    # stop, start
  src/gpubox/targets/sagemaker/teardown.py     # down, sweep, shared-object rule
  src/gpubox/targets/sagemaker/receipt.py      # the cost receipt
  src/gpubox/targets/sagemaker/status.py       # status and state events
  src/gpubox/targets/sagemaker/logs.py         # CloudWatch tail and reader
  src/gpubox/targets/sagemaker/bootstrap.py    # bootstrap print and status
  src/gpubox/targets/sagemaker/target.py       # SageMakerTarget
  src/gpubox/cli.py                            # (modified) the wired commands
  src/gpubox/ui/server.py                      # (modified) proxy and playground routes
  src/gpubox/ui/static/playground.html         # the NER playground view
  src/gpubox/ui/static/consent.html            # (modified) the MFA code field
  src/gpubox/{state,consent,events,errors}.py, src/gpubox/detect/hub.py   # (modified) small additions
  skills/gpubox-deploy/SKILL.md
  tests/unit/test_{images,bundle,sagemaker_render,sagemaker_aws,sagemaker_preflight,invoke_classify,
                   sagemaker_apply,sagemaker_teardown,sagemaker_lifecycle,bootstrap_print,sagemaker_vllm,skill}.py
  tests/local/test_cli_sagemaker.py, tests/local/test_ui_proxy.py
  tests/aws/{__init__,conftest,t2,deploy_child}.py
  tests/aws/test_t2_{harness,aws,plan,ship,deploy,scaling_iam,teardown,lifecycle,bootstrap,e2e_cli,vllm}.py
  tests/reaper/reap.py, tests/spike/conftest.py  # (modified)
  src/gpubox/bootstrap/gpubox.yaml             # (modified) 0.6-draft: tag-scoped scaling writes
  docs/verification.md                              # (modified) T2 section
```

---

### Task 1: Pinned engines, endpoint quota codes and the fit check

**Files:**
- Create: `src/gpubox/engines.lock.json`, `src/gpubox/targets/sagemaker/images.py`, `tests/unit/test_images.py`
- Modify: `src/gpubox/targets/sagemaker/instances.json` (add each type's endpoint quota code), `src/gpubox/targets/sagemaker/allowlist.py` (replace the whole file: `quota_code`, `of_accelerator`, `fit`)

**Interfaces:**
- Consumes:
  - `GpuboxError` (Part A `errors.py`), `allowlist.load` and `allowlist.price` (Part A, unchanged signatures)
  - the M0 evidence files `tests/spike/images.json` and `docs/spikes/m0/step0-quotas.json` (read by the tests only)
- Produces:
  - `images.Engine(key, uri, tag, accelerator, ami)`, `images.lock() -> dict`, `images.engine(key) -> Engine`, `images.for_template(template) -> Engine`, which raises `preflight`/`template-unavailable` (exit 10) for a template without an image, naming its milestone
  - `engines.lock.json` v1: `sagemaker.{ray-cpu, ray-cuda, huggingface-vllm, tei-cpu}` digest-pinned from `tests/spike/images.json`. The Ray pins record the tags `serve-ml-sagemaker-cpu-v1.5.0` and `serve-ml-sagemaker-cuda-v1.5.0`. They sit next to the same digests M0 resolved from the floating `-v1` tags. ECR lists those digests under `-v1.5.0` (research change 14 and its ECR table). `ami` per GPU digest: vLLM (cu130) takes `al2023-ami-sagemaker-inference-gpu-4-1` only, from M0 (c), with no gpu-3-1 fallback (research change 5). Ray CUDA takes `al2-ami-sagemaker-inference-gpu-3-1` from M0 (e) (research change 15). `templates` maps `gliner2 -> ray-cpu` (Task 15 adds `llm`)
  - `allowlist.Instance.quota_code` (`L-28FF72CA`, `L-9A5FC4CF`, `L-D470D954`), `allowlist.of_accelerator("cpu"|"gpu") -> list[str]` in table order, `allowlist.fit(weights_bytes, instance_type) -> {ok, need_gb, have_gb, against}` (weights x 1.5 against GPU memory, or 75% of instance memory on CPU)

- [ ] **Step 1: Write the failing test `tests/unit/test_images.py`**

```python
import json
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist, images

REPO = Path(__file__).resolve().parents[2]
# Research change 14: M0 resolved the floating -v1 Ray tags to these digests, and ECR lists the same digests as -v1.5.0.
RAY_TAGS = {"ray-cpu": "serve-ml-sagemaker-cpu-v1.5.0", "ray-cuda": "serve-ml-sagemaker-cuda-v1.5.0"}
# Research changes 5 and 15: cu130 vLLM only on gpu-4-1 (M0 (c)); Ray CUDA on gpu-3-1 (M0 (e)).
AMIS = {"ray-cpu": None, "ray-cuda": "al2-ami-sagemaker-inference-gpu-3-1",
        "huggingface-vllm": "al2023-ami-sagemaker-inference-gpu-4-1", "tei-cpu": None}


def test_every_engine_is_digest_pinned_from_the_m0_images():
    m0 = json.loads((REPO / "tests/spike/images.json").read_text())
    by_key = {"ray-cpu": "ray-cpu", "ray-cuda": "ray-cuda", "huggingface-vllm": "vllm", "tei-cpu": "tei-cpu"}
    for key, spike_key in by_key.items():
        e = images.engine(key)
        assert images.DIGEST_URI.match(e.uri), e.uri
        assert e.uri == m0[spike_key]["uri"]                                  # the digest M0 ran, byte for byte
        assert e.tag == RAY_TAGS.get(key, m0[spike_key]["tag"]), (key, e.tag)


def test_gpu_engines_record_an_ami_and_cpu_engines_none():
    assert {k: images.engine(k).ami for k in images.lock()["sagemaker"]} == AMIS
    for key in images.lock()["sagemaker"]:
        e = images.engine(key)
        assert (e.ami is not None) == (e.accelerator == "gpu"), key
        if "cu130" in e.tag:                                     # no gpu-3-1 fallback for a cu130 image
            assert e.ami == "al2023-ami-sagemaker-inference-gpu-4-1", key


def test_the_hero_template_runs_on_ray_cpu():
    e = images.for_template("gliner2")
    assert (e.key, e.accelerator, e.ami) == ("ray-cpu", "cpu", None)


def test_a_template_without_an_image_is_template_unavailable():
    with pytest.raises(GpuboxError) as e:
        images.for_template("text-to-image")
    assert (e.value.code, e.value.exit_code) == ("template-unavailable", 10) and "M1b" in e.value.fix


def test_quota_codes_match_m0_step0():
    q = json.loads((REPO / "docs/spikes/m0/step0-quotas.json").read_text())["quotas"]
    assert {t: i.quota_code for t, i in allowlist.load().items()} == {t: v["quota_code"] for t, v in q.items()}


def test_accelerator_order_is_the_allowlist_order():
    assert allowlist.of_accelerator("cpu") == ["ml.c6i.xlarge", "ml.c7i.xlarge"]
    assert allowlist.of_accelerator("gpu") == ["ml.g6.xlarge"]


@pytest.mark.parametrize("weights,instance,ok", [
    (833_938_108, "ml.c6i.xlarge", True),        # fastino/gliner2-base-v1 model.safetensors at the pinned sha
    (14 * 10**9, "ml.c6i.xlarge", False),
    (1_503_300_328, "ml.g6.xlarge", True),       # Qwen/Qwen3-0.6B
    (20 * 10**9, "ml.g6.xlarge", False),
])
def test_fit_check(weights, instance, ok):
    assert allowlist.fit(weights, instance)["ok"] is ok
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_images.py -v`
Expected: an ERROR during collection: `ImportError: cannot import name 'images' from 'gpubox.targets.sagemaker'`.

- [ ] **Step 3: Create `src/gpubox/engines.lock.json`**

```json
{
  "v": 1,
  "as_of": "2026-10-11",
  "region": "us-east-1",
  "source": "tests/spike/images.json: M0 resolved each tag to its digest through ECR. The Ray digests M0 got from the floating -v1 tags are the -v1.5.0 digests (read-only ecr describe-images, 2026-10-11), so the Ray pins record -v1.5.0. cu130 images run on al2023-ami-sagemaker-inference-gpu-4-1 only. M1a pins by hand; from M2 a bump script proposes new digests, and a bump lands only after the T2 template tests pass for that digest.",
  "sagemaker": {
    "ray-cpu": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray@sha256:1034b43dc77db55e45752be37ba487e1feb0d4ed7c5ab700ed28dded9aa4cb2d",
                "tag": "serve-ml-sagemaker-cpu-v1.5.0", "accelerator": "cpu", "ami": null},
    "ray-cuda": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray@sha256:751de62bdcd8e76b39452dd5ef5bd3eb165ce9f22b202cb78378fc4d1ff1e343",
                 "tag": "serve-ml-sagemaker-cuda-v1.5.0", "accelerator": "gpu", "ami": "al2-ami-sagemaker-inference-gpu-3-1"},
    "huggingface-vllm": {"uri": "763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm@sha256:9429cd9d17eca19939b054063bf93348b09b04ce22a1d45b6cea72be5e46d782",
                         "tag": "0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04", "accelerator": "gpu",
                         "ami": "al2023-ami-sagemaker-inference-gpu-4-1"},
    "tei-cpu": {"uri": "683313688378.dkr.ecr.us-east-1.amazonaws.com/tei-cpu@sha256:0c2a795db4354fe80f7bb42a50a43c2c9acc3d9d27d6f98315009261368afd54",
                "tag": "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04", "accelerator": "cpu", "ami": null}
  },
  "templates": {"gliner2": "ray-cpu"}
}
```

- [ ] **Step 4: Create `src/gpubox/targets/sagemaker/images.py`**

```python
"""Pinned SageMaker DLC images (`engines.lock.json`, spec section 3). M1a pins digests by hand."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

from gpubox.errors import GpuboxError

DIGEST_URI = re.compile(r"^\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$")
LATER = {"llm": "M1a if GPU quota allows, else M1b", "generative-reranker": "M1b", "text-to-image": "M1b",
         "text-to-audio": "M1b", "embeddings": "M1b", "reranker": "M1b", "ner": "M1b", "classifier": "M1b",
         "custom": "M1b"}


@dataclass(frozen=True)
class Engine:
    key: str
    uri: str
    tag: str
    accelerator: str          # cpu | gpu
    ami: str | None           # InferenceAmiVersion; every GPU image records one (spec section 4)


@lru_cache(maxsize=1)
def lock() -> dict:
    return json.loads(resources.files("gpubox").joinpath("engines.lock.json").read_text())


def engine(key: str) -> Engine:
    e = lock()["sagemaker"][key]
    return Engine(key=key, uri=e["uri"], tag=e["tag"], accelerator=e["accelerator"], ami=e["ami"])


def for_template(template: str) -> Engine:
    key = lock()["templates"].get(template)
    if key is None:
        raise GpuboxError("preflight", "template-unavailable",
                          f"the {template} template has no SageMaker image in this build",
                          f"it lands in {LATER.get(template, 'a later milestone')}; the M1a hero is gliner2")
    return engine(key)
```

- [ ] **Step 5: Replace the whole file `src/gpubox/targets/sagemaker/instances.json`**

```json
{
  "v": 1,
  "region": "us-east-1",
  "as_of": "2026-10-11",
  "instances": [
    {"type": "ml.c6i.xlarge", "arch": "amd64", "vcpu": 4, "memory_gib": 8, "gpu": null,
     "usd_per_hour": 0.204, "endpoint_quota_code": "L-28FF72CA", "used_by": ["CPU templates", "fault tests"]},
    {"type": "ml.c7i.xlarge", "arch": "amd64", "vcpu": 4, "memory_gib": 8, "gpu": null,
     "usd_per_hour": 0.214, "endpoint_quota_code": "L-9A5FC4CF", "used_by": ["CPU templates"]},
    {"type": "ml.g6.xlarge", "arch": "amd64", "vcpu": 4, "memory_gib": 16,
     "gpu": {"count": 1, "model": "L4", "memory_gb": 24},
     "usd_per_hour": 1.1267, "endpoint_quota_code": "L-D470D954", "used_by": ["vLLM", "Ray CUDA", "TEI on GPU"]}
  ]
}
```

- [ ] **Step 6: Replace the whole file `src/gpubox/targets/sagemaker/allowlist.py`**

```python
"""The SageMaker instance allowlist that ships in the wheel (interfaces doc 5.8). Users can't add types in v1."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

FIT_HEADROOM = 1.5          # weights x 1.5 must fit: load-time copies, activations, the runtime (M1a fit check)
CPU_USABLE = 0.75           # of instance memory on CPU types; the rest is the OS, the Ray processes and the agent


@dataclass(frozen=True)
class Instance:
    type: str
    arch: str
    vcpu: int
    memory_gib: int
    gpu: dict | None
    usd_per_hour: float
    quota_code: str = ""     # the "<type> for endpoint usage" Service Quotas code (M0 step 0)


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(resources.files("gpubox.targets.sagemaker").joinpath("instances.json").read_text())


def load() -> dict[str, Instance]:
    keys = ("type", "arch", "vcpu", "memory_gib", "gpu", "usd_per_hour")
    return {i["type"]: Instance(**{k: i[k] for k in keys}, quota_code=i["endpoint_quota_code"])
            for i in _data()["instances"]}


def price(instance_type: str) -> dict:
    d = _data()
    return {"usd": load()[instance_type].usd_per_hour, "source": f"static {d['region']} rate", "as_of": d["as_of"]}


def of_accelerator(accelerator: str) -> list[str]:
    """Allowlisted types for an image's accelerator, in table order (CPU: c6i, then c7i)."""
    return [t for t, i in load().items() if (i.gpu is not None) == (accelerator == "gpu")]


def fit(weights_bytes: int, instance_type: str) -> dict:
    """The M1a fit check: weights with headroom against GPU memory, or against usable instance memory on CPU."""
    i = load()[instance_type]
    have = i.gpu["memory_gb"] * 10**9 if i.gpu else i.memory_gib * 2**30 * CPU_USABLE
    need = weights_bytes * FIT_HEADROOM
    return {"ok": need <= have, "need_gb": round(need / 10**9, 2), "have_gb": round(have / 10**9, 2),
            "against": "gpu memory" if i.gpu else "instance memory"}
```

- [ ] **Step 7: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_images.py tests/unit/test_config.py -v`
Expected: 25 passed (the 10 new tests, and Part A's 15 config tests still pass).

- [ ] **Step 8: Commit**

```bash
git add src/gpubox/engines.lock.json src/gpubox/targets/sagemaker/images.py src/gpubox/targets/sagemaker/instances.json src/gpubox/targets/sagemaker/allowlist.py tests/unit/test_images.py
git commit -m "M1a-B: pinned DLC digests with per-digest AMIs, endpoint quota codes, the fit check"
```

---

### Task 2: The GLiNER2 app render and the deterministic code bundle

**Files:**
- Create: `src/gpubox/templates/apps/gliner2/config.yaml`, `src/gpubox/templates/apps/gliner2/deployment.py`, `src/gpubox/templates/apps/gliner2/code/requirements.txt`, `src/gpubox/templates/render.py`, `src/gpubox/ship/__init__.py`, `src/gpubox/ship/bundle.py`, `tests/unit/test_bundle.py`, `tests/local/test_cli_sagemaker.py`
- Modify: `src/gpubox/cli.py` (`_init` renders the template's `app/`)

**Interfaces:**
- Consumes:
  - the proven M0 bundle `tests/spike/apps/gliner2`. It keeps config.yaml and the pinned requirements byte for byte. Its deployment.py drops the spike-only probe and load delay, and adds the route check
  - Part A `cli._init`, `GpuboxError`
- Produces:
  - `templates.render.APP_TEMPLATES = ("gliner2",)`, `render_app(template, app_dir) -> list[str]` (never overwrites a file that exists)
  - `ship.bundle.Bundle(data, sha256, files)` with `.key == "bundles/<sha256>.tar.gz"`, and `ship.bundle.build(root) -> Bundle`: sorted entries, zeroed mtimes and owners, gzip mtime 0. The default excludes are `.env*`, `*.pem`, `*.key`, `*credentials*`, `id_*`, `*.pyc`, `.aws/`, `.git/`, `__pycache__/`, `.venv/`. The errors are `preflight`/`secret-scan`, `bundle-symlink`, `no-app`, `bundle-too-large` (50 MiB)
  - the GLiNER2 app contract. The env is `GPUBOX_MODEL_ID`, `GPUBOX_REVISION`, `GPUBOX_WEIGHTS`. The route is `/predict` through `x-amzn-sagemaker-custom-attributes`. It answers 503 `{"error":"loading"}` while it loads, and 500 `{"error":"load-failed","detail"}` once the load has failed (Task 6 reports that as `model-load`, not "still loading"). The body is `{entities: [{label, text, start, end, score}]}` (interfaces 6.2)

- [ ] **Step 1: Write the failing test `tests/unit/test_bundle.py`**

```python
import io
import os
import tarfile
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.ship.bundle import build
from gpubox.templates.render import render_app

REPO = Path(__file__).resolve().parents[2]
PROVEN = REPO / "tests/spike/apps/gliner2"


def _app(tmp_path) -> Path:
    render_app("gliner2", tmp_path)
    return tmp_path / "app"


def test_gliner2_render_keeps_the_proven_config_and_pins(tmp_path):
    assert render_app("gliner2", tmp_path) == ["code/requirements.txt", "config.yaml", "deployment.py"]
    app = tmp_path / "app"
    assert (app / "config.yaml").read_text() == (PROVEN / "config.yaml").read_text()
    assert (app / "code/requirements.txt").read_text() == (PROVEN / "code/requirements.txt").read_text()
    assert "x-amzn-sagemaker-custom-attributes" in (app / "deployment.py").read_text()


def test_render_never_overwrites_user_edits(tmp_path):
    app = _app(tmp_path)
    (app / "deployment.py").write_text("# mine\n")
    assert render_app("gliner2", tmp_path) == []
    assert (app / "deployment.py").read_text() == "# mine\n"
    assert render_app("custom", tmp_path / "other") == []


def test_bundle_is_deterministic_and_has_config_at_the_root(tmp_path):
    app = _app(tmp_path)
    a = build(app)
    os.utime(app / "deployment.py", (1, 1))
    b = build(app)
    assert a.sha256 == b.sha256 and a.data == b.data and len(a.sha256) == 64
    assert a.key == f"bundles/{a.sha256}.tar.gz"
    with tarfile.open(fileobj=io.BytesIO(a.data), mode="r:gz") as tar:
        assert tar.getnames() == ["code/requirements.txt", "config.yaml", "deployment.py"]
        assert {m.mtime for m in tar.getmembers()} == {0}


def test_default_excludes_leave_the_hash_alone(tmp_path):
    app = _app(tmp_path)
    before = build(app).sha256
    (app / ".env").write_text("SECRET=x\n")
    (app / "id_rsa").write_text("x\n")
    (app / ".aws").mkdir()
    (app / ".aws" / "config").write_text("[default]\n")
    (app / "__pycache__").mkdir()
    (app / "__pycache__" / "deployment.cpython-313.pyc").write_bytes(b"\0")
    after = build(app)
    assert after.sha256 == before and ".env" not in after.files


def test_a_changed_file_changes_the_hash(tmp_path):
    app = _app(tmp_path)
    before = build(app).sha256
    (app / "deployment.py").write_text((app / "deployment.py").read_text() + "\n# edit\n")
    assert build(app).sha256 != before


def test_secret_in_code_stops_the_plan(tmp_path):
    app = _app(tmp_path)
    (app / "settings.py").write_text('HF = "hf_' + "a" * 34 + '"\n')
    with pytest.raises(GpuboxError) as e:
        build(app)
    assert (e.value.code, e.value.exit_code) == ("secret-scan", 10) and "settings.py" in e.value.cause


def test_symlinks_and_missing_apps_stop_the_plan(tmp_path):
    app = _app(tmp_path)
    (app / "link.py").symlink_to(app / "deployment.py")
    with pytest.raises(GpuboxError) as e:
        build(app)
    assert e.value.code == "bundle-symlink"
    with pytest.raises(GpuboxError) as e:
        build(tmp_path / "nothing")
    assert e.value.code == "no-app"
```

- [ ] **Step 2: Write the failing CLI test `tests/local/test_cli_sagemaker.py`**

```python
"""The SageMaker commands' local paths: everything here stops before any AWS call (T0)."""
import json

from typer.testing import CliRunner

from gpubox.cli import app

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def test_init_renders_the_hero_app(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "--blank", "--template", "gliner2", "--dir", str(tmp_path / "g"), "--json")
    assert r.exit_code == 0, r.stderr
    app_dir = tmp_path / "g" / "app"
    assert sorted(p.relative_to(app_dir).as_posix() for p in app_dir.rglob("*") if p.is_file()) == [
        "code/requirements.txt", "config.yaml", "deployment.py"]
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_bundle.py tests/local/test_cli_sagemaker.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.ship'`.

- [ ] **Step 4: Create `src/gpubox/templates/apps/gliner2/config.yaml`**

```yaml
applications:
  - name: gliner2
    route_prefix: /
    import_path: deployment:app
```

- [ ] **Step 5: Create `src/gpubox/templates/apps/gliner2/code/requirements.txt`**

```text
gliner2[local]==2.1.0
# Pinned to the Ray 2.59 SageMaker DLC (docker/ray/pyproject.toml) so pip keeps the preinstalled CPU torch.
torch==2.10.0
transformers==5.19.0
```

- [ ] **Step 6: Create `src/gpubox/templates/apps/gliner2/deployment.py` (it imports Ray, so it is package data that only the DLC runs. Nothing in gpubox imports it)**

```python
"""GLiNER2 on the Ray Serve SageMaker DLC (the M0 (a) and (d) app). `gpubox init` wrote this; edit it freely.

gpubox sets GPUBOX_MODEL_ID, GPUBOX_REVISION (a commit sha) and GPUBOX_WEIGHTS (the staged weights channel) on the
Model. While the model loads, every request gets 503 {"error": "loading"}; callers of InvokeEndpoint see it as
424 ModelError (M0 (d)), and gpubox reports "still loading". If the load fails, every request gets
500 {"error": "load-failed", "detail": <the error>}, which gpubox reports as a model-load failure with that cause.
"""
import os
import threading

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

WEIGHTS = os.environ.get("GPUBOX_WEIGHTS", "")
MODEL_ID = os.environ.get("GPUBOX_MODEL_ID", "fastino/gliner2-base-v1")
REVISION = os.environ.get("GPUBOX_REVISION", "main")
ROUTES = ("/predict",)


def _route(custom_attributes: str) -> str:
    parts = dict(p.strip().split("=", 1) for p in custom_attributes.split(";") if "=" in p)
    return parts.get("route", "") or "/predict"


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
class Gliner2:
    def __init__(self):
        self.model, self.error = None, None
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from gliner2 import GLiNER2
            path = WEIGHTS
            if not path:
                from huggingface_hub import snapshot_download
                path = snapshot_download(MODEL_ID, revision=REVISION)
            self.model = GLiNER2.from_pretrained(path)
        except Exception as e:  # surfaced through the load-failed body
            self.error = repr(e)

    async def __call__(self, request: Request):
        route = _route(request.headers.get("x-amzn-sagemaker-custom-attributes", ""))
        if route not in ROUTES:
            return JSONResponse({"error": "unknown-route", "route": route}, status_code=404)
        if self.model is None:
            if self.error is not None:          # it will never load: say so, so nobody waits for it
                return JSONResponse({"error": "load-failed", "detail": self.error}, status_code=500)
            return JSONResponse({"error": "loading"}, status_code=503)
        body = await request.json()
        out = self.model.extract_entities(body["text"], body["labels"], include_confidence=True, include_spans=True)
        entities = [{"label": label, "text": e["text"], "start": e["start"], "end": e["end"], "score": e.get("confidence")}
                    for label, items in out["entities"].items() for e in items]
        threshold = body.get("threshold")
        if threshold is not None:
            entities = [e for e in entities if (e["score"] or 0) >= float(threshold)]
        return JSONResponse({"entities": entities})


app = Gliner2.bind()
```

- [ ] **Step 7: Create `src/gpubox/templates/render.py`**

```python
"""App renders for `gpubox init` (spec section 5). M1a ships the GLiNER2 Ray app; the other templates follow in M1b."""
from __future__ import annotations

from importlib import resources
from pathlib import Path

APP_TEMPLATES = ("gliner2",)


def _walk(node, rel: str = ""):
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        path = f"{rel}{child.name}"
        if child.is_dir():
            if child.name != "__pycache__":
                yield from _walk(child, path + "/")
        else:
            yield path, child


def render_app(template: str, app_dir: Path) -> list[str]:
    """Write the template's files under app_dir/app. Files that already exist are kept (they may hold user edits).
    Returns the relative paths it wrote."""
    if template not in APP_TEMPLATES:
        return []
    out, written = app_dir / "app", []
    for rel, src in _walk(resources.files("gpubox.templates").joinpath(f"apps/{template}")):
        dest = out / rel
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
        written.append(rel)
    return written
```

- [ ] **Step 8: Create `src/gpubox/ship/__init__.py`**

```python
"""Shipping code and weights to the gpubox bucket (spec section 3, `ship/`)."""
```

- [ ] **Step 9: Create `src/gpubox/ship/bundle.py` (Task 7 adds `upload`)**

```python
"""Deterministic code bundles (spec section 4, `bundle`): a tar.gz of app/, scanned for secrets, named by its sha256.

The same app/ always gives the same bytes (sorted entries, zeroed times and owners), so `plan` can hash the bundle
locally, and `apply` refuses to upload anything consent didn't cover.
"""
from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

from gpubox.errors import GpuboxError

EXCLUDE_FILES = (".env*", "*.pem", "*.key", "*credentials*", "id_*", "*.pyc")
EXCLUDE_DIRS = (".aws", ".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints")
SECRET_PATTERNS = (re.compile(rb"hf_[A-Za-z0-9]{30,}"), re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
                   re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"))
MAX_BYTES = 50 * 2**20


@dataclass(frozen=True)
class Bundle:
    data: bytes
    sha256: str
    files: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"bundles/{self.sha256}.tar.gz"


def _included(rel: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    return not any(fnmatch.fnmatch(rel.name, pat) for pat in EXCLUDE_FILES)


def collect(root: Path) -> list[Path]:
    """Regular files under root, minus the default excludes. A symlink stops the plan: it could point anywhere."""
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not _included(rel):
            continue
        if p.is_symlink():
            raise GpuboxError("preflight", "bundle-symlink", f"app/{rel.as_posix()} is a symlink",
                              "replace it with the file itself; bundles hold regular files only")
        if p.is_file():
            out.append(p)
    return out


def scan(rel: str, data: bytes) -> None:
    if any(pat.search(data) for pat in SECRET_PATTERNS):
        raise GpuboxError("preflight", "secret-scan", f"app/{rel} looks like it holds a secret",
                          "remove it from app/; bundles already leave out .env*, *.pem, .aws/, *credentials* and id_*")


def build(root: Path) -> Bundle:
    if not root.is_dir():
        raise GpuboxError("preflight", "no-app", f"{root} is missing", "re-run gpubox init, or write your app in app/")
    files = collect(root)
    if not files:
        raise GpuboxError("preflight", "no-app", f"{root} holds no files", "re-run gpubox init, or write your app in app/")
    buf, rels = io.BytesIO(), []
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar:
            for p in files:
                rel, data = p.relative_to(root).as_posix(), p.read_bytes()
                scan(rel, data)
                info = tarfile.TarInfo(rel)
                info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0, 0, "", ""
                info.mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
                tar.addfile(info, io.BytesIO(data))
                rels.append(rel)
    data = buf.getvalue()
    if len(data) > MAX_BYTES:
        raise GpuboxError("preflight", "bundle-too-large", f"app/ packs to {len(data)} bytes (the cap is {MAX_BYTES})",
                          "keep weights and data out of app/; gpubox stages weights itself")
    return Bundle(data=data, sha256=hashlib.sha256(data).hexdigest(), files=tuple(rels))
```

- [ ] **Step 10: In `src/gpubox/cli.py`, add the import after the `playground` import.** Replace:

```python
from gpubox.templates.playground import playground
```

with:

```python
from gpubox.templates.playground import playground
from gpubox.templates.render import render_app
```

- [ ] **Step 11: In `_init`, render the app before writing `gpubox.toml`.** Replace:

```python
    (app_dir / "app").mkdir(parents=True, exist_ok=True)
    write_app(app_dir / APP_FILE, cfg)
```

with:

```python
    (app_dir / "app").mkdir(parents=True, exist_ok=True)
    render_app(tmpl, app_dir)                             # the template's app/ files (GLiNER2 in M1a)
    write_app(app_dir / APP_FILE, cfg)
```

- [ ] **Step 12: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_bundle.py tests/local/test_cli_sagemaker.py -v`
Expected: 8 passed.

- [ ] **Step 13: Commit**

```bash
git add src/gpubox/templates/apps src/gpubox/templates/render.py src/gpubox/ship src/gpubox/cli.py tests/unit/test_bundle.py tests/local/test_cli_sagemaker.py
git commit -m "M1a-B: GLiNER2 app render from the M0 bundle; deterministic, secret-scanned code bundles"
```

---

### Task 3: The SageMaker request renderer and the plan linter

**Files:**
- Create: `src/gpubox/targets/sagemaker/render.py`, `tests/unit/test_sagemaker_render.py`

**Interfaces:**
- Consumes:
  - Part A `ids.endpoint_name`, `ids.ic_name`, `ids.model_name`, `ids.app_dir_name`, `ids.aws_tags` (exact names. gpubox calls `model_name(dep, request)` on the request body without its name and `Tags`)
  - `allowlist.load` (Task 1), `images.Engine` (Task 1), `GpuboxError`
  - botocore's bundled service models through `botocore.validate.validate_parameters` (offline, spec 9.1)
- Produces:
  - `render.Inputs(deployment, app, model, revision, template, instance_type, engine, bucket, runtime_role_arn, weights_files, bundle_sha256, bundle_files=())`
  - `render.deploy_requests(inp) -> list[dict]`: entries `{kind, name, action, api, request}` in apply order: weights, bundle, model, endpoint-config, endpoint, inference-component, scalable-target, scaling-policy (tt), scaling-policy (wake), alarm. `api` is `service:Operation`. `request` is the exact boto3 kwargs
  - `render.names(dep) -> {endpoint, ic, resource_id, tt_policy, wake_policy, alarm, log_groups}`, `render.weights_prefix(model, sha)`, `render.delete_request(kind, name) -> dict`
  - `render.Live` and `render.reconcile(reqs, live) -> list[dict]`: existing resources become `none`. A changed Model recreates the IC with its scaling (M1a redeploy). `endpoint-change`, `endpoint-failed` and `busy` stop the plan
  - `render.validate(reqs)` (raises `ValueError` on a malformed request) and `render.lint(reqs)` (`preflight`/`lint`: names, tags, 63-character SageMaker names, GPU without `InferenceAmiVersion`, secrets in container env)
  - constants `DIM`, `WEIGHTS_MOUNT`, `STARTUP_S = 1800`, `WAKE_POLICY_ARN`, `CPU_IC` (2 cores + 4096 MB, M0 (a)), `GPU_IC` (1 core + 512 MB + 1 GPU, M0 sizing), `RAY_ENGINES`, `RAY_ENV`, `DATA_CACHE`, `SCALING_KINDS`
  - every IC's `Specification.DataCacheConfig` is `{EnableCaching: true}` (research change 26. Task 8's T2 deploy test reads it from the created IC). The Ray container env adds `RAY_prestart_worker_first_driver=0` (research change 17), and `MinMemoryRequiredInMb` stays at M0's 4096

- [ ] **Step 1: Write the failing test `tests/unit/test_sagemaker_render.py`**

```python
import re

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.render import (WAKE_POLICY_ARN, Inputs, Live, deploy_requests, lint, names, reconcile,
                                             validate)

DEP = "gliner2-base-v1-3fa9c2"
SHA = "f9634218e53580c56edf0de97ca1a7d3f1c2354e"
ROLE = "arn:aws:iam::123456789012:role/gpubox-runtime"


def inputs(**kw) -> Inputs:
    base = dict(deployment=DEP, app="test-run", model="fastino/gliner2-base-v1", revision=SHA, template="gliner2",
                instance_type="ml.c6i.xlarge", engine=images.for_template("gliner2"), bucket="gpubox-123456789012-us-east-1",
                runtime_role_arn=ROLE, weights_files=("config.json", "model.safetensors"), bundle_sha256="ab" * 32,
                bundle_files=("config.yaml", "deployment.py"))
    return Inputs(**{**base, **kw})


def kinds(reqs):
    return [(r["kind"], r["action"]) for r in reqs]


def test_requests_validate_against_the_botocore_models():
    reqs = deploy_requests(inputs())
    validate(reqs)
    lint(reqs)
    assert kinds(reqs) == [("weights", "create"), ("bundle", "create"), ("model", "create"),
                           ("endpoint-config", "create"), ("endpoint", "create"), ("inference-component", "create"),
                           ("scalable-target", "create"), ("scaling-policy", "create"), ("scaling-policy", "create"),
                           ("alarm", "create")]


def test_names_fit_and_are_content_addressed():
    reqs = deploy_requests(inputs())
    by = {r["kind"]: r for r in reqs}
    assert by["endpoint"]["name"] == by["inference-component"]["name"] == f"gpubox-{DEP}"
    assert re.fullmatch(rf"gpubox-{DEP}-[0-9a-f]{{8}}", by["model"]["name"])
    assert re.fullmatch(rf"gpubox-{DEP}-[0-9a-f]{{8}}", by["endpoint-config"]["name"])
    assert all(len(r["name"]) <= 63 for r in reqs if r["api"].startswith("sagemaker:"))
    assert deploy_requests(inputs())[2]["name"] == by["model"]["name"]                       # stable
    assert deploy_requests(inputs(bundle_sha256="cd" * 32))[2]["name"] != by["model"]["name"]  # code changes the Model
    assert deploy_requests(inputs(app="other"))[2]["name"] == by["model"]["name"]             # tags don't
    assert deploy_requests(inputs(instance_type="ml.c7i.xlarge"))[3]["name"] != by["endpoint-config"]["name"]


def test_the_hero_container_mounts_staged_weights_and_the_bundle():
    model = deploy_requests(inputs())[2]["request"]
    c = model["PrimaryContainer"]
    assert c["Image"] == images.for_template("gliner2").uri and "@sha256:" in c["Image"]
    assert c["Environment"] == {"GPUBOX_MODEL_ID": "fastino/gliner2-base-v1", "GPUBOX_REVISION": SHA,
                                "GPUBOX_WEIGHTS": "/opt/ml/additional-model-data-sources/weights",
                                "RAY_prestart_worker_first_driver": "0"}          # research change 17
    assert c["ModelDataSource"]["S3DataSource"]["S3Uri"].endswith(f"bundles/{'ab' * 32}.tar.gz")
    assert c["AdditionalModelDataSources"][0]["S3DataSource"]["S3Uri"] == \
        f"s3://gpubox-123456789012-us-east-1/weights/fastino--gliner2-base-v1/{SHA}/"
    assert model["ExecutionRoleArn"] == ROLE


def test_cpu_ic_reserves_the_m0_shape_and_scales_to_zero():
    by = {(r["kind"], r["name"]): r for r in deploy_requests(inputs())}
    n = names(DEP)
    ic = by[("inference-component", n["ic"])]["request"]
    assert ic["Specification"]["ComputeResourceRequirements"] == {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 4096}
    assert ic["Specification"]["DataCacheConfig"] == {"EnableCaching": True}            # research change 26
    target = by[("scalable-target", n["resource_id"])]["request"]
    assert (target["MinCapacity"], target["MaxCapacity"]) == (0, 1)
    assert by[("alarm", n["alarm"])]["request"]["AlarmActions"] == [WAKE_POLICY_ARN]
    variant = by[("endpoint-config", deploy_requests(inputs())[3]["name"])]["request"]["ProductionVariants"][0]
    assert variant["ManagedInstanceScaling"]["MinInstanceCount"] == 0 and "InferenceAmiVersion" not in variant


def test_every_create_is_tagged():
    for r in deploy_requests(inputs()):
        if r["kind"] in ("weights", "bundle", "scaling-policy"):
            continue
        tags = r["request"]["Tags"]
        keys = set(tags) if isinstance(tags, dict) else {t["Key"] for t in tags}
        assert keys == {"gpubox:app", "gpubox:deployment", "gpubox:version"}, r["kind"]


def test_linter_rejects_gpu_without_ami_and_secrets_in_env():
    reqs = deploy_requests(inputs())
    cfg = next(r for r in reqs if r["kind"] == "endpoint-config")
    cfg["request"]["ProductionVariants"][0]["InstanceType"] = "ml.g6.xlarge"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "InferenceAmiVersion" in e.value.cause
    reqs = deploy_requests(inputs())
    model = next(r for r in reqs if r["kind"] == "model")
    model["request"]["PrimaryContainer"]["Environment"]["HF_TOKEN"] = "x"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert "HF_TOKEN" in e.value.cause
    reqs = deploy_requests(inputs())
    model = next(r for r in reqs if r["kind"] == "model")
    model["request"]["PrimaryContainer"]["Environment"]["NOTE"] = "AKIA" + "A" * 16
    with pytest.raises(GpuboxError):
        lint(reqs)
    # CreateInferenceComponent has no tag condition in gpubox.yaml, so only the linter stops an untagged IC, which
    # ChangeOnlyOwnNamedTagged then couldn't delete and the reaper's tag sweep would miss.
    reqs = deploy_requests(inputs())
    ic = next(r for r in reqs if r["kind"] == "inference-component")
    del ic["request"]["Tags"]
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "missing gpubox tags" in e.value.cause
    reqs = deploy_requests(inputs())
    tgt = next(r for r in reqs if r["kind"] == "scalable-target")
    tgt["request"]["Tags"].pop("gpubox:deployment")
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "missing gpubox tags" in e.value.cause
    reqs = deploy_requests(inputs())
    next(r for r in reqs if r["kind"] == "model")["name"] = "other-x"
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert e.value.code == "lint" and "isn't a gpubox-* name" in e.value.cause


def test_malformed_requests_fail_validation():
    reqs = deploy_requests(inputs())
    reqs[5]["request"]["RuntimeConfig"]["CopyCount"] = "one"
    with pytest.raises(ValueError, match="malformed"):
        validate(reqs)


def test_reconcile_keeps_whats_there_and_recreates_the_ic_on_a_new_model():
    reqs = deploy_requests(inputs())
    by = {r["kind"]: r for r in reqs}
    n = names(DEP)
    scaling = {("scalable-target", n["resource_id"]), ("scaling-policy", n["tt_policy"]),
               ("scaling-policy", n["wake_policy"]), ("alarm", n["alarm"])}
    same = Live(blobs={by["weights"]["name"], by["bundle"]["name"]}, models={by["model"]["name"]},
                endpoint_configs={by["endpoint-config"]["name"]}, endpoint_config=by["endpoint-config"]["name"],
                endpoint_status="InService", ic_model=by["model"]["name"], ic_status="InService", scaling=scaling)
    assert {a for _, a in kinds(reconcile(reqs, same))} == {"none"}
    old = Live(**{**same.__dict__, "ic_model": f"gpubox-{DEP}-00000000", "models": {f"gpubox-{DEP}-00000000"},
                  "blobs": {by["weights"]["name"]}})
    out = reconcile(reqs, old)
    assert kinds(out) == [("weights", "none"), ("bundle", "create"), ("model", "create"), ("endpoint-config", "none"),
                          ("endpoint", "none"), ("alarm", "delete"), ("scaling-policy", "delete"),
                          ("scaling-policy", "delete"), ("scalable-target", "delete"), ("inference-component", "delete"),
                          ("inference-component", "create"), ("scalable-target", "create"), ("scaling-policy", "create"),
                          ("scaling-policy", "create"), ("alarm", "create")]
    validate(out)


def test_reconcile_refuses_endpoint_changes_and_busy_deployments():
    reqs = deploy_requests(inputs())
    with pytest.raises(GpuboxError) as e:
        reconcile(reqs, Live(endpoint_config=f"gpubox-{DEP}-ffffffff", endpoint_status="InService"))
    assert e.value.code == "endpoint-change" and "gpubox down" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        reconcile(reqs, Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Creating"))
    assert e.value.code == "busy" and "35 min" in e.value.fix and "gpubox down" in e.value.fix   # a crash loop never settles
    with pytest.raises(GpuboxError) as e:
        reconcile(reqs, Live(endpoint_config=reqs[3]["name"], endpoint_status="InService", ic_model="x", ic_status="Updating"))
    assert e.value.code == "busy" and "settle" in e.value.fix
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_render.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.render'`.

- [ ] **Step 3: Create `src/gpubox/targets/sagemaker/render.py` (Task 10 adds `lifecycle_requests`, Task 15 the vLLM container)**

```python
"""Plan to the exact boto3 request set that consent covers (spec section 4, part 2 S1). Pure: no AWS calls.

Names follow interfaces 5.7: the endpoint and the IC are `gpubox-<id>`, and the Model and endpoint config are
`gpubox-<id>-<hash8>`, where hash8 hashes the request body without its name and tags. Every create carries the
`gpubox:*` tags. Request entries are `{kind, name, action, api, request}`, run by apply in list order.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from functools import lru_cache

import botocore.session
from botocore.exceptions import ParamValidationError
from botocore.validate import validate_parameters

from gpubox import ids
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.images import Engine

VARIANT = "AllTraffic"
DIM = "sagemaker:inference-component:DesiredCopyCount"
WEIGHTS_MOUNT = "/opt/ml/additional-model-data-sources/weights"     # M0 (d)
STARTUP_S = 1800
WAKE_POLICY_ARN = "${wake-policy-arn}"     # PutScalingPolicy returns the ARN (it holds a random ID); apply fills it in
CPU_IC = {"NumberOfCpuCoresRequired": 2, "MinMemoryRequiredInMb": 4096}                   # M0 (a), ml.c6i.xlarge
GPU_IC = {"NumberOfCpuCoresRequired": 1, "MinMemoryRequiredInMb": 512,
          "NumberOfAcceleratorDevicesRequired": 1}                                       # M0 GPU sizing rule
RAY_ENGINES = ("ray-cpu", "ray-cuda")
RAY_ENV = {"RAY_prestart_worker_first_driver": "0"}   # research change 17; MinMemoryRequiredInMb stays M0's (not raised)
DATA_CACHE = {"EnableCaching": True}       # research change 26: caches the image and artifacts per instance
SECRET_ENV = re.compile(r"(?i)(token|secret|password|api[_-]?key|credential)")
SECRET_VALUE = re.compile(r"hf_[A-Za-z0-9]{30,}|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
DELETE_ORDER = ("alarm", "scaling-policy", "scalable-target", "inference-component")
SCALING_KINDS = ("scalable-target", "scaling-policy", "alarm")


@dataclass(frozen=True)
class Inputs:
    deployment: str
    app: str
    model: str
    revision: str                      # the commit sha
    template: str
    instance_type: str
    engine: Engine
    bucket: str
    runtime_role_arn: str
    weights_files: tuple[str, ...]
    bundle_sha256: str | None          # Ray templates only
    bundle_files: tuple[str, ...] = ()


def weights_prefix(model: str, sha: str) -> str:
    return f"weights/{ids.app_dir_name(model)}/{sha}/"


def names(dep: str) -> dict[str, str]:
    base = ids.endpoint_name(dep)
    return {"endpoint": base, "ic": ids.ic_name(dep), "resource_id": f"inference-component/{ids.ic_name(dep)}",
            "tt_policy": f"{base}-tt", "wake_policy": f"{base}-wake", "alarm": f"{base}-wake-alarm",
            "log_groups": (f"/aws/sagemaker/Endpoints/{base}", f"/aws/sagemaker/InferenceComponents/{base}")}


def _entry(kind: str, name: str, api: str, request: dict, action: str = "create") -> dict:
    return {"kind": kind, "name": name, "action": action, "api": api, "request": request}


def _named(dep: str, body: dict) -> str:
    return ids.model_name(dep, {k: v for k, v in body.items() if k != "Tags"})


def _container(inp: Inputs) -> dict:
    weights = f"s3://{inp.bucket}/{weights_prefix(inp.model, inp.revision)}"
    if inp.engine.key in RAY_ENGINES:
        if not inp.bundle_sha256:
            raise ValueError("Ray templates need a code bundle")
        return {"Image": inp.engine.uri,
                "Environment": {"GPUBOX_MODEL_ID": inp.model, "GPUBOX_REVISION": inp.revision, "GPUBOX_WEIGHTS": WEIGHTS_MOUNT,
                                **RAY_ENV},
                "ModelDataSource": {"S3DataSource": {"S3Uri": f"s3://{inp.bucket}/bundles/{inp.bundle_sha256}.tar.gz",
                                                     "S3DataType": "S3Object", "CompressionType": "Gzip"}},
                "AdditionalModelDataSources": [{"ChannelName": "weights", "S3DataSource": {
                    "S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}}]}
    raise ValueError(f"no container render for engine {inp.engine.key}")


def deploy_requests(inp: Inputs) -> list[dict]:
    """Every request a fresh deploy makes, in apply order, all `create`. `reconcile` then marks what exists."""
    dep, n, tags = inp.deployment, names(inp.deployment), ids.aws_tags(inp.app, inp.deployment)
    gpu = allowlist.load()[inp.instance_type].gpu is not None
    prefix = weights_prefix(inp.model, inp.revision)
    out = [_entry("weights", f"s3://{inp.bucket}/{prefix}", "s3:StageWeights",
                  {"Bucket": inp.bucket, "Prefix": prefix, "Repo": inp.model, "Revision": inp.revision,
                   "Files": list(inp.weights_files)})]
    if inp.bundle_sha256:
        key = f"bundles/{inp.bundle_sha256}.tar.gz"
        out.append(_entry("bundle", f"s3://{inp.bucket}/{key}", "s3:PutObject",
                          {"Bucket": inp.bucket, "Key": key, "Sha256": inp.bundle_sha256, "Files": list(inp.bundle_files)}))
    model = {"ExecutionRoleArn": inp.runtime_role_arn, "PrimaryContainer": _container(inp), "Tags": tags}
    model = {"ModelName": _named(dep, model), **model}
    variant = {"VariantName": VARIANT, "InstanceType": inp.instance_type, "InitialInstanceCount": 1,
               "ManagedInstanceScaling": {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 1,
                                          "ScaleInPolicy": {"Strategy": "IDLE_RELEASE"}},
               "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"}}
    if inp.engine.ami:
        variant["InferenceAmiVersion"] = inp.engine.ami
    config = {"ExecutionRoleArn": inp.runtime_role_arn, "ProductionVariants": [variant], "Tags": tags}
    config = {"EndpointConfigName": _named(dep, config), **config}
    ic = {"InferenceComponentName": n["ic"], "EndpointName": n["endpoint"], "VariantName": VARIANT,
          "Specification": {"ModelName": model["ModelName"],
                            "ComputeResourceRequirements": dict(GPU_IC if gpu else CPU_IC),
                            "StartupParameters": {"ModelDataDownloadTimeoutInSeconds": STARTUP_S,
                                                  "ContainerStartupHealthCheckTimeoutInSeconds": STARTUP_S},
                            "DataCacheConfig": dict(DATA_CACHE)},
          "RuntimeConfig": {"CopyCount": 1}, "Tags": tags}
    target = {"ServiceNamespace": "sagemaker", "ResourceId": n["resource_id"], "ScalableDimension": DIM}
    out += [
        _entry("model", model["ModelName"], "sagemaker:CreateModel", model),
        _entry("endpoint-config", config["EndpointConfigName"], "sagemaker:CreateEndpointConfig", config),
        _entry("endpoint", n["endpoint"], "sagemaker:CreateEndpoint",
               {"EndpointName": n["endpoint"], "EndpointConfigName": config["EndpointConfigName"], "Tags": tags}),
        _entry("inference-component", n["ic"], "sagemaker:CreateInferenceComponent", ic),
        _entry("scalable-target", n["resource_id"], "application-autoscaling:RegisterScalableTarget",
               {**target, "MinCapacity": 0, "MaxCapacity": 1, "Tags": {t["Key"]: t["Value"] for t in tags}}),
        _entry("scaling-policy", n["tt_policy"], "application-autoscaling:PutScalingPolicy", {
            "PolicyName": n["tt_policy"], **target, "PolicyType": "TargetTrackingScaling",
            "TargetTrackingScalingPolicyConfiguration": {
                "TargetValue": 5.0, "ScaleInCooldown": 300, "ScaleOutCooldown": 60,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerInferenceComponentConcurrentRequestsPerCopyHighResolution"}}}),
        _entry("scaling-policy", n["wake_policy"], "application-autoscaling:PutScalingPolicy", {
            "PolicyName": n["wake_policy"], **target, "PolicyType": "StepScaling",
            "StepScalingPolicyConfiguration": {
                "AdjustmentType": "ChangeInCapacity", "MetricAggregationType": "Maximum", "Cooldown": 60,
                "StepAdjustments": [{"MetricIntervalLowerBound": 0, "ScalingAdjustment": 1}]}}),
        _entry("alarm", n["alarm"], "cloudwatch:PutMetricAlarm", {
            "AlarmName": n["alarm"], "MetricName": "NoCapacityInvocationFailures", "Namespace": "AWS/SageMaker",
            "Dimensions": [{"Name": "InferenceComponentName", "Value": n["ic"]}], "Statistic": "Sum", "Period": 60,
            "EvaluationPeriods": 1, "Threshold": 1, "ComparisonOperator": "GreaterThanOrEqualToThreshold",
            "TreatMissingData": "missing", "AlarmActions": [WAKE_POLICY_ARN], "Tags": tags}),
    ]
    return out


def delete_request(kind: str, name: str) -> dict:
    """The delete call for one resource gpubox created (redeploys and `down`)."""
    if kind in ("scalable-target", "scaling-policy"):
        rid = name if kind == "scalable-target" else f"inference-component/{name.rsplit('-', 1)[0]}"
        base = {"ServiceNamespace": "sagemaker", "ResourceId": rid, "ScalableDimension": DIM}
        if kind == "scalable-target":
            return _entry(kind, name, "application-autoscaling:DeregisterScalableTarget", base, "delete")
        return _entry(kind, name, "application-autoscaling:DeleteScalingPolicy", {"PolicyName": name, **base}, "delete")
    api, key = {"alarm": ("cloudwatch:DeleteAlarms", None),
                "inference-component": ("sagemaker:DeleteInferenceComponent", "InferenceComponentName"),
                "endpoint": ("sagemaker:DeleteEndpoint", "EndpointName"),
                "endpoint-config": ("sagemaker:DeleteEndpointConfig", "EndpointConfigName"),
                "model": ("sagemaker:DeleteModel", "ModelName"),
                "log-group": ("logs:DeleteLogGroup", "logGroupName")}[kind]
    return _entry(kind, name, api, {"AlarmNames": [name]} if key is None else {key: name}, "delete")


@dataclass
class Live:
    """What already exists under this deployment's names (read-only Describe calls in plan)."""
    blobs: set[str] = field(default_factory=set)              # entry names (s3 URIs) present in the bucket
    models: set[str] = field(default_factory=set)
    endpoint_configs: set[str] = field(default_factory=set)
    endpoint_config: str | None = None                       # the live endpoint's config; None: no endpoint
    endpoint_status: str | None = None
    ic_model: str | None = None                              # the live IC's Model; None: no IC
    ic_status: str | None = None
    scaling: set[tuple[str, str]] = field(default_factory=set)   # live (kind, name) of the target, policies, alarm


def reconcile(reqs: list[dict], live: Live) -> list[dict]:
    """Mark existing resources `none`, and recreate the IC with its scaling when its Model changed (M1a redeploy).
    An endpoint-level change (another instance type or endpoint config) stops the plan: `down`, then deploy."""
    reqs = copy.deepcopy(reqs)
    get = {r["kind"]: r for r in reqs}
    ep, ic = get["endpoint"], get["inference-component"]
    if live.endpoint_status in ("Creating", "Updating", "SystemUpdating", "Deleting", "RollingBack") or \
            live.ic_status in ("Creating", "Updating", "Deleting"):
        fix = "wait for it to settle (gpubox status), then plan again"
        if live.ic_status == "Creating":           # a crash-looping container keeps the IC Creating for good (M0 (f))
            fix = ("wait for it (gpubox status); if it has been Creating for more than 35 min it is stuck in a crash "
                   "loop (M0 (f)) and still billing: run gpubox down")
        raise GpuboxError("preflight", "busy", "this deployment is changing right now", fix)
    if live.endpoint_status == "Failed":
        raise GpuboxError("preflight", "endpoint-failed", "this deployment's endpoint failed",
                          "run gpubox down, then gpubox deploy (gpubox logs shows why it failed)")
    if live.endpoint_config not in (None, ep["request"]["EndpointConfigName"]):
        raise GpuboxError("preflight", "endpoint-change",
                          "this change needs a new endpoint (the instance type or endpoint settings changed)",
                          "run gpubox down, then gpubox deploy; in-place endpoint changes come in M2")
    for r in reqs:
        k = r["kind"]
        if (k in ("weights", "bundle") and r["name"] in live.blobs) or (k == "model" and r["name"] in live.models) \
                or (k == "endpoint-config" and r["name"] in live.endpoint_configs) \
                or (k == "endpoint" and live.endpoint_config is not None):
            r["action"] = "none"
    if live.ic_model is None:
        return reqs
    if live.ic_model == ic["request"]["Specification"]["ModelName"] and live.ic_status == "InService":
        for r in reqs:
            if r["kind"] == "inference-component" or (r["kind"], r["name"]) in live.scaling:
                r["action"] = "none"
        return reqs
    pos = reqs.index(ic)
    live_scaling = [r for r in reqs if (r["kind"], r["name"]) in live.scaling]
    deletes = [delete_request(r["kind"], r["name"]) for r in sorted(live_scaling, key=lambda r: DELETE_ORDER.index(r["kind"]))]
    deletes.append(delete_request("inference-component", ic["name"]))
    return reqs[:pos] + deletes + reqs[pos:]


@lru_cache(maxsize=None)
def _shape(service: str, operation: str):
    return botocore.session.get_session().get_service_model(service).operation_model(operation).input_shape


def validate(reqs: list[dict]) -> None:
    """Check every AWS request against botocore's bundled service model (offline; no request is sent)."""
    for r in reqs:
        service, op = r["api"].split(":", 1)
        if service == "s3":
            continue                       # gpubox's own staging, upload and prefix-delete steps, not one AWS call
        try:
            validate_parameters(r["request"], _shape(service, op))
        except ParamValidationError as e:
            raise ValueError(f"{r['api']} request for {r['name']} is malformed: {e}") from e


def lint(reqs: list[dict]) -> None:
    """Refuse renders that break the private, tagged, pinned rules (spec 7 and 9.7)."""
    def bad(msg: str) -> GpuboxError:
        return GpuboxError("preflight", "lint", msg, "this is a gpubox render bug; report it")

    want = {"gpubox:app", "gpubox:deployment", "gpubox:version"}
    for r in reqs:
        req, api = r["request"], r["api"]
        if r["action"] != "delete" and r["kind"] not in ("weights", "bundle", "log-group"):
            if not r["name"].startswith(("gpubox-", "inference-component/gpubox-")):
                raise bad(f"{r['name']} isn't a gpubox-* name")
            tags = req.get("Tags")
            keys = set(tags) if isinstance(tags, dict) else {t["Key"] for t in tags or []}
            if api != "application-autoscaling:PutScalingPolicy" and not want <= keys:
                raise bad(f"{r['name']} is missing gpubox tags")
        if api.startswith("sagemaker:") and len(r["name"]) > 63:
            raise bad(f"{r['name']} is longer than SageMaker's 63 characters")
        if api == "sagemaker:CreateEndpointConfig":
            for v in req["ProductionVariants"]:
                if allowlist.load()[v["InstanceType"]].gpu is not None and not v.get("InferenceAmiVersion"):
                    raise bad(f"GPU instance {v['InstanceType']} without an InferenceAmiVersion")
        if api == "sagemaker:CreateModel":
            for k, v in req["PrimaryContainer"].get("Environment", {}).items():
                if SECRET_ENV.search(k) or SECRET_VALUE.search(v):
                    raise bad(f"container environment variable {k} looks like a secret")
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_render.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add src/gpubox/targets/sagemaker/render.py tests/unit/test_sagemaker_render.py
git commit -m "M1a-B: SageMaker request renderer, botocore-validated, with the plan linter and IC-recreate reconcile"
```

---

### Task 4: The T2 harness, the reaper's gpubox names, and AWS sessions

The harness gives each T2 test a private HOME for gpubox. It also gives the test profiles, the account pin, the CLI on a pty, and the reaper check. The reaper stays independent of gpubox. It learns gpubox's deployment-scoped names (`gpubox-<id>`, `gpubox-<id>-<hash8>`) and content-addressed S3 keys. `aws.py` is the one place gpubox makes sessions.

**Files:**
- Create: `tests/aws/__init__.py`, `tests/aws/conftest.py`, `tests/aws/t2.py`, `tests/aws/test_t2_harness.py`, `src/gpubox/targets/sagemaker/aws.py`, `tests/unit/test_sagemaker_aws.py`, `tests/aws/test_t2_aws.py`
- Modify: `tests/reaper/reap.py` (`matches_run`, `find(..., s3_prefixes=())`, the session sweep also takes `bundles/`, `--prefix`), `tests/spike/conftest.py` (its skip hook only touches its own directory)

**Interfaces:**
- Consumes:
  - Part A `tests/conftest.py` fixtures `gpubox_home` and `approve_plan` (exact names)
  - `tests/reaper/reap.py` `find`, `reap`, `_wanted`, `delete_stack`, and `tests/spike/conftest.py` `aws_stack` (the session stack), as committed in `8b72823`, which moved every AWS test to <test-account>
  - Part A `config.UserConfig` / `AwsConfig` (`profile`, `region`, `stack`, `mfa_serial`)
- Produces:
  - T2 rules: `@pytest.mark.aws` tests in `tests/aws/` run only with `GPUBOX_T2=1`. They run one at a time (`~/.gpubox-spike-locks/t2.lock`). The fixture `t2 -> harness.T2` depends on the session fixture `aws_stack`. It imports `aws_stack` from `tests/spike/conftest.py`, so T2 and the spike share one stack lifecycle
  - `harness.T2`: `.home`, `.tmp`, `.config`, `.admin`, `.account`, `.env`, `.cli(*args) -> CompletedProcess` (no TTY), `.pty(*args, answer=b"yes\n") -> (code, output)`, `.init_hero(name, model=HERO) -> (dep, app_dir)` (sets `gpubox:app=test-<dep>`), `.leftovers(dep, prefixes) -> list` (checks every prefix, `weights/` included), `.reap(dep, prefixes) -> list` (the backstop. It returns what is still there. It never deletes the shared `weights/` prefix, which only the session-end `aws_stack` sweep removes)
  - `harness.wrap(config_text, real_home)`, `harness.admin_session(config)`, `harness.setup(home, tmp, setenv, delenv)`, `harness.run_id(prefix)`, `harness.reapable(prefixes)` (drops `harness.SHARED_PREFIXES = ("weights/",)`), constants `ACCOUNT = "<test-account>"`, `REGION`, `PROFILE = "<admin test profile>"`, `HERO`, `HERO_BODY`, `REPO`
  - `reap.matches_run(name, run_id) -> bool`, `reap.find(s, run_id, include_fixtures=False, s3_prefixes=())`. The session sweep (`run_id=None`, `include_fixtures=True`) also covers `bundles/`, so the last session out leaves the bucket empty for `delete_stack`
  - `aws.Stack(name, role_arn, runtime_role_arn, bucket, version)`, `aws.Aws(session, account, region, stack, as_operator)` with `.client(service, config=None)`
  - `aws.connect(user, *, region, deployment, write, profile=None, mfa_code=None, mfa_prompt=None) -> Aws`: source profile -> stack outputs -> AssumeRole on `RoleArn` (refreshable, in memory). With `mfa_serial` set and `write=False` it reads as the source identity
  - `aws.pin(aws, account, region)` (`preflight`/`identity-mismatch`), `aws.check_region`, `aws.source_session`, `aws.caller`, `aws.read_stack` (`bootstrap-missing`, `bootstrap-incomplete`), `aws.assume_kwargs` (`mfa-required`), `aws.session_name`, `aws.CONFIG`, `aws.REGIONS = ("us-east-1",)`
  - `aws.reads(what)`: a context manager for read-only calls that turns a botocore `ClientError` or `BotoCoreError` into `preflight` with the AWS code (`aws-unreachable` or `no-credentials` without one)
  - `aws.next_code(mfa_serial, renewing, first_code, prompt)`: the code for one AssumeRole. A renewal asks `prompt` (the TTY). Without a prompt it raises `mfa-expired`
  - `aws.mfa_budget(budget_s)` (`preflight`/`mfa-session-too-short` when the waits could outlast `aws.MFA_USABLE_S`, one session minus botocore's 10-minute mandatory-refresh window)

- [ ] **Step 1: Write the failing harness test `tests/aws/test_t2_harness.py`**

```python
from pathlib import Path

import pytest

from tests.aws import t2 as harness
from tests.reaper import reap

CONFIG = """[profile test-admin]
credential_process = sso-helper credentials print --account=1 --role=R --format=json
region = us-east-1
"""


def test_wrap_runs_the_credential_helper_under_the_real_home():
    out = harness.wrap(CONFIG, Path("/home/someone"))
    assert "credential_process = /usr/bin/env HOME=/home/someone sso-helper credentials print" in out
    assert out.count("/usr/bin/env") == 1 and "region = us-east-1" in out


def test_reaper_matches_gpubox_deployment_names():
    dep = "gliner2-base-v1-3fa9c2"
    assert reap.matches_run(f"gpubox-{dep}", dep) and reap.matches_run(f"gpubox-{dep}-0a1b2c3d", dep)
    assert reap.matches_run(f"/aws/sagemaker/InferenceComponents/gpubox-{dep}", dep)
    assert not reap.matches_run("gpubox-gliner2-base-v1-ffffff", dep)


def test_the_per_test_reaper_keeps_the_shared_weights_prefix():
    """weights/ is content-addressed and shared by every test and spike of one model in a session: only the session-end
    aws_stack sweep deletes it. A run's own bundle key is still reaped."""
    bundle, weights = f"bundles/{'a' * 64}.tar.gz", "weights/fastino--gliner2-base-v1/f9634218e53580c56edf0de97ca1a7d3f1c2354e/"
    assert harness.reapable((bundle, weights)) == (bundle,)
    assert harness.reapable(()) == ()


@pytest.mark.aws
def test_t2_pins_the_test_account_and_gpubox_runs_under_a_temp_home(t2):
    assert t2.admin.client("sts").get_caller_identity()["Account"] == harness.ACCOUNT
    assert (t2.home / ".gpubox" / "config.toml").read_text().count("<admin test profile>") == 1
    r = t2.cli("ls", "--json")
    assert r.returncode == 0 and r.stdout.strip() == b'{"v":1,"deployments":[]}'
```

- [ ] **Step 2: Write the failing unit test `tests/unit/test_sagemaker_aws.py`**

```python
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.aws import (MFA_USABLE_S, assume_kwargs, check_region, mfa_budget, next_code, reads,
                                          session_name)

ROLE = "arn:aws:iam::123456789012:role/gpubox"


def test_assume_kwargs_without_mfa():
    assert assume_kwargs(ROLE, "gpubox-x") == {"RoleArn": ROLE, "RoleSessionName": "gpubox-x", "DurationSeconds": 3600}


def test_assume_kwargs_with_mfa_needs_the_code():
    serial = "arn:aws:iam::123456789012:mfa/me"
    assert assume_kwargs(ROLE, "n", serial, "123456")["TokenCode"] == "123456"
    with pytest.raises(GpuboxError) as e:
        assume_kwargs(ROLE, "n", serial, None)
    assert (e.value.code, e.value.exit_code) == ("mfa-required", 10)


def test_regions_are_explicit_and_us_east_1_only_in_m1a():
    assert check_region("us-east-1") == "us-east-1"
    for region, code in ((None, "no-region"), ("eu-west-1", "region-unsupported")):
        with pytest.raises(GpuboxError) as e:
            check_region(region)
        assert e.value.code == code


def test_session_names_fit_sts():
    assert session_name("gliner2-base-v1-3fa9c2") == "gpubox-gliner2-base-v1-3fa9c2"
    assert len(session_name("a" * 24 + "-3fa9c2")) <= 64


def test_read_only_aws_errors_become_preflight_with_the_aws_code():
    # The errors are built directly (botocore's own classes, no boto3 call and no stub), the way botocore raises them.
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "not authorized to ListEndpoints"},
                          "ResponseMetadata": {"HTTPStatusCode": 400}}, "ListEndpoints")
    with pytest.raises(GpuboxError) as e:
        with reads("list endpoints"):
            raise denied
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "AccessDeniedException", 10)
    assert e.value.cause.startswith("list endpoints: ") and e.value.__cause__ is denied
    with pytest.raises(GpuboxError) as e:
        with reads("list endpoints"):
            raise EndpointConnectionError(endpoint_url="https://api.sagemaker.us-east-1.amazonaws.com")
    assert (e.value.code, e.value.exit_code) == ("aws-unreachable", 10)


def test_an_mfa_renewal_needs_a_fresh_code_from_the_prompt():
    serial = "arn:aws:iam::123456789012:mfa/me"
    assert next_code("", True, None, None) is None                                 # no MFA: the role just renews
    assert next_code(serial, False, "123456", None) == "123456"                    # the first assume uses the code
    assert next_code(serial, True, "123456", lambda: "654321") == "654321"        # a renewal asks again (the TTY)
    with pytest.raises(GpuboxError) as e:
        next_code(serial, True, "123456", None)                                   # gpubox ui's apply thread
    assert (e.value.code, e.value.exit_code) == ("mfa-expired", 10)


def test_without_a_prompt_an_mfa_session_must_outlast_the_apply():
    mfa_budget(MFA_USABLE_S)
    with pytest.raises(GpuboxError) as e:
        mfa_budget(MFA_USABLE_S + 1)
    assert (e.value.code, e.value.exit_code) == ("mfa-session-too-short", 10) and "own terminal" in e.value.fix
```

- [ ] **Step 3: Write the failing T2 test `tests/aws/test_t2_aws.py`**

```python
import pytest

from gpubox.config import load_user
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import aws
from tests.aws import t2 as harness


@pytest.mark.aws
def test_connect_assumes_the_operator_role_in_the_pinned_account(t2):
    a = aws.connect(load_user(), region=harness.REGION, deployment="t2-aws-000000", write=True)
    who = a.client("sts").get_caller_identity()
    assert who["Account"] == harness.ACCOUNT and ":assumed-role/gpubox/gpubox-t2-aws-000000" in who["Arn"]
    assert a.as_operator and a.stack.bucket == f"gpubox-{harness.ACCOUNT}-{harness.REGION}"
    assert a.stack.runtime_role_arn.endswith(":role/gpubox-runtime") and a.stack.version == "0.5-draft"


@pytest.mark.aws
def test_identity_pin_refuses_another_account(t2):
    a = aws.connect(load_user(), region=harness.REGION, deployment="t2-aws-000000", write=False)
    with pytest.raises(GpuboxError) as e:
        aws.pin(a, "000000000000", harness.REGION)
    assert e.value.code == "identity-mismatch"


@pytest.mark.aws
def test_a_missing_stack_is_bootstrap_missing(t2):
    source = aws.source_session(harness.PROFILE, harness.REGION)
    with pytest.raises(GpuboxError) as e:
        aws.read_stack(source, "gpubox-not-there", harness.REGION)
    assert e.value.code == "bootstrap-missing" and "bootstrap print" in e.value.fix
```

- [ ] **Step 4: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_aws.py tests/aws -v`
Expected: ERRORs during collection: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.aws'`, and `tests.aws` has no `t2` module yet.

- [ ] **Step 5: In `tests/reaper/reap.py`, add `matches_run` above `_wanted`.** Replace:

```python
def _wanted(app: str, run_id: str | None, include_fixtures: bool) -> bool:
```

with:

```python
def matches_run(name: str, run_id: str) -> bool:
    """A gpubox-<run> name (or a log group of one): gpubox-<run> itself, or gpubox-<run>-<suffix>."""
    last = name.rsplit("/", 1)[-1]
    return last == f"gpubox-{run_id}" or last.startswith(f"gpubox-{run_id}-")


def _wanted(app: str, run_id: str | None, include_fixtures: bool) -> bool:
```

- [ ] **Step 6: In `find`, take `s3_prefixes` and match a run's own names even after their IC and endpoint are gone.** Replace:

```python
def find(s: boto3.Session, run_id: str | None, include_fixtures: bool = False) -> list[dict]:
    items = _by_tags(s, run_id, include_fixtures) + _by_name(s, run_id, include_fixtures)
    names = {i["name"] for i in items if i["kind"] in ("inference-component", "endpoint")}
```

with:

```python
def find(s: boto3.Session, run_id: str | None, include_fixtures: bool = False,
         s3_prefixes: tuple[str, ...] = ()) -> list[dict]:
    """`s3_prefixes`: extra bucket prefixes a run wrote (gpubox's content-addressed bundles/ and weights/ keys)."""
    items = _by_tags(s, run_id, include_fixtures) + _by_name(s, run_id, include_fixtures)
    names = {i["name"] for i in items if i["kind"] in ("inference-component", "endpoint")}

    def ours(name: str) -> bool:
        return name in names or (run_id is not None and matches_run(name, run_id))
```

- [ ] **Step 7: In `find`, match scalable targets with `ours`.** Replace:

```python
            if rid.startswith("inference-component/") and rid.split("/", 1)[1] in names:
```

with:

```python
            if rid.startswith("inference-component/") and ours(rid.split("/", 1)[1]):
```

- [ ] **Step 8: In `find`, match log groups with `ours`.** Replace:

```python
                if g["logGroupName"].rsplit("/", 1)[1] in names:
```

with:

```python
                if ours(g["logGroupName"].rsplit("/", 1)[1]):
```

- [ ] **Step 9: In `find`, add the extra prefixes and sweep `bundles/` with the fixtures.** Replace:

```python
    prefixes = [f"spike/{run_id}/" if run_id else "spike/"] + (["weights/"] if include_fixtures and not run_id else [])
```

with:

```python
    # gpubox's content-addressed bundles/ keys carry no run ID, so the session sweep takes them whole.
    fixtures = ["weights/", "bundles/"] if include_fixtures and not run_id else []
    prefixes = [f"spike/{run_id}/" if run_id else "spike/"] + fixtures + list(s3_prefixes)
```

- [ ] **Step 10: In `main`, add `--prefix`.** Replace:

```python
    ap.add_argument("--apply", action="store_true")
```

with:

```python
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--prefix", action="append", default=[], help="an extra bucket prefix the run wrote")
```

- [ ] **Step 11: In `main`, pass the prefixes.** Replace:

```python
    items = find(s, a.run, a.include_fixtures)
```

with:

```python
    items = find(s, a.run, a.include_fixtures, tuple(a.prefix))
```

- [ ] **Step 12: In `tests/spike/conftest.py`, add `HERE`.** Replace:

```python
LOCK_DIR = Path.home() / ".gpubox-spike-locks"
```

with:

```python
LOCK_DIR = Path.home() / ".gpubox-spike-locks"
HERE = Path(__file__).resolve().parent
```

- [ ] **Step 13: Scope the spike skip hook to its own directory (a conftest's `pytest_collection_modifyitems` sees every collected item, and `"aws" in item.keywords` also matches anything under a directory named `aws`).** Replace:

```python
        if "aws" in item.keywords:
            item.add_marker(skip)
```

with:

```python
        if item.get_closest_marker("aws") and Path(item.path).resolve().is_relative_to(HERE):
            item.add_marker(skip)
```

- [ ] **Step 14: Create an empty `tests/aws/__init__.py`**

- [ ] **Step 15: Create `tests/aws/conftest.py`**

```python
"""T2: the real SageMaker test account (docs/verification.md). Gated by GPUBOX_T2=1, one test at a time, account pinned."""
import fcntl
import os
from pathlib import Path

import pytest

from tests.aws import t2 as harness
from tests.spike.conftest import aws_stack  # noqa: F401  the shared session stack (docs/verification.md, Fixtures)

HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    if os.environ.get("GPUBOX_T2") == "1":
        return
    skip = pytest.mark.skip(reason="real AWS test: set GPUBOX_T2=1")
    for item in items:
        if item.get_closest_marker("aws") and Path(item.path).resolve().is_relative_to(HERE):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def t2_lock(request):
    """One T2 test at a time across processes: the T2 tests share one account and its quotas."""
    if request.node.get_closest_marker("aws") is None:   # `in request.keywords` would match this directory's name
        yield
        return
    harness.LOCKS.mkdir(exist_ok=True)
    with open(harness.LOCKS / "t2.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


@pytest.fixture
def t2(aws_stack, gpubox_home, tmp_path, monkeypatch) -> harness.T2:
    """`aws_stack` is session-scoped, so pytest sets it up before `gpubox_home` moves HOME: the stack's admin session
    runs your credential helper under the real HOME. The first session in creates the `gpubox` stack; the last one out reaps every test
    resource and deletes the stack."""
    return harness.setup(gpubox_home, tmp_path, monkeypatch.setenv, monkeypatch.delenv)
```

- [ ] **Step 16: Create `tests/aws/t2.py` (Task 8 adds the plan and event helpers)**

```python
"""T2 harness: a private HOME for gpubox, the test profiles, the account pin, the CLI in a pty, and the reaper check.

The reaper is independent of gpubox (tests/reaper/reap.py). gpubox itself runs as its operator role, assumed from the
`<admin test profile>` profile (spec 9.3); only the harness's account pin and the reaper run as admin.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import select
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import boto3
import botocore.session

from tests.reaper import reap

# Every AWS test runs in <test-account> (human, 2026-10-11: "you can move all the test to <test-account>").
ACCOUNT, REGION, PROFILE = "<test-account>", "us-east-1", "<admin test profile>"
REAL_HOME = Path.home()                     # read at import, before a fixture points HOME at a temp dir
TEST_CONFIG = Path(os.environ.get("GPUBOX_TEST_AWS_CONFIG", REAL_HOME / ".gpubox-test" / "aws-config"))
LOCKS = REAL_HOME / ".gpubox-spike-locks"
REPO = Path(__file__).resolve().parents[2]
CLEARED = ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
           "AWS_REGION", "AWS_DEFAULT_REGION")
HERO = "fastino/gliner2-base-v1"
HERO_BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}
# Content-addressed and shared across the tests and spikes of one session: only the session-end aws_stack sweep
# (reap.find(..., include_fixtures=True)) deletes it, never a per-test reaper.
SHARED_PREFIXES = ("weights/",)


def reapable(prefixes: tuple[str, ...]) -> tuple[str, ...]:
    """The bucket prefixes a per-test reaper may delete: the run's own keys, never the shared weights/ prefix."""
    return tuple(p for p in prefixes if not p.startswith(SHARED_PREFIXES))


def wrap(config_text: str, real_home: Path) -> str:
    """Run every credential_process under the real HOME: your credential helper reads its SSO session there, while gpubox runs under a temp HOME."""
    return re.sub(r"(?m)^(credential_process\s*=\s*)",
                  rf"\g<1>/usr/bin/env HOME={shlex.quote(str(real_home))} ", config_text)


def admin_session(config: Path) -> boto3.Session:
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(config))
    s = boto3.Session(botocore_session=bs, profile_name=PROFILE, region_name=REGION)
    got = s.client("sts").get_caller_identity()["Account"]
    if got != ACCOUNT:
        raise RuntimeError(f"identity pin failed: {PROFILE} is account {got}, want {ACCOUNT}")
    return s


def write_config(dest: Path) -> Path:
    dest.write_text(wrap(TEST_CONFIG.read_text(), REAL_HOME))
    dest.chmod(0o600)
    return dest


@dataclass
class T2:
    home: Path
    tmp: Path
    config: Path
    admin: boto3.Session
    account: str = ACCOUNT
    deployments: list[str] = field(default_factory=list)

    @property
    def env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in CLEARED}
        return {**env, "HOME": str(self.home), "AWS_CONFIG_FILE": str(self.config),
                "AWS_SHARED_CREDENTIALS_FILE": str(self.tmp / "no-credentials")}

    def cli(self, *args: str, timeout: float = 300, stdin: bytes | None = None) -> subprocess.CompletedProcess:
        """gpubox as a subprocess with no TTY (stdin is /dev/null unless given): the agent's view."""
        return subprocess.run([sys.executable, "-m", "gpubox", *args], cwd=REPO, env=self.env, capture_output=True,
                              input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL, timeout=timeout)

    def pty(self, *args: str, answer: bytes = b"yes\n", timeout: float = 2400) -> tuple[int, str]:
        """gpubox on a real pty; types `answer` at the consent prompt: the human's view."""
        master, slave = os.openpty()
        p = subprocess.Popen([sys.executable, "-m", "gpubox", *args], cwd=REPO, env=self.env, stdin=slave,
                             stdout=slave, stderr=slave, close_fds=True)
        os.close(slave)
        buf, answered, deadline = b"", False, time.time() + timeout
        try:
            while time.time() < deadline:
                ready, _, _ = select.select([master], [], [], 0.5)
                if ready:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError:            # EIO once the child has exited
                        break
                    if not chunk:
                        break
                    buf += chunk
                if not answered and b'Type "yes"' in buf:
                    os.write(master, answer)
                    answered = True
                if p.poll() is not None and not ready:
                    break
            else:
                p.kill()
                raise TimeoutError(f"gpubox {' '.join(args)} ran past {timeout}s:\n{buf.decode(errors='replace')[-3000:]}")
        finally:
            os.close(master)
        return p.wait(30), buf.decode(errors="replace")

    def init_hero(self, name: str = "hero", model: str = HERO) -> tuple[str, Path]:
        """`gpubox init` a model (the hero by default), then tag it as a test app: gpubox:app=test-<id>, which the
        reaper matches."""
        from gpubox.config import APP_FILE, load_app, write_app

        app_dir = self.tmp / name
        r = self.cli("init", model, "--dir", str(app_dir), "--json", timeout=120)
        assert r.returncode == 0, r.stderr.decode()
        dep = json.loads(r.stdout)["deployment"]
        cfg = load_app(app_dir / APP_FILE)
        cfg.app = f"test-{dep}"
        write_app(app_dir / APP_FILE, cfg)
        self.deployments.append(dep)
        return dep, app_dir

    def leftovers(self, dep: str, prefixes: tuple[str, ...] = ()) -> list[dict]:
        return reap.find(self.admin, dep, s3_prefixes=prefixes)

    def reap(self, dep: str, prefixes: tuple[str, ...] = ()) -> list[dict]:
        """The backstop: delete whatever the run left, and return what's still there afterwards. It never deletes the
        shared weights/ prefix (gpubox's own `down` removes an unreferenced one, and the tests' leftovers checks see it)."""
        return reap.reap(self.admin, self.leftovers(dep, reapable(prefixes)), apply=True)


def setup(home: Path, tmp: Path, setenv, delenv) -> T2:
    config = write_config(tmp / "aws-config")
    for k in CLEARED:
        delenv(k, raising=False)
    setenv("AWS_CONFIG_FILE", str(config))
    setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp / "no-credentials"))
    gpubox_dir = home / ".gpubox"
    gpubox_dir.mkdir(mode=0o700, exist_ok=True)
    (gpubox_dir / "config.toml").write_text(f'[aws]\nprofile = "{PROFILE}"\nregion = "{REGION}"\nstack = "gpubox"\n')
    return T2(home=home, tmp=tmp, config=config, admin=admin_session(config))


def run_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(3)}"
```

- [ ] **Step 17: Create `src/gpubox/targets/sagemaker/aws.py`**

```python
"""AWS sessions for the SageMaker target (spec section 7, Credentials).

The human's source profile reads the `gpubox` stack's outputs, then gpubox assumes the stack's operator role
(`RoleArn`) for every SageMaker call. The role session lives only in this process's memory: it's never written to
disk or handed to a child process or the browser. With `mfa_serial` set, read-only commands read as the source
identity, and the role (which then requires MFA) is assumed only after consent, with the code.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Iterator

import boto3
import botocore.session
from botocore.config import Config
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, ProfileNotFound

from gpubox import __version__
from gpubox.errors import GpuboxError

REGIONS = ("us-east-1",)          # M1a ships us-east-1 prices and image pins only
OUTPUTS = ("RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion")
READY = ("CREATE_COMPLETE", "UPDATE_COMPLETE", "UPDATE_ROLLBACK_COMPLETE")
SESSION_S = 3600                  # the role's MaxSessionDuration, and the cap for role chaining
MFA_USABLE_S = SESSION_S - 600    # botocore must refresh 10 min before expiry, and an MFA session can't without a code
CONFIG = Config(retries={"mode": "standard", "max_attempts": 8}, user_agent_extra=f"gpubox/{__version__}")


@dataclass(frozen=True)
class Stack:
    name: str
    role_arn: str
    runtime_role_arn: str
    bucket: str
    version: str


@dataclass
class Aws:
    session: boto3.Session
    account: str
    region: str
    stack: Stack
    as_operator: bool

    def client(self, service: str, config: Config | None = None):
        return self.session.client(service, region_name=self.region, config=config or CONFIG)


def check_region(region: str | None) -> str:
    if not region:
        raise GpuboxError("preflight", "no-region", "no AWS region is set",
                          "set [aws] region in ~/.gpubox/config.toml, or pass --region")
    if region not in REGIONS:
        raise GpuboxError("preflight", "region-unsupported", f"M1a deploys to {', '.join(REGIONS)} only, not {region}",
                          "pass --region us-east-1; other regions come with Pricing API rates in M2")
    return region


def _aws_error(e: Exception, what: str) -> GpuboxError:
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})
        return GpuboxError("preflight", err.get("Code") or "ClientError", f"{what}: {err.get('Message', '')}",
                           "check the AWS profile in ~/.gpubox/config.toml and its permissions")
    if isinstance(e, NoCredentialsError):
        return GpuboxError("preflight", "no-credentials", f"{what}: no AWS credentials",
                           "set [aws] profile in ~/.gpubox/config.toml to a profile that has credentials")
    return GpuboxError("preflight", "aws-unreachable", f"{what}: {type(e).__name__}: {e}", "check your network, then retry")


@contextlib.contextmanager
def reads(what: str) -> Iterator[None]:
    """Read-only calls (plan, status, logs, the re-render before an apply): a botocore error becomes preflight with
    the AWS code (spec 8.2), not an internal error. GpuboxErrors pass through unchanged."""
    try:
        yield
    except (ClientError, BotoCoreError) as e:
        raise _aws_error(e, what) from e


def source_session(profile: str | None, region: str) -> boto3.Session:
    try:
        return boto3.Session(profile_name=profile or None, region_name=region)
    except ProfileNotFound as e:
        raise GpuboxError("preflight", "no-profile", f"AWS profile {profile!r} not found",
                          "fix [aws] profile in ~/.gpubox/config.toml, or pass --profile") from e


def caller(session: boto3.Session, region: str) -> dict:
    try:
        return session.client("sts", region_name=region, config=CONFIG).get_caller_identity()
    except (ClientError, BotoCoreError) as e:
        raise _aws_error(e, "sts get-caller-identity") from e


def read_stack(session: boto3.Session, name: str, region: str) -> Stack:
    try:
        stacks = session.client("cloudformation", region_name=region, config=CONFIG).describe_stacks(StackName=name)["Stacks"]
    except ClientError as e:
        if "does not exist" in e.response.get("Error", {}).get("Message", ""):
            raise GpuboxError("preflight", "bootstrap-missing", f"there is no {name} stack in {region}",
                              "an admin applies it once: see gpubox bootstrap print") from e
        raise _aws_error(e, f"describe stack {name}") from e
    except BotoCoreError as e:
        raise _aws_error(e, f"describe stack {name}") from e
    stack = stacks[0]
    out = {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}
    missing = [k for k in OUTPUTS if k not in out]
    if stack["StackStatus"] not in READY or missing:
        raise GpuboxError("preflight", "bootstrap-incomplete",
                          f"the {name} stack is {stack['StackStatus']}" + (f" without outputs {missing}" if missing else ""),
                          "an admin re-applies it: see gpubox bootstrap print")
    return Stack(name=name, role_arn=out["RoleArn"], runtime_role_arn=out["RuntimeRoleArn"], bucket=out["BucketName"],
                 version=out["BootstrapVersion"])


def session_name(deployment: str) -> str:
    return f"gpubox-{deployment}"[:64]


def assume_kwargs(role_arn: str, name: str, mfa_serial: str = "", mfa_code: str | None = None) -> dict:
    kw = {"RoleArn": role_arn, "RoleSessionName": name, "DurationSeconds": SESSION_S}
    if mfa_serial:
        if not mfa_code:
            raise GpuboxError("preflight", "mfa-required", "the gpubox role requires an MFA code",
                              "run the command in your own terminal, or approve in gpubox ui with the code")
        kw.update(SerialNumber=mfa_serial, TokenCode=mfa_code)
    return kw


def next_code(mfa_serial: str, renewing: bool, first_code: str | None, prompt: Callable[[], str] | None) -> str | None:
    """The MFA code for one AssumeRole call. A code works once, so a renewal needs a fresh one from `prompt` (the
    TTY, spec 7). Without a prompt (gpubox ui's apply thread) the session can't renew: mfa-expired."""
    if not mfa_serial:
        return None
    if not renewing:
        return first_code
    if prompt is None:
        raise GpuboxError("preflight", "mfa-expired", "the MFA-backed role session ran out during a long wait",
                          "run the command again in your own terminal, where gpubox asks for a fresh MFA code")
    return prompt()


def mfa_budget(budget_s: int) -> None:
    """With MFA on and no prompt, one role session must outlast the apply's waits: refuse before any write."""
    if budget_s > MFA_USABLE_S:
        raise GpuboxError("preflight", "mfa-session-too-short",
                          f"this apply can wait up to {budget_s // 60} min, and an MFA-backed role session that can't "
                          f"renew lasts about {MFA_USABLE_S // 60} min",
                          "re-run the command in your own terminal and approve it there; it asks for a fresh MFA code "
                          "when the session runs out")


def assume(source: boto3.Session, role_arn: str, region: str, *, name: str, mfa_serial: str = "",
           mfa_code: str | None = None, mfa_prompt: Callable[[], str] | None = None) -> boto3.Session:
    """A session for the operator role that re-assumes itself before it expires (long waits run past an hour).
    An MFA code works once: a renewal asks `mfa_prompt` for a fresh one, and without a prompt it raises mfa-expired.
    botocore refreshes in the calling thread, so the prompt (or the error) lands in the wait that needed it."""
    sts = source.client("sts", region_name=region, config=CONFIG)
    state = {"assumed": False}

    def fetch() -> dict:
        code = next_code(mfa_serial, state["assumed"], mfa_code, mfa_prompt)
        try:
            c = sts.assume_role(**assume_kwargs(role_arn, name, mfa_serial, code))["Credentials"]
        except (ClientError, BotoCoreError) as e:
            raise _aws_error(e, "assume the gpubox operator role") from e    # no role ARN in the cause (spec 6)
        state["assumed"] = True
        return {"access_key": c["AccessKeyId"], "secret_key": c["SecretAccessKey"], "token": c["SessionToken"],
                "expiry_time": c["Expiration"].isoformat()}

    creds = RefreshableCredentials.create_from_metadata(metadata=fetch(), refresh_using=fetch,
                                                        method="gpubox-assume-role")
    bs = botocore.session.Session()
    bs._credentials = creds        # botocore has no public setter for refreshable credentials
    return boto3.Session(botocore_session=bs, region_name=region)


def connect(user, *, region: str | None, deployment: str, write: bool, profile: str | None = None,
            mfa_code: str | None = None, mfa_prompt: Callable[[], str] | None = None) -> Aws:
    """`write=False` (plan, status, logs): read-only calls. `write=True`: after consent, or to invoke."""
    region = check_region(region)
    source = source_session(profile or user.aws.profile, region)
    account = caller(source, region)["Account"]
    stack = read_stack(source, user.aws.stack, region)
    if user.aws.mfa_serial and not write:
        return Aws(source, account, region, stack, as_operator=False)
    session = assume(source, stack.role_arn, region, name=session_name(deployment),
                     mfa_serial=user.aws.mfa_serial, mfa_code=mfa_code, mfa_prompt=mfa_prompt)
    aws = Aws(session, account, region, stack, as_operator=True)
    pin(aws, account, region)
    return aws


def pin(aws: Aws, account: str, region: str) -> None:
    """The identity pin (spec 7): stop before any write or check if the session is in another account or region."""
    got = caller(aws.session, aws.region)["Account"]
    if got != account or aws.region != region:
        raise GpuboxError("preflight", "identity-mismatch",
                          f"this session is account {got} in {aws.region}; the plan is for account {account} in {region}",
                          "switch to the profile the plan used, or plan again")
```

- [ ] **Step 18: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_aws.py tests/aws tests/spike -m "not aws" -v`
Expected: 12 passed (7 unit, 3 harness and the spike's 2 offline tests). pytest deselects the `aws` tests.

- [ ] **Step 19: Run the T2 checks (credentials fresh)**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_harness.py tests/aws/test_t2_aws.py -v`
Expected: 7 passed (the 3 offline harness tests, and 4 against AWS). `aws_stack` creates the `gpubox` stack first, unless another session holds it. Then come the pin to <test-account>, gpubox under a temp HOME (`ls` prints `{"v":1,"deployments":[]}`), and `connect` assuming `assumed-role/gpubox/gpubox-t2-aws-000000`. Then come the stack at `0.5-draft`, the identity pin refusing account 000000000000, and `bootstrap-missing` for an absent stack. As the last session out, it reaps and deletes the stack. Cost: $0 (a bucket and two roles, about 2 minutes each way).

- [ ] **Step 20: Commit**

```bash
git add tests/aws tests/reaper/reap.py tests/spike/conftest.py src/gpubox/targets/sagemaker/aws.py tests/unit/test_sagemaker_aws.py
git commit -m "M1a-B: T2 harness (temp HOME, account pin, pty), reaper learns gpubox names, AWS sessions and the pin"
```

---

### Task 5: Read-only preflight, `SageMakerTarget.plan` and the registry

`gpubox plan` now runs the SageMaker target. It builds and scans the bundle on this machine. It then reads quotas, usage and the existing resources with Get, List and Describe calls only. It renders, reconciles, lints and validates the request set.

**Files:**
- Create: `src/gpubox/ship/weights.py` (file selection, staging comes in Task 7), `src/gpubox/targets/sagemaker/resources.py`, `src/gpubox/targets/sagemaker/preflight.py`, `src/gpubox/targets/sagemaker/target.py`, `tests/unit/test_sagemaker_preflight.py`, `tests/aws/test_t2_plan.py`
- Modify: `src/gpubox/targets/__init__.py` (built-in targets load on first use), `src/gpubox/detect/hub.py` (`HubMeta.files`), `tests/unit/test_plan.py`, `tests/helpers.py`, `tests/local/test_cli_core.py`, `tests/local/test_ui.py` (Part A tests that expected no SageMaker target)

**Interfaces:**
- Consumes:
  - From Part A: `targets.base.PlanContext`, `TargetPlan`, `Target`, `targets.register`, `targets.get`, `targets.unregister`, `targets.MILESTONE`. Also from Part A: `detect.Detection`, `detect.hub.HubMeta`, `detect.hub.fetch`, `state.get_deployment`, `cli._plan` (unchanged: it already calls `targets.get(cfg.target).plan(...)`)
  - From Task 1: `images.for_template` and `allowlist.*`. From Task 2: `bundle.build`. From Task 3: `render.*`. From Task 4: `aws.connect`
  - `tests/spike/sm.py` `gpu_quota_ok(s, instance)`, in the T2 test only. It is M0's live, read-only free-quota check. The name says GPU, but it takes any instance type
- Produces:
  - `HubMeta.files: tuple[tuple[str, int], ...]` (path and bytes at the sha)
  - `ship.weights.select(files) -> list[(name, bytes)]`, `ship.weights.MANIFEST = "gpubox-manifest.json"`
  - `resources.describe(aws, kind, name) -> dict | None` for every kind gpubox creates (weights by manifest, bundle by key), `resources.is_gone(e)`, `resources.split_s3(uri)`, `resources.policy_resource_id(name)`
  - `preflight.quota_value(sq, code)` (unset quota = 0, M0 step 0). `preflight.count_instances(endpoint, config) -> {type: instances}` is pure. A Creating endpoint with no variants yet counts its config's `InitialInstanceCount`, and no config means no count. `preflight.usage(sm, own_endpoint) -> ({type: instances}, unreadable)` skips an endpoint deleted since the list. It counts the ones whose endpoint config is gone as `unreadable`. `preflight.quota_check(...) -> {quota_code, name, needed, available, ok, request_url}`. `preflight.choose(candidates, checks, explicit)` (`preflight`/`quota`, with no fallback). `preflight.live_state(aws, reqs) -> render.Live`
  - `plan_deploy` runs its AWS reads inside `aws.reads`. A denied or failed read is therefore `preflight` with the AWS code. The plan warning `usage-unknown` counts the unreadable endpoints. It does not name them, because warnings reach the consent page, which never shows names
  - `target.SageMakerTarget` (`name = "sagemaker"`) with `plan(ctx)` for `deploy`. `apply`, `status` and `teardown` raise `not-implemented` until Tasks 8 to 10. `target.app_dir(dep)`, `target.IDLE_TAIL_CPU = {to_zero_copies_s: 883, to_zero_instances_s: 1644}` (M0 (b))
  - `targets.BUILTIN`: `targets.get("sagemaker")` imports and registers the target on first use

- [ ] **Step 1: Write the failing test `tests/unit/test_sagemaker_preflight.py`**

```python
import pytest

from gpubox.config import AppConfig, UserConfig
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.ship.weights import select
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker.preflight import choose, count_instances, quota_check
from gpubox.targets.sagemaker.target import SageMakerTarget

GLINER2_FILES = [(".gitattributes", 1693), ("GitHub_new.jpg", 858002), ("README.md", 6784), ("SKILL.md", 6511),
                 ("added_tokens.json", 230), ("config.json", 236), ("encoder_config/config.json", 823),
                 ("image/GLiNER-2-Base-HF-Banner.png", 654344), ("image/GitHub.png", 4408751),
                 ("model.safetensors", 833938108), ("special_tokens_map.json", 2414), ("spm.model", 2464616),
                 ("tokenizer.json", 8650701), ("tokenizer_config.json", 3240)]   # the Hub listing at f963421


def checks(c6i, c7i):
    return {"ml.c6i.xlarge": quota_check("ml.c6i.xlarge", "us-east-1", c6i, 0),
            "ml.c7i.xlarge": quota_check("ml.c7i.xlarge", "us-east-1", c7i, 0)}


def test_quota_check_shape():
    c = quota_check("ml.c7i.xlarge", "us-east-1", 2, 1)
    assert c == {"quota_code": "L-9A5FC4CF", "name": "ml.c7i.xlarge for endpoint usage", "needed": 1, "available": 1,
                 "ok": True, "request_url": "https://us-east-1.console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas/L-9A5FC4CF"}


def test_choose_takes_the_first_cpu_type_with_quota():
    cpu = ["ml.c6i.xlarge", "ml.c7i.xlarge"]
    assert choose(cpu, checks(8, 0), None) == "ml.c6i.xlarge"
    assert choose(cpu, checks(0, 2), None) == "ml.c7i.xlarge"


def test_no_quota_stops_with_every_code_and_link():
    with pytest.raises(GpuboxError) as e:
        choose(["ml.c6i.xlarge", "ml.c7i.xlarge"], checks(0, 0), None)
    assert e.value.code == "quota" and "L-28FF72CA" in e.value.cause and "L-9A5FC4CF" in e.value.cause
    assert "servicequotas/home/services/sagemaker/quotas/L-9A5FC4CF" in e.value.fix
    assert "new AWS accounts default to 0 for every x86 endpoint instance type" in e.value.fix   # research change 27


def test_an_explicit_type_never_falls_back():
    with pytest.raises(GpuboxError) as e:
        choose(["ml.c7i.xlarge"], checks(8, 0), "ml.c7i.xlarge")
    assert e.value.code == "quota" and "L-9A5FC4CF" in e.value.cause


def test_usage_counts_running_and_creating_endpoints():
    """The pure count behind preflight.usage, on DescribeEndpoint and DescribeEndpointConfig shapes."""
    config = {"ProductionVariants": [{"VariantName": "AllTraffic", "InstanceType": "ml.c6i.xlarge",
                                      "InitialInstanceCount": 1}]}
    running = {"EndpointStatus": "InService", "ProductionVariants": [
        {"VariantName": "AllTraffic", "CurrentInstanceCount": 1, "DesiredInstanceCount": 2}]}
    assert count_instances(running, config) == {"ml.c6i.xlarge": 2}                  # scaling out counts what it wants
    assert count_instances({"EndpointStatus": "Creating"}, config) == {"ml.c6i.xlarge": 1}   # no variants listed yet
    assert count_instances(running, None) == {}                         # its endpoint config is gone: type unknown


HERO_FILES = ["added_tokens.json", "config.json", "encoder_config/config.json", "model.safetensors",
              "special_tokens_map.json", "spm.model", "tokenizer.json", "tokenizer_config.json"]


def test_weights_selection_for_the_hero():
    assert [n for n, _ in select(GLINER2_FILES)] == HERO_FILES


@pytest.mark.network
def test_the_hub_lists_the_hero_files_at_the_pinned_sha():
    meta = fetch("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")
    assert sorted(meta.files) == sorted(GLINER2_FILES)
    assert [n for n, _ in select(meta.files)] == HERO_FILES


def test_safetensors_win_over_other_weight_formats():
    files = [("config.json", 1), ("model.safetensors", 9), ("pytorch_model.bin", 9), ("tf_model.h5", 9), ("onnx/model.onnx", 9)]
    assert [n for n, _ in select(files)] == ["config.json", "model.safetensors"]
    assert [n for n, _ in select([("config.json", 1), ("pytorch_model.bin", 9)])] == ["config.json", "pytorch_model.bin"]


def test_plan_stops_before_aws_for_a_template_without_an_image():
    cfg = AppConfig(deployment="my-app-0a1b2c", app="my-app", model="", revision="", template="custom", target="sagemaker")
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().plan(PlanContext(command="deploy", app=cfg, user=UserConfig(), region="us-east-1", detection=None))
    assert e.value.code == "template-unavailable"
```

- [ ] **Step 2: In `tests/unit/test_plan.py`, make EKS the unbuilt target, because this build now includes SageMaker.** Replace:

```python
def test_unregistered_target_is_a_preflight_error():
    with pytest.raises(GpuboxError) as e:
        targets.get("sagemaker")
    assert e.value.code == "target-unavailable" and e.value.exit_code == 10 and "M1a part B" in e.value.fix
```

with:

```python
def test_unregistered_target_is_a_preflight_error():
    with pytest.raises(GpuboxError) as e:
        targets.get("eks")
    assert e.value.code == "target-unavailable" and e.value.exit_code == 10 and "M4" in e.value.fix


def test_sagemaker_is_built_in_and_loads_on_first_use():
    t = targets.get("sagemaker")
    assert t.name == "sagemaker" and targets.get("sagemaker") is t
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_preflight.py tests/unit/test_plan.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.ship.weights'`.

- [ ] **Step 4: In `src/gpubox/detect/hub.py`, give `HubMeta` the file list.** Replace:

```python
    gated: bool
    weights_bytes: int
```

with:

```python
    gated: bool
    weights_bytes: int
    files: tuple[tuple[str, int], ...] = ()        # (path, bytes) at this sha; Part B stages from it
```

- [ ] **Step 5: In `fetch`, fill it in.** Replace:

```python
                   gated=bool(info.gated), weights_bytes=weights_bytes(files))
```

with:

```python
                   gated=bool(info.gated), weights_bytes=weights_bytes(files), files=tuple(files))
```

- [ ] **Step 6: Create `src/gpubox/ship/weights.py`**

```python
"""Weights staged from the CLI host to the content-addressed prefix `weights/<org>--<name>/<sha>/` (spec section 4,
`stage-weights`). The manifest is written last, with IfNoneMatch, so a readable manifest means a complete prefix."""
from __future__ import annotations

SKIP_PREFIXES = ("onnx/", "openvino/", "coreml/", "image/", "images/", "assets/")
DOC_SUFFIXES = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
OTHER_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".ot", ".onnx", ".gguf", ".tflite")
DROP = (".gitattributes",)
MANIFEST = "gpubox-manifest.json"


def select(files: list[tuple[str, int]] | tuple[tuple[str, int], ...]) -> list[tuple[str, int]]:
    """The files a deployment needs: configs, tokenizers and weights. Safetensors win over other weight formats;
    export folders, docs and images are left out."""
    keep = [(n, s) for n, s in files
            if not n.startswith(SKIP_PREFIXES) and not n.lower().endswith(DOC_SUFFIXES) and n.rsplit("/", 1)[-1] not in DROP]
    if any(n.endswith(".safetensors") for n, _ in keep):
        keep = [(n, s) for n, s in keep if not n.endswith(OTHER_WEIGHTS)]
    return sorted(keep)
```

- [ ] **Step 7: Create `src/gpubox/targets/sagemaker/resources.py`**

```python
"""Describe-by-name for what gpubox creates. Every call is read-only; "not found" comes back as None."""
from __future__ import annotations

from botocore.exceptions import ClientError

from gpubox.ship.weights import MANIFEST
from gpubox.targets.sagemaker.render import DIM

GONE_CODES = ("ResourceNotFoundException", "ResourceNotFound", "NoSuchKey", "404", "NotFound", "NoSuchEntity",
              "ObjectNotFoundException")     # the last is Application Auto Scaling's (a policy or target already gone)
SAGEMAKER = {"model": ("describe_model", "ModelName"), "endpoint-config": ("describe_endpoint_config", "EndpointConfigName"),
             "endpoint": ("describe_endpoint", "EndpointName"),
             "inference-component": ("describe_inference_component", "InferenceComponentName")}


def is_gone(e: ClientError) -> bool:
    err = e.response.get("Error", {})
    return err.get("Code") in GONE_CODES or "Could not find" in err.get("Message", "")


def split_s3(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[len("s3://"):].partition("/")
    return bucket, key


def policy_resource_id(policy_name: str) -> str:
    """gpubox-<id>-tt and gpubox-<id>-wake scale inference-component/gpubox-<id>."""
    return f"inference-component/{policy_name.rsplit('-', 1)[0]}"


def describe(aws, kind: str, name: str) -> dict | None:
    try:
        if kind in SAGEMAKER:
            op, key = SAGEMAKER[kind]
            return getattr(aws.client("sagemaker"), op)(**{key: name})
        if kind == "scalable-target":
            found = aws.client("application-autoscaling").describe_scalable_targets(
                ServiceNamespace="sagemaker", ResourceIds=[name], ScalableDimension=DIM)["ScalableTargets"]
        elif kind == "scaling-policy":
            found = aws.client("application-autoscaling").describe_scaling_policies(
                ServiceNamespace="sagemaker", ResourceId=policy_resource_id(name), PolicyNames=[name])["ScalingPolicies"]
        elif kind == "alarm":
            found = aws.client("cloudwatch").describe_alarms(AlarmNames=[name])["MetricAlarms"]
        elif kind == "log-group":
            groups = aws.client("logs").describe_log_groups(logGroupNamePrefix=name)["logGroups"]
            found = [g for g in groups if g["logGroupName"] == name]
        elif kind in ("weights", "bundle"):
            bucket, key = split_s3(name)
            return aws.client("s3").head_object(Bucket=bucket, Key=key + MANIFEST if kind == "weights" else key)
        else:
            raise ValueError(f"unknown resource kind {kind!r}")
    except ClientError as e:
        if is_gone(e):
            return None
        raise
    return found[0] if found else None
```

- [ ] **Step 8: Create `src/gpubox/targets/sagemaker/preflight.py`**

```python
"""Read-only plan checks for SageMaker (spec 4 step 1 and spec 8.1): endpoint quotas, the instance choice, and what
already exists under this deployment's names. Every AWS call here is a Get, List or Describe."""
from __future__ import annotations

from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.render import Live
from gpubox.targets.sagemaker.resources import describe, is_gone


def request_url(region: str, code: str) -> str:
    return f"https://{region}.console.aws.amazon.com/servicequotas/home/services/sagemaker/quotas/{code}"


def quota_value(sq, code: str) -> float:
    try:
        return float(sq.get_service_quota(ServiceCode="sagemaker", QuotaCode=code)["Quota"]["Value"])
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") == "NoSuchResourceException":
            return 0.0                    # never raised in this account: AWS's default is 0 for every type (M0 step 0)
        raise


def count_instances(endpoint: dict, config: dict | None) -> dict[str, int]:
    """One endpoint's instances per type, from DescribeEndpoint and its DescribeEndpointConfig. A Creating endpoint
    may list no variants yet, so it counts what its config asks for. Without the config the type is unknown."""
    variants = (config or {}).get("ProductionVariants", [])
    types = {v["VariantName"]: v.get("InstanceType") for v in variants}
    out: dict[str, int] = {}
    live = endpoint.get("ProductionVariants") or []
    if live:
        for v in live:
            t = types.get(v["VariantName"])
            if t:
                out[t] = out.get(t, 0) + max(v.get("CurrentInstanceCount", 0), v.get("DesiredInstanceCount", 0))
    else:
        for v in variants:
            if v.get("InstanceType"):
                out[v["InstanceType"]] = out.get(v["InstanceType"], 0) + v.get("InitialInstanceCount", 1)
    return out


def usage(sm, own_endpoint: str) -> tuple[dict[str, int], int]:
    """Instances per type across this account's other endpoints (this deployment's own endpoint is left out:
    it never needs more than the one instance it may already hold), and how many endpoints couldn't be counted.
    SageMaker lets an endpoint config be deleted while its endpoint runs, and an endpoint can go between the list
    and the Describe; neither may stop the plan."""
    counts: dict[str, int] = {}
    unreadable = 0
    for page in sm.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            if ep["EndpointName"] == own_endpoint or ep["EndpointStatus"] in ("Deleting", "Failed"):
                continue
            try:
                d = sm.describe_endpoint(EndpointName=ep["EndpointName"])
            except ClientError as e:
                if is_gone(e):
                    continue                     # deleted since the list
                raise
            try:
                config = sm.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            except ClientError as e:
                if not is_gone(e):
                    raise
                config, unreadable = None, unreadable + 1
            for t, n in count_instances(d, config).items():
                counts[t] = counts.get(t, 0) + n
    return counts, unreadable


def quota_check(instance_type: str, region: str, value: float, used: int) -> dict:
    code = allowlist.load()[instance_type].quota_code
    available = int(value) - used
    return {"quota_code": code, "name": f"{instance_type} for endpoint usage", "needed": 1, "available": available,
            "ok": available >= 1, "request_url": request_url(region, code)}


def quota_error(checks: list[dict]) -> GpuboxError:
    """Names each quota code. Research change 27: every x86 type gpubox checks defaults to 0 in a new account
    (ml.t2.medium, at 2, isn't on the allowlist), so a fresh account always lands here first."""
    which = "; ".join(f"{c['name']} ({c['quota_code']}): {c['available']} free" for c in checks)
    links = " ".join(c["request_url"] for c in checks)
    return GpuboxError("preflight", "quota", f"no endpoint quota left: {which}",
                       "new AWS accounts default to 0 for every x86 endpoint instance type; ask AWS to raise one of "
                       f"these quota codes to at least 1 (approval can take days): {links}")


def choose(candidates: list[str], checks: dict[str, dict], explicit: str | None) -> str:
    """The plan approves one type: an explicit one, or the first candidate with quota. It never falls back."""
    if explicit:
        if not checks[explicit]["ok"]:
            raise quota_error([checks[explicit]])
        return explicit
    for t in candidates:
        if checks[t]["ok"]:
            return t
    raise quota_error([checks[t] for t in candidates])


def live_state(aws, reqs: list[dict]) -> Live:
    live = Live()
    for r in reqs:
        kind = r["kind"]
        d = describe(aws, kind, r["name"])
        if d is None:
            continue
        if kind in ("weights", "bundle"):
            live.blobs.add(r["name"])
        elif kind == "model":
            live.models.add(r["name"])
        elif kind == "endpoint-config":
            live.endpoint_configs.add(r["name"])
        elif kind == "endpoint":
            live.endpoint_config, live.endpoint_status = d["EndpointConfigName"], d["EndpointStatus"]
        elif kind == "inference-component":
            live.ic_model, live.ic_status = d["Specification"]["ModelName"], d["InferenceComponentStatus"]
        else:
            live.scaling.add((kind, r["name"]))
    return live
```

- [ ] **Step 9: Create `src/gpubox/targets/sagemaker/target.py`**

```python
"""The SageMaker target (spec section 4): one real-time endpoint per deployment, with one inference component.

`plan` is read-only. `apply` (deploy, stop, start) and `teardown` (down) run only after consent; each re-renders the
plan and refuses a changed hash before it makes any call that writes.
"""
from __future__ import annotations

from pathlib import Path

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.ship import bundle as bundles
from gpubox.ship import weights
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.sagemaker import allowlist, images, preflight, render
from gpubox.targets.sagemaker.aws import connect, reads

IDLE_TAIL_CPU = {"to_zero_copies_s": 883, "to_zero_instances_s": 1644}      # M0 (b), measured on ml.c6i.xlarge


def app_dir(deployment: str) -> Path:
    entry = state.get_deployment(deployment) or {}
    if not entry.get("app_dir"):
        raise GpuboxError("preflight", "bad-config", f"{deployment} has no app directory in the index", "re-run gpubox init")
    return Path(entry["app_dir"])


def _instance_mismatch(instance_type: str, accelerator: str) -> GpuboxError:
    return GpuboxError("preflight", "instance-mismatch",
                       f"{instance_type} doesn't match this template's {accelerator} image",
                       f"use one of: {', '.join(allowlist.of_accelerator(accelerator))}")


def plan_deploy(ctx: PlanContext) -> TargetPlan:
    cfg = ctx.app
    engine = images.for_template(cfg.template)                  # a template without an image stops before any AWS call
    if not cfg.model or ctx.detection is None:
        raise GpuboxError("preflight", "no-model", f"{cfg.deployment} has no model to deploy",
                          "own-code apps come in M1b; init with a model ID")
    meta = ctx.detection.meta
    if cfg.instance_type and (allowlist.load()[cfg.instance_type].gpu is not None) != (engine.accelerator == "gpu"):
        raise _instance_mismatch(cfg.instance_type, engine.accelerator)
    bundle = bundles.build(app_dir(cfg.deployment) / "app") if engine.key in render.RAY_ENGINES else None
    aws = connect(ctx.user, region=ctx.region, deployment=cfg.deployment, write=False, profile=ctx.profile)
    candidates = [cfg.instance_type] if cfg.instance_type else allowlist.of_accelerator(engine.accelerator)
    with reads("read the account's endpoints, quotas and this deployment's resources"):
        used, unreadable = preflight.usage(aws.client("sagemaker"), render.names(cfg.deployment)["endpoint"])
        sq = aws.client("service-quotas")
        checks = {t: preflight.quota_check(t, aws.region, preflight.quota_value(sq, allowlist.load()[t].quota_code),
                                           used.get(t, 0)) for t in candidates}
        instance = preflight.choose(candidates, checks, cfg.instance_type)
        fit = allowlist.fit(meta.weights_bytes, instance)
        if not fit["ok"]:
            raise GpuboxError("preflight", "model-too-large",
                              f"{cfg.model} needs about {fit['need_gb']} GB, and {instance} has {fit['have_gb']} GB of {fit['against']}",
                              "pick a smaller model; bigger instance types come after M1a")
        inp = render.Inputs(deployment=cfg.deployment, app=cfg.app, model=cfg.model, revision=meta.sha,
                            template=cfg.template, instance_type=instance, engine=engine, bucket=aws.stack.bucket,
                            runtime_role_arn=aws.stack.runtime_role_arn,
                            weights_files=tuple(n for n, _ in weights.select(meta.files)),
                            bundle_sha256=bundle.sha256 if bundle else None, bundle_files=bundle.files if bundle else ())
        fresh = render.deploy_requests(inp)
        reqs = render.reconcile(fresh, preflight.live_state(aws, fresh))
    render.lint(reqs)
    render.validate(reqs)
    warnings = []
    if unreadable:
        warnings.append({"code": "usage-unknown",
                         "message": f"{unreadable} other endpoint(s) in this account have no endpoint config to read "
                                    "(it was deleted while the endpoint runs), so the quota check may count too few"})
    if any(r["kind"] == "inference-component" and r["action"] == "delete" for r in reqs):
        warnings.append({"code": "redeploy-outage",
                         "message": "the inference component is recreated, so requests fail for a few minutes"})
    return TargetPlan(target_fields={"account": aws.account, "region": aws.region}, requests=reqs, instance_type=instance,
                      price_per_hour=allowlist.price(instance),
                      idle_tail=IDLE_TAIL_CPU if engine.accelerator == "cpu" else "unknown",
                      quota_checks=[checks[t] for t in candidates], warnings=warnings)


def _not_yet(what: str) -> GpuboxError:
    return GpuboxError("preflight", "not-implemented", f"SageMaker {what} is not in this build yet", "it lands in M1a part B")


class SageMakerTarget:
    name = "sagemaker"

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        raise _not_yet(f"`{ctx.command}`")

    def apply(self, plan: dict, approval, emit) -> dict:
        raise _not_yet("apply")

    def status(self, deployment: str) -> dict:
        raise _not_yet("status")

    def teardown(self, plan: dict, approval, emit) -> dict:
        raise _not_yet("teardown")
```

- [ ] **Step 10: Replace the whole file `src/gpubox/targets/__init__.py`**

```python
"""Deploy targets and their registry. SageMaker ships in M1a; providers follow in M2 and EKS in M4."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from gpubox.targets.base import Target

MILESTONE = {"sagemaker": "M1a part B", "together": "M2", "fireworks": "M2", "groq": "M2", "bedrock": "M2", "eks": "M4"}
BUILTIN = {"sagemaker": ("gpubox.targets.sagemaker.target", "SageMakerTarget")}   # imported on first use (boto3)
_REGISTRY: dict[str, "Target"] = {}


def register(target: "Target") -> None:
    _REGISTRY[target.name] = target


def unregister(name: str) -> None:
    _REGISTRY.pop(name, None)


def get(name: str) -> "Target":
    if name not in _REGISTRY and name in BUILTIN:
        module, cls = BUILTIN[name]
        register(getattr(importlib.import_module(module), cls)())
    try:
        return _REGISTRY[name]
    except KeyError:
        raise GpuboxError("preflight", "target-unavailable", f"this gpubox build has no {name} target yet",
                          f"it lands in {MILESTONE.get(name, 'a later milestone')}; until then init, plan checks, "
                          "ls, events and ui work") from None
```

- [ ] **Step 11: In `tests/helpers.py`, let `sample_doc` name another target.** Replace:

```python
               quota_checks: list[dict] | None = None) -> dict:
    app = AppConfig(deployment=deployment, app="gliner2-base-v1", model="fastino/gliner2-base-v1", revision="main",
                    template="gliner2", target="sagemaker", region="us-east-1")
```

with:

```python
               quota_checks: list[dict] | None = None, target: str = "sagemaker") -> dict:
    app = AppConfig(deployment=deployment, app="gliner2-base-v1", model="fastino/gliner2-base-v1", revision="main",
                    template="gliner2", target=target, region="us-east-1")
```

- [ ] **Step 12: In `tests/local/test_cli_core.py`, a blank app now stops at its template, still before any AWS call.** Replace:

```python
def test_plan_without_a_target_stops_in_preflight(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert doc["error"]["code"] == "target-unavailable" and doc["deployment"] == dep
```

with:

```python
def test_plan_of_a_blank_app_stops_before_any_aws_call(gpubox_home, tmp_path):
    dep = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "plan", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert doc["error"]["code"] == "template-unavailable" and doc["deployment"] == dep
```

- [ ] **Step 13: In `tests/local/test_ui.py`, approve a plan for a target this build lacks.** Replace:

```python
def test_approving_without_a_target_keeps_the_plan(server):
    doc = pending()
```

with:

```python
def test_approving_without_a_target_keeps_the_plan(server):
    doc = pending(target="eks")
```

- [ ] **Step 14: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 205 passed, 0 failed (the count assumes the repo at `8b72823` plus Tasks 1 to 5).

- [ ] **Step 15: Run the T1 check**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_preflight.py -m network -v`
Expected: 1 passed: the real Hub lists the hero's 14 files at `f963421`, and the selection keeps the 8 the app needs.

- [ ] **Step 16: Write the T2 plan tests `tests/aws/test_t2_plan.py`**

```python
"""T2: `gpubox plan` against the real test account is read-only. Cost: $0 (no resources)."""
import json

import pytest

from gpubox import state
from gpubox.events import validate_doc
from gpubox.targets.sagemaker import allowlist
from tests.aws import t2 as harness
from tests.spike import sm

KINDS = ["weights", "bundle", "model", "endpoint-config", "endpoint", "inference-component", "scalable-target",
         "scaling-policy", "scaling-policy", "alarm"]


@pytest.mark.aws
def test_plan_is_read_only_and_prices_the_hero(t2):
    dep, app_dir = t2.init_hero()
    r = t2.cli("plan", "--dir", str(app_dir), "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert (doc["account"], doc["region"], doc["instance_type"]) == (harness.ACCOUNT, harness.REGION, "ml.c6i.xlarge")
    assert doc["price_per_hour"] == {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    assert doc["idle_tail"] == {"to_zero_copies_s": 883, "to_zero_instances_s": 1644}
    assert [x["kind"] for x in doc["resources"]] == KINDS and "requests" not in doc
    c6i, c7i = doc["quota_checks"]
    assert (c6i["quota_code"], c6i["ok"]) == ("L-28FF72CA", True)               # 8 in the test account (working-rules)
    # c7i: AWS's default is 0 unless raised; compare with M0's live, read-only helper (any instance type).
    assert (c7i["quota_code"], c7i["ok"]) == ("L-9A5FC4CF", sm.gpu_quota_ok(t2.admin, "ml.c7i.xlarge"))
    assert not state.ledger_path(dep).exists()                    # plan never writes the ledger
    bundle_key = next(x["name"] for x in doc["resources"] if x["kind"] == "bundle").split("/", 3)[3]
    assert t2.leftovers(dep, (bundle_key,)) == []               # nothing created, nothing uploaded


@pytest.mark.aws
def test_zero_quota_type_stops_with_the_quota_code(t2):
    full = [t for t in allowlist.of_accelerator("cpu") if not sm.gpu_quota_ok(t2.admin, t)]
    if not full:
        pytest.skip("every CPU type has free endpoint quota in this account (expected: ml.c7i.xlarge at AWS's default 0)")
    code = allowlist.load()[full[0]].quota_code
    dep, app_dir = t2.init_hero()
    r = t2.cli("plan", "--dir", str(app_dir), "--instance-type", full[0], "--json")
    assert r.returncode == 10, r.stderr.decode()
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "quota" and code in err["cause"]
    assert f"servicequotas/home/services/sagemaker/quotas/{code}" in err["fix"] and "default to 0" in err["fix"]
    assert t2.leftovers(dep) == []
```

- [ ] **Step 17: Run the T2 plan tests**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_plan.py -v`
Expected: 2 passed. The hero plans on ml.c6i.xlarge at $0.204/h with the 883 s / 1644 s idle tail. Both CPU quota checks run: c6i is ok, and a live read finds the c7i answer. The plan creates nothing, uploads nothing and does not write the ledger. A CPU type with no free quota (ml.c7i.xlarge, at AWS's default of 0) stops with `quota`, `L-9A5FC4CF` and its request link. The error also notes that new accounts default to 0 for every x86 type. If every CPU type has quota, the second test skips and says so. Cost: $0.

- [ ] **Step 18: Commit**

```bash
git add src/gpubox/ship/weights.py src/gpubox/targets/sagemaker/resources.py src/gpubox/targets/sagemaker/preflight.py src/gpubox/targets/sagemaker/target.py src/gpubox/targets/__init__.py src/gpubox/detect/hub.py tests/unit/test_sagemaker_preflight.py tests/unit/test_plan.py tests/helpers.py tests/local/test_cli_core.py tests/local/test_ui.py tests/aws/test_t2_plan.py
git commit -m "M1a-B: SageMaker plan (read-only quotas, usage, live state, fit check) and the built-in registry"
```

---

### Task 6: Private invoke: the zero-copy check and one error classifier

**Files:**
- Create: `src/gpubox/invoke/__init__.py`, `src/gpubox/invoke/sagemaker.py`, `tests/unit/test_invoke_classify.py`

**Interfaces:**
- Consumes:
  - From Task 4: `aws.connect` and `aws.pin`. From Task 3: `render.names`. From Part A: `GpuboxError` (class `invoke`, exit 15)
  - the real M0 answers in `docs/spikes/m0/d.json` (424 loading) and `b.json` (400 no capacity), which the tests read
- Produces:
  - `invoke.sagemaker.Endpoint(endpoint, ic)`, `Reply(status, body, content_type)`, `MAX_BODY = 6_291_456`
  - `check_body(body, schema)` checks the cap, the JSON and the `input_schema`, and raises `body-too-large` or `bad-body`. `zero_copy_error(current, desired)` returns `zero-copies` with the fix "run `gpubox start` (needs consent)", or `waking`. `classify(status, code, message)` returns `load-failed` as class `model-load`, exit 14, with the app's `detail` as the cause. It also returns `model-loading`, `zero-copies`, `ModelError`, else the AWS code
  - `invoke(aws, ep, body, *, route) -> Reply`: DescribeInferenceComponent first, and never InvokeEndpoint at 0 copies. It raises `not-deployed` when there is no IC
  - `invoke_deployment(dep, body, *, route, user, region, account=None, profile=None, mfa_code=None, aws=None) -> Reply` (the CLI and the UI proxy)
  - `smoke(aws, ep, body, *, route) -> {seconds, http_status, attempt}`: 3 tries, with a 20 s wait while the model loads. It never retries a `load-failed` answer
  - `route_attributes(route)` -> `"route=<route>"` for CustomAttributes. The Ray apps route on it, as M0 (a) proved. Task 15 returns None for chat and completions, which vLLM's `/invocations` dispatches by body shape (research change 3)

- [ ] **Step 1: Write the failing test `tests/unit/test_invoke_classify.py`**

```python
import json
from pathlib import Path

import pytest

from gpubox.errors import GpuboxError
from gpubox.invoke.sagemaker import MAX_BODY, check_body, classify, zero_copy_error
from gpubox.templates.playground import playground

M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"


def test_the_m0_loading_answer_is_still_loading():
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    e = classify(d["status"], d["error"], d["body"])
    assert (e.cls, e.code, e.exit_code) == ("invoke", "model-loading", 15)


def test_a_failed_load_is_model_load_not_still_loading():
    """The M0 (d) answer with the app's load-failed body (Task 2) in place of the loading one."""
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    body = d["body"].replace("(503)", "(500)").replace(
        '"error":"loading","detail":null', '"error":"load-failed","detail":"OSError: no file named model.safetensors"')
    e = classify(d["status"], d["error"], body)
    assert (e.cls, e.code, e.exit_code) == ("model-load", "load-failed", 14)
    assert e.cause == "the model failed to load: OSError: no file named model.safetensors" and "gpubox logs" in e.fix


def test_the_m0_no_capacity_answer_is_zero_copies():
    b = json.loads((M0 / "b.json").read_text())
    e = classify(b["no_capacity_status"], "ValidationError", b["no_capacity_message"])
    assert e.code == "zero-copies" and "gpubox start" in e.fix


def test_other_app_errors_keep_their_code():
    assert classify(424, "ModelError", "Received client error (400) from model").code == "ModelError"
    assert classify(429, "ThrottlingException", "Rate exceeded").code == "ThrottlingException"


def test_zero_copies_never_reaches_invoke_endpoint():
    assert zero_copy_error(1, 1) is None
    assert zero_copy_error(0, 0).code == "zero-copies" and zero_copy_error(0, 0).fix == "run `gpubox start` (needs consent)"
    assert zero_copy_error(0, 1).code == "waking"


def test_bodies_are_checked_before_any_call():
    schema = playground("gliner2")["input_schema"]
    assert check_body(b'{"text": "Ada", "labels": ["person"]}', schema) == {"text": "Ada", "labels": ["person"]}
    for body, code in ((b"{nope", "bad-body"), (b'{"text": "Ada"}', "bad-body"), (b" " * (MAX_BODY + 1), "body-too-large")):
        with pytest.raises(GpuboxError) as e:
            check_body(body, schema)
        assert e.value.code == code
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_invoke_classify.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.invoke'`.

- [ ] **Step 3: Create `src/gpubox/invoke/__init__.py`**

```python
"""Private invocation: `gpubox invoke`, the smoke request and the UI proxy (spec section 6)."""
```

- [ ] **Step 4: Create `src/gpubox/invoke/sagemaker.py` (Task 15 adds the body-routed vLLM routes, which never get `route=`)**

```python
"""SigV4 calls to a SageMaker inference component (part 2 S3). `gpubox invoke`, the smoke request and the UI proxy
share it.

It reads CurrentCopyCount first and never calls InvokeEndpoint at 0 copies, because even a refused call fires the
wake alarm and starts billing (M0 (b)). One classifier maps SageMaker's answers to gpubox errors: 424 ModelError
with the app's {"error":"loading"} body is "still loading" (M0 (d)), and 400 "has no capacity" is zero copies.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError, ConnectTimeoutError, ReadTimeoutError
from jsonschema import Draft202012Validator

from gpubox import __version__
from gpubox.errors import GpuboxError

MAX_BODY = 6_291_456                     # InvokeEndpoint's payload cap
LOADING = re.compile(r'"error"\s*:\s*"loading"')
LOAD_FAILED = re.compile(r'"error"\s*:\s*"load-failed"')     # the app's load raised (Task 2): it will never load
DETAIL = re.compile(r'"detail"\s*:\s*"((?:[^"\\]|\\.)*)"')
NO_CAPACITY = "has no capacity"
RUNTIME = Config(read_timeout=70, connect_timeout=10, retries={"mode": "standard", "max_attempts": 2},
                 user_agent_extra=f"gpubox/{__version__}")
SMOKE_TRIES, SMOKE_WAIT_S = 3, 20


@dataclass(frozen=True)
class Endpoint:
    endpoint: str
    ic: str


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    content_type: str


def check_body(body: bytes, schema: dict | None) -> object:
    """The cap, JSON, and the template's input_schema, before any AWS call."""
    if len(body) > MAX_BODY:
        raise GpuboxError("invoke", "body-too-large", f"the request body is {len(body)} bytes; the cap is {MAX_BODY}",
                          "send a smaller body")
    try:
        doc = json.loads(body)
    except ValueError as e:
        raise GpuboxError("invoke", "bad-body", f"the request body isn't JSON ({e})", "pass JSON with --data or --file") from e
    if schema:
        errors = sorted(Draft202012Validator(schema).iter_errors(doc), key=lambda x: list(x.path))
        if errors:
            raise GpuboxError("invoke", "bad-body", "the request doesn't match the template's input_schema: " +
                              "; ".join(f"{'/'.join(map(str, x.path)) or '<root>'}: {x.message}" for x in errors),
                              "see input_schema in the app's playground.json")
    return doc


def zero_copy_error(current: int, desired: int) -> GpuboxError | None:
    if current > 0:
        return None
    if desired > 0:
        return GpuboxError("invoke", "waking", "the deployment is waking up from zero copies",
                           "wait a few minutes; follow it with gpubox status")
    return GpuboxError("invoke", "zero-copies", "the deployment is scaled to zero copies",
                       "run `gpubox start` (needs consent)")


def classify(status: int, code: str, message: str) -> GpuboxError:
    if LOAD_FAILED.search(message):
        found = DETAIL.search(message)
        return GpuboxError("model-load", "load-failed",
                           f"the model failed to load: {(found[1] if found else message)[:500]}",
                           "gpubox logs shows why the model didn't load; fix the app or the model, then deploy again")
    if LOADING.search(message):
        return GpuboxError("invoke", "model-loading", "the model is still loading", "retry in a minute")
    if status == 400 and NO_CAPACITY in message:
        return GpuboxError("invoke", "zero-copies", "the deployment has no copies", "run `gpubox start` (needs consent)")
    if code == "ModelError":
        return GpuboxError("invoke", "ModelError", f"the app returned an error: {message[:500]}",
                           "check the app's logs: gpubox logs")
    return GpuboxError("invoke", code or f"http-{status}", message[:500] or f"HTTP {status}",
                       "check gpubox status and gpubox logs")


def copies(sm, ic: str) -> tuple[int, int]:
    rc = sm.describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"]
    return rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0)


def route_attributes(route: str | None) -> str | None:
    return f"route={route}" if route else None


def call(rt, ep: Endpoint, body: bytes, *, route: str | None, content_type: str = "application/json") -> Reply:
    kw = {"EndpointName": ep.endpoint, "InferenceComponentName": ep.ic, "Body": body, "ContentType": content_type}
    attrs = route_attributes(route)
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
    except ClientError as e:
        err = e.response.get("Error", {})
        raise classify(e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0), err.get("Code", ""),
                       err.get("Message", "")) from e
    except (ReadTimeoutError, ConnectTimeoutError) as e:
        raise GpuboxError("invoke", "timeout", "SageMaker didn't answer within 60 s", "retry; long requests need M2") from e
    except BotoCoreError as e:
        raise GpuboxError("invoke", "aws-unreachable", f"{type(e).__name__}: {e}", "check your network, then retry") from e
    return Reply(200, r["Body"].read(), r.get("ContentType", "application/octet-stream"))


def invoke(aws, ep: Endpoint, body: bytes, *, route: str | None) -> Reply:
    """Never wakes a deployment: at 0 copies it fails fast instead of calling InvokeEndpoint."""
    try:
        current, desired = copies(aws.client("sagemaker"), ep.ic)
    except ClientError as e:
        err = e.response.get("Error", {})
        if "Could not find" in err.get("Message", ""):
            raise GpuboxError("invoke", "not-deployed", "this deployment has no inference component",
                              "run gpubox deploy") from e
        raise GpuboxError("invoke", err.get("Code") or "ClientError", err.get("Message", ""),
                          "check the gpubox role's rights (gpubox bootstrap status)") from e
    err = zero_copy_error(current, desired)
    if err:
        raise err
    return call(aws.client("sagemaker-runtime", config=RUNTIME), ep, body, route=route)


def invoke_deployment(dep: str, body: bytes, *, route: str | None, user, region: str | None,
                      account: str | None = None, profile: str | None = None, mfa_code: str | None = None,
                      aws=None) -> Reply:
    """`gpubox invoke` and the UI proxy: the operator role (invoke rights), pinned to the deployment's account."""
    from gpubox.targets.sagemaker.aws import connect, pin
    from gpubox.targets.sagemaker.render import names

    if aws is None:
        aws = connect(user, region=region, deployment=dep, write=True, profile=profile, mfa_code=mfa_code)
        if account:
            pin(aws, account, aws.region)
    n = names(dep)
    return invoke(aws, Endpoint(n["endpoint"], n["ic"]), body, route=route)


def smoke(aws, ep: Endpoint, body: dict, *, route: str | None) -> dict:
    """One real request must succeed (spec 4 step 7): up to 3 tries, waiting while the model still loads."""
    t0, last = time.monotonic(), None
    for attempt in range(1, SMOKE_TRIES + 1):
        try:
            reply = invoke(aws, ep, json.dumps(body).encode(), route=route)
            return {"seconds": round(time.monotonic() - t0, 1), "http_status": reply.status, "attempt": attempt}
        except GpuboxError as e:
            if e.code not in ("model-loading", "timeout", "waking"):      # load-failed never loads: no retry
                raise
            last = e
            time.sleep(SMOKE_WAIT_S)
    raise last
```

- [ ] **Step 5: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_invoke_classify.py -v`
Expected: 6 passed.

- [ ] **Step 6: Commit**

```bash
git add src/gpubox/invoke tests/unit/test_invoke_classify.py
git commit -m "M1a-B: invoke never wakes at 0 copies; one classifier for 424 loading and 400 no capacity"
```

---

### Task 7: Shipping: weights staged from the CLI host, bundles uploaded write-once

**Files:**
- Modify: `src/gpubox/ship/weights.py` (replace the whole file: adds `staged`, `stage`, `manifest_key`), `src/gpubox/ship/bundle.py` (adds `upload`)
- Create: `tests/aws/test_t2_ship.py`

**Interfaces:**
- Consumes:
  - From Task 5: `weights.select` and `weights.MANIFEST`. From Task 2: `bundle.Bundle` and `bundle.build`. From Task 4: `aws.connect`, `harness.run_id` and `T2.reap`. Also `huggingface_hub.snapshot_download`
- Produces:
  - `weights.stage(s3, *, bucket, prefix, repo, sha, files) -> {reused, files, bytes?}`: download at the pinned sha on this machine, upload each file, then upload the manifest with `IfNoneMatch="*"`. `stage` reuses a prefix whose manifest exists. Errors are class `ship` (exit 17)
  - `weights.staged(s3, bucket, prefix) -> bool`, `weights.manifest_key(prefix)`
  - `bundle.upload(s3, bucket, bundle, key=None) -> {reused, bytes}` (`IfNoneMatch="*"`: write-once)
  - S3 objects carry no object tags, because the operator role has no `s3:PutObjectTagging`. `down` uses the ledger's `blob` records (Task 8)

- [ ] **Step 1: Write the failing T2 test `tests/aws/test_t2_ship.py`**

```python
"""T2: staging weights and uploading a bundle as the operator role. Cost: S3 only, under spike/<run>/ (cents)."""
import json

import pytest

from gpubox.config import load_user
from gpubox.detect.hub import fetch
from gpubox.ship.bundle import build, upload
from gpubox.ship.weights import MANIFEST, select, stage
from gpubox.targets.sagemaker.aws import connect
from gpubox.templates.render import render_app
from tests.aws import t2 as harness

TINY = ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535")


@pytest.mark.aws
def test_stage_writes_the_manifest_last_and_reuses_a_complete_prefix(t2):
    run = harness.run_id("t2s")
    a = connect(load_user(), region=harness.REGION, deployment=run, write=True)       # the operator role stages
    s3, bucket = a.client("s3"), a.stack.bucket
    prefix = f"spike/{run}/weights/hf-internal-testing--tiny-random-bert/{TINY[1]}/"
    files = [n for n, _ in select(fetch(*TINY).files)]
    try:
        first = stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files)
        assert first["reused"] is False and first["files"] == len(files) == 6
        keys = sorted(o["Key"][len(prefix):] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix)["Contents"])
        assert keys == sorted(files + [MANIFEST])
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=prefix + MANIFEST)["Body"].read())
        assert manifest == {"repo": TINY[0], "sha": TINY[1], "files": sorted(files)}
        assert stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files)["reused"] is True
        render_app("gliner2", t2.tmp)
        b = build(t2.tmp / "app")
        key = f"spike/{run}/{b.key}"
        assert upload(s3, bucket, b, key)["reused"] is False
        assert upload(s3, bucket, b, key)["reused"] is True             # IfNoneMatch: write-once
    finally:
        assert t2.reap(run) == []
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/aws/test_t2_ship.py -v`
Expected: an ERROR during collection: `ImportError: cannot import name 'upload' from 'gpubox.ship.bundle'`.

- [ ] **Step 3: Replace the whole file `src/gpubox/ship/weights.py`**

```python
"""Weights staged from the CLI host to the content-addressed prefix `weights/<org>--<name>/<sha>/` (spec section 4,
`stage-weights`). The manifest is written last, with IfNoneMatch, so a readable manifest means a complete prefix."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from gpubox.errors import GpuboxError

SKIP_PREFIXES = ("onnx/", "openvino/", "coreml/", "image/", "images/", "assets/")
DOC_SUFFIXES = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
OTHER_WEIGHTS = (".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".ot", ".onnx", ".gguf", ".tflite")
DROP = (".gitattributes",)
MANIFEST = "gpubox-manifest.json"


def select(files: list[tuple[str, int]] | tuple[tuple[str, int], ...]) -> list[tuple[str, int]]:
    """The files a deployment needs: configs, tokenizers and weights. Safetensors win over other weight formats;
    export folders, docs and images are left out."""
    keep = [(n, s) for n, s in files
            if not n.startswith(SKIP_PREFIXES) and not n.lower().endswith(DOC_SUFFIXES) and n.rsplit("/", 1)[-1] not in DROP]
    if any(n.endswith(".safetensors") for n, _ in keep):
        keep = [(n, s) for n, s in keep if not n.endswith(OTHER_WEIGHTS)]
    return sorted(keep)


def manifest_key(prefix: str) -> str:
    return prefix + MANIFEST


def _ship_error(e: Exception, what: str) -> GpuboxError:
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})
        return GpuboxError("ship", err.get("Code") or "ClientError", f"{what}: {err.get('Message', '')}",
                           "check the bucket and the gpubox role's S3 rights (gpubox bootstrap status)")
    return GpuboxError("ship", "hub-download", f"{what}: {type(e).__name__}: {e}", "retry; the Hub may be rate limiting")


def staged(s3, bucket: str, prefix: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=manifest_key(prefix))
        return True
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return False
        raise _ship_error(e, f"check s3://{bucket}/{manifest_key(prefix)}") from e


def stage(s3, *, bucket: str, prefix: str, repo: str, sha: str, files: list[str]) -> dict:
    """Download the selected files at the pinned sha on this machine, upload them, then write the manifest.
    A prefix whose manifest exists is complete and is reused as is."""
    if staged(s3, bucket, prefix):
        return {"reused": True, "files": len(files)}
    from huggingface_hub import snapshot_download

    with tempfile.TemporaryDirectory(prefix="gpubox-weights-") as tmp:
        try:
            local = Path(snapshot_download(repo, revision=sha, local_dir=tmp, allow_patterns=list(files)))
        except Exception as e:  # Hub errors of every kind: HTTP, network, disk
            raise _ship_error(e, f"download {repo}@{sha[:12]}") from e
        missing = [f for f in files if not (local / f).is_file()]
        if missing:
            raise GpuboxError("ship", "hub-download", f"{repo}@{sha[:12]} has no {missing}", "plan again")
        total = 0
        try:
            for f in files:
                total += (local / f).stat().st_size
                s3.upload_file(str(local / f), bucket, prefix + f)
            manifest = json.dumps({"repo": repo, "sha": sha, "files": sorted(files)}, sort_keys=True).encode()
            s3.put_object(Bucket=bucket, Key=manifest_key(prefix), Body=manifest, IfNoneMatch="*",
                          ContentType="application/json")
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in ("PreconditionFailed", "412"):   # another stager won
                raise _ship_error(e, f"upload to s3://{bucket}/{prefix}") from e
        except BotoCoreError as e:
            raise GpuboxError("ship", "s3-unreachable", f"upload to s3://{bucket}/{prefix}: {e}", "retry") from e
    return {"reused": False, "files": len(files), "bytes": total}
```

- [ ] **Step 4: In `src/gpubox/ship/bundle.py`, import botocore's errors.** Replace:

```python
from gpubox.errors import GpuboxError
```

with:

```python
from botocore.exceptions import BotoCoreError, ClientError

from gpubox.errors import GpuboxError
```

- [ ] **Step 5: Append `upload` to `bundle.py`**

```python
def upload(s3, bucket: str, bundle: Bundle, key: str | None = None) -> dict:
    """Content-addressed, so an existing key already holds these bytes: IfNoneMatch makes the upload write-once."""
    try:
        s3.put_object(Bucket=bucket, Key=key or bundle.key, Body=bundle.data, IfNoneMatch="*",
                      ContentType="application/gzip")
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("PreconditionFailed", "412"):
            return {"reused": True, "bytes": len(bundle.data)}
        err = e.response.get("Error", {})
        raise GpuboxError("ship", err.get("Code") or "ClientError", f"upload s3://{bucket}/{key or bundle.key}: "
                          f"{err.get('Message', '')}", "check the gpubox role's S3 rights (gpubox bootstrap status)") from e
    except BotoCoreError as e:
        raise GpuboxError("ship", "s3-unreachable", f"upload s3://{bucket}/{key or bundle.key}: {e}", "retry") from e
    return {"reused": False, "bytes": len(bundle.data)}
```

- [ ] **Step 6: Run it to see it pass**

Run: `uv run --group dev pytest tests/aws/test_t2_ship.py tests/unit/test_bundle.py tests/unit/test_sagemaker_preflight.py -m "not network" -v`
Expected: 15 passed, 1 skipped (the T2 test, without `GPUBOX_T2`), 1 deselected (the T1 Hub check).

- [ ] **Step 7: Run the T2 test**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_ship.py -v`
Expected: 1 passed. As the operator role, `hf-internal-testing/tiny-random-bert` at `f171d7b` stages its 6 selected files and then the manifest under `spike/t2s-<hex>/weights/...`. A second stage reports `reused`. The GLiNER2 bundle uploads once and then reports `reused`. The reaper leaves nothing. Cost: under $0.01 (S3 only, under `spike/`, which the bucket also expires after 2 days).

- [ ] **Step 8: Commit**

```bash
git add src/gpubox/ship/weights.py src/gpubox/ship/bundle.py tests/aws/test_t2_ship.py
git commit -m "M1a-B: stage weights from the CLI host (manifest last, IfNoneMatch) and upload bundles write-once"
```

---

### Task 8: Apply: the deploy flow, ledger first

`SageMakerTarget.apply` re-renders the approved plan and refuses a changed hash. It then assumes the operator role and pins the identity. Then it runs the request set phase by phase: `stage-weights`, `bundle`, `create-model`, `create-endpoint-config`, `create-endpoint`, `create-ic`, `container-start`, `model-load`, `ic-in-service`, `smoke`, `scaling-armed`, `ready`. Every create writes an fsynced ledger `intent` first.

**Files:**
- Create: `src/gpubox/targets/sagemaker/phases.py`, `src/gpubox/targets/sagemaker/logs.py`, `src/gpubox/targets/sagemaker/apply.py`, `tests/unit/test_sagemaker_apply.py`, `tests/aws/test_t2_deploy.py`, `tests/aws/test_t2_scaling_iam.py`
- Modify: `src/gpubox/errors.py` (`GpuboxError.emitted`), `src/gpubox/state.py` (`plan_path`, `receipt_path`, `last_plan`, `update_deployment`), `src/gpubox/consent.py` (`Approval.mfa_code`, `Approval.mfa_prompt`, `begin_apply(..., mfa_code=None)`), `src/gpubox/events.py` (the SageMaker phases' `detail` schema). Also `src/gpubox/targets/__init__.py` (`make_plan`), `src/gpubox/targets/sagemaker/target.py` (replace the whole file), `tests/aws/t2.py` (plan, event and scaling helpers). Also `src/gpubox/bootstrap/gpubox.yaml` (Step 23: tag-scoped scaling writes, 0.6-draft, plus Step 20's IC fallback only if it's needed), `tests/aws/test_t2_aws.py` (the stack version)

**Interfaces:**
- Consumes:
  - Part A `ledger.Ledger.append` / `replay` with kinds `header`, `plan`, `intent`, `created`, `deleted`, `blob`, `setting`. Also `events.Emitter.emit`, `events.FLOWS`, `events.DETAIL_SCHEMAS`, `events.read_events`, `events.STATES`. Also `state.atomic_write_json`, `state.update_index`, `state.events_path`, `state.ledger_path`. Also `consent.Approval`, `consent.begin_apply`. Also `plan.build_plan` and `detect.detect`
  - Tasks 2 to 7: `bundle.build/upload`, `weights.stage`, `render.*`, `aws.connect/pin`, `resources.describe`, `invoke.sagemaker.smoke`
- Produces:
  - `state.plan_path(dep)`, `state.receipt_path(dep)`, `state.last_plan(dep) -> dict | None`, `state.update_deployment(dep, **fields)`
  - `consent.Approval(..., mfa_code=None, mfa_prompt=None)` (in memory only, not in `repr`, and `mfa_prompt` asks the TTY for a fresh code when the session renews), `consent.begin_apply(dep, h, *, via, now=None, mfa_code=None)`
  - `GpuboxError.emitted` (False until a phase or `consent` event carries the error. `_run_apply` and the CLI's `_gated` write a terminal `failed` event only for errors that aren't marked)
  - `events.PHASE_DETAIL`: the `detail` of every SageMaker phase holds only `seconds`, `reused`, `files`, `bytes`, `attempt`, `copies`, `http_status`, `recreated`, `stuck_ic`, `deleted`, `kept`, `leftovers`, `billable`, `usd`, `instance_type`, `traceback_id`
  - `targets.make_plan(command, cfg, user, *, region, profile=None, context=None, namespace=None) -> dict` (the CLI, the UI's re-render and the tests all plan through it. Non-deploy commands take the revision from `plan.json`)
  - `phases.Phases(emit)` with `.run(phase)`, `.progress(phase, message)` and `.on_failure`. `.run(phase)` is a context manager that yields the success detail, and it emits a failure once and marks it `emitted`. `.progress(phase, message)` prints human-only lines on long waits. Set `.on_failure` once billable resources exist: it adds what still bills to the failure before the event goes out. Also `phases.still_billing(err, price)`, `phases.Ticker`, `phases.emit_state(emit, dep, state)` (only on change), `phases.CLASS_OF`, `phases.FIX`
  - `logs.stream_started(aws, group)` and `logs.tail(aws, dep, lines=50)`. `logs.tail` gives the NEWEST lines, redacted. It calls GetLogEvents with `startFromHead=False` on each group's most recently written streams, because FilterLogEvents' `limit` returns the oldest. Also `logs.newest(events, lines)` (pure: the last `lines` by timestamp across streams, printed oldest first)
  - `apply.create(aws, ledger, req, *, fresh=False)`, `apply.adopts(e, *, fresh) -> bool` and `apply.create_fresh(aws, ledger, req)`. A GPU placement retry and a redeploy reuse the IC name `gpubox-<id>` only once the old IC is confirmed gone: `delete` waited for "not found". An "already exists" answer is retried, never recorded as created. Also `apply.delete(aws, ledger, req, *, deadline_s=900) -> bool`, `apply.wait_endpoint` (60 min, M0 (e)), `apply.wait_ic` (GPU placement retries: 4 tries, backoff 60 s x attempt), `apply.ic_failure(phase, reason, logs_tail)`, `apply.arm_scaling`, `apply.record_plan`, `apply.smoke_request(template)` and `apply.deploy(plan, emit, *, aws, app_dir) -> result`. After create-endpoint a failure says the endpoint still bills. A smoke failure still arms scale to zero
  - bootstrap `0.6-draft`: the statements `ScalingCreateTagged` (RegisterScalableTarget and TagResource with `aws:RequestTag/gpubox:app`) and `ScalingChangeOwnTagged` (every other scaling write with `aws:ResourceTag/gpubox:app`) replace `Scaling`. Then `tests/aws/test_t2_scaling_iam.py` (`RESIDUAL`, `BROADENED`, IAM's policy simulator on the operator role). An untagged foreign scalable target can't be changed or given any tag but `gpubox:app`. A request that sends `gpubox:app` is allowed on any target, the recorded residual
  - `SageMakerTarget.apply(plan, approval, emit)` for `deploy` (refusals before any write, including a botocore error in the re-render and an MFA session too short for a UI apply, are a `consent` `failed` event). Also `target.APPLY_BUDGET_S`
  - `harness.plan(command, app_dir)`, `harness.emitter(dep)`, `harness.blob_prefixes(doc)`, `harness.wait_event(dep, phase, status, timeout_s, since=None)` (any `failed` event ends the wait at once), `harness.assert_scaling_armed(admin, dep)`

- [ ] **Step 1: Write the failing test `tests/unit/test_sagemaker_apply.py`**

```python
import io
import json
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from rich.console import Console

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, SchemaError, read_events, validate_event
from gpubox.targets.sagemaker.apply import adopts, ic_failure
from gpubox.targets.sagemaker.logs import newest
from gpubox.targets.sagemaker.phases import FIX, Phases, emit_state, still_billing

DEP = "gliner2-base-v1-3fa9c2"
PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"


def test_ic_failures_are_classified():
    placement = json.loads((M0 / "e-attempt2.json").read_text())["error"].split("IC failed: ", 1)[1]   # a real M0 refusal
    assert (ic_failure("container-start", placement, "").cls, ic_failure("container-start", placement, "").code) == (
        "capacity", "placement")
    assert ic_failure("model-load", "The primary container failed the ping health check", "").cls == "health"
    assert ic_failure("container-start", "CannotStartContainerError: exec format error", "").cls == "container"
    e = ic_failure("model-load", "Worker died: out of memory", "tail line")
    assert (e.cls, e.code, e.exit_code, e.logs_tail) == ("model-load", "model-load", 14, "tail line")


def test_phases_emit_started_then_succeeded_or_one_failure(gpubox_home):
    ph = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    with ph.run("create-model") as out:
        out["reused"] = True
    with pytest.raises(GpuboxError) as raised:
        with ph.run("smoke"):
            raise GpuboxError("invoke", "ModelError", "the app returned an error", "gpubox logs")
    evs = read_events(state.events_path(DEP))
    assert [(e["phase"], e["status"]) for e in evs] == [("create-model", "started"), ("create-model", "succeeded"),
                                                        ("smoke", "started"), ("smoke", "failed")]
    assert evs[1]["detail"] == {"reused": True} and evs[3]["error"]["code"] == "ModelError"
    assert raised.value.emitted                       # so no terminal `failed` event repeats it


def test_a_failure_after_create_endpoint_says_the_endpoint_still_bills(gpubox_home):
    e = still_billing(GpuboxError("invoke", "ModelError", "the app returned an error", FIX["invoke"]), PRICE)
    assert e.fix.startswith(FIX["invoke"]) and "still billing at $0.204/h" in e.fix and "gpubox down" in e.fix
    assert still_billing(e, PRICE).fix == e.fix                                       # said once
    ph = Phases(Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    ph.on_failure = lambda err: still_billing(err, PRICE)
    with pytest.raises(GpuboxError):
        with ph.run("model-load"):
            raise GpuboxError("model-load", "timeout", "the inference component wasn't InService", FIX["model-load"])
    assert "still billing at $0.204/h" in read_events(state.events_path(DEP))[-1]["error"]["fix"]   # in the event too


def test_state_is_emitted_only_when_it_changes(gpubox_home):
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    for s in ("serving", "serving", "scaled-to-zero", "scaled-to-zero", "serving"):
        emit_state(em, DEP, s)
    assert [e["detail"]["state"] for e in read_events(state.events_path(DEP))] == ["serving", "scaled-to-zero", "serving"]


def test_phase_details_never_carry_names():
    ok = {"v": 1, "ts": "2026-10-11T09:30:12.345Z", "deployment": DEP, "phase": "create-endpoint", "status": "succeeded",
          "detail": {"seconds": 137.0}}
    validate_event(ok)
    with pytest.raises(SchemaError):
        validate_event({**ok, "detail": {"endpoint": f"gpubox-{DEP}"}})


def test_progress_lines_are_for_humans_only():
    buf = io.StringIO()
    Phases(Emitter(DEP, path=None, json_out=False, console=Console(file=buf, width=200))).progress(
        "create-endpoint", "Creating for 4 min")
    assert buf.getvalue() == "  create-endpoint: Creating for 4 min\n"
    quiet = io.StringIO()
    Phases(Emitter(DEP, path=None, json_out=True, out=quiet)).progress("create-endpoint", "Creating for 4 min")
    assert quiet.getvalue() == ""


def test_logs_tail_keeps_the_newest_lines_across_streams():
    """The ordering behind logs.tail: two streams' GetLogEvents pages (each chronological, as CloudWatch returns them
    from the end with startFromHead=False). The tail is the newest lines overall, printed oldest first."""
    ic = [{"timestamp": t, "ingestionTime": t + 1, "message": f"ic {t}\n"} for t in (1, 4, 6)]
    endpoint = [{"timestamp": t, "ingestionTime": t + 1, "message": f"ep {t}"} for t in (2, 3, 5, 7)]
    assert newest(ic + endpoint, 3) == ["ep 5", "ic 6", "ep 7"]
    assert newest(endpoint + ic, 50) == ["ic 1", "ep 2", "ep 3", "ic 4", "ep 5", "ic 6", "ep 7"]
    assert newest([], 50) == []


def test_a_recreated_ic_never_adopts_its_old_namesake():
    """The errors are built directly (botocore's own class, no boto3 call and no stub), the way botocore raises them."""
    taken = ClientError({"Error": {"Code": "ValidationException",
                                   "Message": "Cannot create already existing inference component."}},
                        "CreateInferenceComponent")
    other = ClientError({"Error": {"Code": "ValidationException", "Message": "not enough memory available"}},
                        "CreateInferenceComponent")
    assert adopts(taken, fresh=False)          # a resumed apply: the ledger's intent made it, so it's kept
    assert not adopts(taken, fresh=True)       # right after gpubox deleted it: the old IC may still hold the name
    assert not adopts(other, fresh=False)
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_apply.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.apply'`.

- [ ] **Step 3: In `src/gpubox/state.py`, add the plan and receipt paths.** Replace:

```python
def lock_path(dep: str) -> Path:
    return dep_dir(dep) / "lock"
```

with:

```python
def lock_path(dep: str) -> Path:
    return dep_dir(dep) / "lock"


def plan_path(dep: str) -> Path:
    """The last approved plan (interfaces 5.4)."""
    return dep_dir(dep) / "plan.json"


def receipt_path(dep: str) -> Path:
    return dep_dir(dep) / "receipt.json"


def last_plan(dep: str) -> dict | None:
    p = root() / "deployments" / dep / "plan.json"
    return json.loads(p.read_text()) if p.exists() else None
```

- [ ] **Step 4: Add `update_deployment` above `get_deployment`.** Replace:

```python
def get_deployment(dep: str) -> dict | None:
```

with:

```python
def update_deployment(dep: str, **fields) -> None:
    """Merge fields into one index entry under the index lock."""
    def merge(idx: dict) -> None:
        idx["deployments"].setdefault(dep, {}).update(fields)
    update_index(merge)


def get_deployment(dep: str) -> dict | None:
```

- [ ] **Step 5: In `src/gpubox/errors.py`, mark errors once an event carries them (spec 8.2: one structured event per failure).** Replace:

```python
        self.cls, self.code, self.cause, self.fix, self.logs_tail = cls, code, cause, fix, logs_tail
```

with:

```python
        self.cls, self.code, self.cause, self.fix, self.logs_tail = cls, code, cause, fix, logs_tail
        self.emitted = False      # True once a phase or consent event carries it: no terminal event repeats it
```

- [ ] **Step 6: In `src/gpubox/consent.py`, import `field`.** Replace:

```python
from dataclasses import dataclass
```

with:

```python
from dataclasses import dataclass, field
```

- [ ] **Step 7: Give `Approval` the MFA code, and on a TTY the prompt for a fresh one.** Replace:

```python
    via: str          # tty | ui | fixture
    at: str
```

with:

```python
    via: str          # tty | ui | fixture
    at: str
    mfa_code: str | None = field(default=None, repr=False, compare=False)   # in memory only, for the role's MFA
    mfa_prompt: Callable[[], str] | None = field(default=None, repr=False, compare=False)   # the TTY, on renewal
```

And add the import: replace

```python
from typing import TextIO
```

with:

```python
from typing import Callable, TextIO
```

- [ ] **Step 8: Let `begin_apply` carry it.** Replace:

```python
def begin_apply(dep: str, h: str, *, via: str, now: datetime | None = None) -> tuple[Approval, dict]:
```

with:

```python
def begin_apply(dep: str, h: str, *, via: str, now: datetime | None = None,
                mfa_code: str | None = None) -> tuple[Approval, dict]:
```

- [ ] **Step 9: And return it.** Replace:

```python
    return Approval(dep, h, via, now_ts(_now(now))), rec
```

with:

```python
    return Approval(dep, h, via, now_ts(_now(now)), mfa_code=mfa_code), rec
```

- [ ] **Step 10: In `src/gpubox/events.py`, add the phase detail schema after `DETAIL_SCHEMAS`.** Replace:

```python
    "result": {"type": "object"},
}
EVENT_SCHEMA = {
```

with:

```python
    "result": {"type": "object"},
}
_INT, _NUM, _BOOL = {"type": "integer", "minimum": 0}, {"type": "number", "minimum": 0}, {"type": "boolean"}
PHASE_DETAIL = {   # the SageMaker phases' detail (M1a part B): counts and timings only, never names or bodies
    "type": "object", "additionalProperties": False,
    "properties": {"seconds": _NUM, "reused": _BOOL, "files": _INT, "bytes": _INT, "attempt": _INT, "copies": _INT,
                   "http_status": _INT, "recreated": _BOOL, "stuck_ic": _BOOL, "deleted": _INT, "kept": _INT,
                   "leftovers": _INT, "billable": _INT, "usd": _NUM, "instance_type": {"type": "string"},
                   "traceback_id": {"type": "string"}},
}
DETAIL_SCHEMAS.update({p: PHASE_DETAIL for p in FLOWS["sagemaker-deploy"][2:] + FLOWS["down"][2:] + ["stop", "start"]})
EVENT_SCHEMA = {
```

- [ ] **Step 11: Create `src/gpubox/targets/sagemaker/phases.py`**

```python
"""Phase events for the SageMaker flows (interfaces doc section 4): `started`, then `succeeded` with counts and
timings, or `failed` with one structured error whose class follows the interfaces doc's phase-to-class table."""
from __future__ import annotations

import contextlib
import time
from typing import Iterator

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.events import read_events

CLASS_OF = {"stage-weights": "ship", "bundle": "ship", "create-model": "preflight", "create-endpoint-config": "preflight",
            "create-endpoint": "capacity", "create-ic": "capacity", "container-start": "container",
            "model-load": "model-load", "ic-in-service": "health", "smoke": "invoke", "scaling-armed": "preflight",
            "ready": "health", "stop": "capacity", "start": "capacity", "down-stop-billing": "teardown",
            "down-delete": "teardown", "down-sweep": "teardown", "receipt": "teardown"}
FIX = {"preflight": "check the gpubox role's rights (gpubox bootstrap status), then deploy again; it resumes from the ledger",
       "ship": "retry gpubox deploy; it resumes from the ledger",
       "capacity": "retry later, or plan again with another allowlisted instance type",
       "container": "check the image and AMI first (these failures can leave no logs), then gpubox logs",
       "health": "gpubox logs shows the container's health checks",
       "model-load": "gpubox logs shows why the model didn't load",
       "invoke": "gpubox logs shows the app's error",
       "teardown": "run gpubox down again; it resumes from the ledger"}
CAPACITY_CODES = ("ResourceLimitExceeded", "InsufficientCapacity", "InsufficientInstanceCapacity")


def from_client_error(phase: str, e: ClientError) -> GpuboxError:
    err = e.response.get("Error", {})
    code = err.get("Code") or "ClientError"
    cls = CLASS_OF.get(phase, "preflight")
    if code.startswith("AccessDenied") or code in ("UnauthorizedOperation", "ExpiredToken"):
        cls = "preflight"
    elif code in CAPACITY_CODES:
        cls = "capacity"
    return GpuboxError(cls, code, f"{phase}: {err.get('Message', '')}"[:800], FIX[cls])


class Ticker:
    """True once every `every_s` seconds: throttles progress lines on long waits."""

    def __init__(self, every_s: float = 120):
        self.every_s, self.last = every_s, time.monotonic()

    def __call__(self) -> bool:
        if time.monotonic() - self.last >= self.every_s:
            self.last = time.monotonic()
            return True
        return False


BILLING_NOTE = "The endpoint is still billing"


def still_billing(err: GpuboxError, price) -> GpuboxError:
    """A deploy that fails once its endpoint exists leaves billable resources up: the fix says so, with the rate,
    and names `gpubox down` (the skill relays `fix` verbatim)."""
    if BILLING_NOTE not in err.fix:
        rate = f"${price['usd']}/h" if isinstance(price, dict) else "its hourly rate"
        err.fix = f"{err.fix}. {BILLING_NOTE} at {rate}: run `gpubox down`, or fix the app and deploy again"
    return err


class Phases:
    def __init__(self, emit):
        self.emit = emit
        self.on_failure = None     # set once billable resources exist: adds what still bills before the event goes out

    def progress(self, phase: str, message: str) -> None:
        """A line for the human on long waits (M0 (e): a g6 endpoint took 27 min). Not an event, never in --json."""
        if self.emit.echo and not self.emit.json_out:
            self.emit.console.print(f"  {phase}: {message}", markup=False)

    def _failed(self, phase: str, err: GpuboxError) -> GpuboxError:
        if self.on_failure is not None:
            err = self.on_failure(err)
        self.emit.emit(phase, "failed", {}, error=err)
        err.emitted = True                 # _run_apply and the CLI's _gated won't write it again
        return err

    @contextlib.contextmanager
    def run(self, phase: str) -> Iterator[dict]:
        """Yields the `succeeded` detail to fill in. Any failure is emitted once, then raised as a GpuboxError."""
        self.emit.emit(phase, "started", {})
        out: dict = {}
        try:
            yield out
        except GpuboxError as e:
            if not e.emitted:
                self._failed(phase, e)
            raise
        except ClientError as e:
            raise self._failed(phase, from_client_error(phase, e)) from e
        except BotoCoreError as e:
            raise self._failed(phase, GpuboxError(CLASS_OF.get(phase, "preflight"), "aws-unreachable",
                                                  f"{phase}: {type(e).__name__}: {e}",
                                                  "check your network, then run the command again")) from e
        self.emit.emit(phase, "succeeded", out)


def last_state(dep: str) -> str | None:
    states = [e["detail"]["state"] for e in read_events(state.events_path(dep)) if e["phase"] == "state"]
    return states[-1] if states else None


def emit_state(emit, dep: str, new: str) -> None:
    """The `state` phase is emitted only when the state changes (interfaces doc section 4)."""
    if last_state(dep) != new:
        emit.emit("state", "succeeded", {"state": new})
```

- [ ] **Step 12: Create `src/gpubox/targets/sagemaker/logs.py` (Tasks 10 and 11 add the log reader)**

```python
"""CloudWatch logs for one deployment: the endpoint's and the inference component's log groups (part 2 S6)."""
from __future__ import annotations

from botocore.exceptions import ClientError

from gpubox.errors import redact
from gpubox.targets.sagemaker.render import names


def stream_started(aws, group: str) -> bool:
    try:
        return bool(aws.client("logs").describe_log_streams(logGroupName=group, limit=1)["logStreams"])
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            return False
        raise


STREAMS_PER_GROUP = 3        # the IC group has a stream per copy and instance; the newest few hold the failure


def newest(events: list[dict], lines: int) -> list[str]:
    """The newest `lines` messages across streams and groups, printed oldest first (pure, T0-tested)."""
    ordered = sorted(events, key=lambda e: (e["timestamp"], e.get("ingestionTime", 0)))
    return [e["message"].rstrip() for e in ordered[-lines:]] if lines > 0 else []


def tail(aws, dep: str, lines: int = 50) -> str:
    """The NEWEST lines for an error's logs_tail, redacted. FilterLogEvents reads forward from the oldest event, so its
    `limit` returns a group's first lines, not its last; GetLogEvents with startFromHead=False returns each stream's
    last `lines` instead. Missing groups are skipped."""
    logs, found = aws.client("logs"), []
    for group in names(dep)["log_groups"]:
        try:
            streams = logs.describe_log_streams(logGroupName=group, orderBy="LastEventTime", descending=True,
                                                limit=STREAMS_PER_GROUP)["logStreams"]
            for s in streams:
                found += logs.get_log_events(logGroupName=group, logStreamName=s["logStreamName"], limit=lines,
                                             startFromHead=False)["events"]
        except ClientError:
            continue
    return redact("\n".join(newest(found, lines)))
```

- [ ] **Step 13: Create `src/gpubox/targets/sagemaker/apply.py`**

```python
"""The SageMaker deploy flow (spec section 4, interfaces 4 `SageMaker deploy`). It runs after consent only.

Every create is written to the ledger as an `intent` first (fsynced), then `created` with its ARN, so `down` can
always find what exists, and a re-run resumes. Waits poll as the operator role with read-only calls.
"""
from __future__ import annotations

import contextlib
import time

from botocore import xform_name
from botocore.exceptions import ClientError

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.invoke.sagemaker import Endpoint, smoke
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles
from gpubox.ship import weights
from gpubox.targets.sagemaker import allowlist, render
from gpubox.targets.sagemaker.logs import stream_started, tail
from gpubox.targets.sagemaker.phases import FIX, Phases, Ticker, emit_state, still_billing
from gpubox.targets.sagemaker.resources import describe, is_gone
from gpubox.templates.playground import playground

POLL_S = 15
ENDPOINT_DEADLINE_S = 3600          # M0 (e): a g6 endpoint took 27 min to reach InService (capacity), so wait an hour
IC_DEADLINE_S = render.STARTUP_S + 300                 # the IC's startup timeouts plus 5 min (interfaces 5.9)
DELETE_DEADLINE_S = 900
PLACEMENT = ("not enough memory", "not enough hardware")
PLACEMENT_TRIES, PLACEMENT_BACKOFF_S = 4, 60
ARN_KEYS = ("ModelArn", "EndpointConfigArn", "EndpointArn", "InferenceComponentArn", "ScalableTargetARN", "PolicyARN")
RETRY_DELETE = ("in-progress", "in progress", "IN_PROGRESS", "while it is in state", "ResourceInUse", "ConcurrentUpdate")


def call(aws, req: dict) -> dict:
    service, op = req["api"].split(":", 1)
    return getattr(aws.client(service), xform_name(op))(**req["request"])


def record_plan(ledger: Ledger, plan: dict) -> None:
    if not ledger.records():
        ledger.append("header", deployment=plan["deployment"], target="sagemaker", account=plan["account"],
                      region=plan["region"], plan_hash=plan["plan_hash"], command=plan["command"])
    else:
        ledger.append("plan", plan_hash=plan["plan_hash"], command=plan["command"])


def already_exists(e: ClientError) -> bool:
    return "already exist" in e.response.get("Error", {}).get("Message", "")


def adopts(e: ClientError, *, fresh: bool) -> bool:
    """Whether a create refused as "already exists" counts as created. On a resumed apply it does: the ledger's
    intent made it. Right after gpubox deleted its namesake (a GPU placement retry, a redeploy's IC) it doesn't:
    the old IC may still hold the name `gpubox-<id>`, which interfaces 5.7 keeps across redeploys."""
    return not fresh and already_exists(e)


def create(aws, ledger: Ledger, req: dict, *, fresh: bool = False) -> dict:
    """Ledger `intent`, the create call, then `created`. A resource that's already there (a resumed apply) is kept,
    unless `fresh`: then "already exists" is raised, never recorded as created."""
    kind, name = req["kind"], req["name"]
    cur = ledger.replay().resources.get((kind, name))
    status = cur.status if cur else None
    if status == "created":
        if describe(aws, kind, name) is not None:
            return {}
        ledger.append("deleted", resource_kind=kind, name=name)        # gone since: Describe said "not found"
        status = "deleted"
    if status != "intent":
        ledger.append("intent", resource_kind=kind, name=name)
    try:
        resp = call(aws, req)
    except ClientError as e:
        if not adopts(e, fresh=fresh):
            raise
        resp = {}
    arn = next((resp[k] for k in ARN_KEYS if k in resp), None)
    ledger.append("created", resource_kind=kind, name=name, **({"arn": arn} if arn else {}))
    return resp


def create_fresh(aws, ledger: Ledger, req: dict, *, deadline_s: int = DELETE_DEADLINE_S) -> dict:
    """Create the IC again under its old name, once `delete` has confirmed the old one gone (Describe said "not
    found", as M0's create_ic_placed waited for). A create still refused as "already exists" means SageMaker hasn't
    released the name yet: it's retried until the deadline, never taken as created."""
    t0 = time.monotonic()
    while True:
        try:
            return create(aws, ledger, req, fresh=True)
        except ClientError as e:
            if not already_exists(e) or time.monotonic() - t0 > deadline_s:
                raise
            time.sleep(POLL_S)


def _deleting(kind: str, d: dict) -> bool:
    return d.get("EndpointStatus") == "Deleting" or d.get("InferenceComponentStatus") == "Deleting"


def delete(aws, ledger: Ledger, req: dict, *, deadline_s: int = DELETE_DEADLINE_S) -> bool:
    """Delete, then wait for Describe to say "not found" (only then is it `deleted` in the ledger). Calls refused
    because the resource is busy are retried. Returns whether the resource existed."""
    kind, name, t0, existed = req["kind"], req["name"], time.monotonic(), False
    while True:
        d = describe(aws, kind, name)
        if d is None:
            break
        existed = True
        if not _deleting(kind, d):
            try:
                call(aws, req)
            except ClientError as e:
                if is_gone(e):
                    break
                text = f"{e.response.get('Error', {}).get('Code', '')} {e.response.get('Error', {}).get('Message', '')}"
                if not any(m in text for m in RETRY_DELETE):
                    raise
        if time.monotonic() - t0 > deadline_s:
            raise GpuboxError("teardown", "delete-timeout", f"{kind} {name} was still there after {deadline_s} s",
                              FIX["teardown"])
        time.sleep(POLL_S)
    cur = ledger.replay().resources.get((kind, name))
    if cur and cur.status != "deleted":
        ledger.append("deleted", resource_kind=kind, name=name)
    return existed


def wait_endpoint(aws, name: str, phases: Phases, deadline_s: int = ENDPOINT_DEADLINE_S) -> float:
    t0, tick = time.monotonic(), Ticker()
    while True:
        d = describe(aws, "endpoint", name)
        status = d["EndpointStatus"] if d else "missing"
        if status == "InService":
            return round(time.monotonic() - t0, 1)
        if tick():
            phases.progress("create-endpoint", f"{status} for {(time.monotonic() - t0) / 60:.0f} min")
        if status in ("Failed", "missing"):
            reason = (d or {}).get("FailureReason", "the endpoint disappeared")
            cls = "capacity" if "capacity" in reason.lower() else "container"
            raise GpuboxError(cls, "endpoint-failed", f"the endpoint failed: {reason}", FIX[cls])
        if time.monotonic() - t0 > deadline_s:
            raise GpuboxError("capacity", "timeout", f"the endpoint wasn't InService after {deadline_s} s", FIX["capacity"])
        time.sleep(POLL_S)


def ic_failure(phase: str, reason: str, logs_tail: str) -> GpuboxError:
    r = reason.lower()
    if any(p in r for p in PLACEMENT):
        cls, code = "capacity", "placement"
    elif "health" in r or "ping" in r:
        cls, code = "health", "health-check"
    elif phase == "container-start" or "container" in r or "image" in r:
        cls, code = "container", "container-start"
    else:
        cls, code = "model-load", "model-load"
    return GpuboxError(cls, code, f"the inference component failed: {reason or 'no reason given'}", FIX[cls],
                       logs_tail=logs_tail)


def wait_ic(aws, ledger: Ledger, ic_req: dict, phases: Phases, *, dep: str, gpu: bool) -> None:
    """container-start (with GPU placement retries), model-load, ic-in-service. botocore has no IC waiter."""
    name, group = ic_req["name"], render.names(dep)["log_groups"][1]
    t0, attempt, tick = time.monotonic(), 1, Ticker()

    def status() -> dict:
        d = describe(aws, "inference-component", name)
        if d is None:
            raise GpuboxError("container", "ic-missing", "the inference component disappeared", FIX["container"])
        return d

    def overdue(phase: str) -> None:
        if time.monotonic() - t0 > IC_DEADLINE_S:
            cls = "container" if phase == "container-start" else "model-load"
            raise GpuboxError(cls, "timeout", f"the inference component wasn't InService after {IC_DEADLINE_S} s",
                              FIX[cls], logs_tail=tail(aws, dep))

    with phases.run("container-start") as out:
        while True:
            d = status()
            if d["InferenceComponentStatus"] == "Failed":
                reason = d.get("FailureReason", "")
                if gpu and any(p in reason.lower() for p in PLACEMENT) and attempt < PLACEMENT_TRIES:
                    # M0 GPU sizing rule. delete() returns only once Describe says "not found"; create_fresh never
                    # adopts the old IC's name, so the retry can't watch the Failed IC it just deleted.
                    delete(aws, ledger, render.delete_request("inference-component", name))
                    time.sleep(PLACEMENT_BACKOFF_S * attempt)
                    create_fresh(aws, ledger, ic_req)
                    attempt += 1
                    continue
                raise ic_failure("container-start", reason, tail(aws, dep))
            if d["InferenceComponentStatus"] == "InService" or stream_started(aws, group):
                break
            overdue("container-start")
            if tick():
                phases.progress("container-start", f"waiting for the container, {(time.monotonic() - t0) / 60:.0f} min")
            time.sleep(POLL_S)
        out.update(seconds=round(time.monotonic() - t0, 1), attempt=attempt)
    with phases.run("model-load") as out:
        while (d := status())["InferenceComponentStatus"] != "InService":
            if d["InferenceComponentStatus"] == "Failed":
                raise ic_failure("model-load", d.get("FailureReason", ""), tail(aws, dep))
            overdue("model-load")
            if tick():
                phases.progress("model-load", f"loading, {(time.monotonic() - t0) / 60:.0f} min")
            time.sleep(POLL_S)
        out["seconds"] = round(time.monotonic() - t0, 1)
    with phases.run("ic-in-service") as out:
        out.update(seconds=round(time.monotonic() - t0, 1), copies=d["RuntimeConfig"].get("CurrentCopyCount", 0))


def arm_scaling(aws, ledger: Ledger, reqs: list[dict], dep: str) -> None:
    """The scalable target (min 0 copies), target tracking, and the wake alarm on NoCapacityInvocationFailures."""
    wake = render.names(dep)["wake_policy"]
    for r in reqs:
        if r["api"] == "cloudwatch:PutMetricAlarm":
            arn = describe(aws, "scaling-policy", wake)["PolicyARN"]
            r = {**r, "request": {**r["request"], "AlarmActions": [
                arn if a == render.WAKE_POLICY_ARN else a for a in r["request"]["AlarmActions"]]}}
        create(aws, ledger, r)
    ledger.append("setting", key="idle", value="on")


def smoke_request(template: str) -> tuple[dict, str]:
    pg = playground(template)
    return pg["examples"][0], pg["route"]


def deploy(plan: dict, emit, *, aws, app_dir) -> dict:
    dep, reqs, n = plan["deployment"], plan["requests"], render.names(plan["deployment"])
    ledger = Ledger(state.ledger_path(dep))
    record_plan(ledger, plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    state.update_deployment(dep, account=plan["account"], region=plan["region"], state="deploying")
    phases, s3, t0 = Phases(emit), aws.client("s3"), time.monotonic()
    of = lambda kind: [r for r in reqs if r["kind"] == kind and r["action"] != "delete"]      # noqa: E731
    with phases.run("stage-weights") as out:
        for r in of("weights"):
            q = r["request"]
            ledger.append("blob", bucket=q["Bucket"], prefix=q["Prefix"], content_hash=q["Revision"], role="weights")
            out.update(weights.stage(s3, bucket=q["Bucket"], prefix=q["Prefix"], repo=q["Repo"], sha=q["Revision"],
                                     files=q["Files"]) if r["action"] == "create" else {"reused": True})
    for r in of("bundle"):
        with phases.run("bundle") as out:
            q, b = r["request"], bundles.build(app_dir / "app")
            if b.sha256 != q["Sha256"]:
                raise GpuboxError("preflight", "plan-changed", "app/ changed after the plan was approved",
                                  "plan again and approve the new plan")
            ledger.append("blob", bucket=q["Bucket"], prefix=q["Key"], content_hash=b.sha256, role="bundle")
            out.update(bundles.upload(s3, q["Bucket"], b) if r["action"] == "create" else {"reused": True})
    for phase, kind in (("create-model", "model"), ("create-endpoint-config", "endpoint-config")):
        with phases.run(phase) as out:
            todo = [r for r in of(kind) if r["action"] == "create"]
            for r in todo:
                create(aws, ledger, r)
            out["reused"] = not todo
    with phases.run("create-endpoint") as out:
        for r in of("endpoint"):
            if r["action"] == "create":
                create(aws, ledger, r)
        # From here on the endpoint exists: every failure says it still bills, with the rate, and names gpubox down.
        phases.on_failure = lambda err: still_billing(err, plan["price_per_hour"])
        out["seconds"] = wait_endpoint(aws, n["endpoint"], phases)
    ic_req = of("inference-component")[0]
    with phases.run("create-ic") as out:
        deletes = [r for r in reqs if r["action"] == "delete"]
        for r in deletes:                     # M1a redeploy: scaling first, then the IC (each waits for "not found")
            delete(aws, ledger, r)
        if ic_req["action"] == "create":      # a recreated IC reuses gpubox-<id> only once the old one is gone
            (create_fresh if deletes else create)(aws, ledger, ic_req)
        out.update(recreated=bool(deletes), reused=ic_req["action"] == "none")
    if ic_req["action"] == "create":
        wait_ic(aws, ledger, ic_req, phases, dep=dep, gpu=allowlist.load()[plan["instance_type"]].gpu is not None)
    else:
        for phase in ("container-start", "model-load", "ic-in-service"):
            with phases.run(phase) as out:
                out["reused"] = True
    body, route = smoke_request(plan["template"])
    scaling = [r for r in reqs if r["kind"] in render.SCALING_KINDS and r["action"] == "create"]
    try:
        with phases.run("smoke") as out:
            try:
                out.update(smoke(aws, Endpoint(n["endpoint"], n["ic"]), body, route=route))
            except GpuboxError as e:
                if e.code == "load-failed" and not e.logs_tail:
                    e.logs_tail = tail(aws, dep)
                raise
    except GpuboxError as failed:
        # The IC is InService and its copy bills: arm scale to zero anyway (it's in the approved request set), so an
        # idle copy is released after the measured tail (883 s to 0 copies, 1644 s to 0 instances, M0 (b)).
        with contextlib.suppress(GpuboxError):
            with phases.run("scaling-armed") as out:
                arm_scaling(aws, ledger, scaling, dep)
                out["reused"] = not scaling
        raise failed
    with phases.run("scaling-armed") as out:
        arm_scaling(aws, ledger, scaling, dep)
        out["reused"] = not scaling
    state.update_deployment(dep, state="serving")
    emit_state(emit, dep, "serving")
    with phases.run("ready") as out:
        out["seconds"] = round(time.monotonic() - t0, 1)
    return {"command": "deploy", "deployment": dep, "endpoint": n["endpoint"], "inference_component": n["ic"],
            "instance_type": plan["instance_type"], "price_per_hour": plan["price_per_hour"],
            "seconds": round(time.monotonic() - t0, 1)}
```

- [ ] **Step 14: Append `make_plan` to `src/gpubox/targets/__init__.py`**

```python
def make_plan(command: str, cfg, user, *, region: str | None, profile: str | None = None, context: str | None = None,
              namespace: str | None = None) -> dict:
    """The full plan document (with its request set) for one command. Read-only. The CLI, the UI's re-render before
    an apply, and the library tests all plan through here."""
    from gpubox import state
    from gpubox.detect import detect
    from gpubox.plan import build_plan
    from gpubox.targets.base import PlanContext

    found = None
    if command == "deploy" and cfg.model:
        found = detect(cfg.model, cfg.revision, template=cfg.template)
        if found.meta.gated:
            raise GpuboxError("preflight", "gated-repo", f"{cfg.model} is a gated repo", "gated repos need the stager (M2)")
        sha = found.meta.sha
    else:
        sha = (state.last_plan(cfg.deployment) or {}).get("revision", "")
    tp = get(cfg.target).plan(PlanContext(command=command, app=cfg, user=user, region=region, detection=found,
                                          profile=profile, context=context, namespace=namespace))
    return build_plan(command=command, app=cfg, revision_sha=sha, tp=tp)
```

- [ ] **Step 15: Replace the whole file `src/gpubox/targets/sagemaker/target.py`**

```python
"""The SageMaker target (spec section 4): one real-time endpoint per deployment, with one inference component.

`plan` is read-only. `apply` (deploy, stop, start) and `teardown` (down) run only after consent; each re-renders the
plan and refuses a changed hash before it makes any call that writes.
"""
from __future__ import annotations

from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, load_app, load_user
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ship import bundle as bundles
from gpubox.ship import weights
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.sagemaker import allowlist, images, preflight, render
from gpubox.targets.sagemaker.aws import _aws_error, connect, mfa_budget, pin, reads

IDLE_TAIL_CPU = {"to_zero_copies_s": 883, "to_zero_instances_s": 1644}      # M0 (b), measured on ml.c6i.xlarge
# The longest each apply's waits ran in M0, with headroom, for gpubox ui's MFA check (aws.mfa_budget): a CPU deploy
# took about 10 min (endpoint 137 s, IC 214 s, plus staging 834 MB), a g6 endpoint alone 27 min (M0 (e)), a CPU wake
# from 0 instances 364 s (M0 (b)), stop 159 s and a stuck-IC teardown 119 s (M0 (f), (h)).
APPLY_BUDGET_S = {"deploy": {"cpu": 1800, "gpu": 3600}, "start": {"cpu": 1200, "gpu": 3600},
                  "stop": {"cpu": 900, "gpu": 900}, "down": {"cpu": 1800, "gpu": 1800}}


def app_dir(deployment: str) -> Path:
    entry = state.get_deployment(deployment) or {}
    if not entry.get("app_dir"):
        raise GpuboxError("preflight", "bad-config", f"{deployment} has no app directory in the index", "re-run gpubox init")
    return Path(entry["app_dir"])


def _instance_mismatch(instance_type: str, accelerator: str) -> GpuboxError:
    return GpuboxError("preflight", "instance-mismatch",
                       f"{instance_type} doesn't match this template's {accelerator} image",
                       f"use one of: {', '.join(allowlist.of_accelerator(accelerator))}")


def plan_deploy(ctx: PlanContext) -> TargetPlan:
    cfg = ctx.app
    engine = images.for_template(cfg.template)                  # a template without an image stops before any AWS call
    if not cfg.model or ctx.detection is None:
        raise GpuboxError("preflight", "no-model", f"{cfg.deployment} has no model to deploy",
                          "own-code apps come in M1b; init with a model ID")
    meta = ctx.detection.meta
    if cfg.instance_type and (allowlist.load()[cfg.instance_type].gpu is not None) != (engine.accelerator == "gpu"):
        raise _instance_mismatch(cfg.instance_type, engine.accelerator)
    bundle = bundles.build(app_dir(cfg.deployment) / "app") if engine.key in render.RAY_ENGINES else None
    aws = connect(ctx.user, region=ctx.region, deployment=cfg.deployment, write=False, profile=ctx.profile)
    candidates = [cfg.instance_type] if cfg.instance_type else allowlist.of_accelerator(engine.accelerator)
    with reads("read the account's endpoints, quotas and this deployment's resources"):
        used, unreadable = preflight.usage(aws.client("sagemaker"), render.names(cfg.deployment)["endpoint"])
        sq = aws.client("service-quotas")
        checks = {t: preflight.quota_check(t, aws.region, preflight.quota_value(sq, allowlist.load()[t].quota_code),
                                           used.get(t, 0)) for t in candidates}
        instance = preflight.choose(candidates, checks, cfg.instance_type)
        fit = allowlist.fit(meta.weights_bytes, instance)
        if not fit["ok"]:
            raise GpuboxError("preflight", "model-too-large",
                              f"{cfg.model} needs about {fit['need_gb']} GB, and {instance} has {fit['have_gb']} GB of {fit['against']}",
                              "pick a smaller model; bigger instance types come after M1a")
        inp = render.Inputs(deployment=cfg.deployment, app=cfg.app, model=cfg.model, revision=meta.sha,
                            template=cfg.template, instance_type=instance, engine=engine, bucket=aws.stack.bucket,
                            runtime_role_arn=aws.stack.runtime_role_arn,
                            weights_files=tuple(n for n, _ in weights.select(meta.files)),
                            bundle_sha256=bundle.sha256 if bundle else None, bundle_files=bundle.files if bundle else ())
        fresh = render.deploy_requests(inp)
        reqs = render.reconcile(fresh, preflight.live_state(aws, fresh))
    render.lint(reqs)
    render.validate(reqs)
    warnings = []
    if unreadable:
        warnings.append({"code": "usage-unknown",
                         "message": f"{unreadable} other endpoint(s) in this account have no endpoint config to read "
                                    "(it was deleted while the endpoint runs), so the quota check may count too few"})
    if any(r["kind"] == "inference-component" and r["action"] == "delete" for r in reqs):
        warnings.append({"code": "redeploy-outage",
                         "message": "the inference component is recreated, so requests fail for a few minutes"})
    return TargetPlan(target_fields={"account": aws.account, "region": aws.region}, requests=reqs, instance_type=instance,
                      price_per_hour=allowlist.price(instance),
                      idle_tail=IDLE_TAIL_CPU if engine.accelerator == "cpu" else "unknown",
                      quota_checks=[checks[t] for t in candidates], warnings=warnings)


def _not_yet(what: str) -> GpuboxError:
    return GpuboxError("preflight", "not-implemented", f"SageMaker {what} is not in this build yet", "it lands in M1a part B")


class SageMakerTarget:
    name = "sagemaker"

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        raise _not_yet(f"`{ctx.command}`")

    def _approved(self, plan: dict, approval, emit: Emitter):
        """Before any write: the approval matches, a fresh render has the same hash (spec 7, hand-off step 2), and the
        operator session is in the plan's account and region. A failure here is a `consent` failure, botocore errors
        included (they become preflight with the AWS code)."""
        try:
            if (approval.deployment, approval.plan_hash) != (plan["deployment"], plan["plan_hash"]):
                raise GpuboxError("preflight", "plan-changed", "the approval is for another plan", "plan again")
            dep, user = plan["deployment"], load_user()
            if user.aws.mfa_serial and approval.mfa_prompt is None:     # gpubox ui: the session can't renew
                gpu = bool(plan.get("instance_type")) and allowlist.load()[plan["instance_type"]].gpu is not None
                mfa_budget(APPLY_BUDGET_S[plan["command"]]["gpu" if gpu else "cpu"])
            cfg = load_app(app_dir(dep) / APP_FILE)
            if plan.get("instance_type"):
                cfg.instance_type = plan["instance_type"]       # consent covers exactly this type
            fresh = targets.make_plan(plan["command"], cfg, user, region=plan["region"])
            if fresh["plan_hash"] != plan["plan_hash"]:
                raise GpuboxError("preflight", "plan-changed", "the plan changed after it was approved",
                                  "plan again and approve the new plan")
            aws = connect(user, region=plan["region"], deployment=dep, write=True, mfa_code=approval.mfa_code,
                          mfa_prompt=approval.mfa_prompt)
            pin(aws, plan["account"], plan["region"])
            return aws
        except (ClientError, BotoCoreError) as e:
            err = _aws_error(e, "re-render the approved plan")
            emit.emit("consent", "failed", {"plan_hash": plan["plan_hash"]}, error=err)
            err.emitted = True
            raise err from e
        except GpuboxError as e:
            emit.emit("consent", "failed", {"plan_hash": plan["plan_hash"]}, error=e)
            e.emitted = True
            raise

    def apply(self, plan: dict, approval, emit: Emitter) -> dict:
        aws = self._approved(plan, approval, emit)
        if plan["command"] == "deploy":
            from gpubox.targets.sagemaker.apply import deploy
            return deploy(plan, emit, aws=aws, app_dir=app_dir(plan["deployment"]))
        raise _not_yet(f"`{plan['command']}`")

    def status(self, deployment: str) -> dict:
        raise _not_yet("status")

    def teardown(self, plan: dict, approval, emit: Emitter) -> dict:
        raise _not_yet("teardown")
```

- [ ] **Step 16: Append the plan and event helpers to `tests/aws/t2.py`**

```python
def plan(command: str, app_dir: Path) -> dict:
    """The full plan document, made the way the CLI makes it (gpubox.targets.make_plan)."""
    from gpubox import targets
    from gpubox.config import APP_FILE, load_app, load_user

    user = load_user()
    return targets.make_plan(command, load_app(app_dir / APP_FILE), user, region=user.aws.region)


def emitter(dep: str):
    from gpubox import state
    from gpubox.events import Emitter

    return Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)


def blob_prefixes(doc: dict) -> tuple[str, ...]:
    """The bucket keys a deploy plan writes (its bundle and weights), for the reaper's check."""
    return tuple(r["name"].split("/", 3)[3] for r in doc["requests"] if r["kind"] in ("weights", "bundle"))


def wait_event(dep: str, phase: str, status: str, timeout_s: float, since=None) -> dict:
    """Wait for `phase` to reach `status`. Any `failed` event (at or after `since`) ends the wait at once: a failure
    in another phase means `phase` will never come."""
    from gpubox import state
    from gpubox.events import read_events

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for e in reversed(read_events(state.events_path(dep), since)):
            if e["status"] == "failed":
                raise AssertionError(f"{dep}: {e['phase']} failed while waiting for {phase} {status}: {e.get('error')}")
            if e["phase"] == phase and e["status"] == status:
                return e
        time.sleep(5)
    raise TimeoutError(f"no {phase} {status} for {dep} within {timeout_s}s")


def assert_scaling_armed(admin, dep: str) -> None:
    """The wake path as deployed: the scalable target at min 0 and max 1, both policies, and the wake alarm acting on
    the wake policy's ARN. Apply fills that ARN in at create time, so only a Describe can show it's right."""
    rid, dim = f"inference-component/gpubox-{dep}", "sagemaker:inference-component:DesiredCopyCount"
    aas = admin.client("application-autoscaling")
    found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid],
                                          ScalableDimension=dim)["ScalableTargets"]
    assert [(t["MinCapacity"], t["MaxCapacity"]) for t in found] == [(0, 1)], found
    pols = {p["PolicyName"]: p for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid,
                                                                      ScalableDimension=dim)["ScalingPolicies"]}
    tt, wake = f"gpubox-{dep}-tt", f"gpubox-{dep}-wake"
    assert set(pols) == {tt, wake}, sorted(pols)
    assert (pols[tt]["PolicyType"], pols[wake]["PolicyType"]) == ("TargetTrackingScaling", "StepScaling")
    alarms = admin.client("cloudwatch").describe_alarms(AlarmNames=[f"gpubox-{dep}-wake-alarm"])["MetricAlarms"]
    assert [a["AlarmActions"] for a in alarms] == [[pols[wake]["PolicyARN"]]], alarms
```

- [ ] **Step 17: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 219 passed, 0 failed.

- [ ] **Step 18: Write the T2 deploy tests `tests/aws/test_t2_deploy.py` (Task 9 replaces the reaper cleanup with `gpubox down`)**

```python
"""T2, library level: deploy the hero through SageMakerTarget with the approve_plan fixture (spec 9.1) and serve a real
request. Until Task 9 adds `down`, the reaper is the cleanup here. Cost: one ml.c6i.xlarge ($0.204/h) for about
15 minutes, about $0.05; $0 for the refusal."""
import json

import pytest
from botocore.exceptions import ClientError

from gpubox import state, targets
from gpubox.config import APP_FILE, load_app, load_user
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, read_events
from gpubox.invoke.sagemaker import invoke_deployment
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import apply as sm_apply
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import connect
from tests.aws import t2 as harness


def _as_operator(what: str, fn, *args):
    """One write as the operator role on this test's own resources. An AccessDenied names the action that Task 8
    Step 20 (the IC delete) or Step 24 (the scaling writes) decides about."""
    try:
        return fn(*args)
    except ClientError as e:
        assert not e.response["Error"]["Code"].startswith("AccessDenied"), \
            f"the operator role was denied {what} on its own tagged resource; see Task 8 Steps 20 and 24: {e}"
        raise


@pytest.mark.aws
def test_deploy_serves_a_real_request(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        result = sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert (result["deployment"], result["instance_type"]) == (dep, "ml.c6i.xlarge")
        done = [e["phase"] for e in read_events(state.events_path(dep)) if e["status"] == "succeeded" and e["phase"] != "state"]
        assert done == FLOWS["sagemaker-deploy"][2:]                       # stage-weights ... ready, in order
        live = sorted(r.resource_kind for r in Ledger(state.ledger_path(dep)).replay().live())
        assert live == ["alarm", "endpoint", "endpoint-config", "inference-component", "model", "scalable-target",
                        "scaling-policy", "scaling-policy"]
        spec = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert spec["Specification"].get("DataCacheConfig") == {"EnableCaching": True}, spec   # research change 26
        reply = invoke_deployment(dep, json.dumps(harness.HERO_BODY).encode(), route="/predict", user=load_user(),
                                  region=harness.REGION, account=harness.ACCOUNT)
        entities = json.loads(reply.body)["entities"]
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in entities), entities
        harness.assert_scaling_armed(t2.admin, dep)                     # the alarm acts on the wake policy's ARN
        # The scaling writes gpubox makes later, as the operator on its own tagged target (bootstrap 0.6-draft
        # tag-scopes them, Task 8 Step 23). arm_scaling above already registered the target with gpubox's tags and
        # put both policies. Now: a bounds update with no tags (stop and start), then down's first step.
        op, ledger = connect(load_user(), region=harness.REGION, deployment=dep, write=True), Ledger(state.ledger_path(dep))
        target = {"ServiceNamespace": "sagemaker", "ResourceId": f"inference-component/gpubox-{dep}",
                  "ScalableDimension": render.DIM}
        _as_operator("RegisterScalableTarget (an update)", sm_apply.call, op, {
            "api": "application-autoscaling:RegisterScalableTarget", "request": {**target, "MinCapacity": 0, "MaxCapacity": 1}})
        for kind, name in (("alarm", f"gpubox-{dep}-wake-alarm"), ("scaling-policy", f"gpubox-{dep}-wake")):
            _as_operator(f"the {kind} delete", sm_apply.delete, op, ledger, render.delete_request(kind, name))
        # M0 (h) tore down as admin, so this is the first delete as the operator role: DeleteInferenceComponent under
        # ChangeOnlyOwnNamedTagged's aws:ResourceTag condition, with the scalable target still registered. Every down,
        # GPU placement retry and redeploy needs it.
        assert _as_operator("DeleteInferenceComponent", sm_apply.delete, op, ledger,
                            render.delete_request("inference-component", f"gpubox-{dep}"))
        # Then target tracking and the target, in down's order (a target AWS already removed with its IC is fine).
        for kind, name in (("scaling-policy", f"gpubox-{dep}-tt"), ("scalable-target", f"inference-component/gpubox-{dep}")):
            _as_operator(f"the {kind} delete", sm_apply.delete, op, ledger, render.delete_request(kind, name))
    finally:
        assert t2.reap(dep, prefixes) == []


@pytest.mark.aws
def test_apply_refuses_a_changed_plan(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    doc = harness.plan("deploy", app_dir)
    prefixes = harness.blob_prefixes(doc)
    before = t2.leftovers(dep, prefixes)       # an earlier test's failure may have left the shared weights/ prefix
    try:
        approval = approve_plan(doc)
        code = app_dir / "app" / "deployment.py"
        code.write_text(code.read_text() + "\n# edited after approval\n")        # the bundle hash moves
        with pytest.raises(GpuboxError) as e:
            targets.get("sagemaker").apply(doc, approval, harness.emitter(dep))
        assert (e.value.code, e.value.exit_code) == ("plan-changed", 10)
        assert not state.ledger_path(dep).exists()                          # nothing was written, so nothing to delete
        assert t2.leftovers(dep, prefixes) == before                        # nothing created, nothing uploaded
        assert read_events(state.events_path(dep))[-1]["error"]["code"] == "plan-changed"
        assert load_app(app_dir / APP_FILE).deployment == dep
    finally:
        assert t2.reap(dep, prefixes) == []      # a regression that deploys anyway can't leave an endpoint billing
```

- [ ] **Step 19: Run the T2 tests**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_deploy.py -v`
Expected: 2 passed. The deploy succeeds every phase from `stage-weights` to `ready` in order. The ledger holds the 8 live resources. A real `/predict` call returns Ada Lovelace as a person. In M0 the endpoint took about 137 s and the IC about 200 s. The created IC reads back `DataCacheConfig {EnableCaching: true}`. The scalable target is at min 0 and max 1. Both policies exist. The wake alarm's action is the wake policy's ARN. These calls run as the operator role, with no AccessDenied. First a bounds update of the target with no tags. Then the wake alarm and wake policy deletes. Then the IC delete, with the scalable target still registered, as Task 9's `down` does. Then target tracking and the target. The changed-plan test stops with `plan-changed`. It writes no ledger and creates nothing. Its reaper finds nothing. Cost: one ml.c6i.xlarge for about 15 minutes, about $0.05.

Two results answer the research's unverified "image caching skips CPU types". The first: CreateInferenceComponent refuses `DataCacheConfig` on ml.c6i.xlarge, with a ValidationException at `create-ic` that names it. The second: DescribeInferenceComponent doesn't echo it there. For either result, render it on GPU types only (`**({"DataCacheConfig": dict(DATA_CACHE)} if gpu else {})` in `deploy_requests`). Then make `test_cpu_ic_reserves_the_m0_shape_and_scales_to_zero` assert `"DataCacheConfig" not in ic["Specification"]`, and make this test assert it's absent. Then add the GPU assertion to Task 15's T2 test. Then record the answer under (a) in `docs/spikes/2026-10-11-m0-results.md`.

The delete may be refused for another reason, because the scalable target is still registered. That refusal is a ValidationException, not AccessDenied. It answers Task 9's teardown-order question early. Apply the order fallback in Task 9 Step 14 when you get there. Here, deregister the target as the operator first (`sm_apply.delete(op, Ledger(state.ledger_path(dep)), render.delete_request("scalable-target", f"inference-component/gpubox-{dep}"))`, just before the IC delete). Then re-run.

- [ ] **Step 20: Only if Step 19's operator delete was AccessDenied, add the name-scoped fallback to `src/gpubox/bootstrap/gpubox.yaml`.** It is shaped like `CreateInferenceComponentOwnNames`, which M0 (h) needed for the same reason. Replace:

```yaml
              - Sid: TagOnlyOwnNames
```

with:

```yaml
              - Sid: ChangeInferenceComponentOwnNames
                # M1a part B: DeleteInferenceComponent was denied under the aws:ResourceTag condition, as
                # CreateInferenceComponent was under aws:RequestTag in M0 (h), so IC changes are scoped by name
                # (the endpoint and the IC must both be gpubox-*) and region only.
                Effect: Allow
                Action: [sagemaker:DeleteInferenceComponent, sagemaker:UpdateInferenceComponent]
                Resource:
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:endpoint/gpubox-*"
                  - !Sub "arn:aws:sagemaker:*:${AWS::AccountId}:inference-component/gpubox-*"
                Condition:
                  StringEquals: {"aws:RequestedRegion": !Ref AllowedRegions}
              - Sid: TagOnlyOwnNames
```

Step 23 bumps the bootstrap to `0.6-draft` for this change and the scaling one together. Step 24 then re-runs Step 19's tests on a stack made from the new template. Note in the commit message that Step 20 ran: Task 16 then adds `ChangeInferenceComponentOwnNames` to the interfaces doc. If Step 19 passed, skip this step.

- [ ] **Step 21: Write the failing T2 test `tests/aws/test_t2_scaling_iam.py`.** `src/gpubox/bootstrap/gpubox.yaml` grants every Application Auto Scaling write (RegisterScalableTarget, DeregisterScalableTarget, PutScalingPolicy, DeleteScalingPolicy, TagResource, Put/DeleteScheduledAction) on `"*"` with only `service-namespace=sagemaker`. That contradicts spec 9.7 (the "scalable target" case is denied), part 2 S2 and spec 7. A real foreign scalable target would need a foreign IC, which bills. So this test asks IAM's policy simulator instead. It asks about the operator role's real attached policy, with the request's context keys, on a made-up target ARN. The test creates and touches no foreign resource. Step 18's deploy test makes the real calls on gpubox's own target.

You can't simply drop TagResource. AWS authorizes a RegisterScalableTarget that sends Tags as two IAM actions: `application-autoscaling:RegisterScalableTarget` and `application-autoscaling:TagResource`. The source is the Service Authorization Reference, Application Auto Scaling, the RegisterScalableTarget operation's authorized actions. And `render.deploy_requests` always sends Tags on the scalable-target request. M0 (h) proved tagging at registration under 0.5-draft, which grants TagResource. So `ScalingCreateTagged` keeps TagResource under `aws:RequestTag/gpubox:app`, as part 2 S2 says. The test records a TagResource that sends `gpubox:app` on a foreign target as an expected allowance (`RESIDUAL`), not a denial. Tag-scoping is an accident guard, because a mistyped `stop` could otherwise zero a production endpoint (part 2 S2). It stops changes to an untagged foreign target. It does not stop a deliberate request that tags one into scope. The test gives the simulator `service-namespace` for every action, so the simulator answers the worst case. The reference lists no `service-namespace` key for TagResource. So that condition might refuse a standalone TagResource on a foreign target for real. Nothing here relies on it.

```python
"""T2: the operator role's Application Auto Scaling writes are tag-scoped (spec 9.7: an untagged foreign scalable
target is denied). IAM's policy simulator runs against the role's real attached policy, with the context keys each
request carries, on a made-up scalable-target ARN: nothing is created, and no foreign resource is touched. A request
that sends gpubox:app is allowed on any target, and the test pins that recorded residual (RESIDUAL). The real calls on
gpubox's own tagged target run as the operator in test_t2_deploy.py. Cost: $0."""
import pytest

from gpubox.targets.sagemaker.aws import read_stack
from tests.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"
FOREIGN = (f"arn:aws:application-autoscaling:{harness.REGION}:{harness.ACCOUNT}:scalable-target/"
           "0123456789abcdef0123456789abcdef")        # made up: the simulator needs no real resource
CHANGES = ("application-autoscaling:RegisterScalableTarget", "application-autoscaling:DeregisterScalableTarget",
           "application-autoscaling:PutScalingPolicy", "application-autoscaling:DeleteScalingPolicy",
           "application-autoscaling:PutScheduledAction", "application-autoscaling:DeleteScheduledAction")
TAG = "application-autoscaling:TagResource"
# The recorded residual, allowed on purpose on ANY target when the request sends gpubox:app. AWS authorizes
# arm_scaling's tagged RegisterScalableTarget as RegisterScalableTarget plus TagResource, and IAM can't tell a new
# target from a foreign one (no resource-ID condition key). So a foreign target can be tagged into scope and then
# changed, or have its bounds set by a tagged registration (spec 9.7's third documented exception, interfaces 7
# "Scaling writes").
RESIDUAL = ("application-autoscaling:RegisterScalableTarget", TAG)
# The actions Task 8 Step 24's real run showed AWS can't authorize by tag, kept on "*" in ScalingUntaggedBroadening
# next to AutoScalingCallerCheck (a documented broadening, spec 9.7). Empty unless that run said otherwise.
BROADENED: tuple[str, ...] = ()


def _ctx(**keys: str) -> list[dict]:
    base = {"application-autoscaling:service-namespace": "sagemaker", "application-autoscaling:scalable-dimension": DIM}
    return [{"ContextKeyName": k, "ContextKeyValues": [v], "ContextKeyType": "string"} for k, v in {**base, **keys}.items()]


def _decisions(t2, actions: tuple[str, ...], context: list[dict]) -> dict[str, str]:
    role = read_stack(t2.admin, "gpubox", harness.REGION).role_arn
    out = t2.admin.client("iam").simulate_principal_policy(PolicySourceArn=role, ActionNames=list(actions),
                                                           ResourceArns=[FOREIGN], ContextEntries=context)
    return {r["EvalActionName"]: r["EvalDecision"] for r in out["EvaluationResults"]}


@pytest.mark.aws
def test_scaling_writes_are_tag_scoped(t2):
    # (a) gpubox's own: changes to a target tagged gpubox:app.
    ours = _decisions(t2, CHANGES, _ctx(**{"aws:ResourceTag/gpubox:app": "test-x"}))
    assert set(ours.values()) == {"allowed"}, ours
    # (b) an untagged foreign scalable target: no change goes through (a mistyped stop or down can't reach it), and no
    # tag but gpubox:app can be put on it.
    foreign = _decisions(t2, CHANGES, _ctx())
    foreign.update(_decisions(t2, (TAG,), _ctx(**{"aws:RequestTag/team": "x"})))
    assert {a for a, d in foreign.items() if d == "allowed"} == set(BROADENED), foreign
    # (c) the recorded residual: a request that sends gpubox:app, i.e. arm_scaling's tagged registration (both of its
    # IAM actions). The simulator can't tell this made-up ARN from a new target, so this is also spec 9.7's "tag a
    # foreign resource, then change it", allowed by deliberate request. Denied here would mean arm_scaling breaks.
    tagged = _decisions(t2, RESIDUAL, _ctx(**{"aws:RequestTag/gpubox:app": "test-x"}))
    assert set(tagged.values()) == {"allowed"}, tagged
```

- [ ] **Step 22: Run it to see it fail**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_scaling_iam.py -v`
Expected: 1 failed, at (b). Under `0.5-draft`'s `Scaling` statement, the six changes on the untagged foreign target all come back `allowed`. TagResource with a non-gpubox tag also comes back `allowed`. The assertion lists all seven. ((a) passes, and (c) isn't reached.) Cost: $0. Let the session end, so the last session out deletes the stack (Step 24 needs one made from the new template).

- [ ] **Step 23: Tag-scope the scaling writes in `src/gpubox/bootstrap/gpubox.yaml`.** Replace:

```yaml
              - Sid: Scaling
                Effect: Allow
                Action:
                  - application-autoscaling:RegisterScalableTarget
                  - application-autoscaling:DeregisterScalableTarget
                  - application-autoscaling:PutScalingPolicy
                  - application-autoscaling:DeleteScalingPolicy
                  - application-autoscaling:TagResource
                  - application-autoscaling:PutScheduledAction
                  - application-autoscaling:DeleteScheduledAction
                Resource: "*"
                Condition: {StringEquals: {"application-autoscaling:service-namespace": sagemaker}}
```

with:

```yaml
              - Sid: ScalingCreateTagged
                # M1a part B (spec 9.7): gpubox registers a scalable target with its gpubox:* tags in the request.
                # AWS authorizes a RegisterScalableTarget that sends Tags as RegisterScalableTarget plus TagResource
                # (Service Authorization Reference), so both are here. This guards against accidents (a mistyped stop
                # or down on an untagged foreign target), not deliberate requests. The documented residual: IAM can't
                # tell a tagged registration from an update of an existing target that sends the same tags (there's
                # no resource-ID condition key), so such a request can set a foreign target's Min/MaxCapacity; and
                # TagResource can tag a foreign target gpubox:app, after which ScalingChangeOwnTagged lets it be
                # deregistered or re-policied.
                Effect: Allow
                Action: [application-autoscaling:RegisterScalableTarget, application-autoscaling:TagResource]
                Resource: "*"
                Condition:
                  StringEquals: {"application-autoscaling:service-namespace": sagemaker}
                  StringLike: {"aws:RequestTag/gpubox:app": "*"}
              - Sid: ScalingChangeOwnTagged
                # Updates and deletes only on a scalable target tagged gpubox:app (policies and scheduled actions
                # are authorized against their target's tags).
                Effect: Allow
                Action:
                  - application-autoscaling:RegisterScalableTarget
                  - application-autoscaling:DeregisterScalableTarget
                  - application-autoscaling:PutScalingPolicy
                  - application-autoscaling:DeleteScalingPolicy
                  - application-autoscaling:PutScheduledAction
                  - application-autoscaling:DeleteScheduledAction
                Resource: "*"
                Condition:
                  StringEquals: {"application-autoscaling:service-namespace": sagemaker}
                  StringLike: {"aws:ResourceTag/gpubox:app": "*"}
```

Then replace `BootstrapVersion: {Value: "0.5-draft"}` with `BootstrapVersion: {Value: "0.6-draft"}`. Then, in `tests/aws/test_t2_aws.py` (`test_connect_assumes_the_operator_role_in_the_pinned_account`), replace `a.stack.version == "0.5-draft"` with `a.stack.version == "0.6-draft"`.

- [ ] **Step 24: Run the T2 checks on the new stack, and let the real run decide.** Start a fresh session (no other session holding the stack), so `aws_stack` creates the stack from the new template.

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_aws.py tests/aws/test_t2_scaling_iam.py tests/aws/test_t2_deploy.py -v`
Expected: 6 passed. The stack is at `0.6-draft`. The simulator allows gpubox's own changes. It denies every change to the untagged foreign target, and a TagResource with any tag but `gpubox:app`. It allows RegisterScalableTarget and TagResource that send `gpubox:app` on that same made-up ARN (`RESIDUAL`, the recorded residual). In the deploy test, these calls run as the operator with no AccessDenied: arm_scaling's tagged registration (authorized as RegisterScalableTarget plus TagResource) and both policies. Then the untagged bounds update, the wake policy delete and the IC delete. Then target tracking and the target. Cost: one ml.c6i.xlarge for about 15 minutes, about $0.05.

The simulator only evaluates the policy. Only the real calls in the deploy test show whether AWS actually supplies `aws:RequestTag` or `aws:ResourceTag` for an action. So if a real scaling call as the operator returns AccessDenied:
- **The denied action has no tag support.** This is an update or delete that doesn't honour `aws:ResourceTag`. It can also be a tagged registration refused under `aws:RequestTag` even though the request sent `gpubox:app`, as CreateInferenceComponent was in M0 (h). The denial names RegisterScalableTarget or TagResource. Move the action out of `ScalingCreateTagged`/`ScalingChangeOwnTagged` into a new statement `ScalingUntaggedBroadening`, placed right after `AutoScalingCallerCheck`, with `Resource: "*"` and only the `service-namespace` condition. Add a comment there that names the denied call and this run's date. Add the action to `BROADENED` in `tests/aws/test_t2_scaling_iam.py` (it stays in `RESIDUAL` if it's there). Task 16 then lists it in spec 9.7 and the interfaces doc's section 7, next to `AutoScalingCallerCheck`.
- **AWS denies PutScalingPolicy only right after the registration that tagged the target, and a re-run passes:** that's tag propagation, not a missing key. Retry that create in `arm_scaling` (3 tries, 10 s apart, on AccessDenied only) instead of broadening.

Re-run this step in a fresh session after each change, until it passes.

- [ ] **Step 25: Commit**

```bash
git add src/gpubox/errors.py src/gpubox/state.py src/gpubox/consent.py src/gpubox/events.py src/gpubox/targets/__init__.py src/gpubox/targets/sagemaker/phases.py src/gpubox/targets/sagemaker/logs.py src/gpubox/targets/sagemaker/apply.py src/gpubox/targets/sagemaker/target.py tests/unit/test_sagemaker_apply.py tests/aws/t2.py tests/aws/test_t2_deploy.py tests/aws/test_t2_scaling_iam.py tests/aws/test_t2_aws.py src/gpubox/bootstrap/gpubox.yaml
git commit -m "M1a-B: SageMaker deploy apply (re-render and pin, ledger-first creates, IC waits, smoke, scaling); bootstrap 0.6-draft tag-scopes scaling writes"
```

If Step 20 ran, add "; IC deletes scoped by name (Step 20)" to the message. If Step 24 kept any action on `"*"`, name it there too.

---

### Task 9: Teardown, the verify sweep and the receipt

**Files:**
- Create: `src/gpubox/targets/sagemaker/receipt.py`, `src/gpubox/targets/sagemaker/teardown.py`, `tests/unit/test_sagemaker_teardown.py`, `tests/aws/deploy_child.py`, `tests/aws/test_t2_teardown.py`
- Modify: `src/gpubox/targets/sagemaker/target.py` (`plan_down`, `teardown`, `down_config`, `config_for`, and `_approved` re-renders through `config_for`), `tests/aws/test_t2_deploy.py` (replace the whole file: the deploy test now ends with `down`, twice)

**Interfaces:**
- Consumes:
  - Task 8 `apply.delete`, `apply.IC_DEADLINE_S`, `phases.Phases` (`.on_failure`), `phases.FIX`, `harness.assert_scaling_armed`. Task 5 `resources.describe`. Task 3 `render.delete_request`, `render.names`. Part A `ledger.LedgerState.live()`, `.blobs`, `.header`
- Produces:
  - `teardown.down_requests(ledger_state, dep) -> list[dict]` (pure, because `down --plan` needs no AWS call), in `teardown.ORDER` by `teardown.slot(req)`: alarm, wake-policy, inference-component, endpoint, tt-policy, scalable-target, endpoint-config, model, log-group, bundle, weights. `down-stop-billing` removes only the wake path (`teardown.WAKE_PATH`: the alarm and the wake policy). Target tracking and the scalable target go once the IC and endpoint are gone. So an idle copy still scales to zero if `down` stops early
  - `teardown.left_billing(ledger_state, price) -> str` (what still bills, and whether scale to zero is still armed, for a failure's cause. It is `""` once nothing billable is left), `teardown.with_billing(err, ledger, price)`
  - `teardown.split_blobs(blobs, refs) -> (delete, keep)` (the shared-object rule), `teardown.other_model_refs(aws) -> set[str]`, `teardown.delete_blob(s3, req)` (manifest first), `teardown.sweep(aws, dep, reqs) -> (leftovers, foreign)`, `teardown.down(plan, emit, *, aws) -> {command, deployment, receipt}`. Also `BILLABLE = ("endpoint", "inference-component", "alarm")`
  - the stuck-IC rule: `teardown.STUCK_IC = ("Creating", "Updating")` and `teardown.endpoint_first(ic_status) -> bool`. An IC in either state refuses calls. SageMaker refused DeleteInferenceComponent while Creating in M0 (f). An Updating IC in `UPDATE_RC_IN_PROGRESS` refused the next call in M0 (h) attempt 4. So `down` deletes the endpoint directly and re-checks the IC until it's gone
  - `receipt.compute(dep, ledger_records, price, *, instance_type, now=None, deleted, kept, leftovers, warnings) -> {v, deployment, instance_type, price_per_hour, endpoint_hours, usd_upper_bound, basis, windows, deleted, kept, leftovers, warnings}` (written to `receipt.json`)
  - `SageMakerTarget.plan` for `down` (from the ledger header and records), `SageMakerTarget.teardown`. Also `target.plan_down`, `target._ledger_state` (`preflight`/`not-deployed` without a ledger)
  - `target.down_config(dep) -> AppConfig` (from the ledger header, the index and `plan.json`, for a `down` whose `gpubox.toml` is gone: teardown always works from the ledger, spec 8.3), `target.config_for(command, dep)` (what `_approved` re-renders with)
  - phases `down-stop-billing`, `down-delete` (`stuck_ic` in its detail), `down-sweep`, `receipt`. Exit `teardown` (16) with `billable-leftovers` only while a billable ledger resource remains

- [ ] **Step 1: Write the failing test `tests/unit/test_sagemaker_teardown.py`**

```python
from datetime import datetime, timezone

from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.receipt import compute, endpoint_windows
from gpubox.targets.sagemaker.render import validate
from gpubox.targets.sagemaker.teardown import blob_request, down_requests, endpoint_first, left_billing, split_blobs

DEP = "gliner2-base-v1-3fa9c2"
BUCKET = "gpubox-123456789012-us-east-1"
W = f"weights/fastino--gliner2-base-v1/{'f' * 40}/"
B = f"bundles/{'a' * 64}.tar.gz"


def deployed(tmp_path) -> Ledger:
    """A real ledger file, written the way apply writes it (a full deploy, scaling armed)."""
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append("header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64)
    led.append("blob", bucket=BUCKET, prefix=W, content_hash="f" * 40, role="weights")
    led.append("blob", bucket=BUCKET, prefix=B, content_hash="a" * 64, role="bundle")
    for kind, name in [("model", f"gpubox-{DEP}-0a1b2c3d"), ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e"),
                       ("endpoint", f"gpubox-{DEP}"), ("inference-component", f"gpubox-{DEP}"),
                       ("scalable-target", f"inference-component/gpubox-{DEP}"), ("scaling-policy", f"gpubox-{DEP}-tt"),
                       ("scaling-policy", f"gpubox-{DEP}-wake"), ("alarm", f"gpubox-{DEP}-wake-alarm")]:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    led.append("blob", bucket=BUCKET, prefix=W, content_hash="f" * 40, role="weights")      # a redeploy re-records it
    return led


def test_down_plan_is_the_ledger_in_teardown_order(tmp_path):
    reqs = down_requests(deployed(tmp_path).replay(), DEP)
    # The wake path goes first; target tracking and the scalable target stay until the IC and endpoint are gone, so
    # an idle copy still scales to zero if down stops early.
    assert [r["kind"] for r in reqs] == ["alarm", "scaling-policy", "inference-component", "endpoint",
                                         "scaling-policy", "scalable-target", "endpoint-config", "model",
                                         "log-group", "log-group", "bundle", "weights"]
    assert reqs[1]["name"] == f"gpubox-{DEP}-wake" and reqs[4]["name"] == f"gpubox-{DEP}-tt"
    assert {r["action"] for r in reqs} == {"delete"}
    validate(reqs)
    assert reqs[8]["request"] == {"logGroupName": f"/aws/sagemaker/Endpoints/gpubox-{DEP}"}
    assert reqs[5]["request"]["ResourceId"] == f"inference-component/gpubox-{DEP}"


def test_down_plan_skips_what_the_ledger_says_is_gone(tmp_path):
    led = deployed(tmp_path)
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("endpoint", f"gpubox-{DEP}")]:
        led.append("deleted", resource_kind=kind, name=name)
    kinds = [r["kind"] for r in down_requests(led.replay(), DEP)]
    assert "alarm" not in kinds and "endpoint" not in kinds and kinds.count("log-group") == 2


def test_a_failed_down_says_what_still_bills(tmp_path):
    led = deployed(tmp_path)
    price = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    for kind, name in [("alarm", f"gpubox-{DEP}-wake-alarm"), ("scaling-policy", f"gpubox-{DEP}-wake")]:
        led.append("deleted", resource_kind=kind, name=name)                  # down-stop-billing ran, then it stopped
    note = left_billing(led.replay(), price)
    assert "$0.204/h" in note and "scale to zero is still armed" in note
    for kind, name in [("scaling-policy", f"gpubox-{DEP}-tt"), ("scalable-target", f"inference-component/gpubox-{DEP}")]:
        led.append("deleted", resource_kind=kind, name=name)
    note = left_billing(led.replay(), price)
    assert "$0.204/h" in note and "isn't armed" in note
    for kind, name in [("inference-component", f"gpubox-{DEP}"), ("endpoint", f"gpubox-{DEP}")]:
        led.append("deleted", resource_kind=kind, name=name)
    assert left_billing(led.replay(), price) == ""


def test_an_ic_that_refuses_deletes_goes_with_its_endpoint():
    assert endpoint_first("Creating")          # DeleteInferenceComponent is refused while Creating (M0 (f))
    assert endpoint_first("Updating")          # UPDATE_RC_IN_PROGRESS refuses further calls (M0 (h) attempt 4)
    for status in ("InService", "Failed", "Deleting", None):
        assert not endpoint_first(status), status


def test_blobs_are_kept_while_another_model_references_them():
    blobs = [blob_request("weights", BUCKET, W), blob_request("bundle", BUCKET, B)]
    drop, keep = split_blobs(blobs, {f"s3://{BUCKET}/{W}", "s3://other-bucket/x"})
    assert [b["kind"] for b in drop] == ["bundle"] and [b["kind"] for b in keep] == ["weights"]
    drop, keep = split_blobs(blobs, set())
    assert len(drop) == 2 and keep == []


def test_receipt_prices_the_endpoint_window():
    recs = [{"kind": "created", "resource_kind": "endpoint", "ts": "2026-10-11T09:00:00.000Z"},
            {"kind": "created", "resource_kind": "model", "ts": "2026-10-11T09:00:05.000Z"},
            {"kind": "deleted", "resource_kind": "endpoint", "ts": "2026-10-11T09:30:00.000Z"}]
    price = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}
    r = compute(DEP, recs, price, instance_type="ml.c6i.xlarge")
    assert (r["endpoint_hours"], r["usd_upper_bound"]) == (0.5, 0.102)
    assert r["windows"] == [{"from": "2026-10-11T09:00:00.000Z", "to": "2026-10-11T09:30:00.000Z"}]
    assert compute(DEP, recs, "unknown", instance_type=None)["usd_upper_bound"] is None


def test_an_endpoint_still_standing_runs_until_now():
    recs = [{"kind": "created", "resource_kind": "endpoint", "ts": "2026-10-11T09:00:00.000Z"}]
    now = datetime(2026, 10, 11, 10, 0, tzinfo=timezone.utc)
    assert endpoint_windows(recs, now) == [{"from": "2026-10-11T09:00:00.000Z", "to": "2026-10-11T10:00:00.000Z"}]
    assert compute(DEP, recs, {"usd": 0.204, "source": "s", "as_of": "d"}, instance_type="ml.c6i.xlarge", now=now)[
        "usd_upper_bound"] == 0.204
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_teardown.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.receipt'`.

- [ ] **Step 3: Create `src/gpubox/targets/sagemaker/receipt.py`**

```python
"""The cost receipt (spec section 4, Teardown). M1a prices endpoint time at the plan's static, dated $/h: an upper
bound, because scale-to-zero time isn't subtracted until the receipt reads metrics (M2)."""
from __future__ import annotations

from datetime import datetime

from gpubox.events import now_ts, parse_ts

BASIS = ("upper bound: one instance for the endpoint's whole life at the plan's static rate; time scaled to zero "
         "isn't subtracted until the receipt reads metrics (M2)")


def endpoint_windows(records: list[dict], now: datetime | None = None) -> list[dict]:
    """From each endpoint `created` to its `deleted` in the ledger; an endpoint still standing runs until now."""
    windows, start = [], None
    for r in records:
        if r.get("resource_kind") != "endpoint":
            continue
        if r["kind"] == "created" and start is None:
            start = r["ts"]
        elif r["kind"] == "deleted" and start is not None:
            windows.append({"from": start, "to": r["ts"]})
            start = None
    if start is not None:
        windows.append({"from": start, "to": now_ts(now)})
    return windows


def compute(deployment: str, records: list[dict], price, *, instance_type: str | None, now: datetime | None = None,
            deleted=(), kept=(), leftovers=(), warnings=()) -> dict:
    windows = endpoint_windows(records, now)
    seconds = sum((parse_ts(w["to"]) - parse_ts(w["from"])).total_seconds() for w in windows)
    hours = seconds / 3600
    usd = round(hours * price["usd"], 4) if isinstance(price, dict) else None
    return {"v": 1, "deployment": deployment, "instance_type": instance_type, "price_per_hour": price,
            "endpoint_hours": round(hours, 4), "usd_upper_bound": usd, "basis": BASIS, "windows": windows,
            "deleted": list(deleted), "kept": list(kept), "leftovers": list(leftovers), "warnings": list(warnings)}
```

- [ ] **Step 4: Create `src/gpubox/targets/sagemaker/teardown.py`**

```python
"""`gpubox down` for SageMaker (spec section 4, Teardown), driven by the ledger and run after consent only.

Order: first the wake path (the wake alarm and the wake policy), so nothing scales the IC up again. Then the IC and the
endpoint, and only once they're gone target tracking and the scalable target: until then an idle copy still scales to
zero, so a `down` that stops early never leaves a copy billing around the clock. Then the configs, the Models, the
log groups, and last the S3 objects no other gpubox-* Model still references. If the IC is Creating,
DeleteInferenceComponent is refused (M0 (f)), and an Updating IC (UPDATE_RC_IN_PROGRESS) refuses further calls until
it settles (M0 (h) attempt 4), so gpubox deletes the endpoint directly, which takes the IC with it, and re-checks the
IC until it's gone. Then a verify sweep, then the receipt.
"""
from __future__ import annotations

from botocore.exceptions import ClientError

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger, LedgerState
from gpubox.ship.weights import MANIFEST
from gpubox.targets.sagemaker import receipt, render
from gpubox.targets.sagemaker.apply import IC_DEADLINE_S, delete
from gpubox.targets.sagemaker.phases import FIX, Phases
from gpubox.targets.sagemaker.resources import describe

ORDER = ("alarm", "wake-policy", "inference-component", "endpoint", "tt-policy", "scalable-target", "endpoint-config",
         "model", "log-group", "bundle", "weights")
WAKE_PATH = ("alarm", "wake-policy")
BILLABLE = ("endpoint", "inference-component", "alarm")
STUCK_IC = ("Creating", "Updating")      # refused: DeleteInferenceComponent while Creating (M0 (f)); Updating, M0 (h) #4
SAGEMAKER_LISTS = (("model", "list_models", "Models", "ModelName"),
                   ("endpoint-config", "list_endpoint_configs", "EndpointConfigs", "EndpointConfigName"),
                   ("endpoint", "list_endpoints", "Endpoints", "EndpointName"),
                   ("inference-component", "list_inference_components", "InferenceComponents", "InferenceComponentName"))


def endpoint_first(ic_status: str | None) -> bool:
    """The stuck-IC rule: an IC that refuses DeleteInferenceComponent goes with its endpoint instead."""
    return ic_status in STUCK_IC


def slot(req: dict) -> str:
    """A request's place in ORDER: the wake policy goes with the alarm, target tracking waits for the IC."""
    if req["kind"] == "scaling-policy":
        return "wake-policy" if req["name"].endswith("-wake") else "tt-policy"
    return req["kind"]


def left_billing(st: LedgerState, price) -> str:
    """What still bills when `down` stops early, for the failure's cause ("" once nothing billable is left)."""
    live = [(r.resource_kind, r.name) for r in st.live()]
    kinds = {k for k, _ in live}
    billable = [k for k in ("endpoint", "inference-component") if k in kinds]
    if not billable:
        return ""
    rate = f"${price['usd']}/h" if isinstance(price, dict) else "its hourly rate"
    if "scalable-target" in kinds and any(k == "scaling-policy" and n.endswith("-tt") for k, n in live):
        return (f"; the {billable[0]} still bills {rate} while it holds an instance, but scale to zero is still armed, "
                "so an idle copy and its instance are released (about 27 min, M0 (b)); run gpubox down again to finish")
    return f"; scale to zero isn't armed, so the {billable[0]} bills {rate} until gpubox down finishes"


def with_billing(err: GpuboxError, ledger: Ledger, price) -> GpuboxError:
    note = left_billing(ledger.replay(), price)
    if note and note not in err.cause:
        err.cause += note
    return err


def blob_request(role: str, bucket: str, prefix: str) -> dict:
    return {"kind": role, "name": f"s3://{bucket}/{prefix}", "action": "delete", "api": "s3:DeleteObjects",
            "request": {"Bucket": bucket, "Prefix": prefix}}


def down_requests(st: LedgerState, dep: str) -> list[dict]:
    """Everything the ledger says may still exist, in teardown order. Pure: `down --plan` needs no AWS call."""
    reqs = [render.delete_request(r.resource_kind, r.name) for r in st.live()]
    if any(kind in ("endpoint", "inference-component") for kind, _ in st.resources):
        reqs += [render.delete_request("log-group", g) for g in render.names(dep)["log_groups"]]   # SageMaker made them
    seen: set[tuple[str, str]] = set()
    for b in st.blobs:
        if (b["bucket"], b["prefix"]) not in seen:
            seen.add((b["bucket"], b["prefix"]))
            reqs.append(blob_request(b.get("role", "weights"), b["bucket"], b["prefix"]))
    return sorted(reqs, key=lambda r: ORDER.index(slot(r)))


def split_blobs(blobs: list[dict], refs: set[str]) -> tuple[list[dict], list[dict]]:
    """The shared-object rule: keep an S3 object while any other gpubox-* Model in the account and region uses it."""
    drop, keep = [], []
    for b in blobs:
        (keep if any(ref == b["name"] or ref.startswith(b["name"]) for ref in refs) else drop).append(b)
    return drop, keep


def other_model_refs(aws) -> set[str]:
    sm, refs = aws.client("sagemaker"), set()
    for page in sm.get_paginator("list_models").paginate(NameContains="gpubox-"):
        for m in page["Models"]:
            if not m["ModelName"].startswith("gpubox-"):
                continue
            try:
                d = sm.describe_model(ModelName=m["ModelName"])
            except ClientError:
                continue                                  # removed while we listed
            for c in [d.get("PrimaryContainer") or {}] + d.get("Containers", []):
                if c.get("ModelDataSource", {}).get("S3DataSource", {}).get("S3Uri"):
                    refs.add(c["ModelDataSource"]["S3DataSource"]["S3Uri"])
                if c.get("ModelDataUrl"):
                    refs.add(c["ModelDataUrl"])
                refs.update(a["S3DataSource"]["S3Uri"] for a in c.get("AdditionalModelDataSources", []))
    return refs


def delete_blob(s3, req: dict) -> bool:
    """A weights prefix loses its manifest first, so a half-removed prefix never looks complete."""
    bucket, prefix = req["request"]["Bucket"], req["request"]["Prefix"]
    keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for o in page.get("Contents", [])]
    if req["kind"] == "bundle":
        keys = [k for k in keys if k == prefix]
    if not keys:
        return False
    first = [k for k in keys if k.endswith(MANIFEST)]
    for batch in (first, [k for k in keys if k not in first]):
        for i in range(0, len(batch), 1000):
            out = s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in batch[i:i + 1000]],
                                                           "Quiet": True})
            if out.get("Errors"):
                e = out["Errors"][0]
                raise GpuboxError("teardown", e.get("Code", "s3-delete"),
                                  f"s3://{bucket}/{e.get('Key')}: {e.get('Message')}", FIX["teardown"])
    return True


def _arn_kind(arn: str) -> tuple[str | None, str]:
    if ":sagemaker:" in arn:
        kind, _, name = arn.split(":", 5)[5].partition("/")
        return (kind if kind in ("inference-component", "endpoint", "endpoint-config", "model") else None), name
    if ":cloudwatch:" in arn and ":alarm:" in arn:
        return "alarm", arn.split(":alarm:", 1)[1]
    return None, arn


def sweep(aws, dep: str, reqs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Re-check every ledger resource with Describe, then look for anything else carrying this deployment's tag or
    names. Ledger resources still there are leftovers; other matches are only reported (gpubox never removes them)."""
    known = {(r["kind"], r["name"]) for r in reqs}
    left = [{"kind": r["kind"], "name": r["name"]} for r in reqs
            if r["kind"] not in ("weights", "bundle") and describe(aws, r["kind"], r["name"]) is not None]
    foreign: list[dict] = []
    tagging = aws.client("resourcegroupstaggingapi")
    for page in tagging.get_paginator("get_resources").paginate(
            TagFilters=[{"Key": "gpubox:deployment", "Values": [dep]}]):
        for r in page["ResourceTagMappingList"]:
            kind, name = _arn_kind(r["ResourceARN"])
            if (kind, name) in known:
                continue
            if kind is None or describe(aws, kind, name) is not None:      # the tag index lags; Describe decides
                foreign.append({"code": "foreign-match", "message": r["ResourceARN"]})
    sm, needle = aws.client("sagemaker"), f"gpubox-{dep}"
    for kind, op, key, name_key in SAGEMAKER_LISTS:
        for page in sm.get_paginator(op).paginate(NameContains=needle):
            for item in page[key]:
                name = item[name_key]
                if (name == needle or name.startswith(needle + "-")) and (kind, name) not in known:
                    foreign.append({"code": "foreign-match", "message": f"{kind} {name}"})
    return left, foreign


def down(plan: dict, emit, *, aws) -> dict:
    dep, reqs = plan["deployment"], plan["requests"]
    ledger = Ledger(state.ledger_path(dep))
    ledger.append("plan", plan_hash=plan["plan_hash"], command="down")
    state.atomic_write_json(state.plan_path(dep), plan)
    phases, removed, kept = Phases(emit), [], []
    # Any failure from here on says in its cause what still bills, and whether scale to zero is still armed.
    phases.on_failure = lambda err: with_billing(err, ledger, plan["price_per_hour"])

    def of(*slots: str) -> list[dict]:
        return [r for r in reqs if slot(r) in slots]

    def gone(r: dict, **kw) -> None:
        if delete(aws, ledger, r, **kw):
            removed.append({"kind": r["kind"], "name": r["name"]})

    with phases.run("down-stop-billing") as out:
        for r in of(*WAKE_PATH):               # nothing can scale the IC up again; target tracking can still scale it in
            gone(r)
        out["deleted"] = len(removed)
    with phases.run("down-delete") as out:
        stuck = False
        for r in of("inference-component"):
            d = describe(aws, r["kind"], r["name"])
            if d is not None and endpoint_first(d["InferenceComponentStatus"]):
                stuck = True                   # Creating (M0 (f)) or Updating (M0 (h) attempt 4): the endpoint goes first
                continue
            gone(r)
        for r in of("endpoint"):
            gone(r)
        if stuck:
            for r in of("inference-component"):
                gone(r, deadline_s=IC_DEADLINE_S)   # the endpoint's removal takes it along; re-check until it's gone
        for r in of("tt-policy", "scalable-target"):   # the IC is gone now: delete() waited for "not found"
            gone(r)
        for r in of("endpoint-config", "model", "log-group"):
            gone(r)
        drop, keep = split_blobs(of("bundle", "weights"), other_model_refs(aws))
        s3 = aws.client("s3")
        for r in drop:
            if delete_blob(s3, r):
                removed.append({"kind": r["kind"], "name": r["name"]})
        kept += [{"kind": r["kind"], "name": r["name"], "reason": "another gpubox Model uses it"} for r in keep]
        out.update(deleted=len(removed), kept=len(kept), stuck_ic=stuck)
    with phases.run("down-sweep") as out:
        left, foreign = sweep(aws, dep, reqs)
        billable = [x for x in left if x["kind"] in BILLABLE]
        out.update(leftovers=len(left), billable=len(billable))
    rec = receipt.compute(dep, ledger.records(), plan["price_per_hour"], instance_type=plan.get("instance_type"),
                          deleted=removed, kept=kept, leftovers=left, warnings=foreign)
    state.atomic_write_json(state.receipt_path(dep), rec)
    with phases.run("receipt") as out:
        out["leftovers"] = len(left)
        if rec["usd_upper_bound"] is not None:
            out["usd"] = rec["usd_upper_bound"]
        if billable:
            state.update_deployment(dep, state="down-incomplete")
            raise GpuboxError("teardown", "billable-leftovers", "still there after down: " +
                              ", ".join(f"{x['kind']} {x['name']}" for x in billable), FIX["teardown"])
    state.update_deployment(dep, state="deleted")
    return {"command": "down", "deployment": dep, "receipt": rec}
```

- [ ] **Step 5: In `src/gpubox/targets/sagemaker/target.py`, import `AppConfig` and `Ledger`.** Replace:

```python
from gpubox.config import APP_FILE, load_app, load_user
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
```

with:

```python
from gpubox.config import APP_FILE, AppConfig, load_app, load_user
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
```

- [ ] **Step 6: Add `_ledger_state`, `plan_down`, `down_config` and `config_for` above `_not_yet`.** Replace:

```python
def _not_yet(what: str) -> GpuboxError:
```

with:

```python
def _ledger_state(dep: str):
    ledger = Ledger(state.ledger_path(dep))
    st = ledger.replay()
    if st.header is None:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has nothing in the cloud",
                          "nothing to change; deploy it first (gpubox deploy)")
    return st


def plan_down(ctx: PlanContext) -> TargetPlan:
    """From the ledger alone, so `down --plan` works without credentials. The account and region come from the
    ledger header, and the apply pins them."""
    from gpubox.targets.sagemaker.teardown import down_requests

    dep = ctx.app.deployment
    st = _ledger_state(dep)
    last = state.last_plan(dep) or {}
    return TargetPlan(target_fields={"account": st.header["account"], "region": st.header["region"]},
                      requests=down_requests(st, dep), instance_type=last.get("instance_type"),
                      price_per_hour=last.get("price_per_hour", "unknown"), idle_tail="unknown")


def down_config(dep: str) -> AppConfig:
    """`down` after the app dir was moved or deleted: the ledger header, the index and plan.json hold everything
    plan_down needs, so teardown still works from the ledger (spec 8.3). `app` isn't hashed, so the ID stands in."""
    st = _ledger_state(dep)
    last = state.last_plan(dep) or {}
    return AppConfig(deployment=dep, app=dep, model=last.get("model", ""), revision=last.get("revision", ""),
                     template=last.get("template", "custom"), target=st.header.get("target", "sagemaker"),
                     region=st.header["region"])


def config_for(command: str, dep: str) -> AppConfig:
    """The config a re-render uses: gpubox.toml, or for `down` without one, the ledger (down_config)."""
    entry = state.get_deployment(dep) or {}
    toml = Path(entry["app_dir"]) / APP_FILE if entry.get("app_dir") else None
    if command == "down" and (toml is None or not toml.exists()):
        return down_config(dep)
    return load_app(app_dir(dep) / APP_FILE)


def _not_yet(what: str) -> GpuboxError:
```

- [ ] **Step 7: Plan `down` too.** Replace:

```python
    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        raise _not_yet(f"`{ctx.command}`")
```

with:

```python
    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        raise _not_yet(f"`{ctx.command}`")
```

- [ ] **Step 8: Replace the `teardown` stub.** Replace:

```python
    def teardown(self, plan: dict, approval, emit: Emitter) -> dict:
        raise _not_yet("teardown")
```

with:

```python
    def teardown(self, plan: dict, approval, emit: Emitter) -> dict:
        aws = self._approved(plan, approval, emit)
        from gpubox.targets.sagemaker.teardown import down
        return down(plan, emit, aws=aws)
```

- [ ] **Step 9: In `_approved`, re-render with `config_for`, so a `down` approved in `gpubox ui` works without gpubox.toml too.** Replace:

```python
            cfg = load_app(app_dir(dep) / APP_FILE)
            if plan.get("instance_type"):
```

with:

```python
            cfg = config_for(plan["command"], dep)                 # down falls back to the ledger (spec 8.3)
            if plan.get("instance_type"):
```

- [ ] **Step 10: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 226 passed, 0 failed.

- [ ] **Step 11: Replace the whole T2 deploy file `tests/aws/test_t2_deploy.py`**

```python
"""T2, library level: deploy the hero through SageMakerTarget with the approve_plan fixture (spec 9.1), serve a real
request, then `down`. Cost: one ml.c6i.xlarge ($0.204/h) for about 15 minutes, about $0.05; $0 for the refusal."""
import json

import pytest

from gpubox import state, targets
from gpubox.config import APP_FILE, load_app, load_user
from gpubox.errors import GpuboxError
from gpubox.events import FLOWS, read_events
from gpubox.invoke.sagemaker import invoke_deployment
from gpubox.ledger import Ledger
from tests.aws import t2 as harness


@pytest.mark.aws
def test_deploy_serves_then_down_leaves_nothing(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        result = sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert (result["deployment"], result["instance_type"]) == (dep, "ml.c6i.xlarge")
        done = [e["phase"] for e in read_events(state.events_path(dep)) if e["status"] == "succeeded" and e["phase"] != "state"]
        assert done == FLOWS["sagemaker-deploy"][2:]                       # stage-weights ... ready, in order
        live = sorted(r.resource_kind for r in Ledger(state.ledger_path(dep)).replay().live())
        assert live == ["alarm", "endpoint", "endpoint-config", "inference-component", "model", "scalable-target",
                        "scaling-policy", "scaling-policy"]
        spec = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert spec["Specification"].get("DataCacheConfig") == {"EnableCaching": True}, spec   # research change 26
        reply = invoke_deployment(dep, json.dumps(harness.HERO_BODY).encode(), route="/predict", user=load_user(),
                                  region=harness.REGION, account=harness.ACCOUNT)
        entities = json.loads(reply.body)["entities"]
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in entities), entities
        harness.assert_scaling_armed(t2.admin, dep)                     # min 0, max 1, the alarm on the wake policy
        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [] and rec["usd_upper_bound"] > 0
        assert {d["kind"] for d in rec["deleted"]} >= {"endpoint", "inference-component", "model", "bundle"}
        # The teardown order ran as planned in AWS (M0's reaper only ever removed the target first): the wake path,
        # then the IC and endpoint, then target tracking and the scalable target.
        deleted = [(r["resource_kind"], r["name"]) for r in Ledger(state.ledger_path(dep)).records()
                   if r["kind"] == "deleted"]
        assert deleted[:6] == [("alarm", f"gpubox-{dep}-wake-alarm"), ("scaling-policy", f"gpubox-{dep}-wake"),
                               ("inference-component", f"gpubox-{dep}"), ("endpoint", f"gpubox-{dep}"),
                               ("scaling-policy", f"gpubox-{dep}-tt"),
                               ("scalable-target", f"inference-component/gpubox-{dep}")], deleted
        assert json.loads(state.receipt_path(dep).read_text()) == rec
        assert t2.leftovers(dep, prefixes) == []
        again = harness.plan("down", app_dir)                              # down twice: nothing left to do
        assert sm.teardown(again, approve_plan(again), harness.emitter(dep))["receipt"]["deleted"] == []
    finally:
        assert t2.reap(dep, prefixes) == []


@pytest.mark.aws
def test_apply_refuses_a_changed_plan(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    doc = harness.plan("deploy", app_dir)
    prefixes = harness.blob_prefixes(doc)
    before = t2.leftovers(dep, prefixes)       # an earlier test's failure may have left the shared weights/ prefix
    try:
        approval = approve_plan(doc)
        code = app_dir / "app" / "deployment.py"
        code.write_text(code.read_text() + "\n# edited after approval\n")        # the bundle hash moves
        with pytest.raises(GpuboxError) as e:
            targets.get("sagemaker").apply(doc, approval, harness.emitter(dep))
        assert (e.value.code, e.value.exit_code) == ("plan-changed", 10)
        assert not state.ledger_path(dep).exists()                          # nothing was written, so nothing to delete
        assert t2.leftovers(dep, prefixes) == before                        # nothing created, nothing uploaded
        assert read_events(state.events_path(dep))[-1]["error"]["code"] == "plan-changed"
        assert load_app(app_dir / APP_FILE).deployment == dep
    finally:
        assert t2.reap(dep, prefixes) == []      # a regression that deploys anyway can't leave an endpoint billing
```

- [ ] **Step 12: Create the deploy child `tests/aws/deploy_child.py`**

```python
"""One approved deploy in its own process, so a test can SIGKILL it mid-apply: python -m tests.aws.deploy_child <dir>.
It approves the way the approve_plan fixture does (tests/conftest.py): consent.py in-process, no gpubox command."""
import sys
from pathlib import Path

from gpubox import consent, targets
from tests.aws import t2 as harness

doc = harness.plan("deploy", Path(sys.argv[1]))
consent.write_pending(doc)
approval = consent.approve(doc["deployment"], doc["plan_hash"], via="fixture")
targets.get("sagemaker").apply(doc, approval, harness.emitter(doc["deployment"]))
```

- [ ] **Step 13: Write the stuck-IC T2 test `tests/aws/test_t2_teardown.py`**

```python
"""T2: `down` while the IC is still Creating, after the deploy was SIGKILLed (spec 9.3 fault cases 1 and 2).
Cost: one ml.c6i.xlarge for about 10 minutes, about $0.04."""
import signal
import subprocess
import sys
import time

import pytest

from gpubox import state, targets
from gpubox.events import read_events
from gpubox.ledger import Ledger
from tests.aws import t2 as harness


@pytest.mark.aws
def test_down_while_ic_creating_deletes_the_endpoint_directly(t2, approve_plan):
    dep, app_dir = t2.init_hero("stuck")
    ic = f"gpubox-{dep}"
    child = subprocess.Popen([sys.executable, "-m", "tests.aws.deploy_child", str(app_dir)], cwd=harness.REPO,
                             env=t2.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    prefixes = ()
    try:
        ledger, deadline = Ledger(state.ledger_path(dep)), time.time() + 1800
        while time.time() < deadline:
            res = ledger.replay().resources.get(("inference-component", ic))
            if res and res.status == "created":
                break
            assert child.poll() is None, child.stdout.read().decode(errors="replace")[-3000:]
            time.sleep(3)
        child.send_signal(signal.SIGKILL)
        child.wait(30)
        before = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
        assert before["InferenceComponentStatus"] == "Creating"
        down = harness.plan("down", app_dir)
        prefixes = harness.blob_prefixes(down)
        assert [r["kind"] for r in down["resources"]] == ["inference-component", "endpoint", "endpoint-config", "model",
                                                          "log-group", "log-group", "bundle", "weights"]
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        stuck = [e for e in read_events(state.events_path(dep)) if e["phase"] == "down-delete" and e["status"] == "succeeded"]
        assert stuck[-1]["detail"]["stuck_ic"] is True
        assert rec["leftovers"] == [] and t2.leftovers(dep, prefixes) == []
    finally:
        if child.poll() is None:
            child.kill()
        assert t2.reap(dep, prefixes) == []
```

- [ ] **Step 14: Run the T2 tests**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_deploy.py tests/aws/test_t2_teardown.py -v`
Expected: 3 passed. The test deploys and invokes. The created IC reads back `DataCacheConfig {EnableCaching: true}`. The scaling wiring is right. Then `down` runs as the operator, under 0.6-draft's tag-scoped scaling statements. It removes every ledger resource, the log groups, and the unshared bundle and weights. It removes them in the order the ledger shows. First the wake alarm and wake policy. Then the IC and endpoint. Then target tracking and the scalable target. The receipt has no leftovers and a cost above $0. The reaper finds nothing. A second `down` deletes nothing and succeeds. The SIGKILL test finds the IC still Creating. `down` then deletes the endpoint directly (`down-delete` detail `stuck_ic: true`), and leaves nothing. M0 (f) took 119 s. An Updating IC takes the same path. `test_an_ic_that_refuses_deletes_goes_with_its_endpoint` pins that rule in T0, and this T2 run covers the Creating case. Cost: about 25 minutes of ml.c6i.xlarge in all, about $0.09.

SageMaker may refuse DeleteInferenceComponent while the scalable target is registered. Task 8 Step 19 would have shown it first. Then put `"tt-policy"` and `"scalable-target"` back before `"inference-component"` in `teardown.ORDER` and in `test_down_plan_is_the_ledger_in_teardown_order`. Keep the wake path first. Move the `tt-policy`/`scalable-target` loop in `down` to the end of `down-stop-billing`. Record the refusal in `docs/spikes/2026-10-11-m0-results.md` under (h). `left_billing` then reports "scale to zero isn't armed" for a `down` that stops after `down-stop-billing`. This order avoids that case.

- [ ] **Step 15: Commit**

```bash
git add src/gpubox/targets/sagemaker/receipt.py src/gpubox/targets/sagemaker/teardown.py src/gpubox/targets/sagemaker/target.py tests/unit/test_sagemaker_teardown.py tests/aws/test_t2_deploy.py tests/aws/deploy_child.py tests/aws/test_t2_teardown.py
git commit -m "M1a-B: down from the ledger: the wake path first, scale to zero last, the stuck-IC rule, shared-object S3 rule, sweep, receipt"
```

---

### Task 10: `stop`, `start`, `status` and logs

**Files:**
- Create: `src/gpubox/targets/sagemaker/lifecycle.py`, `src/gpubox/targets/sagemaker/status.py`, `tests/unit/test_sagemaker_lifecycle.py`, `tests/aws/test_t2_lifecycle.py`
- Modify: `src/gpubox/targets/sagemaker/render.py` (`lifecycle_requests`), `src/gpubox/targets/sagemaker/logs.py` (`fetch`, `lines`), `src/gpubox/targets/sagemaker/target.py` (`plan_lifecycle`, `apply` for stop and start, `status`)

**Interfaces:**
- Consumes:
  - Task 8 `apply.call`, `apply.record_plan`, `apply.smoke_request`, `apply.POLL_S`, `phases.*`. Task 6 `invoke.sagemaker.smoke`. Task 4 `aws.connect`, `aws.pin`. Part A `events.STATES`, `errors.redact`
- Produces:
  - `render.lifecycle_requests(dep, command, *, has_target) -> list[dict]`: `stop` = RegisterScalableTarget (min 0, max 0) then 0 copies. `start` = max 1 then 1 copy, in the order M0 (h) proved. Min stays 0, so scale to zero stays armed
  - `lifecycle.run(plan, emit, *, aws) -> {command, deployment, copies, seconds}`: it waits for InService before each IC update (M0 (g)). It skips a copy count the IC already has. It retries while Auto Scaling's own update runs. The deadlines are stop 15 min and start 60 min. `start` ends with `smoke`
  - `status.state_of(endpoint_status, ic_status, current, desired)` -> `not-deployed|creating|failed|scaled-to-zero|waking|serving|updating`. `status.status(dep) -> dict` is read-only. It makes its Describe calls inside `aws.reads`, and appends a `state` event only on change
  - `logs.fetch(aws, dep, start_ms, seen)`, `logs.lines(aws, dep, since_ms, *, follow, poll_s=5, overlap_ms=30000)`
  - `SageMakerTarget.plan` for `stop` and `start`, from the ledger with no AWS call. `start` refuses with `preflight`/`scaling-not-armed` when the deploy never armed scale to zero, because one copy would then bill with nothing to release it. Also `.apply` for them, and `.status(dep)`

- [ ] **Step 1: Write the failing test `tests/unit/test_sagemaker_lifecycle.py`**

```python
import pytest

from gpubox import state
from gpubox.config import AppConfig, UserConfig
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker.render import lifecycle_requests, validate
from gpubox.targets.sagemaker.status import state_of
from gpubox.targets.sagemaker.target import plan_lifecycle

DEP = "gliner2-base-v1-3fa9c2"


def test_stop_caps_the_target_then_sets_zero_copies():
    reqs = lifecycle_requests(DEP, "stop", has_target=True)
    validate(reqs)
    assert [(r["kind"], r["action"]) for r in reqs] == [("scalable-target", "update"), ("inference-component", "update")]
    assert (reqs[0]["request"]["MinCapacity"], reqs[0]["request"]["MaxCapacity"]) == (0, 0)
    assert reqs[1]["request"] == {"InferenceComponentName": f"gpubox-{DEP}", "DesiredRuntimeConfig": {"CopyCount": 0}}


def test_start_lifts_the_cap_and_keeps_scale_to_zero_armed():
    reqs = lifecycle_requests(DEP, "start", has_target=True)
    assert (reqs[0]["request"]["MinCapacity"], reqs[0]["request"]["MaxCapacity"]) == (0, 1)
    assert reqs[1]["request"]["DesiredRuntimeConfig"] == {"CopyCount": 1}
    assert [r["kind"] for r in lifecycle_requests(DEP, "start", has_target=False)] == ["inference-component"]
    with pytest.raises(ValueError):
        lifecycle_requests(DEP, "down", has_target=True)


@pytest.mark.parametrize("ep,ic,cur,want,expected", [
    (None, None, 0, 0, "not-deployed"),
    ("Creating", None, 0, 0, "creating"),
    ("InService", "Creating", 0, 1, "creating"),
    ("InService", "InService", 1, 1, "serving"),
    ("InService", "InService", 0, 0, "scaled-to-zero"),
    ("InService", "Updating", 0, 1, "waking"),
    ("InService", "Updating", 1, 0, "updating"),
    ("InService", "Failed", 0, 1, "failed"),
])
def test_state_of(ep, ic, cur, want, expected):
    assert state_of(ep, ic, cur, want) == expected


def test_start_refuses_a_deployment_whose_scale_to_zero_never_armed(gpubox_home):
    led = Ledger(state.ledger_path(DEP))
    led.append("header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1",
               plan_hash="0" * 64, command="deploy")
    for kind, name in [("endpoint", f"gpubox-{DEP}"), ("inference-component", f"gpubox-{DEP}")]:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)          # the deploy stopped before scaling-armed
    cfg = AppConfig(deployment=DEP, app="test", model="fastino/gliner2-base-v1", revision="", template="gliner2",
                    target="sagemaker", region="us-east-1")

    def ctx(command: str) -> PlanContext:
        return PlanContext(command=command, app=cfg, user=UserConfig(), region="us-east-1", detection=None)

    with pytest.raises(GpuboxError) as e:
        plan_lifecycle(ctx("start"))
    assert (e.value.code, e.value.exit_code) == ("scaling-not-armed", 10) and "gpubox down" in e.value.fix
    assert [r["kind"] for r in plan_lifecycle(ctx("stop")).requests] == ["inference-component"]   # 0 copies is safe
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_lifecycle.py -v`
Expected: an ERROR during collection: `ImportError: cannot import name 'lifecycle_requests'`.

- [ ] **Step 3: In `src/gpubox/targets/sagemaker/render.py`, add `lifecycle_requests` above `Live`.** Replace:

```python
@dataclass
class Live:
```

with:

```python
def lifecycle_requests(dep: str, command: str, *, has_target: bool) -> list[dict]:
    """`stop` caps the scalable target at 0 and sets 0 copies; `start` lifts the cap to 1 and asks for one copy
    (the order M0 (h) proved). Scale to zero stays armed: min copies stays 0."""
    if command not in ("stop", "start"):
        raise ValueError(command)
    n, copies = names(dep), 0 if command == "stop" else 1
    out = []
    if has_target:
        out.append(_entry("scalable-target", n["resource_id"], "application-autoscaling:RegisterScalableTarget",
                          {"ServiceNamespace": "sagemaker", "ResourceId": n["resource_id"], "ScalableDimension": DIM,
                           "MinCapacity": 0, "MaxCapacity": copies}, "update"))
    out.append(_entry("inference-component", n["ic"], "sagemaker:UpdateInferenceComponentRuntimeConfig",
                      {"InferenceComponentName": n["ic"], "DesiredRuntimeConfig": {"CopyCount": copies}}, "update"))
    return out


@dataclass
class Live:
```

- [ ] **Step 4: Create `src/gpubox/targets/sagemaker/lifecycle.py`**

```python
"""`gpubox stop` and `gpubox start` for SageMaker (spec section 4, Idle), after consent only.

After any copy-count change the IC is Updating and refuses further updates until it's InService again (M0 (g)
and (h)), so every step waits for InService before its next call. M0 (h) measured stop at 159 s and start at 217 s.
"""
from __future__ import annotations

import time

from botocore.exceptions import ClientError

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.invoke.sagemaker import Endpoint, smoke
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.apply import POLL_S, call, record_plan, smoke_request
from gpubox.targets.sagemaker.phases import FIX, Phases, Ticker, emit_state
from gpubox.targets.sagemaker.resources import describe

DEADLINE_S = {"stop": 900, "start": 3600}   # start may wait for a new instance: 6.1 min on CPU (M0 (b)), 27 min on g6 (M0 (e))
BUSY = ("in-progress", "in progress", "IN_PROGRESS", "while it is in state", "ConcurrentUpdate")


def settle(aws, ic: str, deadline: float) -> dict:
    while True:
        d = describe(aws, "inference-component", ic)
        if d is None:
            raise GpuboxError("preflight", "not-deployed", "the inference component is gone", "run gpubox deploy")
        if d["InferenceComponentStatus"] == "InService":
            return d
        if d["InferenceComponentStatus"] == "Failed":
            raise GpuboxError("capacity", "ic-failed", f"the inference component failed: {d.get('FailureReason', '')}",
                              FIX["capacity"])
        if time.monotonic() > deadline:
            raise GpuboxError("capacity", "timeout", "the inference component didn't settle in time", FIX["capacity"])
        time.sleep(POLL_S)


def update_ic(aws, req: dict, deadline: float) -> None:
    """UpdateInferenceComponentRuntimeConfig, retried while Application Auto Scaling's own update is in progress.
    Skipped when the IC already has that copy count (capping the target at 0 may have scaled it in already)."""
    want = req["request"]["DesiredRuntimeConfig"]["CopyCount"]
    while True:
        rc = settle(aws, req["name"], deadline)["RuntimeConfig"]
        if rc.get("CurrentCopyCount") == want and rc.get("DesiredCopyCount", want) == want:
            return
        try:
            call(aws, req)
            return
        except ClientError as e:
            text = f"{e.response.get('Error', {}).get('Code', '')} {e.response.get('Error', {}).get('Message', '')}"
            if not any(m in text for m in BUSY) or time.monotonic() > deadline:
                raise
            time.sleep(POLL_S)


def wait_copies(aws, ic: str, want: int, deadline: float, phases: Phases, phase: str) -> None:
    t0, tick = time.monotonic(), Ticker()
    while True:
        d = settle(aws, ic, deadline)
        if d["RuntimeConfig"].get("CurrentCopyCount", 0) == want:
            return
        if time.monotonic() > deadline:
            raise GpuboxError("capacity", "timeout", f"the inference component didn't reach {want} copies in time",
                              FIX["capacity"])
        if tick():
            phases.progress(phase, f"waiting for {want} copies, {(time.monotonic() - t0) / 60:.0f} min")
        time.sleep(POLL_S)


def run(plan: dict, emit, *, aws) -> dict:
    dep, command = plan["deployment"], plan["command"]
    n, want = render.names(dep), 0 if command == "stop" else 1
    record_plan(Ledger(state.ledger_path(dep)), plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    phases, t0 = Phases(emit), time.monotonic()
    deadline = t0 + DEADLINE_S[command]
    with phases.run(command) as out:
        settle(aws, n["ic"], deadline)
        for r in plan["requests"]:
            if r["kind"] == "inference-component":
                update_ic(aws, r, deadline)
            else:
                call(aws, r)
        wait_copies(aws, n["ic"], want, deadline, phases, command)
        out.update(seconds=round(time.monotonic() - t0, 1), copies=want)
    if command == "start":
        body, route = smoke_request(plan["template"])
        with phases.run("smoke") as out:
            out.update(smoke(aws, Endpoint(n["endpoint"], n["ic"]), body, route=route))
    new = "scaled-to-zero" if command == "stop" else "serving"
    state.update_deployment(dep, state=new)
    emit_state(emit, dep, new)
    return {"command": command, "deployment": dep, "copies": want, "seconds": round(time.monotonic() - t0, 1)}
```

- [ ] **Step 5: Create `src/gpubox/targets/sagemaker/status.py`**

```python
"""`gpubox status` for SageMaker: read-only Describe calls, and a `state` event only when the state changed."""
from __future__ import annotations

from gpubox import state
from gpubox.config import load_user
from gpubox.events import STATES, Emitter
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import connect, pin, reads
from gpubox.targets.sagemaker.phases import emit_state
from gpubox.targets.sagemaker.resources import describe


def state_of(endpoint_status: str | None, ic_status: str | None, current: int, desired: int) -> str:
    if endpoint_status is None and ic_status is None:
        return "not-deployed"
    if "Failed" in (endpoint_status, ic_status):
        return "failed"
    if ic_status is None or "Creating" in (endpoint_status, ic_status):
        return "creating"
    if current == 0:
        return "waking" if desired > 0 else "scaled-to-zero"
    if ic_status == "InService" and desired == current:
        return "serving"
    return "updating"


def status(dep: str) -> dict:
    entry = state.get_deployment(dep) or {}
    doc = {"v": 1, "deployment": dep, "target": "sagemaker", "state": entry.get("state", "initialized")}
    header = Ledger(state.ledger_path(dep)).replay().header
    if header is None or doc["state"] == "deleted":
        return doc
    aws = connect(load_user(), region=header["region"], deployment=dep, write=False)
    pin(aws, header["account"], header["region"])
    n, last = render.names(dep), state.last_plan(dep) or {}
    with reads("describe this deployment's endpoint, inference component and wake alarm"):
        ep, ic = describe(aws, "endpoint", n["endpoint"]), describe(aws, "inference-component", n["ic"])
        armed = describe(aws, "alarm", n["alarm"]) is not None
    rc = (ic or {}).get("RuntimeConfig", {})
    variant = ((ep or {}).get("ProductionVariants") or [{}])[0]
    now = state_of((ep or {}).get("EndpointStatus"), (ic or {}).get("InferenceComponentStatus"),
                   rc.get("CurrentCopyCount", 0), rc.get("DesiredCopyCount", 0))
    doc.update(state=now, account=header["account"], region=header["region"],
               instance_type=last.get("instance_type"), price_per_hour=last.get("price_per_hour", "unknown"),
               endpoint_status=(ep or {}).get("EndpointStatus"), ic_status=(ic or {}).get("InferenceComponentStatus"),
               copies={"current": rc.get("CurrentCopyCount", 0), "desired": rc.get("DesiredCopyCount", 0)},
               instances={"current": variant.get("CurrentInstanceCount", 0), "desired": variant.get("DesiredInstanceCount", 0)},
               scaling_armed=armed)
    if now in STATES:
        emit_state(Emitter(dep, path=state.events_path(dep), json_out=False, echo=False), dep, now)
    state.update_deployment(dep, state=now)
    return doc
```

- [ ] **Step 6: In `src/gpubox/targets/sagemaker/logs.py`, import `time`.** Replace:

```python
from __future__ import annotations

from botocore.exceptions import ClientError
```

with:

```python
from __future__ import annotations

import time

from botocore.exceptions import ClientError
```

- [ ] **Step 7: Append `fetch` and `lines`**

```python
def fetch(aws, dep: str, start_ms: int, seen: set[str]) -> list[dict]:
    """New lines from both log groups since start_ms, oldest first, each redacted. `seen` dedupes by eventId."""
    logs, out = aws.client("logs"), []
    for source, group in zip(("endpoint", "ic"), names(dep)["log_groups"]):
        kw = {"logGroupName": group, "startTime": start_ms}
        while True:
            try:
                page = logs.filter_log_events(**kw)
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
                    break
                raise
            for e in page["events"]:
                if e["eventId"] not in seen:
                    seen.add(e["eventId"])
                    out.append({"ms": e["timestamp"], "source": source, "message": redact(e["message"].rstrip())})
            if not page.get("nextToken"):
                break
            kw["nextToken"] = page["nextToken"]
    return sorted(out, key=lambda x: x["ms"])


def lines(aws, dep: str, since_ms: int, *, follow: bool, poll_s: float = 5.0, overlap_ms: int = 30_000):
    """Yield log lines; with follow, keep polling (with a cursor overlap, since CloudWatch indexes late)."""
    seen: set[str] = set()
    cursor = since_ms
    while True:
        batch = fetch(aws, dep, cursor, seen)
        yield from batch
        if not follow:
            return
        if batch:
            cursor = max(cursor, batch[-1]["ms"] - overlap_ms)
        time.sleep(poll_s)
```

- [ ] **Step 8: In `src/gpubox/targets/sagemaker/target.py`, add `plan_lifecycle` above `_not_yet`.** Replace:

```python
def _not_yet(what: str) -> GpuboxError:
```

with:

```python
def plan_lifecycle(ctx: PlanContext) -> TargetPlan:
    """From the ledger alone (no AWS call, like plan_down)."""
    dep = ctx.app.deployment
    st = _ledger_state(dep)
    n = render.names(dep)
    live = {(r.resource_kind, r.name) for r in st.live()}
    if ("inference-component", n["ic"]) not in live:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has no inference component", "run gpubox deploy")
    has_target = ("scalable-target", n["resource_id"]) in live
    if ctx.command == "start" and not has_target:      # one copy would bill with nothing to scale it back to zero
        raise GpuboxError("preflight", "scaling-not-armed",
                          f"{dep}'s scale to zero isn't armed (its deploy stopped before scaling-armed)",
                          "run gpubox deploy to finish it, or gpubox down")
    last = state.last_plan(dep) or {}
    return TargetPlan(target_fields={"account": st.header["account"], "region": st.header["region"]},
                      requests=render.lifecycle_requests(dep, ctx.command, has_target=has_target),
                      instance_type=last.get("instance_type"), price_per_hour=last.get("price_per_hour", "unknown"),
                      idle_tail="unknown")


def _not_yet(what: str) -> GpuboxError:
```

- [ ] **Step 9: Plan `stop` and `start`.** Replace:

```python
    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        raise _not_yet(f"`{ctx.command}`")
```

with:

```python
    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        if ctx.command in ("stop", "start"):
            return plan_lifecycle(ctx)
        raise _not_yet(f"`{ctx.command}`")
```

- [ ] **Step 10: Apply them, and wire `status`.** Replace:

```python
        if plan["command"] == "deploy":
            from gpubox.targets.sagemaker.apply import deploy
            return deploy(plan, emit, aws=aws, app_dir=app_dir(plan["deployment"]))
        raise _not_yet(f"`{plan['command']}`")

    def status(self, deployment: str) -> dict:
        raise _not_yet("status")
```

with:

```python
        if plan["command"] == "deploy":
            from gpubox.targets.sagemaker.apply import deploy
            return deploy(plan, emit, aws=aws, app_dir=app_dir(plan["deployment"]))
        if plan["command"] in ("stop", "start"):
            from gpubox.targets.sagemaker.lifecycle import run
            return run(plan, emit, aws=aws)
        raise _not_yet(f"`{plan['command']}`")

    def status(self, deployment: str) -> dict:
        from gpubox.targets.sagemaker.status import status
        return status(deployment)
```

- [ ] **Step 11: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 237 passed, 0 failed.

- [ ] **Step 12: Write the T2 lifecycle test `tests/aws/test_t2_lifecycle.py`**

```python
"""T2: stop, then invoke must be refused without waking anything, even with scale to zero armed; a raw call at zero
copies wakes the deployment through the wake alarm (the spec 9.3 wake step, on the Ray CPU family); then start
serves again (spec section 4, Idle). Cost: one ml.c6i.xlarge for about 45 minutes, about $0.15."""
import json
import time
from datetime import datetime, timezone

import pytest
from botocore.exceptions import ClientError

from gpubox import targets
from gpubox.config import load_user
from gpubox.errors import GpuboxError
from gpubox.invoke.sagemaker import invoke_deployment
from tests.aws import t2 as harness

DIM = "sagemaker:inference-component:DesiredCopyCount"


def _invoke(dep: str) -> dict:
    reply = invoke_deployment(dep, json.dumps(harness.HERO_BODY).encode(), route="/predict", user=load_user(),
                              region=harness.REGION, account=harness.ACCOUNT)
    return json.loads(reply.body)


def _copies(t2, ic: str) -> dict:
    rc = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic)["RuntimeConfig"]
    return {"current": rc.get("CurrentCopyCount", 0), "desired": rc.get("DesiredCopyCount", 0)}


def _raw(t2, dep: str) -> dict:
    """A user's own boto3 snippet: InvokeEndpoint with no zero-copy check, so at 0 copies it fires the wake alarm."""
    return t2.admin.client("sagemaker-runtime").invoke_endpoint(
        EndpointName=f"gpubox-{dep}", InferenceComponentName=f"gpubox-{dep}", ContentType="application/json",
        CustomAttributes="route=/predict", Body=json.dumps(harness.HERO_BODY).encode())


@pytest.mark.aws
def test_stop_refuses_invoke_without_waking_then_start_serves(t2, approve_plan):
    dep, app_dir = t2.init_hero("life")
    ic, alarm = f"gpubox-{dep}", f"gpubox-{dep}-wake-alarm"
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert sm.status(dep)["state"] == "serving"
        stop = harness.plan("stop", app_dir)
        assert [(r["kind"], r["action"]) for r in stop["resources"]] == [("scalable-target", "update"),
                                                                         ("inference-component", "update")]
        assert sm.apply(stop, approve_plan(stop), harness.emitter(dep))["copies"] == 0
        assert sm.status(dep)["state"] == "scaled-to-zero"
        with pytest.raises(GpuboxError) as e:
            _invoke(dep)
        assert (e.value.code, e.value.exit_code) == ("zero-copies", 15) and "gpubox start" in e.value.fix

        # Review Focus 3. `stop` capped the target at max 0, where no wake can happen at all, so re-arm the idle
        # state (min 0, max 1, as after an idle scale-in) on this test's own resource. Here a stray InvokeEndpoint
        # would wake the deployment (M0 (b)); gpubox's refused invoke must send none.
        t2.admin.client("application-autoscaling").register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=f"inference-component/{ic}", ScalableDimension=DIM,
            MinCapacity=0, MaxCapacity=1)
        t_inv = datetime.now(timezone.utc)
        with pytest.raises(GpuboxError) as e:
            _invoke(dep)
        assert e.value.code == "zero-copies"
        time.sleep(300)               # the alarm is Sum >= 1 over one 60 s period: a sent call would have fired it
        assert _copies(t2, ic)["desired"] == 0
        cw = t2.admin.client("cloudwatch")
        history = cw.describe_alarm_history(AlarmName=alarm, HistoryItemType="StateUpdate",
                                            StartDate=t_inv)["AlarmHistoryItems"]
        assert not any("to ALARM" in h["HistorySummary"] for h in history), history
        points = cw.get_metric_statistics(Namespace="AWS/SageMaker", MetricName="NoCapacityInvocationFailures",
                                          Dimensions=[{"Name": "InferenceComponentName", "Value": ic}],
                                          StartTime=t_inv, EndTime=datetime.now(timezone.utc), Period=60,
                                          Statistics=["Sum"])["Datapoints"]
        assert all(p["Sum"] == 0 for p in points), points

        # The wake step (spec 9.3), once for the Ray CPU family: a raw InvokeEndpoint at 0 copies gets 400 "has no
        # capacity", and the wake alarm gpubox armed brings a copy back.
        with pytest.raises(ClientError) as raw:
            _raw(t2, dep)
        assert raw.value.response["ResponseMetadata"]["HTTPStatusCode"] == 400
        assert "has no capacity" in raw.value.response["Error"]["Message"]
        t_wake = time.time()
        while _copies(t2, ic)["current"] < 1 and time.time() - t_wake < 1800:
            time.sleep(20)
        assert _copies(t2, ic)["current"] == 1, "the wake alarm didn't bring a copy back within 30 min"
        for _ in range(10):                            # a fresh copy can answer 424 loading for a moment (M0 (d))
            try:
                entities = json.loads(_raw(t2, dep)["Body"].read())["entities"]
                break
            except ClientError as err:
                if "loading" not in err.response["Error"]["Message"]:
                    raise
                time.sleep(20)
        else:
            pytest.fail("the woken copy kept answering loading for 200 s")
        assert any(x["label"] == "person" for x in entities), entities

        stop = harness.plan("stop", app_dir)                 # back to 0 copies, so `start` runs from zero
        assert sm.apply(stop, approve_plan(stop), harness.emitter(dep))["copies"] == 0
        start = harness.plan("start", app_dir)
        assert sm.apply(start, approve_plan(start), harness.emitter(dep))["copies"] == 1
        assert sm.status(dep)["state"] == "serving"
        assert any(x["label"] == "person" for x in _invoke(dep)["entities"])
        down = harness.plan("down", app_dir)
        assert sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]["leftovers"] == []
        assert t2.leftovers(dep, prefixes) == []
    finally:
        assert t2.reap(dep, prefixes) == []
```

- [ ] **Step 13: Run the T2 test**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_lifecycle.py -v`
Expected: 1 passed. `status` says serving. `stop` reaches 0 copies (159 s in M0 (h)), and `status` says scaled-to-zero. `invoke` fails `zero-copies` (exit 15). With scale to zero re-armed (min 0, max 1), a second `invoke` also fails `zero-copies` and calls no InvokeEndpoint. 5 minutes later desired copies are still 0. The alarm history has no transition to ALARM. `NoCapacityInvocationFailures` has no datapoint above 0. A raw InvokeEndpoint then gets 400 "has no capacity". The wake alarm brings a copy back (41 s with the instance still there in M0 (g), 364 s from 0 instances in M0 (b)). A retried raw call then serves. A second `stop` returns to 0 copies. `start` reaches 1 copy (217 s in M0 (h)) and smokes. A real call serves. `down` leaves nothing. Cost: one ml.c6i.xlarge for about 45 minutes, about $0.15.

- [ ] **Step 14: Commit**

```bash
git add src/gpubox/targets/sagemaker/render.py src/gpubox/targets/sagemaker/lifecycle.py src/gpubox/targets/sagemaker/status.py src/gpubox/targets/sagemaker/logs.py src/gpubox/targets/sagemaker/target.py tests/unit/test_sagemaker_lifecycle.py tests/aws/test_t2_lifecycle.py
git commit -m "M1a-B: stop and start (InService between updates), status with state events, CloudWatch log reader"
```

---

### Task 11: Wire the CLI: deploy, invoke, status, logs, stop, start, down, bootstrap

Gated commands all go through one path. It resolves the deployment, and never guesses. It takes the apply lock. It plans through `targets.make_plan`. It calls `consent.gate`, which gives a TTY prompt, or `needs-approval` and a pending plan. It asks for the MFA code when `mfa_serial` is set. Then it calls `Target.apply` in this process, or `Target.teardown` for `down`.

**Files:**
- Modify: `src/gpubox/cli.py` (docstring and imports, `MILESTONE` keeps only unbuilt commands, replace everything from `def _plan(` to just before `@idle_app.command("on")`), `src/gpubox/targets/sagemaker/logs.py` (`read`), `src/gpubox/events.py` (`status`, `invoke`, `bootstrap-print` and `bootstrap-status` document schemas), `tests/local/test_cli_scaffold.py` (two Part A stub tests now use commands that are still stubs), `tests/local/test_cli_sagemaker.py` (replace the whole file)
- Create: `src/gpubox/targets/sagemaker/bootstrap.py`, `tests/unit/test_bootstrap_print.py`, `tests/aws/test_t2_bootstrap.py`

**Interfaces:**
- Consumes:
  - Part A `cli.handle`, `cli.Run`, `cli.Globals`, `cli.with_globals`, `cli.print_json`, `cli._init`, `cli.stub`, `cli.not_built`, `cli.MUTATING`. `state.resolve_deployment(..., gated=)`. `consent.gate`, `consent.ApplyLock`. `events.Emitter.result`, `validate_doc`. `plan.public_view`
  - Task 8 `targets.make_plan`. Task 6 `invoke.sagemaker.check_body`, `invoke_deployment`. Task 10 `logs.lines`
- Produces:
  - `gpubox deploy [<model-id>] [--instance-type]` (reuses the app dir `init` wrote for the same model), `stop`, `start`, `down` (consent-gated, and `--json` streams events, then one `result` line), and `down --plan` (read-only, from the ledger)
  - gated commands refuse `--profile` (usage, exit 2), so an approval in `gpubox ui` applies as the same identity
  - `down` and `down --plan` work after the app dir is gone: `_app_config(run, gated=, command="down")` falls back to `target.down_config` (the ledger header, the index and `plan.json`), so `gpubox down -d <id>` still tears down (spec 8.3)
  - `_gated` writes one terminal `failed` event (the command's `TERMINAL_PHASE`) for any apply failure no event carries yet. Those are an unmarked `GpuboxError`, an internal error with its traceback ID (which `handle` then reuses), or Ctrl-C as class `internal`, code `interrupted`. With MFA it passes the TTY prompt as `Approval.mfa_prompt`, so a long wait can renew the role session
  - `logs.read` runs its CloudWatch reads inside `aws.reads`
  - `gpubox invoke --data <json> | --file <path> [--route]`: it checks the body before any AWS call. JSON replies print as is, or as the `invoke` document with `--json`
  - `gpubox status`, `gpubox logs [--follow] [--since]` (default the last hour), `gpubox bootstrap print`, `gpubox bootstrap status`. `gpubox ui` prints each live deployment's playground URL
  - `bootstrap.principal_arn(caller_arn)`, `bootstrap.print_doc(...)`, `bootstrap.render_text(doc)`, `bootstrap.print_doc_for(user, *, profile, region)`, `bootstrap.status_doc_for(...)`
  - `events.DOC_SCHEMAS` gains `status`, `invoke`, `bootstrap-print`, `bootstrap-status`
  - `cli._app_config`, `cli._make_plan`, `cli._gated`, `cli._done`, `cli._print_plan`, `cli._existing_app`

- [ ] **Step 1: Replace the whole CLI test file `tests/local/test_cli_sagemaker.py`**

```python
"""The SageMaker commands' local paths: everything here stops before any AWS call (T0)."""
import json
import shutil

from typer.testing import CliRunner

from gpubox import consent
from gpubox.cli import app
from gpubox.events import read_events, validate_doc, validate_event
from gpubox import state
from gpubox.ledger import Ledger

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def blank(home, tmp_path, name="my-app"):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / name), "--json")
    assert r.exit_code == 0, r.stderr
    return json.loads(r.stdout)["deployment"], tmp_path / name


def test_status_before_any_deploy_needs_no_aws(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "status", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert (doc["deployment"], doc["state"]) == (dep, "initialized")


def test_down_plan_before_any_deploy_is_not_deployed(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "down", "--plan", "--dir", str(d), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert (doc["command"], doc["deployment"], doc["error"]["code"]) == ("down --plan", dep, "not-deployed")


def test_down_plan_works_from_the_ledger_after_the_app_dir_is_gone(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    ledger = Ledger(state.ledger_path(dep))                 # written the way apply writes it
    ledger.append("header", deployment=dep, target="sagemaker", account="123456789012", region="us-east-1",
                  plan_hash="0" * 64, command="deploy")
    ledger.append("intent", resource_kind="endpoint", name=f"gpubox-{dep}")
    ledger.append("created", resource_kind="endpoint", name=f"gpubox-{dep}")
    shutil.rmtree(d)                                        # the user moved or deleted the app dir
    r = run(gpubox_home, "down", "--plan", "-d", dep, "--json")
    assert r.exit_code == 0, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert (doc["command"], doc["deployment"], doc["account"], doc["region"]) == ("down", dep, "123456789012", "us-east-1")
    assert [(x["kind"], x["action"]) for x in doc["resources"]] == [("endpoint", "delete"), ("log-group", "delete"),
                                                                    ("log-group", "delete")]


def test_stop_before_any_deploy_is_not_deployed_and_ends_with_a_result(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "stop", "--dir", str(d), "--json")
    assert r.exit_code == 10
    lines = [json.loads(x) for x in r.stdout.splitlines()]
    for e in lines:
        validate_event(e)
    assert [(e["phase"], e["status"]) for e in lines] == [("plan", "started"), ("plan", "failed"), ("result", "failed")]
    assert lines[-1]["error"]["code"] == "not-deployed"
    assert [e["detail"]["command"] for e in read_events(state.events_path(dep))] == ["stop", "stop"]


def test_deploy_of_a_blank_app_stops_in_plan(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "deploy", "--dir", str(d), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "template-unavailable"


def test_gated_commands_report_a_running_apply(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    with consent.ApplyLock(dep):                      # as if gpubox ui were applying this deployment's plan
        r = run(gpubox_home, "stop", "--dir", str(d), "--json")
    assert r.exit_code == 10
    last = json.loads(r.stdout.splitlines()[-1])
    assert last["error"]["code"] == "applying" and "events --follow" in last["error"]["fix"]


def test_invoke_checks_its_body_before_any_aws_call(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    assert run(gpubox_home, "invoke", "--dir", str(d)).exit_code == 2
    assert run(gpubox_home, "invoke", "--dir", str(d), "--data", "{}", "--file", str(d / "gpubox.toml")).exit_code == 2
    for body in ("{nope", "[1, 2]"):                   # not JSON; not the custom template's object
        r = run(gpubox_home, "invoke", "--dir", str(d), "--data", body, "--json")
        assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body"


def test_init_renders_the_hero_app(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "--blank", "--template", "gliner2", "--dir", str(tmp_path / "g"), "--json")
    assert r.exit_code == 0, r.stderr
    app_dir = tmp_path / "g" / "app"
    assert sorted(p.relative_to(app_dir).as_posix() for p in app_dir.rglob("*") if p.is_file()) == [
        "code/requirements.txt", "config.yaml", "deployment.py"]


def test_gated_commands_take_the_profile_from_config_only(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "stop", "--dir", str(d), "--profile", "other")
    assert r.exit_code == 2 and "--profile" in r.stderr
```

- [ ] **Step 2: Write the failing unit test `tests/unit/test_bootstrap_print.py`**

```python
from pathlib import Path

from gpubox.events import validate_doc
from gpubox.targets.sagemaker.bootstrap import principal_arn, print_doc, render_text


def test_an_assumed_role_session_trusts_its_role():
    arn = "arn:aws:sts::<account-id>:assumed-role/<admin-role>/me@EXAMPLE"
    assert principal_arn(arn) == "arn:aws:iam::<account-id>:role/<admin-role>"
    assert principal_arn("arn:aws:iam::123456789012:user/alice") == "arn:aws:iam::123456789012:user/alice"


def test_print_doc_has_the_stack_command_quotas_and_profile():
    doc = print_doc(account="123456789012", region="us-east-1", caller_arn="arn:aws:iam::123456789012:user/alice",
                    profile="work", stack="gpubox", mfa_serial="")
    validate_doc("bootstrap-print", doc)
    cmd = doc["commands"][0]
    assert cmd.startswith("aws cloudformation deploy --template-file ") and "--capabilities CAPABILITY_NAMED_IAM" in cmd
    assert "DeployPrincipals=arn:aws:iam::123456789012:user/alice" in cmd and "RequireMfa=false" in cmd
    assert Path(doc["template"]).name == "gpubox.yaml" and Path(doc["template"]).exists()
    assert [q["quota_code"] for q in doc["quota_requests"]] == ["L-28FF72CA", "L-9A5FC4CF", "L-D470D954"]
    assert doc["aws_config_profile"] == ("[profile gpubox]\nrole_arn = arn:aws:iam::123456789012:role/gpubox\n"
                                         "source_profile = work\nregion = us-east-1\n")
    assert "request-service-quota-increase" in render_text(doc)


def test_mfa_shows_in_the_stack_and_the_profile():
    doc = print_doc(account="123456789012", region="us-east-1", caller_arn="arn:aws:iam::123456789012:user/alice",
                    profile=None, stack="gpubox", mfa_serial="arn:aws:iam::123456789012:mfa/alice")
    assert "RequireMfa=true" in doc["commands"][0]
    assert doc["aws_config_profile"].endswith("mfa_serial = arn:aws:iam::123456789012:mfa/alice\n")
```

- [ ] **Step 3: In `tests/local/test_cli_scaffold.py`, `status` is wired now. `doctor` is still a stub.** Replace:

```python
def test_read_only_command_uses_the_only_deployment(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "status", "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["deployment"] == DEP and doc["error"]["code"] == "not-implemented" and "M1a part B" in doc["error"]["fix"]
```

with:

```python
def test_read_only_command_uses_the_only_deployment(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "status", "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert (doc["deployment"], doc["state"]) == (DEP, "initialized")       # nothing deployed: no AWS call


def test_unbuilt_commands_name_their_milestone(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed(DEP)
    r = run(gpubox_home, "doctor", "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert doc["error"]["code"] == "not-implemented" and "M1b" in doc["error"]["fix"]
```

- [ ] **Step 4: In `test_mutating_stub_ends_with_a_result_event`, use `idle on` (M1b), since `stop` is wired.** Replace:

```python
    r = run(gpubox_home, "stop", "-d", DEP, "--json")
```

with:

```python
    r = run(gpubox_home, "idle", "on", "-d", DEP, "--json")
```

- [ ] **Step 5: Run them to see them fail**

Run: `uv run --group dev pytest tests/local/test_cli_sagemaker.py tests/unit/test_bootstrap_print.py tests/local/test_cli_scaffold.py -v`
Expected: an ERROR during collection: `ModuleNotFoundError: No module named 'gpubox.targets.sagemaker.bootstrap'`. (Run alone, the CLI tests fail too: `status` and `stop` are stubs.)

- [ ] **Step 6: In `src/gpubox/cli.py`, update the docstring and import `dataclasses`.** Replace:

```python
"""The gpubox CLI (interfaces doc section 1).

Every command maps errors to the interfaces doc's exit codes. Part A wires init, plan, ls, events and ui. The
others resolve their deployment exactly as they will (consent-gated ones never guess), then exit
preflight/not-implemented, naming the milestone that ships them.
"""
import contextlib
import functools
```

with:

```python
"""The gpubox CLI (interfaces doc section 1).

Every command maps errors to the interfaces doc's exit codes. M1a wires init, plan, deploy, invoke, ls, status,
logs, events, stop, start, down, ui and bootstrap. The others resolve their deployment exactly as they will
(consent-gated ones never guess), then exit preflight/not-implemented, naming the milestone that ships them.
"""
import contextlib
import dataclasses
import functools
```

- [ ] **Step 7: Drop the imports that move into `targets.make_plan`, and import `TERMINAL_PHASE` for `_gated`.** Replace:

```python
from gpubox.events import follow, now_ts, parse_since, read_events, render, until_terminal
from gpubox.plan import build_plan, public_view
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import allowlist
```

with:

```python
from gpubox.events import TERMINAL_PHASE, follow, now_ts, parse_since, read_events, render, until_terminal
from gpubox.plan import public_view
from gpubox.targets.sagemaker import allowlist
```

- [ ] **Step 8: Keep only the unbuilt commands in `MILESTONE`.** Replace:

```python
MILESTONE = {"deploy": "M1a part B", "invoke": "M1a part B", "status": "M1a part B", "logs": "M1a part B",
             "stop": "M1a part B", "start": "M1a part B", "down": "M1a part B", "bootstrap print": "M1a part B",
             "bootstrap status": "M1a part B", "idle on": "M1b", "idle off": "M1b",
             "doctor": "M1b", "skills install": "M3", "help": "M3", "key rotate": "M4"}
```

with:

```python
MILESTONE = {"idle on": "M1b", "idle off": "M1b", "doctor": "M1b", "skills install": "M3", "help": "M3", "key rotate": "M4"}
```

- [ ] **Step 9: Rename the section comment. Then let `handle` reuse a traceback ID that `_gated` already wrote to the events (one ID per bug, in the event and on stderr).** Replace:

```python
# ---- stubs until Task 12 or a later milestone -------------------------------------------------------------
```

with:

```python
# ---- deployment commands ------------------------------------------------------------------------------------
```

Then replace:

```python
    except Exception as e:  # a bug: exit 1 with a traceback ID, and never secrets
        tb_id, err = internal_error(e)
```

with:

```python
    except Exception as e:  # a bug: exit 1 with a traceback ID, and never secrets
        tb_id, err = getattr(e, "gpubox_internal", None) or internal_error(e)   # _gated may have emitted it already
```

- [ ] **Step 10: In `src/gpubox/cli.py`, replace everything from `def _plan(run: Run, on: Optional[str], instance_type: Optional[str]) -> dict:` down to (not including) `@idle_app.command("on")` with:**

```python
def _app_config(run: Run, *, gated: bool, command: Optional[str] = None) -> tuple[state.Resolved, AppConfig]:
    g = run.g
    res = state.resolve_deployment(g.deployment, g.dir, gated=gated)
    run.deployment = res.deployment
    if command == "down" and (res.app_dir is None or not (res.app_dir / APP_FILE).exists()):
        from gpubox.targets.sagemaker.target import down_config     # teardown always works from the ledger (spec 8.3)
        return res, down_config(res.deployment)
    if res.app_dir is None:
        raise GpuboxError("preflight", "bad-config", f"{res.deployment} has no app directory in the index",
                          "re-run gpubox init")
    cfg = load_app(res.app_dir / APP_FILE)
    if cfg.deployment != res.deployment:
        raise GpuboxError("preflight", "bad-config", f"{res.app_dir / APP_FILE} belongs to {cfg.deployment}, not {res.deployment}",
                          "pass the matching -d or --dir")
    return res, cfg


def _make_plan(run: Run, cfg: AppConfig, command: str, em: Optional[Emitter],
               instance_type: Optional[str] = None) -> dict:
    """The full plan document, with `plan` events when `em` is given. A failure is emitted, then raised."""
    g = run.g
    if em:
        em.emit("plan", "started", {"command": command})
    try:
        if instance_type is not None:
            if cfg.target != "sagemaker" or instance_type not in allowlist.load():
                raise GpuboxError("preflight", "instance-not-allowed",
                                  f"{instance_type} is not an allowlisted {cfg.target} instance type",
                                  f"use one of: {', '.join(allowlist.load())}")
            cfg.instance_type = instance_type
        user = load_user()
        doc = targets.make_plan(command, cfg, user, region=resolve_region(g.region, cfg, user), profile=g.profile,
                                context=g.context, namespace=g.namespace)
    except GpuboxError as e:
        if em:
            em.emit("plan", "failed", {"command": command}, error=e)
        raise
    if em:
        em.emit("plan", "succeeded", {"command": command, "plan_hash": doc["plan_hash"], "resources": len(doc["resources"])})
    return doc


def _plan(run: Run, on: Optional[str], instance_type: Optional[str]) -> dict:
    g = run.g
    res, cfg = _app_config(run, gated=False)
    if on is not None and on != cfg.target:
        raise UsageError(f"{cfg.deployment} targets {cfg.target}; edit gpubox.toml or init a new deployment for --on {on}")
    em = Emitter(cfg.deployment, path=state.events_path(cfg.deployment), json_out=g.json_out, echo=not g.json_out,
                 console=g.console())
    try:
        doc = _make_plan(run, cfg, "deploy", em, instance_type)
    except GpuboxError as e:
        failed = {"v": 1, "deployment": cfg.deployment, "command": "deploy", "target": cfg.target, "error": e.to_dict()}
        validate_doc("plan", failed)
        if g.json_out:
            print_json(failed)
        raise typer.Exit(e.exit_code)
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
        _print_plan(g, doc)


def _print_plan(g: Globals, doc: dict) -> None:
    out = g.console()
    price = doc["price_per_hour"]
    out.print(f"plan {doc['plan_hash'][:12]} for {doc['deployment']} ({doc['target']}, {doc['command']}): "
              f"{doc.get('instance_type') or 'no instance'}, "
              f"{'$' + str(price['usd']) + '/h' if isinstance(price, dict) else '$/h unknown'}", markup=False)
    for r in doc["resources"]:
        out.print(f"  {r['action']:<7} {r['kind']:<24} {r['name']}", markup=False)
    if isinstance(doc.get("idle_tail"), dict):
        t = doc["idle_tail"]
        out.print(f"idle tail: 0 copies after {t['to_zero_copies_s'] / 60:.1f} min of no traffic, 0 instances "
                  f"(billing stops) after {t['to_zero_instances_s'] / 60:.1f} min", markup=False)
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
        expire = functools.partial(consent.expire_due, res.deployment)    # an expired plan ends the wait (spec 7.4)
        stream = follow(path, start_at, until=until_terminal(), on_idle=expire) if follow_ else read_events(path, start_at)
        for e in stream:
            if g.json_out:
                print_json(e)
            else:
                out.print(render(e), markup=False)


INTERRUPTED = {"class": "internal", "code": "interrupted", "cause": "the apply was interrupted",
               "fix": "run the command again to resume from the ledger, or gpubox down to remove what it made",
               "logs_tail": ""}


def _mfa_code() -> str:
    return typer.prompt("MFA code for the gpubox role", err=True, hide_input=True)


def _end_failed(em: Emitter, terminal: str, e: BaseException) -> None:
    """One terminal `failed` event in events.ndjson for a failure no event carries yet, so an agent waiting with
    `gpubox events --follow` always sees the apply end (spec 8.2). The `result` line goes to stdout only."""
    if isinstance(e, GpuboxError):
        if not e.emitted:
            em.emit(terminal, "failed", {}, error=e)
            e.emitted = True
    elif isinstance(e, (KeyboardInterrupt, typer.Abort)):
        em.emit(terminal, "failed", {}, error=INTERRUPTED)
    elif isinstance(e, Exception):
        e.gpubox_internal = internal_error(e)             # handle prints the same traceback ID
        em.emit(terminal, "failed", {"traceback_id": e.gpubox_internal[0]}, error=e.gpubox_internal[1])


def _gated(run: Run, command: str, *, instance_type: Optional[str] = None) -> dict:
    """Plan, consent (a TTY prompt, or needs-approval and a pending plan), then apply in this process. The apply lock
    is held from the plan to the end of the apply, so a running apply reports `applying` (spec 7, hand-off step 6)."""
    g = run.g
    _, cfg = _app_config(run, gated=True, command=command)
    if g.profile:
        raise UsageError("consent-gated commands use [aws] profile in ~/.gpubox/config.toml, so an approval in "
                         "gpubox ui applies as the same identity; drop --profile")
    with consent.ApplyLock(cfg.deployment):
        em = Emitter(cfg.deployment, path=state.events_path(cfg.deployment), json_out=g.json_out, console=g.console())
        doc = _make_plan(run, cfg, command, em, instance_type)
        approval = consent.gate(doc, emitter=em)
        target = targets.get(cfg.target)
        try:
            if load_user().aws.mfa_serial:       # the code now; a fresh one if a long wait outlasts the role session
                approval = dataclasses.replace(approval, mfa_code=_mfa_code(), mfa_prompt=_mfa_code)
            result = (target.teardown if command == "down" else target.apply)(doc, approval, em)
        except BaseException as e:
            _end_failed(em, TERMINAL_PHASE.get(command, "ready"), e)
            raise
    em.result(result)
    return result


def _done(g: Globals, result: dict) -> None:
    if g.json_out:
        return
    out, dep = g.console(), result["deployment"]
    if result["command"] == "deploy":
        out.print(f"{dep} is serving on {result['instance_type']}. Try: gpubox invoke -d {dep} --data '<json>', "
                  "or open gpubox ui. It scales to zero when idle; gpubox down removes it.", markup=False)
    elif result["command"] == "down":
        rec = result["receipt"]
        usd = rec["usd_upper_bound"]
        out.print(f"{dep} is down: {len(rec['deleted'])} removed, {len(rec['kept'])} kept (shared), "
                  f"{len(rec['leftovers'])} left. Cost: {'$' + format(usd, '.4f') if usd is not None else 'unknown'} "
                  f"(upper bound, {rec['endpoint_hours']} endpoint hours).", markup=False)
        for w in rec["warnings"]:
            out.print(f"warning {w['code']}: {w['message']}", markup=False)
    else:
        n = result["copies"]
        out.print(f"{dep}: {result['command']} done; {n} {'copy' if n == 1 else 'copies'} now.", markup=False)


def _existing_app(g: Globals, model_id: str) -> Optional[Path]:
    """`deploy <model-id>` re-run after needs-approval: reuse the app dir init wrote for this model."""
    app_dir = (g.dir or Path.cwd() / ids.app_dir_name(model_id)).resolve()
    if (app_dir / APP_FILE).exists() and load_app(app_dir / APP_FILE).model == model_id:
        return app_dir
    return None


@app.command()
@with_globals
def deploy(model_id: Annotated[Optional[str], typer.Argument(help="Run init for this model ID first.")] = None,
           on: Annotated[Optional[On], typer.Option("--on", help="Target.")] = None,
           instance_type: Annotated[Optional[str], typer.Option("--instance-type", help="An allowlisted instance type.")] = None,
           *, g: Globals) -> None:
    """Plan, consent (TTY prompt or gpubox ui), then apply. Consent-gated."""
    with handle(g, "deploy") as run:
        if model_id:
            app_dir = _existing_app(g, model_id)
            if app_dir is None:
                app_dir = Path(_init(run, model_id, False, None, (on or On.sagemaker).value)["app_dir"])
            run.g = dataclasses.replace(g, dir=app_dir, deployment=None)
        _done(g, _gated(run, "deploy", instance_type=instance_type))


@app.command()
@with_globals
def invoke(data: Annotated[Optional[str], typer.Option("--data", help="A JSON request body.")] = None,
           file: Annotated[Optional[Path], typer.Option("--file", help="Read the request body from a file.")] = None,
           route: Annotated[Optional[str], typer.Option("--route", help="Override the playground route.")] = None,
           *, g: Globals) -> None:
    """A private, signed call to the deployment. Never wakes one at 0 copies."""
    from gpubox.invoke.sagemaker import check_body, invoke_deployment

    with handle(g, "invoke") as run:
        res, cfg = _app_config(run, gated=False)
        if (data is None) == (file is None):
            raise UsageError("invoke takes exactly one of --data <json> or --file <path>")
        body = data.encode() if data is not None else file.read_bytes()
        pg_path = res.app_dir / "playground.json"
        pg = json.loads(pg_path.read_text()) if pg_path.exists() else playground(cfg.template)
        check_body(body, pg.get("input_schema"))
        targets.get(cfg.target)                                   # only built targets get this far
        user, code = load_user(), None
        if user.aws.mfa_serial:
            if not sys.stdin.isatty():
                raise GpuboxError("preflight", "mfa-required", "the gpubox role requires an MFA code",
                                  "run gpubox invoke in your own terminal")
            code = typer.prompt("MFA code for the gpubox role", err=True, hide_input=True)
        entry = state.get_deployment(cfg.deployment) or {}
        reply = invoke_deployment(cfg.deployment, body, route=route or pg["route"], user=user,
                                  region=entry.get("region") or resolve_region(g.region, cfg, user),
                                  account=entry.get("account"), profile=g.profile, mfa_code=code)
        if reply.content_type.startswith("application/json"):
            parsed = json.loads(reply.body)
            if g.json_out:
                doc = {"v": 1, "deployment": cfg.deployment, "content_type": reply.content_type, "body": parsed}
                validate_doc("invoke", doc)
                print_json(doc)
            else:
                typer.echo(json.dumps(parsed, indent=2, ensure_ascii=False))
        else:
            sys.stdout.buffer.write(reply.body)
            sys.stdout.flush()


@app.command()
@with_globals
def status(*, g: Globals) -> None:
    """Deployment state (read-only)."""
    with handle(g, "status") as run:
        res = state.resolve_deployment(g.deployment, g.dir, gated=False)
        run.deployment = res.deployment
        entry = state.get_deployment(res.deployment) or {}
        doc = targets.get(entry.get("target", "sagemaker")).status(res.deployment)
        validate_doc("status", doc)
        if g.json_out:
            print_json(doc)
            return
        line = f"{doc['deployment']}: {doc['state']}"
        if "copies" in doc:
            line += (f", {doc['copies']['current']} of {doc['copies']['desired']} copies, "
                     f"{doc['instances']['current']} instances ({doc['instance_type']})")
        g.console().print(line, markup=False)


@app.command()
@with_globals
def logs(follow_: Annotated[bool, typer.Option("--follow", help="Keep printing new lines.")] = False,
         since: Annotated[Optional[str], typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
         *, g: Globals) -> None:
    """Container logs (read-only)."""
    from gpubox.targets.sagemaker.logs import read

    with handle(g, "logs") as run:
        res = state.resolve_deployment(g.deployment, g.dir, gated=False)
        run.deployment = res.deployment
        start_at = parse_since(since or "1h")
        out = g.console()
        for line in read(res.deployment, start_at, follow=follow_, profile=g.profile):
            if g.json_out:
                print_json({"v": 1, **line})
            else:
                out.print(f"{line['ts']}  {line['source']:<8} {line['message']}", markup=False)


@app.command()
@with_globals
def stop(*, g: Globals) -> None:
    """Scale to zero now. Consent-gated."""
    with handle(g, "stop") as run:
        _done(g, _gated(run, "stop"))


@app.command()
@with_globals
def start(*, g: Globals) -> None:
    """Warm up one copy, for example before a demo. Consent-gated."""
    with handle(g, "start") as run:
        _done(g, _gated(run, "start"))


@app.command()
@with_globals
def down(plan_only: Annotated[bool, typer.Option("--plan", help="List what would be deleted (read-only).")] = False,
         *, g: Globals) -> None:
    """Ordered teardown, verify sweep and cost receipt. Consent-gated, except --plan."""
    if plan_only:
        with handle(g, "down --plan") as run:
            _, cfg = _app_config(run, gated=False, command="down")
            doc = public_view(_make_plan(run, cfg, "down", None))
            validate_doc("plan", doc)
            if g.json_out:
                print_json(doc)
            else:
                _print_plan(g, doc)
        return
    with handle(g, "down") as run:
        _done(g, _gated(run, "down"))


@app.command()
@with_globals
def ui(port: Annotated[int, typer.Option("--port", help="Loopback port; 0 picks a free one.")] = 0,
       *, g: Globals) -> None:
    """The local dashboard and consent page, on 127.0.0.1 only."""
    import webbrowser

    from gpubox.ui.server import APPLIES, UiServer, write_redirect

    with handle(g, "ui"):
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise GpuboxError("preflight", "no-tty", "gpubox ui hands out an approval link, so it starts only from a "
                              "person's terminal", "run gpubox ui yourself in a terminal; an agent waits with "
                              "gpubox events --follow")
        srv = UiServer(port)
        url = srv.launch.url()
        redirect = write_redirect(url, srv.launch.port)
        typer.echo(f"gpubox ui is listening on 127.0.0.1:{srv.launch.port} only. Open this link "
                   "(it holds this launch's token; don't share it):", err=True)
        typer.echo(url, err=True)
        for dep, entry in sorted(state.load_index()["deployments"].items()):
            if entry.get("target") == "sagemaker" and entry.get("state") not in (None, "initialized", "deleted"):
                typer.echo(f"playground for {dep}: http://127.0.0.1:{srv.launch.port}/d/{dep}", err=True)
        webbrowser.open(redirect.as_uri())                  # the token stays out of the browser's argv
        try:
            srv.run()
        except KeyboardInterrupt:
            pass
        finally:
            redirect.unlink(missing_ok=True)
        running = [t for t in list(APPLIES) if t.is_alive()]
        if running:
            typer.echo(f"waiting for {len(running)} running apply to finish (follow it with gpubox events --follow)", err=True)
            for t in running:
                t.join()


@bootstrap_app.command("print")
@with_globals
def bootstrap_print(eks: Annotated[bool, typer.Option("--eks", help="Print the EKS access entries and Roles.")] = False,
                    *, g: Globals) -> None:
    """Print the CloudFormation command for the one `gpubox` stack, and the quota requests."""
    from gpubox.targets.sagemaker import bootstrap

    with handle(g, "bootstrap print"):
        if eks:
            raise GpuboxError("preflight", "not-implemented", "the EKS bootstrap is not in this build yet", "it lands in M4")
        doc = bootstrap.print_doc_for(load_user(), profile=g.profile, region=g.region)
        validate_doc("bootstrap-print", doc)
        if g.json_out:
            print_json(doc)
            return
        typer.echo(bootstrap.render_text(doc))


@bootstrap_app.command("status")
@with_globals
def bootstrap_status(*, g: Globals) -> None:
    """Check the `gpubox` stack and its outputs (read-only)."""
    from gpubox.targets.sagemaker import bootstrap

    with handle(g, "bootstrap status"):
        doc = bootstrap.status_doc_for(load_user(), profile=g.profile, region=g.region)
        validate_doc("bootstrap-status", doc)
        if g.json_out:
            print_json(doc)
            return
        g.console().print(f"stack {doc['stack']} in {doc['account']}/{doc['region']}: version {doc['bootstrap_version']}, "
                          f"bucket {doc['bucket']}", markup=False)
```

- [ ] **Step 11: Append `read` to `logs.py`**

```python
def read(dep: str, since, *, follow: bool, profile: str | None = None):
    """`gpubox logs`: lines as {ts, source, message}, from the ledger's account and region (read-only)."""
    from datetime import datetime, timezone

    from gpubox import state
    from gpubox.config import load_user
    from gpubox.errors import GpuboxError
    from gpubox.events import now_ts
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.aws import connect, pin, reads

    header = Ledger(state.ledger_path(dep)).replay().header
    if header is None:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has nothing in the cloud yet", "run gpubox deploy")
    aws = connect(load_user(), region=header["region"], deployment=dep, write=False, profile=profile)
    pin(aws, header["account"], header["region"])
    with reads("read this deployment's CloudWatch logs"):        # a denied read is preflight, not a bug
        for line in lines(aws, dep, int(since.timestamp() * 1000), follow=follow):
            yield {"ts": now_ts(datetime.fromtimestamp(line["ms"] / 1000, tz=timezone.utc)), "source": line["source"],
                   "message": line["message"]}
```

- [ ] **Step 12: Create `src/gpubox/targets/sagemaker/bootstrap.py`**

```python
"""`gpubox bootstrap print` and `bootstrap status` (interfaces doc section 7). gpubox never applies the stack: an
admin runs the printed command once per account and region. Both commands are read-only."""
from __future__ import annotations

import re
import shlex
from importlib import resources

from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.aws import caller, check_region, read_stack, source_session

ASSUMED = re.compile(r"^arn:aws:sts::(\d{12}):assumed-role/([^/]+)/")


def principal_arn(caller_arn: str) -> str:
    """The trust principal for DeployPrincipals: an assumed-role session becomes its role's ARN."""
    m = ASSUMED.match(caller_arn)
    return f"arn:aws:iam::{m[1]}:role/{m[2]}" if m else caller_arn


def template_path() -> str:
    return str(resources.files("gpubox").joinpath("bootstrap/gpubox.yaml"))


def print_doc(*, account: str, region: str, caller_arn: str, profile: str | None, stack: str, mfa_serial: str) -> dict:
    principal = principal_arn(caller_arn)
    deploy = ["aws", "cloudformation", "deploy", "--template-file", template_path(), "--stack-name", stack,
              "--capabilities", "CAPABILITY_NAMED_IAM", "--region", region, "--parameter-overrides",
              f"DeployPrincipals={principal}", f"RequireMfa={'true' if mfa_serial else 'false'}",
              f"AllowedRegions={region}"]
    quotas = [{"instance_type": t, "quota_code": i.quota_code,
               "command": shlex.join(["aws", "service-quotas", "request-service-quota-increase", "--service-code",
                                      "sagemaker", "--quota-code", i.quota_code, "--desired-value", "1",
                                      "--region", region])}
              for t, i in allowlist.load().items()]
    block = ["[profile gpubox]", f"role_arn = arn:aws:iam::{account}:role/gpubox",
             f"source_profile = {profile or 'default'}", f"region = {region}"]
    if mfa_serial:
        block.append(f"mfa_serial = {mfa_serial}")
    return {"v": 1, "account": account, "region": region, "stack": stack, "principal": principal,
            "template": template_path(), "commands": [shlex.join(deploy)], "quota_requests": quotas,
            "aws_config_profile": "\n".join(block) + "\n"}


def render_text(doc: dict) -> str:
    lines = [f"# An admin runs this once in account {doc['account']} ({doc['region']}):", *doc["commands"], "",
             "# Endpoint quotas default to 0 in new accounts. Ask for 1 of the type you'll use (approval can take days):",
             *[q["command"] for q in doc["quota_requests"]], "",
             "# Optional: an ~/.aws/config profile that assumes the gpubox operator role:", doc["aws_config_profile"]]
    return "\n".join(lines)


def print_doc_for(user, *, profile: str | None, region: str | None) -> dict:
    region = check_region(region or user.aws.region)
    profile = profile or user.aws.profile
    who = caller(source_session(profile, region), region)
    return print_doc(account=who["Account"], region=region, caller_arn=who["Arn"], profile=profile,
                     stack=user.aws.stack, mfa_serial=user.aws.mfa_serial)


def status_doc_for(user, *, profile: str | None, region: str | None) -> dict:
    region = check_region(region or user.aws.region)
    source = source_session(profile or user.aws.profile, region)
    account = caller(source, region)["Account"]
    s = read_stack(source, user.aws.stack, region)
    return {"v": 1, "account": account, "region": region, "stack": s.name, "bootstrap_version": s.version,
            "role_arn": s.role_arn, "runtime_role_arn": s.runtime_role_arn, "bucket": s.bucket}
```

- [ ] **Step 13: In `src/gpubox/events.py`, add the four document schemas.** Replace:

```python
DOC_SCHEMAS = {"plan": PLAN_DOC_SCHEMA, "needs-approval": NEEDS_APPROVAL_SCHEMA, "ls": LS_DOC_SCHEMA,
               "init": INIT_DOC_SCHEMA, "error": ERROR_DOC_SCHEMA}
```

with:

```python
_COUNT = {"type": "object", "required": ["current", "desired"],
          "properties": {"current": {"type": "integer"}, "desired": {"type": "integer"}}}
STATUS_DOC_SCHEMA = {
    "type": "object", "required": ["v", "deployment", "target", "state"],
    "properties": {"v": {"const": V}, "deployment": {"type": "string", "pattern": ID_PATTERN},
                   "target": {"enum": list(TARGETS)}, "state": {"type": "string"}, "account": {"type": "string"},
                   "region": {"type": "string"}, "instance_type": {"type": ["string", "null"]},
                   "price_per_hour": PRICE_SCHEMA, "endpoint_status": {"type": ["string", "null"]},
                   "ic_status": {"type": ["string", "null"]}, "copies": _COUNT, "instances": _COUNT,
                   "scaling_armed": {"type": "boolean"}},
}
INVOKE_DOC_SCHEMA = {
    "type": "object", "required": ["v", "deployment", "content_type", "body"],
    "properties": {"v": {"const": V}, "deployment": {"type": "string", "pattern": ID_PATTERN},
                   "content_type": {"type": "string"}, "body": {}},
}
BOOTSTRAP_PRINT_SCHEMA = {
    "type": "object",
    "required": ["v", "account", "region", "stack", "principal", "template", "commands", "quota_requests",
                 "aws_config_profile"],
    "properties": {"v": {"const": V}, "account": {"type": "string"}, "region": {"type": "string"},
                   "stack": {"type": "string"}, "principal": {"type": "string"}, "template": {"type": "string"},
                   "commands": {"type": "array", "items": {"type": "string"}},
                   "quota_requests": {"type": "array", "items": {"type": "object",
                                                                 "required": ["instance_type", "quota_code", "command"]}},
                   "aws_config_profile": {"type": "string"}},
}
BOOTSTRAP_STATUS_SCHEMA = {
    "type": "object",
    "required": ["v", "account", "region", "stack", "bootstrap_version", "role_arn", "runtime_role_arn", "bucket"],
    "properties": {"v": {"const": V}, "account": {"type": "string"}, "region": {"type": "string"},
                   "stack": {"type": "string"}, "bootstrap_version": {"type": "string"}, "role_arn": {"type": "string"},
                   "runtime_role_arn": {"type": "string"}, "bucket": {"type": "string"}},
}
DOC_SCHEMAS = {"plan": PLAN_DOC_SCHEMA, "needs-approval": NEEDS_APPROVAL_SCHEMA, "ls": LS_DOC_SCHEMA,
               "init": INIT_DOC_SCHEMA, "error": ERROR_DOC_SCHEMA, "status": STATUS_DOC_SCHEMA,
               "invoke": INVOKE_DOC_SCHEMA, "bootstrap-print": BOOTSTRAP_PRINT_SCHEMA,
               "bootstrap-status": BOOTSTRAP_STATUS_SCHEMA}
```

- [ ] **Step 14: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 249 passed, 0 failed.

- [ ] **Step 15: Run T1**

Run: `uv run --group dev pytest -m network -q`
Expected: 17 passed (Part A's 16, plus the hero file list from Task 5).

- [ ] **Step 16: Write the T2 bootstrap test `tests/aws/test_t2_bootstrap.py`**

```python
"""T2: `gpubox bootstrap status` and `bootstrap print` read the real stack and caller (read-only). Cost: $0."""
import json

import pytest

from gpubox.events import validate_doc
from tests.aws import t2 as harness


@pytest.mark.aws
def test_bootstrap_status_reads_the_stack_outputs(t2):
    r = t2.cli("bootstrap", "status", "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("bootstrap-status", doc)
    assert (doc["account"], doc["stack"], doc["bootstrap_version"]) == (harness.ACCOUNT, "gpubox", "0.6-draft")
    assert doc["role_arn"] == f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox"
    assert doc["bucket"] == f"gpubox-{harness.ACCOUNT}-{harness.REGION}"


@pytest.mark.aws
def test_bootstrap_print_names_the_caller_as_the_deploy_principal(t2):
    r = t2.cli("bootstrap", "print", "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("bootstrap-print", doc)
    assert doc["principal"] == f"arn:aws:iam::{harness.ACCOUNT}:role/<admin-role>"
    assert "--stack-name gpubox" in doc["commands"][0]
```

- [ ] **Step 17: Run the T2 test**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_bootstrap.py -v`
Expected: 2 passed. `bootstrap status` reads `gpubox` at `0.6-draft` (Task 8 Step 23) with the operator role, runtime role and bucket. `bootstrap print` names `arn:aws:iam::<account-id>:role/<admin-role>` as the deploy principal. Cost: $0.

- [ ] **Step 18: Commit**

```bash
git add src/gpubox/cli.py src/gpubox/targets/sagemaker/logs.py src/gpubox/targets/sagemaker/bootstrap.py src/gpubox/events.py tests/local/test_cli_scaffold.py tests/local/test_cli_sagemaker.py tests/unit/test_bootstrap_print.py tests/aws/test_t2_bootstrap.py
git commit -m "M1a-B: CLI: deploy, invoke, status, logs, stop, start, down, bootstrap print/status, one gated path"
```

---

### Task 12: `gpubox ui`: the SigV4 invoke proxy and the GLiNER2 playground view

**Files:**
- Modify: `src/gpubox/ui/server.py` (replace the whole file. The Part A guard and consent routes stay the same. The file adds `Sessions`, the proxy and playground routes, the MFA code, browser-safe proxy errors, one terminal event per failed apply, and `down` through `Target.teardown`), `src/gpubox/ui/static/consent.html` (replace the whole file: the MFA code field)
- Create: `src/gpubox/ui/static/playground.html`, `tests/local/test_ui_proxy.py`

**Interfaces:**
- Consumes:
  - Part A `ui.server.Guard`, `Launch`, `csp`, `_deny`, `build_app`, `UiServer`, `_run_apply` and `APPLIES`, with the exact names kept. `consent.begin_apply(..., mfa_code=)` (Task 8). Task 6 `check_body`, `invoke_deployment`, `MAX_BODY`. Task 4 `aws.connect`, `aws.pin`. Part A `tests/local/test_ui.py` helpers `client` and `post`
- Produces:
  - `GET /d/<id>`: the NER playground page (CSP nonce, no remote assets, text nodes only)
  - `GET /api/d/<id>/playground`: the deployment's `playground.json`
  - `POST /api/d/<id>/invoke` (interfaces 6.3): 413 over the 6,291,456-byte cap, and 422 for a body that fails `input_schema`. Both of those checks run before any AWS call. 409 `zero-copies`, and never a wake. 503 with Retry-After for `waking` and `model-loading`. Otherwise the raw bytes with their Content-Type. Its errors go through `ui.server._browser_error`: no ARNs, `gpubox-*` names, 12-digit account IDs or console links, and no log lines. Spec 6: the browser never sees names, ARNs or hosts
  - `ui.server.Sessions` (operator sessions per deployment, in this process's memory only), `INVOKE_STATUS`, `RETRY_AFTER`. With `mfa_serial` set, `Sessions.get` answers 412 `mfa-required` before any AWS call: the proxy can't ask for a code in M1a, so the playground points to `gpubox invoke`
  - `GET /api/consent` items carry `mfa_required`. `POST /api/consent/<id>/<hash>` accepts `mfa_code` (six digits) and passes it to the apply. With `mfa_serial` set and no code, it answers 400 `mfa-required` before it claims anything, so the plan stays pending. `consent.html` shows a 6-digit field for those plans and sends `mfa_code`
  - `_run_apply` writes the terminal `failed` event only for an error no event carries yet (`GpuboxError.emitted`), the same rule as the CLI's `_gated`

- [ ] **Step 1: Write the failing test `tests/local/test_ui_proxy.py`**

```python
"""The invoke proxy, the playground view and the consent page's MFA code on real uvicorn: everything here is refused
or answered before any AWS call. The proxy's AWS path runs in T2 (tests/aws/test_t2_e2e_cli.py)."""
import json
import re
import time
from pathlib import Path

import pytest

from gpubox import consent, state, targets
from gpubox.errors import GpuboxError
from gpubox.events import read_events
from gpubox.invoke.sagemaker import MAX_BODY
from gpubox.templates.playground import playground
from gpubox.ui.server import CSRF_HEADER, UiServer
from tests.helpers import DEP
from tests.local.test_ui import client, pending, post


NO_AWS = ("AWS_PROFILE", "AWS_DEFAULT_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
          "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_WEB_IDENTITY_TOKEN_FILE")
M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"
MFA_SERIAL = "arn:aws:iam::123456789012:mfa/me"


@pytest.fixture
def mfa(gpubox_home):
    """The gpubox role requires MFA: config.toml names the MFA device (and there are still no AWS credentials)."""
    root = gpubox_home / ".gpubox"
    root.mkdir(mode=0o700, exist_ok=True)
    (root / "config.toml").write_text(f'[aws]\nregion = "us-east-1"\nmfa_serial = "{MFA_SERIAL}"\n')


@pytest.fixture
def server(gpubox_home, tmp_path, monkeypatch):
    for k in NO_AWS:                                    # no credential source at all: an AWS call can't even start
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "playground.json").write_text(json.dumps(playground("gliner2")))
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(app_dir),
                               "account": "123456789012", "region": "us-east-1"})
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def test_playground_page_has_a_nonce_and_no_remote_assets(server):
    r = client(server).get(f"/d/{DEP}")
    assert r.status_code == 200
    nonce = r.headers["content-security-policy"].split("'nonce-")[1].split("'")[0]
    assert f'nonce="{nonce}"' in r.text and "{{nonce}}" not in r.text
    assert "http://" not in r.text and "https://" not in r.text and "innerHTML" not in r.text


def test_playground_json_and_unknown_deployments(server):
    c = client(server)
    assert c.get(f"/api/d/{DEP}/playground").json() == playground("gliner2")
    assert c.get("/api/d/other-app-000000/playground").status_code == 404
    assert c.get("/d/Not-An-Id").status_code == 404


def test_the_proxy_sits_behind_the_guard(server):
    path = f"/api/d/{DEP}/invoke"
    assert client(server, login=False).post(path, json={}).status_code == 401
    c = client(server)
    assert post(c, server, path, {}, origin="http://evil.example").json()["error"]["code"] == "bad-origin"
    no_csrf = c.post(path, json={}, headers={"origin": f"http://127.0.0.1:{server.launch.port}"})
    assert no_csrf.status_code == 403 and no_csrf.json()["error"]["code"] == "csrf"


def test_proxy_refuses_oversized_and_invalid_bodies_before_any_aws_call(server):
    c, path = client(server), f"/api/d/{DEP}/invoke"
    h = {"origin": f"http://127.0.0.1:{server.launch.port}", CSRF_HEADER: server.launch.csrf,
         "content-type": "application/json"}
    big = c.post(path, content=b" " * (MAX_BODY + 1), headers=h)
    assert big.status_code == 413 and big.json()["error"]["code"] == "body-too-large"
    bad = c.post(path, content=b'{"text": "Ada"}', headers=h)                # no labels: input_schema refuses it
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "bad-body"
    assert post(c, server, "/api/d/other-app-000000/invoke", {"text": "x", "labels": []}).status_code == 404


def test_a_valid_body_needs_aws_and_reports_it_cleanly(server):
    r = post(client(server), server, f"/api/d/{DEP}/invoke", {"text": "Ada", "labels": ["person"]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "no-credentials"      # it got as far as the session
    assert "aws_secret_access_key" not in r.text.lower()


def test_proxy_errors_hide_names_arns_and_account_ids():
    """Spec 6: the browser sees deployment IDs only. SageMaker's messages carry the endpoint's log group, a console
    link and the account; an AccessDenied carries the assumed-role ARN."""
    from gpubox.invoke.sagemaker import classify
    from gpubox.ui.server import _invoke_error

    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    message = d["body"].replace('"error":"loading"', '"error":"boom"').replace("in account 1368",
                                                                               "in account <retired-account>")
    denied = GpuboxError("invoke", "AccessDeniedException",
                         "User: arn:aws:sts::<account-id>:assumed-role/gpubox/gpubox-gliner2-base-v1-3fa9c2 is not "
                         "authorized to perform: sagemaker:InvokeEndpoint on resource: arn:aws:sagemaker:us-east-1:"
                         "<test-account>:endpoint/gpubox-gliner2-base-v1-3fa9c2", "check the gpubox role's rights",
                         logs_tail="a log line from gpubox-gliner2-base-v1-3fa9c2")
    for err in (classify(d["status"], d["error"], message), denied):
        body = _invoke_error(err).body.decode()
        assert "arn:" not in body and "gpubox-" not in body and not re.search(r"\b\d{12}\b", body), body
        assert "https://" not in body and json.loads(body)["error"]["code"] == err.code


def test_the_proxy_under_mfa_is_412_before_any_aws_call(server, mfa):
    r = post(client(server), server, f"/api/d/{DEP}/invoke", {"text": "Ada", "labels": ["person"]})
    assert r.status_code == 412 and r.json()["error"]["code"] == "mfa-required"
    assert "gpubox invoke" in r.json()["error"]["fix"]


def test_the_consent_page_asks_for_the_mfa_code(server, mfa):
    doc = pending()
    c = client(server)
    page = c.get("/").text                      # what the page posts; a browser run of it comes with M2's Playwright
    assert "mfa_code" in page and 'inputMode = "numeric"' in page and "p.mfa_required" in page
    item = c.get("/api/consent").json()["pending"][0]
    assert item["plan_hash"] == doc["plan_hash"] and item["mfa_required"] is True


def test_approving_without_the_mfa_code_keeps_the_plan_pending(server, mfa):
    doc = pending()
    r = post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True})
    assert r.status_code == 400 and r.json()["error"]["code"] == "mfa-required"
    assert json.loads(consent.pending_path(DEP, doc["plan_hash"]).read_text())["status"] == "pending"


def test_a_malformed_mfa_code_keeps_the_plan_pending(server, mfa):
    doc = pending()
    c = client(server)
    for code in ("12ab", "1234567", 123456):
        r = post(c, server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True, "mfa_code": code})
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad-request", code
    assert json.loads(consent.pending_path(DEP, doc["plan_hash"]).read_text())["status"] == "pending"


def test_the_mfa_code_stays_out_of_the_approval_repr(gpubox_home):
    doc = pending()
    approval, _ = consent.begin_apply(DEP, doc["plan_hash"], via="ui", mfa_code="123456")
    assert approval.mfa_code == "123456" and "123456" not in repr(approval)


class PhaseFailTarget:
    """A real Target that touches no cloud: its apply fails inside a phase, the way SageMakerTarget's phases fail."""

    name = "sagemaker"

    def plan(self, ctx):
        raise NotImplementedError

    def apply(self, plan, approval, emit):
        from gpubox.targets.sagemaker.phases import Phases

        with Phases(emit).run("create-endpoint"):
            raise GpuboxError("capacity", "InsufficientCapacity", "no ml.c7i.xlarge capacity", "retry later")

    def status(self, deployment):
        return {}

    def teardown(self, plan, approval, emit):
        return {}


def test_a_phase_failure_is_written_once_on_the_ui_path(server):
    targets.register(PhaseFailTarget())
    try:
        doc = pending()
        assert post(client(server), server, f"/api/consent/{DEP}/{doc['plan_hash']}", {"approve": True}).status_code == 202
        deadline = time.time() + 10
        while consent.pending_path(DEP, doc["plan_hash"]).exists() and time.time() < deadline:
            time.sleep(0.1)                          # _run_apply consumes the plan after its last event
        failed = [(e["phase"], e["error"]["code"]) for e in read_events(state.events_path(DEP)) if e["status"] == "failed"]
        assert failed == [("create-endpoint", "InsufficientCapacity")]
    finally:
        targets.unregister("sagemaker")
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/local/test_ui_proxy.py -v`
Expected: 10 failed, 2 passed. The routes don't exist yet, and the Part A server has no MFA checks, `_invoke_error` or emitted rule. The guard test passes, because the guard runs before routing. The repr test passes too, because Task 8 already keeps `mfa_code` out of the `Approval` repr.

- [ ] **Step 3: Replace the whole file `src/gpubox/ui/server.py`**

```python
"""`gpubox ui`, loopback only (spec section 6): the security shell, the consent endpoint, the SigV4 invoke proxy and
the hero's playground view. M2 adds the dashboard. Every request passes the Guard first: Host (with the port),
Origin and Sec-Fetch-Site checks, the per-launch token cookie, and double-submit CSRF on POST.
"""
from __future__ import annotations

import hmac
import html
import json
import os
import re
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from gpubox import consent, ids, state, targets
from gpubox.config import load_user
from gpubox.errors import GpuboxError, internal_error
from gpubox.events import TERMINAL_PHASE, Emitter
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
INVOKE_STATUS = {"zero-copies": 409, "waking": 503, "model-loading": 503, "body-too-large": 413, "bad-body": 422,
                 "not-deployed": 404, "timeout": 504, "mfa-required": 412}
RETRY_AFTER = {"waking": "30", "model-loading": "20"}
MFA_CODE = re.compile(r"[0-9]{6}")           # ASCII digits only (\d also matches other scripts' digits)
# What the proxy never hands the browser (spec 6): ARNs, console links, gpubox-* resource names, account IDs.
HIDDEN = re.compile(r"arn:aws[^\s\"']+|https?://\S+|gpubox-[a-z0-9-]+|\b\d{12}\b")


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


APPLIES: set[threading.Thread] = set()     # running applies; `gpubox ui` waits for them before it exits


def _run_apply(target, rec: dict, approval: consent.Approval, lock: consent.ApplyLock) -> None:
    """Runs in the UI process after approval. The target re-renders and refuses a changed hash, pins the identity,
    and holds the operator-role session only for this apply. Any failure ends with exactly one `failed` event: the
    phase's own (or `consent`'s), or else a terminal one. The pending plan is consumed either way: a partial apply
    needs a new consent (spec 7.6)."""
    dep, h = rec["deployment"], rec["plan_hash"]
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    terminal = TERMINAL_PHASE.get(rec["command"], "ready")
    try:
        (target.teardown if rec["command"] == "down" else target.apply)(rec["plan"], approval, em)
    except GpuboxError as e:
        if not e.emitted:                    # a phase or consent event already carries a marked one
            em.emit(terminal, "failed", {}, error=e)
    except Exception as e:  # a bug in the target: report it with a traceback ID, never the message
        tb_id, err = internal_error(e)
        em.emit(terminal, "failed", {"traceback_id": tb_id}, error=err)
    finally:
        consent.consume(dep, h)
        lock.release()
        APPLIES.discard(threading.current_thread())


def write_redirect(url: str, port: int) -> Path:
    """A 0600 page that forwards to the tokenized link, so the token never appears in a browser's argv."""
    path = state.ensure_root() / f"ui-{port}.html"
    u = html.escape(url, quote=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={u}">'
                 f'<a href="{u}">Open gpubox ui</a>\n')
    return path


class Sessions:
    """Operator-role sessions for the invoke proxy, one per deployment, held in this process's memory only."""

    def __init__(self):
        self._lock, self._by_dep = threading.Lock(), {}

    def get(self, dep: str, region: str | None, account: str | None):
        from gpubox.targets.sagemaker.aws import connect, pin

        user = load_user()
        if user.aws.mfa_serial:          # M1a: the proxy can't ask for a code (the playground's MFA prompt is M2)
            raise GpuboxError("preflight", "mfa-required",
                              "the gpubox role requires MFA, and the playground can't ask for the code yet",
                              "call it from your own terminal with gpubox invoke, which asks for the code")
        with self._lock:
            if dep not in self._by_dep:
                aws = connect(user, region=region, deployment=dep, write=True)
                if account:
                    pin(aws, account, aws.region)
                self._by_dep[dep] = aws
            return self._by_dep[dep]


def _browser_error(e: GpuboxError) -> dict:
    """The proxy's error object for the browser: no names, ARNs, account IDs or console links, and no log lines."""
    d = e.to_dict()
    for key in ("cause", "fix"):
        d[key] = HIDDEN.sub("[hidden]", d[key])
    d["logs_tail"] = ""
    return d


def _invoke_error(e: GpuboxError) -> JSONResponse:
    headers = {"retry-after": RETRY_AFTER[e.code]} if e.code in RETRY_AFTER else None
    status = INVOKE_STATUS.get(e.code, 403 if e.cls == "preflight" else 502)
    return JSONResponse({"error": _browser_error(e)}, status_code=status, headers=headers)


def _proxied(dep: str) -> tuple[dict, dict] | None:
    """The index entry and playground.json of a deployment the proxy may call, or None (an unknown ID)."""
    if not ids.is_id(dep):
        return None
    entry = state.get_deployment(dep)
    if not entry or entry.get("target") != "sagemaker" or not entry.get("app_dir"):
        return None
    path = Path(entry["app_dir"]) / "playground.json"
    if not path.exists():
        return None
    return entry, json.loads(path.read_text())


def build_app(launch: Launch, sessions: Sessions | None = None) -> Starlette:
    page = resources.files("gpubox.ui").joinpath("static/consent.html").read_text()
    playground_page = resources.files("gpubox.ui").joinpath("static/playground.html").read_text()
    sessions = sessions or Sessions()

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
        now, mfa = datetime.now(timezone.utc), bool(load_user().aws.mfa_serial)
        items = []
        for rec in consent.list_pending(now):
            status = consent.effective_status(rec, now)
            items.append({**browser_view(rec["plan"]), "created_at": rec["created_at"], "expires_at": rec["expires_at"],
                          "status": status, "approvable": status == "pending" and consent.intact(rec),
                          "mfa_required": mfa})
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
        lock = None
        try:
            if not body["approve"]:
                consent.refuse(dep, h, via="ui")
                return JSONResponse({"v": 1, "status": "refused", "deployment": dep, "plan_hash": h})
            mfa_code = body.get("mfa_code")
            if mfa_code is not None and not (isinstance(mfa_code, str) and MFA_CODE.fullmatch(mfa_code)):
                return _deny(400, "bad-request", "mfa_code must be the 6-digit code", "")
            if mfa_code is None and load_user().aws.mfa_serial:  # before anything is claimed: the plan stays pending
                return _deny(400, "mfa-required", "the gpubox role requires an MFA code",
                             "enter the 6-digit code from your MFA device, then approve")
            consent.approve(dep, h, via="ui")                     # validate before anything is claimed
            _, peek = consent.load_pending(dep, h)
            target = targets.get(peek["target"])
            lock = consent.ApplyLock(dep).acquire()
            approval, rec = consent.begin_apply(dep, h, via="ui", mfa_code=mfa_code)  # re-validate and claim, locked
        except GpuboxError as e:
            if lock is not None:
                lock.release()
            return JSONResponse({"error": e.to_dict()}, status_code=ERROR_STATUS.get(e.code, 400))
        worker = threading.Thread(target=_run_apply, args=(target, rec, approval, lock), name=f"apply-{dep}")
        APPLIES.add(worker)
        worker.start()
        return JSONResponse({"v": 1, "status": "applying", "deployment": dep, "plan_hash": h}, status_code=202)

    async def playground_view(request: Request) -> Response:
        if _proxied(request.path_params["deployment"]) is None:
            return _deny(404, "unknown-deployment", "no such deployment", "see gpubox ls")
        nonce = secrets.token_urlsafe(16)
        return HTMLResponse(playground_page.replace("{{nonce}}", nonce), headers={"content-security-policy": csp(nonce)})

    async def playground_json(request: Request) -> Response:
        found = _proxied(request.path_params["deployment"])
        if found is None:
            return _deny(404, "unknown-deployment", "no such deployment", "see gpubox ls")
        return JSONResponse(found[1])

    async def invoke_route(request: Request) -> Response:
        """POST /api/d/<id>/invoke (interfaces 6.3): cap, JSON and input_schema checks before any AWS call; then the
        zero-copy check (409, never a wake), SigV4 InvokeEndpoint with route= from playground.json, and the raw bytes
        back with their Content-Type."""
        from gpubox.invoke.sagemaker import MAX_BODY, check_body, invoke_deployment

        dep = request.path_params["deployment"]
        found = _proxied(dep)
        if found is None:
            return _deny(404, "unknown-deployment", "no such deployment", "see gpubox ls")
        entry, pg = found
        if int(request.headers.get("content-length") or 0) > MAX_BODY:
            return _invoke_error(GpuboxError("invoke", "body-too-large", f"the cap is {MAX_BODY} bytes", "send less"))
        body = await request.body()
        try:
            check_body(body, pg.get("input_schema"))
            aws = await run_in_threadpool(sessions.get, dep, entry.get("region"), entry.get("account"))
            reply = await run_in_threadpool(invoke_deployment, dep, body, route=pg["route"], user=None,
                                            region=entry.get("region"), aws=aws)
        except GpuboxError as e:
            return _invoke_error(e)
        return Response(reply.body, media_type=reply.content_type)

    routes = [Route("/", index, methods=["GET"]),
              Route("/api/consent", list_consent, methods=["GET"]),
              Route("/api/consent/{deployment}/{plan_hash}", decide, methods=["POST"]),
              Route("/d/{deployment}", playground_view, methods=["GET"]),
              Route("/api/d/{deployment}/playground", playground_json, methods=["GET"]),
              Route("/api/d/{deployment}/invoke", invoke_route, methods=["POST"])]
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
        self.sessions = Sessions()
        self.server = uvicorn.Server(uvicorn.Config(build_app(self.launch, self.sessions), log_level="warning",
                                                    lifespan="off", access_log=False, server_header=False))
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

- [ ] **Step 4: Create `src/gpubox/ui/static/playground.html`**

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>gpubox: playground</title>
<style nonce="{{nonce}}">
  body { font: 14px/1.5 system-ui, sans-serif; margin: 2rem; color: #1b1f24; max-width: 60rem; }
  label { display: block; margin: .8rem 0 .2rem; font-weight: 600; }
  textarea, input { width: 100%; box-sizing: border-box; font: inherit; padding: .4rem; }
  textarea { min-height: 6rem; }
  button { margin-top: .8rem; padding: .4rem 1rem; }
  .muted { color: #57606a; }
  .banner { padding: .6rem .8rem; border-radius: 4px; background: #fff8c5; margin: 1rem 0; }
  .banner.error { background: #ffebe9; }
  #spans { margin: 1rem 0; line-height: 2; white-space: pre-wrap; }
  mark { padding: .1rem .2rem; border-radius: 3px; background: #ddf4ff; }
  mark small { margin-left: .3rem; color: #0969da; font-weight: 600; }
  pre { background: #f6f8fa; padding: .8rem; overflow: auto; }
</style>
</head>
<body>
<h1 id="title">Playground</h1>
<p class="muted">Requests go through this local server, signed with your gpubox role. Nothing here is public.</p>
<div id="banner" class="banner" hidden></div>
<label for="text">Text</label>
<textarea id="text"></textarea>
<label for="labels">Labels (comma-separated)</label>
<input id="labels">
<label for="threshold">Threshold (optional)</label>
<input id="threshold" type="number" min="0" max="1" step="0.05">
<button id="run">Run</button>
<div id="spans"></div>
<pre id="raw"></pre>
<script nonce="{{nonce}}">
const dep = decodeURIComponent(location.pathname.split("/")[2] || "");
const csrf = ((document.cookie.split("; ").find(c => c.startsWith("gpubox_csrf=")) || "").split("=")[1]) || "";
const $ = id => document.getElementById(id);
function banner(text, error) {
  const b = $("banner");
  b.hidden = !text;
  b.className = error ? "banner error" : "banner";
  b.textContent = text || "";
}
function highlight(text, entities) {
  const box = $("spans");
  box.replaceChildren();
  let at = 0;
  for (const e of [...entities].sort((a, b) => a.start - b.start)) {
    if (typeof e.start !== "number" || e.start < at) continue;
    box.appendChild(document.createTextNode(text.slice(at, e.start)));
    const m = document.createElement("mark");
    m.appendChild(document.createTextNode(text.slice(e.start, e.end)));
    const tag = document.createElement("small");
    tag.textContent = e.label + (typeof e.score === "number" ? " " + e.score.toFixed(2) : "");
    m.appendChild(tag);
    box.appendChild(m);
    at = e.end;
  }
  box.appendChild(document.createTextNode(text.slice(at)));
}
async function run() {
  banner("");
  const body = {text: $("text").value, labels: $("labels").value.split(",").map(s => s.trim()).filter(Boolean)};
  if ($("threshold").value !== "") body.threshold = Number($("threshold").value);
  const r = await fetch(`/api/d/${encodeURIComponent(dep)}/invoke`, {
    method: "POST", headers: {"content-type": "application/json", "x-gpubox-csrf": csrf}, body: JSON.stringify(body)});
  const type = r.headers.get("content-type") || "";
  const data = type.startsWith("application/json") ? await r.json() : null;
  if (!r.ok) {
    const err = (data && data.error) || {code: String(r.status), cause: "request failed", fix: ""};
    if (err.code === "zero-copies") banner("Scaled to zero. To warm it up, run `gpubox start` in your terminal (it asks for consent).", false);
    else if (err.code === "mfa-required") banner("The gpubox role requires MFA, and this page can't ask for the code yet. Use `gpubox invoke` in your terminal.", false);
    else if (r.status === 503) banner(`${err.cause}. Try again in ${r.headers.get("retry-after") || "30"} s.`, false);
    else banner(`${err.code}: ${err.cause}${err.fix ? " (" + err.fix + ")" : ""}`, true);
    return;
  }
  $("raw").textContent = JSON.stringify(data, null, 2);
  if (data && Array.isArray(data.entities)) highlight(body.text, data.entities);
}
async function load() {
  const r = await fetch(`/api/d/${encodeURIComponent(dep)}/playground`);
  if (!r.ok) { banner("This deployment has no playground here.", true); return; }
  const pg = await r.json();
  $("title").textContent = `Playground: ${dep} (${pg.template})`;
  const ex = (pg.examples || [])[0] || {};
  $("text").value = ex.text || "";
  $("labels").value = (ex.labels || []).join(", ");
}
$("run").addEventListener("click", run);
load();
</script>
</body>
</html>
```

- [ ] **Step 5: Replace the whole file `src/gpubox/ui/static/consent.html` (spec 6: it asks for the MFA code when the role requires one, as the TTY prompt does)**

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
  input.mfa { width: 7em; margin-right: .4rem; font: inherit; }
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
function say(text) { document.getElementById("msg").textContent = text; }
async function decide(p, approve, mfa) {
  const body = {approve};
  if (approve && p.mfa_required) {
    const code = mfa ? mfa.value.trim() : "";
    if (!/^[0-9]{6}$/.test(code)) { say(`${p.deployment}: enter the 6-digit MFA code for the gpubox role first`); return; }
    body.mfa_code = code;
  }
  const r = await fetch(`/api/consent/${encodeURIComponent(p.deployment)}/${encodeURIComponent(p.plan_hash)}`, {
    method: "POST", headers: {"content-type": "application/json", "x-gpubox-csrf": csrf}, body: JSON.stringify(body)});
  const out = await r.json();
  say(r.ok ? `${p.deployment}: ${out.status}` : `${p.deployment}: ${out.error.code}: ${out.error.cause}`);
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
      let mfa = null;
      if (p.mfa_required) {              // the gpubox role requires MFA: the same code the TTY prompt asks for
        mfa = document.createElement("input");
        mfa.className = "mfa";
        mfa.inputMode = "numeric";
        mfa.autocomplete = "one-time-code";
        mfa.maxLength = 6;
        mfa.placeholder = "MFA code";
        mfa.setAttribute("aria-label", `MFA code for ${p.deployment}`);
        td.appendChild(mfa);
      }
      for (const [label, ok] of [["Approve", true], ["Refuse", false]]) {
        const b = document.createElement("button");
        b.textContent = label;
        b.addEventListener("click", () => decide(p, ok, mfa));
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

- [ ] **Step 6: Run it to see it pass**

Run: `uv run --group dev pytest tests/local/test_ui_proxy.py tests/local/test_ui.py -v`
Expected: 28 passed (12 new proxy tests, and every Part A UI test still passes, the consent page ones included).

- [ ] **Step 7: Commit**

```bash
git add src/gpubox/ui/server.py src/gpubox/ui/static/playground.html src/gpubox/ui/static/consent.html tests/local/test_ui_proxy.py
git commit -m "M1a-B: gpubox ui SigV4 invoke proxy (409 at zero copies, checks before AWS, no names), the GLiNER2 playground, the MFA code at consent"
```

---

### Task 13: The end-to-end T2 run through the CLI, a pty and `gpubox ui`

This is the M1a exit check (spec 12). An agent's `deploy` stops at `needs-approval`. A human approves it. The playground proxy serves a real request. `down` passes the verify sweep and prints a receipt. The human approves the deploy through the consent endpoint. That is spec 9.3's UI consent path: a non-TTY `deploy`, the approval, the apply in the UI's thread, and its events. The apply does the re-render, staging, the IC waits and smoke. The human approves `stop`, `start` and `down` on a pty, so both consent paths run for real.

**Files:**
- Create: `tests/aws/test_t2_e2e_cli.py`

**Interfaces:**
- Consumes:
  - everything above. `harness.T2.cli`, `T2.pty`, `harness.wait_event(..., since=)`. Part A `tests/local/test_ui.py` `client`, `post`. `ui.server.UiServer`, `APPLIES`, `CSRF_HEADER`. `consent.pending_path`
- Produces:
  - one T2 test, `test_cli_end_to_end_hero`, run before the demo recording

- [ ] **Step 1: Write the test `tests/aws/test_t2_e2e_cli.py`**

```python
"""T2, the M1a exit check through the real CLI: an agent's deploy stops at needs-approval, the human approves it in
gpubox ui (the UI consent path, spec 9.3: a non-TTY deploy, approval through the consent endpoint, the apply and its
events), invoke serves, `stop` is approved on a TTY, the proxy refuses a call at zero copies, `start` and `down` are
approved on a TTY, and the verify sweep and receipt pass.
Cost: one ml.c6i.xlarge ($0.204/h) for about 30 minutes, about $0.10."""
import json
from datetime import datetime, timezone

import pytest

from gpubox import consent, state
from gpubox.events import FLOWS, read_events, validate_doc, validate_event
from gpubox.ui.server import APPLIES, CSRF_HEADER, UiServer
from tests.aws import t2 as harness
from tests.local.test_ui import client, post


def _json_lines(r) -> list[dict]:
    return [json.loads(x) for x in r.stdout.decode().splitlines() if x.strip()]


@pytest.mark.aws
def test_cli_end_to_end_hero(t2):
    dep, app_dir = t2.init_hero("e2e")
    d, prefixes, srv = str(app_dir), (), None
    try:
        p = t2.cli("plan", "--dir", d, "--json")
        assert p.returncode == 0, p.stderr.decode()
        doc = json.loads(p.stdout)
        prefixes = tuple(x["name"].split("/", 3)[3] for x in doc["resources"] if x["kind"] in ("weights", "bundle"))
        agent = t2.cli("deploy", "--dir", d, "--json")                          # no TTY: the agent's view
        assert agent.returncode == 3, agent.stderr.decode()
        na = _json_lines(agent)[-1]
        assert (na["phase"], na["status"]) == ("result", "needs-approval")
        h = na["detail"]["plan_hash"]
        assert consent.pending_path(dep, h).exists()

        srv = UiServer(0).start_in_thread()                                     # the human approves in gpubox ui
        c = client(srv)
        item = next(x for x in c.get("/api/consent").json()["pending"] if x["plan_hash"] == h)
        assert (item["command"], item["approvable"], item["mfa_required"]) == ("deploy", True, False)
        assert (item["account"], item["region"]) == (harness.ACCOUNT, harness.REGION)
        since = datetime.now(timezone.utc)
        r = post(c, srv, f"/api/consent/{dep}/{h}", {"approve": True})
        assert r.status_code == 202, r.text
        harness.wait_event(dep, "ready", "succeeded", 2400, since=since)       # the apply runs in the UI's thread
        for t in list(APPLIES):                                                 # it releases the lock and the plan
            t.join(120)
        evs = read_events(state.events_path(dep))
        for e in evs:
            validate_event(e)
        done = [e["phase"] for e in evs if e["status"] == "succeeded" and e["phase"] not in ("plan", "state")]
        assert done == FLOWS["sagemaker-deploy"][1:]                            # consent, stage-weights ... ready
        assert [e["detail"]["via"] for e in evs if e["phase"] == "consent" and e["status"] == "succeeded"] == ["ui"]
        assert not consent.pending_path(dep, h).exists()                        # the approved plan is consumed

        inv = t2.cli("invoke", "--dir", d, "--data", json.dumps(harness.HERO_BODY), "--json")
        assert inv.returncode == 0, inv.stderr.decode()
        body = json.loads(inv.stdout)
        validate_doc("invoke", body)
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in body["body"]["entities"])
        st = t2.cli("status", "--dir", d, "--json")
        assert st.returncode == 0 and json.loads(st.stdout)["state"] == "serving"
        logs = t2.cli("logs", "--dir", d, "--since", "30m", "--json")
        assert logs.returncode == 0 and all({"ts", "source", "message"} <= set(x) for x in _json_lines(logs))

        code, out = t2.pty("stop", "--dir", d)                                  # the human types yes
        assert code == 0 and "0 copies now" in out, out[-3000:]
        hdr = {"origin": f"http://127.0.0.1:{srv.launch.port}", CSRF_HEADER: srv.launch.csrf}
        cold = c.post(f"/api/d/{dep}/invoke", json=harness.HERO_BODY, headers=hdr)
        assert cold.status_code == 409 and cold.json()["error"]["code"] == "zero-copies"

        code, out = t2.pty("start", "--dir", d)
        assert code == 0 and "1 copy now" in out, out[-3000:]
        warm = c.post(f"/api/d/{dep}/invoke", json=harness.HERO_BODY, headers=hdr)
        assert warm.status_code == 200 and warm.headers["content-type"].startswith("application/json")
        assert any(e["label"] == "person" for e in warm.json()["entities"])
        srv.stop()
        srv = None

        plan_down = t2.cli("down", "--plan", "--dir", d, "--json")
        assert plan_down.returncode == 0 and json.loads(plan_down.stdout)["command"] == "down"
        code, out = t2.pty("down", "--dir", d)
        assert code == 0 and "is down" in out, out[-3000:]
        rec = json.loads(state.receipt_path(dep).read_text())
        assert rec["leftovers"] == [] and rec["usd_upper_bound"] > 0
        for e in _json_lines(t2.cli("events", "--dir", d, "--json")):
            validate_event(e)
        assert t2.leftovers(dep, prefixes) == []
    finally:
        if srv is not None:
            srv.stop()
        assert t2.reap(dep, prefixes) == []
```

- [ ] **Step 2: Check that it collects**

Run: `uv run --group dev pytest tests/aws/test_t2_e2e_cli.py -v`
Expected: 1 skipped, because it needs `GPUBOX_T2=1`. It collects cleanly.

- [ ] **Step 3: Run it (credentials fresh)**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_e2e_cli.py -v -s`
Expected: 1 passed. `plan` exits 0. The no-TTY `deploy` exits 3 with a `needs-approval` result and a pending plan. The consent endpoint approves that plan (202). The apply in the UI's thread succeeds every phase from `consent` (via `ui`) to `ready`. Every event validates, and the apply consumes the plan. `invoke --json` returns Ada as a person. `status` says serving. `logs --since 30m --json` exits 0. The pty `stop` prints "0 copies now". The proxy answers 409 `zero-copies`. The pty `start` prints "1 copy now", and the proxy then answers 200. `down --plan` lists the ledger. The pty `down` prints "is down". `receipt.json` has no leftovers and a cost above $0. Every event validates. The reaper finds nothing. Cost: one ml.c6i.xlarge for about 30 minutes, about $0.10.

- [ ] **Step 4: Commit**

```bash
git add tests/aws/test_t2_e2e_cli.py
git commit -m "M1a-B: end-to-end T2: needs-approval, UI-approved deploy, invoke, pty stop, proxy, start, down"
```

---

### Task 14: Two instances behind one endpoint (done in M0 (i))

Nothing to build or run: M0 spike (i) answered this on 2026-10-11 in <test-account>, so this task has no files, tests, cost or commit.
- **Evidence:** `tests/spike/test_i_multi_instance.py`, `docs/spikes/m0/i.json`, and section (i) of `docs/spikes/2026-10-11-m0-results.md`.
- **What ran:** GLiNER2 on the Ray CPU DLC, on an endpoint with `MaxInstanceCount` 2. Each copy reserved 2 cores + 4096 MB, so two copies can't share one ml.c6i.xlarge. Going from 1 copy to 2 made SageMaker add the second instance. Both copies were InService 372 s later on 2 instances. All 48 concurrent requests (8 at a time) returned 200, spread over both containers (32 and 16 by hostname). Leftovers `[]`.
- **The rule:** horizontal scale on SageMaker means more IC copies (the scalable target's `MaxCapacity`) and a higher `MaxInstanceCount`. Ray is single-node per copy. Each copy is its own one-node Ray. SageMaker does not use Ray's autoscaler or its multi-node features (multi-node Ray belongs to the EKS target).
- **In M1a:** gpubox keeps max 1 instance and max 1 copy. M2's max-copies setting builds on this rule.

---

### Task 15: vLLM Qwen3-0.6B on ml.g6.xlarge (conditional)

Do this task only if M0 (c) passed and the GPU quota allows it (spec 12, M1a row). If not, record it as blocked. On 2026-10-11 `docs/spikes/m0/c.json` says passed, on `al2023-ami-sagemaker-inference-gpu-4-1`. A chat request to `/invocations` returned 200. Like every T2 test, it runs in <test-account>. That account has 1 ml.g6.xlarge endpoint instance of quota (working-rules). The test skips as blocked when that one instance is in use.

**Files:**
- Modify: `src/gpubox/engines.lock.json` (`llm -> huggingface-vllm`), `src/gpubox/targets/sagemaker/render.py` (the vLLM container), `src/gpubox/invoke/sagemaker.py` (`BODY_ROUTED`: no `route=` for chat or completions), `src/gpubox/targets/sagemaker/apply.py` and `lifecycle.py` (the LLM smoke request)
- Create: `tests/unit/test_sagemaker_vllm.py`, `tests/aws/test_t2_vllm.py`, `docs/spikes/m1a-vllm.json` (written by the test)

**Interfaces:**
- Consumes:
  - Task 1 `images.for_template`. Task 3 `render._container`, `render.GPU_IC`. Task 8 `apply.smoke_request`, `apply.wait_ic` (placement retries). Task 10 `lifecycle.run`. Task 4 fixture `t2`. `tests/spike/sm.py` `gpu_quota_ok(s, instance)` (live, read-only)
- Produces:
  - `render.served_model_name(model)` (for example `qwen3-0-6b`) and `render.VLLM_MAX_MODEL_LEN = "8192"`. The `huggingface-vllm` container gets the env `SM_VLLM_MODEL=/opt/ml/model`, `SM_VLLM_HOST`, `SM_VLLM_MAX_MODEL_LEN`, `SM_VLLM_SERVED_MODEL_NAME`, and `HF_ENABLE_LMCACHE=0`. Research change 4: LMCache's CPU KV offload defaults to half of host RAM, about 7 GB of ml.g6.xlarge's 16 GiB host. The container takes the weights as the `S3Prefix` ModelDataSource
  - `invoke.sagemaker.BODY_ROUTED = ("/v1/chat/completions", "/v1/completions")`: these never get CustomAttributes `route=`. Research change 3: neither the HF vLLM image nor vLLM 0.30.0 reads CustomAttributes. `/invocations` picks chat or completions by body shape (M0 (c)'s chat request had none). The Ray `route=/predict` path stays as M0 (a) proved it
  - `apply.smoke_request(template, model="")`: a short, non-streaming chat completion for `llm`

- [ ] **Step 1: Check the gate.** Read `docs/spikes/m0/c.json`. The gate fails if `status` isn't `passed`. It also fails if the T2 test below skips because the account's one ml.g6.xlarge endpoint instance is in use (`L-D470D954`). On a failed gate, add `vLLM Qwen3-0.6B: blocked (<reason>)` to the top entry of `docs/progress.md`. Commit it with the message `M1a-B: vLLM blocked (<reason>)`. Then skip the rest of this task.

- [ ] **Step 2: Write the failing test `tests/unit/test_sagemaker_vllm.py`**

```python
from gpubox.invoke.sagemaker import route_attributes
from gpubox.targets.sagemaker import images
from gpubox.targets.sagemaker.apply import smoke_request
from gpubox.targets.sagemaker.render import Inputs, deploy_requests, lint, validate

DEP = "qwen3-0-6b-0a1b2c"
SHA = "c1899de289a04d12100db370d81485cdf75e47ca"


def test_vllm_on_g6_is_env_only_with_the_gpu_sizing_rule_and_an_ami():
    e = images.for_template("llm")
    reqs = deploy_requests(Inputs(deployment=DEP, app="test-run", model="Qwen/Qwen3-0.6B", revision=SHA, template="llm",
                                  instance_type="ml.g6.xlarge", engine=e, bucket="gpubox-123456789012-us-east-1",
                                  runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
                                  weights_files=("config.json", "model.safetensors"), bundle_sha256=None))
    lint(reqs)
    validate(reqs)
    by = {r["kind"]: r for r in reqs}
    assert "bundle" not in by
    c = by["model"]["request"]["PrimaryContainer"]
    assert c["Environment"] == {"SM_VLLM_MODEL": "/opt/ml/model", "SM_VLLM_HOST": "0.0.0.0",
                                "SM_VLLM_MAX_MODEL_LEN": "8192", "SM_VLLM_SERVED_MODEL_NAME": "qwen3-0-6b",
                                "HF_ENABLE_LMCACHE": "0"}                       # research change 4
    assert by["endpoint-config"]["request"]["ProductionVariants"][0]["InferenceAmiVersion"] == \
        "al2023-ami-sagemaker-inference-gpu-4-1"                               # cu130: gpu-4-1 only (change 5)
    assert c["ModelDataSource"]["S3DataSource"]["S3Uri"].endswith(f"weights/Qwen--Qwen3-0.6B/{SHA}/")
    assert by["endpoint-config"]["request"]["ProductionVariants"][0]["InferenceAmiVersion"] == e.ami
    assert by["inference-component"]["request"]["Specification"]["ComputeResourceRequirements"] == {
        "NumberOfCpuCoresRequired": 1, "MinMemoryRequiredInMb": 512, "NumberOfAcceleratorDevicesRequired": 1}


def test_vllm_smoke_is_one_short_chat_completion_on_the_default_route():
    body, route = smoke_request("llm", "Qwen/Qwen3-0.6B")
    assert body == {"model": "qwen3-0-6b", "messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}
    # Research change 3: /invocations dispatches chat and completions by body shape, so route= is never sent.
    assert route == "/v1/chat/completions" and route_attributes(route) is None
    assert route_attributes("/v1/completions") is None
    assert route_attributes("/predict") == "route=/predict"                     # the Ray apps, as M0 (a) proved
```

- [ ] **Step 3: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_sagemaker_vllm.py -v`
Expected: 2 failed: `llm` has no image yet (`template-unavailable`), and `smoke_request` takes no model.

- [ ] **Step 4: In `src/gpubox/engines.lock.json`, map the LLM template.** Replace:

```json
  "templates": {"gliner2": "ray-cpu"}
```

with:

```json
  "templates": {"gliner2": "ray-cpu", "llm": "huggingface-vllm"}
```

- [ ] **Step 5: In `src/gpubox/targets/sagemaker/render.py`, add the fixed max model length.** Replace:

```python
RAY_ENGINES = ("ray-cpu", "ray-cuda")
```

with:

```python
RAY_ENGINES = ("ray-cpu", "ray-cuda")
VLLM_MAX_MODEL_LEN = "8192"                 # the fixed M1a default (spec section 12, M1a row)
```

- [ ] **Step 6: Add `served_model_name` above `_container`.** Replace:

```python
def _container(inp: Inputs) -> dict:
```

with:

```python
def served_model_name(model: str) -> str:
    """The name vLLM serves the model under (the OpenAI `model` field)."""
    return ids.slugify(ids.app_name(model))


def _container(inp: Inputs) -> dict:
```

- [ ] **Step 7: Render the vLLM container before the final `raise` in `_container`.** Replace:

```python
    raise ValueError(f"no container render for engine {inp.engine.key}")
```

with:

```python
    if inp.engine.key == "huggingface-vllm":            # env only: the staged weights are the model directory (M0 (c))
        return {"Image": inp.engine.uri,
                "Environment": {"SM_VLLM_MODEL": "/opt/ml/model", "SM_VLLM_HOST": "0.0.0.0",
                                "SM_VLLM_MAX_MODEL_LEN": VLLM_MAX_MODEL_LEN,
                                "SM_VLLM_SERVED_MODEL_NAME": served_model_name(inp.model),
                                # Research change 4: LMCache's CPU KV offload takes half the host's RAM by default,
                                # about 7 GB of ml.g6.xlarge's 16 GiB (M1a's only GPU type).
                                "HF_ENABLE_LMCACHE": "0"},
                "ModelDataSource": {"S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"}}}
    raise ValueError(f"no container render for engine {inp.engine.key}")
```

- [ ] **Step 8: In `src/gpubox/invoke/sagemaker.py`, never send `route=` for chat or completions.** Replace:

```python
def route_attributes(route: str | None) -> str | None:
    return f"route={route}" if route else None
```

with:

```python
# Research change 3: neither the HF vLLM image nor vLLM 0.30.0 reads CustomAttributes; /invocations picks chat or
# completions by body shape (M0 (c)'s chat request sent none). So these routes never get route=. The Ray apps route on
# it (M0 (a)), so every other route keeps it.
BODY_ROUTED = ("/v1/chat/completions", "/v1/completions")


def route_attributes(route: str | None) -> str | None:
    return f"route={route}" if route and route not in BODY_ROUTED else None
```

- [ ] **Step 9: In `src/gpubox/targets/sagemaker/apply.py`, smoke an LLM with one short chat completion.** Replace:

```python
def smoke_request(template: str) -> tuple[dict, str]:
    pg = playground(template)
    return pg["examples"][0], pg["route"]
```

with:

```python
def smoke_request(template: str, model: str = "") -> tuple[dict, str]:
    pg = playground(template)
    body = dict(pg["examples"][0])
    if template == "llm":                          # one short, non-streaming completion
        body = {"model": render.served_model_name(model), "messages": body["messages"], "max_tokens": 16}
    return body, pg["route"]
```

- [ ] **Step 10: And pass the model in `deploy`.** Replace:

```python
    body, route = smoke_request(plan["template"])
```

with:

```python
    body, route = smoke_request(plan["template"], plan["model"])
```

- [ ] **Step 11: And in `lifecycle.run`.** Replace:

```python
        body, route = smoke_request(plan["template"])
```

with:

```python
        body, route = smoke_request(plan["template"], plan["model"])
```

- [ ] **Step 12: Run the whole T0 suite**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 263 passed, 0 failed.

- [ ] **Step 13: Write the T2 test `tests/aws/test_t2_vllm.py`**

```python
"""T2, conditional: vLLM Qwen3-0.6B on ml.g6.xlarge, only when M0 (c) passed and the account's one g6 endpoint
instance is free (a live, read-only check). It also measures the LLM wake from 0 instances (spec 13), and writes
docs/spikes/m1a-vllm.json. Cost: ml.g6.xlarge ($1.1267/h) for about 60 minutes, about $1.15."""
import json
import time

import pytest

from gpubox import targets
from gpubox.config import load_user
from gpubox.invoke.sagemaker import invoke_deployment
from tests.aws import t2 as harness
from tests.spike import sm as spike

QWEN = "Qwen/Qwen3-0.6B"
C_JSON = harness.REPO / "docs/spikes/m0/c.json"
OUT = harness.REPO / "docs/spikes/m1a-vllm.json"
CHAT = {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}


def _instances(t2, dep: str) -> int:
    ep = t2.admin.client("sagemaker").describe_endpoint(EndpointName=f"gpubox-{dep}")
    return ep["ProductionVariants"][0].get("CurrentInstanceCount", 0)


@pytest.mark.aws
def test_vllm_qwen3_deploy_invoke_cold_wake_down(t2, approve_plan):
    c = json.loads(C_JSON.read_text())
    if c.get("status") != "passed":
        pytest.skip(f"blocked: M0 (c) is {c.get('status')}")
    if not spike.gpu_quota_ok(t2.admin, "ml.g6.xlarge"):
        pytest.skip("blocked: no free ml.g6.xlarge endpoint instance (quota L-D470D954)")
    dep, app_dir = t2.init_hero("qwen", model=QWEN)
    sm, prefixes, result = targets.get("sagemaker"), (), {"passed": False, "account": t2.account}
    try:
        doc = harness.plan("deploy", app_dir)
        assert (doc["template"], doc["instance_type"], doc["account"]) == ("llm", "ml.g6.xlarge", harness.ACCOUNT)
        prefixes = harness.blob_prefixes(doc)
        t0 = time.time()
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        result["deploy_s"] = round(time.time() - t0, 1)
        out = json.loads(invoke_deployment(dep, json.dumps(CHAT).encode(), route="/v1/chat/completions",
                                           user=load_user(), region=harness.REGION, account=t2.account).body)
        assert out["choices"][0]["message"]["content"], out
        stop = harness.plan("stop", app_dir)
        sm.apply(stop, approve_plan(stop), harness.emitter(dep))
        t1 = time.time()
        while _instances(t2, dep) > 0 and time.time() - t1 < 3600:
            time.sleep(30)
        result["stop_to_zero_instances_s"] = round(time.time() - t1, 1)
        assert _instances(t2, dep) == 0
        start = harness.plan("start", app_dir)
        t3 = time.time()
        sm.apply(start, approve_plan(start), harness.emitter(dep))          # start ends with a smoke request
        result["cold_start_s"] = round(time.time() - t3, 1)               # the LLM wake from 0 instances
        down = harness.plan("down", app_dir)
        assert sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]["leftovers"] == []
        result["passed"] = True
    finally:
        result["leftovers"] = t2.reap(dep, prefixes)
        OUT.write_text(json.dumps(result, indent=2) + "\n")
    assert result["leftovers"] == []
```

- [ ] **Step 14: Run it**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws/test_t2_vllm.py -v -s`
Expected: 1 passed. The plan picks ml.g6.xlarge in <test-account>, on `al2023-ami-sagemaker-inference-gpu-4-1`. The IC places with 1 core + 512 MB + the GPU (397 s in M0 (c), which ran with LMCache on). This is the first run with `HF_ENABLE_LMCACHE=0`. A chat completion answers, sent with no CustomAttributes. After `stop` the instance goes away. `start` from 0 instances records the LLM wake (M0 estimated about 9 min). `down` leaves nothing. `docs/spikes/m1a-vllm.json` has the timings. A g6 endpoint can take 27 min to start (M0 (e)). The deploy prints a progress line every 2 minutes while it waits. Cost: ml.g6.xlarge at $1.1267/h for about an hour, about $1.15.

- [ ] **Step 15: Record the LLM wake.** Add the `deploy_s` and `cold_start_s` values from `docs/spikes/m1a-vllm.json` to the top entry of `docs/progress.md`. Then note under (c) in `docs/spikes/2026-10-11-m0-results.md` that M1a measured the LLM wake.

- [ ] **Step 16: Commit**

```bash
git add src/gpubox/engines.lock.json src/gpubox/targets/sagemaker/render.py src/gpubox/invoke/sagemaker.py src/gpubox/targets/sagemaker/apply.py src/gpubox/targets/sagemaker/lifecycle.py tests/unit/test_sagemaker_vllm.py tests/aws/test_t2_vllm.py docs/spikes/m1a-vllm.json docs/spikes/2026-10-11-m0-results.md docs/progress.md
git commit -m "M1a-B: vLLM Qwen3-0.6B on ml.g6.xlarge (AL2023 GPU AMI), and the measured LLM wake"
```

---

### Task 16: The `gpubox-deploy` skill, the docs, and the full run

**Files:**
- Create: `skills/gpubox-deploy/SKILL.md`, `tests/unit/test_skill.py`
- Modify: `docs/verification.md` (append the T2 section), `docs/specs/2026-10-11-gpubox-interfaces.md` (sections 1, 2, 3, 4, 5.9, 6.3 and 7: the contract Part B added, and bootstrap 0.6-draft), `docs/specs/2026-10-11-gpubox-design.md` (section 4 step 1, Idle and Teardown, section 7 MFA and least privilege, and section 9.7: Part B's rulings), `docs/README.md` (plans list), `docs/progress.md` (log entry, with the open questions for the human)

**Interfaces:**
- Consumes:
  - the CLI surface from Task 11 and the event contract (Part A `events.TERMINAL_PHASE`: `deploy -> ready`, `stop -> stop`, `start -> smoke`, `down -> receipt`)
  - every name, code, document, detail key, deadline and route that Tasks 1 to 15 added or changed
- Produces:
  - a hand-written `skills/gpubox-deploy/SKILL.md` (spec 10): plan, relay `needs-approval`, follow events to a terminal phase, stop and report on `superseded` or `expired`, never start `gpubox ui` and never give its token to anyone
  - `docs/verification.md` T2 section, with the cost of every T2 test
  - the interfaces doc and the design spec agree with the code at the end of M1a. The progress entry lists the judgement calls the human hasn't ruled on

- [ ] **Step 1: Write the failing test `tests/unit/test_skill.py`**

```python
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / "skills/gpubox-deploy/SKILL.md"


def frontmatter(text: str) -> dict:
    head = text.split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.strip().splitlines())


def test_frontmatter_follows_the_agent_skills_format():
    meta = frontmatter(SKILL.read_text())
    assert set(meta) == {"name", "description"} and meta["name"] == "gpubox-deploy"
    assert 0 < len(meta["description"]) <= 1024


def test_the_skill_relays_consent_and_never_approves():
    body = SKILL.read_text()
    for must in ("needs-approval", "gpubox events --dir <dir> --follow --json", "superseded", "expired",
                 "Never run `gpubox ui` yourself", "gpubox down --plan --json", "zero-copies"):
        assert must in body, must
    assert "--yes" not in body.replace("there is no `--yes` flag", "")
```

- [ ] **Step 2: Run it to see it fail**

Run: `uv run --group dev pytest tests/unit/test_skill.py -v`
Expected: 2 failed with `FileNotFoundError` (no SKILL.md yet).

- [ ] **Step 3: Create `skills/gpubox-deploy/SKILL.md`**

```markdown
---
name: gpubox-deploy
description: Deploy a Hugging Face model into the user's own AWS account with the gpubox CLI (SageMaker, private, scale to zero). Use when the user asks to deploy, host or serve a model such as fastino/gliner2-base-v1 in their AWS account, or to stop, start or tear down a gpubox deployment. You plan and relay; a human approves every change.
---

# gpubox-deploy

gpubox turns a Hugging Face model ID into a private, scale-to-zero SageMaker endpoint in the user's own AWS account.
You drive the read-only commands and relay plans. **You never approve anything.** Every command that creates, changes
or deletes cloud resources stops at a consent gate that only a human can pass, on their own terminal or in `gpubox ui`.

## Before you start
- `gpubox bootstrap status --json` must succeed. If it fails with `bootstrap-missing`, run `gpubox bootstrap print`
  and show the human its output: an admin applies the stack once. Don't apply it yourself.
- Endpoint quotas start at 0 in new AWS accounts. A plan that stops with `quota` names the quota code and a request
  link; relay both. The human files the request (approval can take days).

## Deploy
1. `gpubox init <org/name> --json` writes `./<org>--<name>/` (`app/`, `gpubox.toml`, `playground.json`) and prints the
   deployment ID. M1a deploys the `gliner2` template; other templates stop with `template-unavailable`.
2. `gpubox plan --dir <dir> --json`. Show the human the account, region, instance type, `price_per_hour`, the
   `idle_tail` (minutes until it scales to zero and billing stops) and every resource. A plan that stops has an
   `error` with a `fix`; relay the fix.
3. `gpubox deploy --dir <dir> --json`. You have no TTY, so it exits 3 with a `result` line whose status is
   `needs-approval`, and leaves a pending plan. Tell the human, in these words or close:
   "gpubox needs your approval for plan `<first 12 of plan_hash>`. Run `gpubox deploy --dir <dir>` in your own terminal
   and type yes, or run `gpubox ui` and approve it there. It expires at `<expires_at>`."
4. Wait with `gpubox events --dir <dir> --follow --json` (or poll `gpubox status --dir <dir> --json`) until a terminal
   phase: `ready` succeeded, or any `failed` event.
   - `superseded` or `expired` on a `consent` event: stop and report. Don't re-plan in a loop.
   - Any `failed` event: report its `error.class`, `code`, `cause` and `fix` verbatim. Don't retry on your own. When
     the fix says the endpoint is still billing, say so first: the human decides between `gpubox down` and a fix.
5. On `ready`, report the deployment ID and the `smoke` result. Don't send your own test request unless the human
   asks. Then `gpubox invoke --dir <dir> --data '<json>'` is fine: it never wakes a deployment.

## Calls, logs and status
- `gpubox invoke --dir <dir> --data '{"text": "...", "labels": ["person", "company"]}' --json`.
  - `zero-copies` means it's scaled to zero: tell the human to run `gpubox start` (it needs their consent).
  - `model-loading` means the model is still loading: wait a minute and try once more.
  - `load-failed` means the model failed to load and never will as it is: report the cause and `gpubox logs`, and
    don't retry.
- `gpubox status --json`, `gpubox logs --since 30m --json` and `gpubox events --json` are read-only; use them freely.

## Stop, start, down
`gpubox stop`, `gpubox start` and `gpubox down` are consent-gated exactly like `deploy`: run them with `--json`,
relay the `needs-approval` result, and follow events (`stop` ends at phase `stop`, `start` at `smoke`, `down` at
`receipt`). `gpubox down --plan --json` is read-only: show it before asking for a teardown. After `down`, report the
receipt: what was removed, what was kept because another deployment shares it, any leftovers, and the cost.

## Never
- Never run `gpubox ui` yourself, and never pass on its token or link. Ask the human to run it; it opens their browser.
- Never look for a way around consent: there is no `--yes` flag, environment variable or config key, and editing files
  under `~/.gpubox/` isn't allowed.
- Never pass `--profile` to a gated command; gpubox uses `[aws] profile` from `~/.gpubox/config.toml`.
- Never make anything public, and never put tokens or keys in `app/` (the plan's secret scan stops on them).
```

- [ ] **Step 4: Run it to see it pass**

Run: `uv run --group dev pytest tests/unit/test_skill.py -v`
Expected: 2 passed.

- [ ] **Step 5: Append to `docs/verification.md`**

```markdown
## T2 in practice (M1a part B)
- **Run:** `GPUBOX_T2=1 uv run --group dev pytest tests/aws -v`, with fresh credentials. Run T2 only while no spike test runs: they share the account's quotas. (Two instances behind one endpoint is M0 spike (i)'s result, `docs/spikes/m0/i.json`; T2 doesn't repeat it.)
- **Identity:** gpubox runs as its operator role `gpubox`, assumed from the `<admin test profile>` profile (spec 9.3). Only the harness's account pin, the session stack and the reaper run as admin.
- **A private HOME per test:** `~/.gpubox/config.toml` holds `profile = "<admin test profile>"` and `region = "us-east-1"`. The test profiles are copied from `~/.gpubox-test/aws-config` with each `credential_process` run as `/usr/bin/env HOME=<your home> <credential helper> ...`, because your credential helper reads its SSO session from the real HOME. `AWS_CONFIG_FILE` points at the copy; `~/.aws` is never read.
- **Account pin:** <test-account>, like every AWS test (working-rules). Any other account stops the test before its first call.
- **The session stack:** the `t2` fixture depends on `aws_stack`, imported from `tests/spike/conftest.py`, so T2 and the spike share one stack lifecycle and its locks. The first session in creates the `gpubox` stack. The last one out reaps every test resource with the fixtures, which now include `bundles/` as well as `weights/`, then deletes the stack and verifies. Each session therefore restages the hero weights (about 834 MB from the CLI host).
- **Names and tags:** a test app is tagged `gpubox:app=test-<deployment id>`, so the reaper's run ID is the deployment ID. gpubox's names (`gpubox-<id>`, `gpubox-<id>-<hash8>`) and its content-addressed keys (`bundles/<sha256>.tar.gz`, `weights/<org>--<name>/<sha>/`) reach the reaper through `s3_prefixes` (`--prefix` on the command line).
- **Consent:** library tests approve with `approve_plan` (and `tests/aws/deploy_child.py` the same way, in its own process). CLI tests answer the real prompt on a pty (`T2.pty`). The end-to-end test approves the agent's non-TTY `deploy` through the real consent endpoint (spec 9.3's UI consent path), and `stop`, `start` and `down` on a pty.
- **Wake:** the lifecycle test runs spec 9.3's wake step once for the Ray CPU family: a raw InvokeEndpoint at 0 copies gets 400 "has no capacity" and the wake alarm brings a copy back. The deploy tests check the scaling wiring with Describe calls (`harness.assert_scaling_armed`).
- **Operator deletes:** M0 tore down as admin only. Task 8's deploy test runs the first DeleteInferenceComponent as the operator role, and every `down` after it deletes as the operator too.
- **Scaling IAM:** bootstrap 0.6-draft tag-scopes the Application Auto Scaling writes, as a guard against accidental changes to untagged foreign targets. `test_t2_scaling_iam.py` asks IAM's policy simulator about the operator role's attached policy on a made-up scalable-target ARN (a foreign target is never created or touched): untagged changes are denied, and a request that sends `gpubox:app` (tagged registration, TagResource) is the recorded residual (`RESIDUAL`). The deploy test makes the real scaling calls as the operator on its own tagged target.
- **Cleanup:** every test ends with `t2.reap(...)` in `finally` and fails if anything was left; a test that only expects a refusal does too, so a regression that deploys anyway can't leave an endpoint billing. A passing test has already run `gpubox down`, so the reaper finds nothing. `down` also removes the weights prefix when no other gpubox Model uses it, so the next test restages it. The per-test reaper never deletes the shared `weights/` prefix itself (`harness.reapable`); only the session-end `aws_stack` sweep does.
- **One at a time:** `~/.gpubox-spike-locks/t2.lock`.
- **GPU:** the vLLM test skips as blocked when the account's one ml.g6.xlarge endpoint instance is in use (`tests/spike/sm.py` `gpu_quota_ok`, a live, read-only check).
- **Cost per test** (ml.c6i.xlarge at $0.204/h, ml.g6.xlarge at $1.1267/h, us-east-1):

  | Test | Resources | Time | Cost |
  |---|---|---|---|
  | `test_t2_harness`, `test_t2_aws`, `test_t2_plan`, `test_t2_bootstrap`, `test_t2_scaling_iam`, `test_apply_refuses_a_changed_plan` | none | under 1 min each | $0 |
  | `test_t2_ship` | S3 under `spike/<run>/` | 1 min | under $0.01 |
  | `test_deploy_serves_then_down_leaves_nothing` | 1 x ml.c6i.xlarge | about 15 min | about $0.05 |
  | `test_down_while_ic_creating_deletes_the_endpoint_directly` | 1 x ml.c6i.xlarge | about 10 min | about $0.04 |
  | `test_stop_refuses_invoke_without_waking_then_start_serves` | 1 x ml.c6i.xlarge | about 45 min | about $0.15 |
  | `test_cli_end_to_end_hero` | 1 x ml.c6i.xlarge | about 30 min | about $0.10 |
  | `test_vllm_qwen3_deploy_invoke_cold_wake_down` | 1 x ml.g6.xlarge | about 60 min | about $1.15 |
  | the session stack (once per session) | a bucket and two roles | about 2 min to create, 2 to delete | $0 |
  | the whole suite | | | about $1.50 |

- No moto, botocore Stubber, `unittest.mock`, or fake Hub, AWS or Kubernetes responses anywhere. Request shapes are checked offline against botocore's bundled models (`render.validate`).
```

- [ ] **Step 6: Bring `docs/specs/2026-10-11-gpubox-interfaces.md` up to the code.** The plan copied its names from this contract, and Tasks 1 to 15 added to it. Make these edits:

  1. Section 1. Replace "`--context <ctx>` and `-n/--namespace <ns>` (EKS), `--no-color`." with "`--context <ctx>` and `-n/--namespace <ns>` (EKS), `--no-color`. Consent-gated commands (`deploy`, `stop`, `start`, `idle`, `down`) refuse `--profile` with exit 2: they use `[aws] profile`, so an approval in `gpubox ui` applies as the same identity."
  2. Section 2. Replace the class-to-phase table (its header row through the `teardown` row) with:

     ```markdown
     | Class | Raised in phases | Typical `code` values |
     |---|---|---|
     | `preflight` | `plan`, `preflight`, `render`, `diff`, `consent`, `apply-check`, `validate-key`, `validate-access`, `create-model`, `create-endpoint-config`, `scaling-armed`, and the identity pin before any write | `quota`, `bootstrap-missing`, `bootstrap-incomplete`, `identity-mismatch`, `secret-scan`, `bundle-symlink`, `no-app`, `bundle-too-large`, `lint`, `gated-repo`, `plan-changed`, `refused`, `expired`, `superseded`, `applying`, `provider-key`, `template-unavailable`, `target-unavailable`, `no-model`, `not-deployed`, `instance-mismatch`, `instance-not-allowed`, `model-too-large`, `busy`, `endpoint-change`, `endpoint-failed`, `scaling-not-armed`, `no-region`, `region-unsupported`, `no-profile`, `no-credentials`, `aws-unreachable`, `mfa-required`, `mfa-expired`, `mfa-session-too-short`, and the AWS code of a denied call (`AccessDeniedException`, `Forbidden`) |
     | `ship` | `stage-weights`, `bundle` | `hub-download`, `s3-unreachable`, S3 upload error codes |
     | `capacity` | `create-endpoint`, `create-ic`, `swap`, `stop`, `start`, `pods-scheduled`, an EKS upgrade that doesn't finish | `ResourceLimitExceeded`, `InsufficientCapacity`, `placement`, `endpoint-failed`, `ic-failed`, `timeout`, `FailedScheduling` |
     | `container` | `container-start`, `image-pull` | `CannotStartContainerError`, `container-start`, `ic-missing`, `endpoint-failed`, `timeout`, `ImagePullBackOff` |
     | `health` | `ic-in-service`, `serve-deploy`, `ready` | `health-check` |
     | `model-load` | `model-load`, and `smoke` when the app answers `load-failed` | `oom`, `model-load`, `load-failed`, `timeout` |
     | `invoke` | `smoke`, and every `gpubox invoke` or proxy call | `zero-copies`, `waking`, `model-loading`, `ModelError`, `not-deployed`, `bad-body`, `body-too-large`, `timeout`, `aws-unreachable` |
     | `teardown` | `down-stop-billing`, `down-delete`, `down-sweep`, `receipt` | `delete-timeout`, `billable-leftovers` |
     ```

     Then, after the "**Still loading:**" bullet, add:

     ```markdown
     - **Load failed:** once a Ray app's model load has failed, the app answers 500 `{"error":"load-failed","detail"}`, which reaches the caller as 424 `ModelError`. gpubox reports class `model-load`, code `load-failed`, with the app's detail as the cause, and the smoke request doesn't retry it.
     - **Still billing:** a deploy that fails once its endpoint exists says in its fix that the endpoint still bills, with the rate, and names `gpubox down`. A smoke failure still arms scale to zero. A `down` that stops early says in its cause what still bills and whether scale to zero is still armed.
     - **One failure, one event:** a failure already carried by a phase event or a `consent` `failed` event isn't repeated. Any other failure of an apply appends one terminal `failed` event (the command's last phase), with class `internal` and code `internal-error` (and a `traceback_id`) for a bug, or code `interrupted` for Ctrl-C, so `gpubox events --follow` always ends.
     - **Read-only paths:** a denied or failed AWS read in `plan`, `status`, `logs` or the re-render before an apply is `preflight` with the AWS code, never an internal error.
     ```
  3. Section 3. After the "**`needs-approval` result:**" paragraph, add:

     ```markdown
     **Other documents (M1a part B):**
     - `status --json`: `v`, `deployment`, `target`, `state` (`initialized` or `deleted` from the index; otherwise read live: `not-deployed`, `creating`, `failed`, `scaled-to-zero`, `waking`, `serving`, `updating`), and once deployed `account`, `region`, `instance_type`, `price_per_hour`, `endpoint_status`, `ic_status`, `copies` and `instances` (each `{current, desired}`), and `scaling_armed`.
     - `invoke --json`: `v`, `deployment`, `content_type`, `body` (the parsed JSON reply). A reply that isn't JSON goes to stdout as raw bytes.
     - `logs --json`: one line per log event, `{v, ts, source, message}`, where `source` is `endpoint` or `ic` and messages are redacted.
     - `bootstrap print --json`: `v`, `account`, `region`, `stack`, `principal`, `template`, `commands`, `quota_requests` (each `{instance_type, quota_code, command}`), `aws_config_profile`.
     - `bootstrap status --json`: `v`, `account`, `region`, `stack`, `bootstrap_version`, `role_arn`, `runtime_role_arn`, `bucket`.
     ```
  4. Section 4. After the "**State:**" bullet, add:

     ```markdown
     - **SageMaker phase `detail`** (M1a part B) holds counts and timings only: `seconds`, `reused`, `files`, `bytes`, `attempt`, `copies`, `http_status`, `recreated`, `stuck_ic`, `deleted`, `kept`, `leftovers`, `billable`, `usd`, `instance_type`, `traceback_id`. Names and ARNs go to the `result` line, the ledger and `plan.json`.
     - **One terminal failure:** a failed apply writes exactly one `failed` event to the file: the phase's own, the `consent` one, or else one for the command's last phase (`ready`, `stop`, `smoke` or `receipt`), on the CLI path and the UI path alike.
     ```
  5. Section 5.9. Replace "Every wait polls as the `gpubox` operator role with read-only calls, or with the observe context on EKS (M4 decides EKS identity)." with "Every wait inside an apply polls as the `gpubox` operator role with read-only calls, or with the observe context on EKS (M4 decides EKS identity). Read-only commands read as that role too, except with MFA on, where they read as the source identity." In the table, replace "| Wake to 1 copy (`start`) | 30 min |" with these three rows: "| Endpoint InService | 60 min: a g6 endpoint took 27 min in M0 (e) |", "| `stop` to 0 copies | 15 min |" and "| Wake to 1 copy (`start`) | 60 min: it may wait for a new g6 instance |". Then replace "| Smoke request | 60 s per try, 3 tries |" with "| Smoke request | 60 s per try, 3 tries, 20 s apart while the model loads |".
  6. Section 6.3. Replace the `POST /api/d/<id>/invoke` bullet's last sentence end "and passes raw bytes through with their Content-Type." with "and passes raw bytes through with their Content-Type. Its errors carry no ARNs, `gpubox-*` names, account IDs, console links or log lines. With MFA on, M1a's proxy answers 412 `mfa-required` (it can't ask for a code), and the playground points to `gpubox invoke`." Add a bullet after it: "- `GET /d/<id>`: the deployment's playground view (M1a: the GLiNER2 NER view)." Replace "(body `{approve, mfa_code?}`): the consent endpoint, separate from the proxy and the snippets." with "(body `{approve, mfa_code?}`, where each pending item has `mfa_required`): the consent endpoint, separate from the proxy and the snippets. With MFA on, an approval without a 6-digit `mfa_code` gets 400 `mfa-required`, and the plan stays pending."
  7. Section 7 (bootstrap). Its wording may have changed since someone wrote this plan, so edit by meaning. Say the template is at 0.6-draft. M0 (h) passed under 0.5-draft. M1a part B tag-scoped the Application Auto Scaling writes in Task 8 Steps 21 to 24. If Task 8 Step 20 ran, it also scoped IC deletes by name in `ChangeInferenceComponentOwnNames`, which then joins the `CreateInferenceComponent` exception sentence. After the "**The one broadening**" bullet, add:

     ```markdown
     - **Scaling writes** (statements `ScalingCreateTagged` and `ScalingChangeOwnTagged`, from 0.6-draft): RegisterScalableTarget and TagResource need `gpubox:app` in the request's tags, and every other Application Auto Scaling write needs it on the scalable target. TagResource is granted because AWS authorizes a RegisterScalableTarget that sends Tags as RegisterScalableTarget plus TagResource, and gpubox always registers with its tags. This blocks accidental changes to an untagged foreign target, such as a mistyped `stop` or `down`. It doesn't block deliberate requests that send `gpubox:app`, which is the documented residual: TagResource can tag a foreign SageMaker target into scope, after which it can be deregistered or its policies replaced; and IAM can't tell a tagged registration from an update of an existing target that sends the same tags, so such a request can set a foreign target's Min/MaxCapacity. That reaches further than `AutoScalingCallerCheck`'s copy-count change: the bounds persist and cap that target's own autoscaler, while a copy-count change alone leaves the autoscaler free to move it again.
     ```

     Task 8 Step 24 may have kept an action on `*` (statement `ScalingUntaggedBroadening`, TagResource or RegisterScalableTarget included). List each one in that bullet as a documented broadening, with the denied call that showed it.

- [ ] **Step 7: Bring `docs/specs/2026-10-11-gpubox-design.md` up to Part B's rulings.** Each is a judgement call the spec left open or that M0 settled. The human reviews them in the progress entry (Step 8).

  1. Section 4, deploy step 1. Replace "1. `plan` (read-only calls as the `gpubox` role; no writes)" with "1. `plan` (read-only calls as the `gpubox` role, or as the source identity when the role requires MFA; no writes)".
  2. Section 4, Idle. Replace "- `stop` sets min and max copies to 0. `start` sets min 1 and max back to the plan's max in one call, waits, smokes, then restores the stored idle minimum." with "- `stop` sets min and max copies to 0, then 0 copies. `start` sets max back to 1 with min still 0. It then asks for one copy, waits and smokes (the order M0 (h) proved). Scale to zero stays armed throughout, so there's no idle minimum to restore. `start` refuses a deployment whose deploy never armed it."
  3. Section 4, Teardown. Replace "  1. Stop billing first: max copies 0, then delete the wake alarm, the scaling policies and the scalable target." with "  1. Remove the wake path first: delete the wake alarm and the wake (step) policy, so nothing scales the IC up again. There's no max-copies-0 update. That update puts the IC in Updating, and an Updating IC refuses further changes until it's InService again (M0 (g) and (h)). Target tracking and the scalable target stay until the IC and endpoint are gone. So an idle copy still scales to zero if `down` stops early." Then replace "  2. Delete the IC, endpoint, config, model and the tagged log groups, then the S3 objects" with "  2. Delete the IC and the endpoint, then the target-tracking policy and the scalable target, then the config, model and the tagged log groups, then the S3 objects".
  4. Section 7, Identities. Replace "With MFA on, the TTY prompt and the consent page ask for the code." with "With MFA on, the TTY prompt and the consent page ask for the code. Read-only commands (`plan`, `status`, `logs`, `down --plan`) read as the source identity, since an agent can't enter a code. M1a's invoke proxy answers 412 `mfa-required`, because the playground can't ask for a code until M2."
  5. Section 7, Session. Replace "asking for the MFA code again when needed, notably during teardown's IC reaping." with "asking for the MFA code again when needed, notably during teardown's IC reaping. On a TTY it asks. `gpubox ui`'s apply thread can't ask. So with MFA on it refuses, before any write, an apply whose waits could outlast one role session (`mfa-session-too-short`). It then points to the terminal."
  6. Section 7, Least privilege. Say the template is at 0.6-draft (it says 0.5-draft after M0 (h)). After the `AutoScalingCallerCheck` bullet, add the same **Scaling writes** bullet as Step 6 item 7, with any action Task 8 Step 24 kept on `*`. Keep its residual: tag-scoping guards against accidental changes to untagged foreign targets, not deliberate tagging into scope.
  7. Section 9.7. After "The tests record those two as the documented exceptions, and any other allowed case fails.", add: "The scalable-target case runs in `tests/aws/test_t2_scaling_iam.py` (IAM's policy simulator on the operator role's attached policy, a made-up target ARN, M1a part B). IAM denies a change to an untagged foreign target, and a change that gives it any tag but `gpubox:app`. So a mistyped `stop` or `down` can't reach it. IAM allows a caller to tag a foreign target `gpubox:app` and then change it. It also allows a registration that sends gpubox's tags: AWS authorizes a tagged RegisterScalableTarget as TagResource too, and IAM can't tell a registration from an update. The test records these as the third documented exception (`RESIDUAL`, section 7, **Scaling writes**). Tag-scoping guards against accidents, not deliberate requests." Task 8 Step 24 may have kept an action on `*` (`ScalingUntaggedBroadening`, `BROADENED`), TagResource or RegisterScalableTarget included. Name each one there as a further documented exception, with the real call that showed AWS can't scope it by tag.

- [ ] **Step 8: Update `docs/README.md` and `docs/progress.md`.** In `docs/README.md`, under "Plans (`docs/plans/`)", add `2026-10-11-m1a-part-b-sagemaker.md`: M1a Part B, the SageMaker target, the hero's deploy-to-down path, the minimal UI additions and the deploy skill. In `docs/progress.md`, add a dated entry at the top. The entry records M1a Part B as complete. It holds the T0, T1 and T2 counts from the next steps, the measured stop, start, wake and teardown times from the T2 runs, the vLLM outcome from Task 15, whether Task 8 Step 20 needed its bootstrap fallback, which scaling actions (if any) Task 8 Step 24 kept on `*`, whether `DataCacheConfig` held on CPU (Task 8 Step 19), and the commit range. End the entry with "Open questions for the human". List these Part B rulings, which Steps 6 and 7 wrote into the spec and the interfaces doc:
  - `down` removes the wake path first and keeps target tracking until the IC is gone, with no max-copies-0 step (spec section 4, Teardown).
  - `start` keeps min copies at 0 instead of min 1 and a later restore (spec section 4, Idle).
  - With MFA on, read-only commands read as the source identity. `gpubox ui` refuses applies that could outlast one MFA session (deploys and starts on GPU types, by `APPLY_BUDGET_S`). The playground proxy is off under MFA until M2.
  - Gated commands refuse `--profile`.
  - The `start` deadline is 60 min, not 30, for a fresh g6 instance.
  - Whether `usage-unknown` should name the unreadable endpoints in the CLI (it doesn't, because plan warnings reach the consent page).
  - The scaling residual: a RegisterScalableTarget that sends gpubox's tags can still set a foreign SageMaker target's bounds, because IAM can't tell it from a create. A TagResource that sends `gpubox:app` can tag a foreign target into scope. A caller can then deregister that target or replace its policies (spec 9.7, interfaces 7). Tag-scoping stops accidents, not deliberate requests. Persistent bounds reach further than `AutoScalingCallerCheck`'s copy-count change. Accept the residual next to `AutoScalingCallerCheck`, or find another guard.

- [ ] **Step 9: Run T0**

Run: `uv run --group dev pytest -m "not aws and not network" -q`
Expected: 265 passed, 0 failed.

- [ ] **Step 10: Run T1**

Run: `uv run --group dev pytest -m network -q`
Expected: 17 passed.

- [ ] **Step 11: Run T2 once more, end to end**

Run: `GPUBOX_T2=1 uv run --group dev pytest tests/aws -v`
Expected: every T2 test passes (19 with the GPU test, the 3 offline harness tests included). The zero-quota plan test skips only if every CPU type has quota. Each test's reaper check finds nothing. As the last session out, `aws_stack` reaps and deletes the `gpubox` stack. Then, as a final check, `python -m tests.reaper.reap --all-test --include-fixtures` prints `"found": []`. Last, `AWS_CONFIG_FILE=~/.gpubox-test/aws-config aws cloudformation describe-stacks --stack-name gpubox --profile <read-only test profile> --region us-east-1` says the stack does not exist.

- [ ] **Step 12: Commit**

```bash
git add skills/gpubox-deploy/SKILL.md tests/unit/test_skill.py docs/verification.md docs/specs/2026-10-11-gpubox-interfaces.md docs/specs/2026-10-11-gpubox-design.md docs/README.md docs/progress.md
git commit -m "M1a-B: gpubox-deploy skill, T2 testing docs, the interfaces doc and spec at Part B's contract, plans index, progress log"
```

---


## Self-review

- **Spec and interfaces coverage:**

  | Item | Task |
  |---|---|
  | Pinned digests in `engines.lock.json` (Ray at `-v1.5.0`), the AMI per GPU digest (spec 3, 4 step 5, research changes 5, 14, 15) | 1 |
  | Allowlist quota codes, CPU-first choice by quota, the fit check (interfaces 5.8) | 1, 5 |
  | The GLiNER2 `app/` render from the M0 bundle, and the deterministic, secret-scanned bundle (spec 4 steps 1 and 4) | 2 |
  | The exact request set, names, tags, managed instance scaling, IC sizing (spec 4 step 5, 5, interfaces 5.7) | 3 |
  | Linter: tags, names, GPU AMI, secrets in env (spec 9.7) | 3 |
  | Sessions: source profile, stack outputs, operator role, PassRole of `gpubox-runtime`, identity pin, MFA with a fresh code on renewal (spec 7) | 4, 8, 11 |
  | T2 harness, account pin, reaper with no gpubox code (spec 9.3) | 4 |
  | Read-only `plan`: caller and region, stack, quotas and usage (correct even with foreign endpoints), Hub sha, bundle hash, idle tail, $/h (spec 4 step 1, 8.1) | 5 |
  | Every failure is one structured event. Read-only botocore errors are `preflight` with the AWS code. Each failed apply writes one terminal event on both paths (spec 8.2) | 4, 5, 8, 10, 11, 12 |
  | `gpubox invoke` never wakes at 0 copies. 424 loading, 500 load-failed and 400 no capacity (spec 4 Idle, 8.2, interfaces 2) | 2, 6, 10 |
  | `stage-weights` from the CLI host, manifest last, and the `bundle` upload (spec 4 steps 3 and 4) | 7 |
  | Apply: re-render and refuse a changed hash, the ledger before each create, the SageMaker deploy phases, IC waits, GPU placement retries, smoke, scaling armed. A failure says what still bills (spec 4 steps 5 to 9, 7 hand-off step 2) | 8 |
  | Operator-role deletes, first proven in M1a (M0 tore down as admin) | 8, 9 |
  | Redeploy by recreating the IC (spec 12, M1a row) | 3, 8 |
  | Teardown: the wake path first and scale to zero last. Then the stuck-IC rule, the shared-object rule, the verify sweep, the receipt, the exit rule, and `down` from the ledger without gpubox.toml (spec 4 Teardown, 8.3, interfaces 2) | 9, 11 |
  | `stop` and `start` with InService between updates, `status` with `state` on change, logs, and the wake step (spec 4 Idle, 9.3, interfaces 4) | 10 |
  | CLI wiring of every M1a command, gated commands through `consent.gate`, `bootstrap print`/`status` (interfaces 1, 3, 7) | 11 |
  | UI: the SigV4 `/api/d/<id>/invoke` proxy with browser-safe errors, `playground.json` route, the hero's view, the MFA code on the consent page (spec 6, interfaces 6.3) | 12 |
  | The M1a exit check: needs-approval, UI consent for the deploy, TTY consent for the rest. Then a real request, and `down` with sweep and receipt (spec 9.3, 12) | 13 |
  | Two instances behind one endpoint: M0 spike (i) answered it. Task 14 records the rule, with nothing to build | 14 |
  | Least privilege for scaling writes: IAM denies an untagged foreign scalable target. A request that sends `gpubox:app` is the recorded residual (spec 9.7, 7, part 2 S2) | 8 |
  | vLLM Qwen3-0.6B if quota allows, and the measured LLM wake (spec 12, 13) | 15 |
  | `skills/gpubox-deploy/SKILL.md` (spec 10), `docs/verification.md` T2 section, the interfaces doc and spec at Part B's contract | 16 |

- **Deferred, by design:**
  - drain-then-swap redeploys, in-place endpoint changes, overlap swaps, and a max-copies setting (M2)
  - Pricing API rates and a receipt from metrics (M2). The M1a receipt is an upper bound from the ledger
  - the stager and gated repos (M2). `gpubox_runtime` too, because the hero app routes and reports `loading` itself (M1b, with the other Ray templates)
  - hash-locked requirements: M1a keeps the proven `==` pins compiled against the DLC (M1b, with own code)
  - `idle on|off` and `doctor` (M1b), the deployment-list API and dashboard (M2), and the rest of the skill pack (M3)
  - a local Ray Serve run of the hero (spec 9.2). M0 smoke-tested this same bundle on Ray 2.59 and py3.13. T2 runs it on the real DLC. The local run joins the M1b Ray templates
- **Placeholders:** none. Every code step holds the full code, or an exact replacement with both the old and the new text. Every run step has its command and expected result.
  - The first draft's steps ran in order on a copy of the repo at `8b72823`. Each failing run failed as stated. Each T0 and T1 run passed with the stated count.
  - The review fixes of 2026-10-11 added 16 T0 tests (Tasks 4, 5, 6, 8, 9, 10, 11 and 12) and changed code in most tasks. The research-and-minors pass below added 4 more (Task 4: 1, Task 8: 2, Task 9: 1) and one T2 test (Task 8). Those steps didn't run again. Their counts are the replayed counts plus the added tests: 205, 219, 226, 237, 249, 263 and 265 at the full-suite runs, and 19 in T2. The first execution confirms them.
  - A check confirmed that the T2 and spike commands collect and skip without `GPUBOX_T2`/`GPUBOX_SPIKE`. Their expected results come from the M0 measurements, because this plan makes no AWS calls.
- **Names that must match across tasks:**
  - `render.deploy_requests`, `render.reconcile`, `render.lifecycle_requests`, `render.delete_request`, `render.names`, `render.Live`, `render.validate`, `render.lint`
  - `aws.connect`, `aws.pin`, `aws.reads`, `aws.next_code`, `aws.mfa_budget`, `resources.describe`, `preflight.live_state`, `preflight.usage`, `preflight.count_instances`
  - `apply.create` (`fresh=`), `apply.create_fresh`, `apply.adopts`, `apply.already_exists`, `apply.delete`, `apply.deploy`, `apply.smoke_request`, `apply.IC_DEADLINE_S`
  - `teardown.down_requests`, `teardown.down`, `teardown.slot`, `teardown.left_billing`, `teardown.split_blobs`, `teardown.endpoint_first`, `teardown.STUCK_IC`, `receipt.compute`
  - `target.down_config`, `target.config_for`, `target.plan_lifecycle`, `target.APPLY_BUDGET_S`
  - `lifecycle.run`, `status.status`, `status.state_of`, `logs.tail`, `logs.newest`, `logs.lines`, `logs.read`
  - `targets.make_plan`, `targets.BUILTIN`
  - `invoke.sagemaker.invoke`, `invoke_deployment`, `check_body`, `classify`, `smoke`, `route_attributes`, `BODY_ROUTED`
  - `render.RAY_ENV`, `render.DATA_CACHE`, and the bootstrap statements `ScalingCreateTagged`, `ScalingChangeOwnTagged` (and `ScalingUntaggedBroadening` only if Task 8 Step 24 needs it)
  - `phases.Phases.run`, `phases.Phases.progress`, `phases.Phases.on_failure`, `phases.still_billing`, `phases.emit_state`
  - `state.plan_path`, `state.receipt_path`, `state.last_plan`, `state.update_deployment`
  - `consent.Approval.mfa_code`, `consent.Approval.mfa_prompt`, `GpuboxError.emitted`
  - `ui.server._browser_error`, `ui.server._invoke_error`, `cli._end_failed`
  - the harness: `harness.plan`, `harness.emitter`, `harness.blob_prefixes`, `harness.wait_event`, `harness.assert_scaling_armed`, `harness.reapable`, `harness.SHARED_PREFIXES`, `T2.init_hero`, `T2.leftovers`, `T2.reap`, and the fixtures `t2` and `aws_stack` (the spike's, imported)
  - the ledger kinds `weights` and `bundle` (for `blob` roles), `model`, `endpoint-config`, `endpoint`, `inference-component`, `scalable-target`, `scaling-policy`, `alarm`, `log-group`
- **Review Focus pins:**

  | Focus | Test | Task |
  |---|---|---|
  | 1 | `test_down_while_ic_creating_deletes_the_endpoint_directly`, `test_an_ic_that_refuses_deletes_goes_with_its_endpoint` | 9 |
  | 2 | `test_apply_refuses_a_changed_plan` | 8 |
  | 3 | `test_stop_refuses_invoke_without_waking_then_start_serves` | 10 |
  | 4 | `test_blobs_are_kept_while_another_model_references_them` | 9 |
  | 5 | `test_linter_rejects_gpu_without_ami_and_secrets_in_env` | 3 |

- **Judgement calls to confirm in review** (ambiguities the spec leaves open):
  - **Test account:** the brief named <retired-account> and `<retired admin profile>`. The human has since moved every AWS test to <test-account> (`8b72823`, working-rules). So T2 pins that account, uses `<admin test profile>`, and shares the spike's per-session stack. Quota-dependent assertions read live quotas (c7i, g6) instead of assuming the old account's values.
  - **MFA:** with `mfa_serial` set, read-only commands read as the source identity, because an agent has no way to enter a code. Gated commands take the code after consent, and `invoke` asks for one on a TTY. A TTY apply asks for a fresh code when the role session renews (spec 7). `gpubox ui` can't ask mid-apply. So it refuses, before any write, an apply whose `APPLY_BUDGET_S` exceeds one session's usable 50 min. In practice that means deploys and starts on GPU types, which then go through the terminal. The playground proxy answers 412 under MFA until M2.
  - **No `--profile` on gated commands:** an approval in `gpubox ui` re-renders with `[aws] profile`, so the CLI may not apply as a different identity.
  - **us-east-1 only:** M1a's static prices and image pins exist only there. The per-region image-account map comes with multi-region support (research change 24).
  - **`hash8` leaves out the tags,** so a gpubox version bump doesn't rename Models.
  - **Teardown order: the wake path first, scale to zero last.** `down-stop-billing` deletes the wake alarm and the wake policy, so nothing scales the IC up again. Target tracking and the scalable target go only after the IC and endpoint are gone. So a `down` that stops in between still leaves an idle copy that scales to zero. There's no MaxCapacity 0 update first, because that puts the IC in Updating, which refuses further changes until InService (M0 (g), (h)). M0's reaper only ever removed the target first, so Task 9's T2 test checks this order once, with a fallback if SageMaker refuses it.
  - **`start` keeps min copies at 0,** with max 1 then 1 copy (M0 (h)'s proven order), instead of min 1 and a later restore. It refuses a deployment whose scale to zero never armed.
  - **After create-endpoint, a failure says what still bills,** and a smoke failure still arms scale to zero, which is part of the approved request set.
  - **`usage-unknown` counts the unreadable endpoints but doesn't name them,** because plan warnings reach the consent page.
  - **Log groups:** SageMaker creates them, and the operator role has no `logs:CreateLogGroup`. So gpubox doesn't pre-create them (no retention setting), and `down` deletes the two derived names.
  - **S3:** no object tags. gpubox records reused prefixes as `blob` too, so `down` removes them once no other gpubox Model uses them. In T2, each test therefore restages the hero weights.
  - **`down --plan` and the down plan come from the ledger alone** (no AWS call). The apply's identity pin covers the account.
  - **Redeploy:** a new Model recreates the IC. An endpoint-level change (instance type, config) stops the plan with `endpoint-change` until M2.
  - **`engines.lock.json` lives in `src/gpubox/`**, so it ships in the wheel. Spec 11 shows it at the repo root.
  - **Deadlines:** endpoint and `start` waits are 60 min, because a g6 endpoint took 27 min in M0 (e). Interfaces 5.9 said 30 min for `start`, and Task 16 updates it. Long waits print progress lines, not events.
  - **Phase `detail` holds counts and timings only,** with names in the `result` line, for the browser rule in spec 6.
  - **vLLM:** chat and completions go to `/invocations` with no CustomAttributes (research change 3, and M0 (c)'s chat request sent none). The served model name is the slug of the model name. `HF_ENABLE_LMCACHE=0` on ml.g6.xlarge (research change 4). The GPU test skips as blocked when the account's one ml.g6.xlarge endpoint instance is in use.
  - **Two instances:** M0 spike (i) answered it, so Task 14 builds nothing. gpubox keeps max 1 instance and copy in M1a.
  - **The scaling residual:** with tag-scoped scaling writes, a RegisterScalableTarget that sends gpubox's tags still looks like a create to IAM on any target. TagResource, which that tagged registration needs, can tag a foreign target into scope. Tag-scoping blocks accidental changes to untagged foreign targets, not deliberate ones. Task 16 records it next to `AutoScalingCallerCheck`. `RESIDUAL` in `test_t2_scaling_iam.py` pins it. The plan lists it as an open question, and hides nothing.
- **Research and reviewer-minor pass (2026-10-11):** one line per change, with why. Sources: `docs/research/2026-10-11-sagemaker-hosting-options.md` ("Changes to the gpubox spec", numbered) and the M0 evidence.
  - **M0 (i) already did Task 14:** `tests/spike/test_i_multi_instance.py` and `docs/spikes/m0/i.json` already showed 2 instances x 2 copies, a 372 s scale-out, and 48 concurrent requests over both containers. So the plan's own spike test, its JSON, its $0.14 and its verification.md rows are gone. The T2 total is about $1.50, not $1.65.
  - **Change 3:** Task 15's `BODY_ROUTED` keeps `route=` off chat and completions, because neither the HF vLLM image nor vLLM 0.30.0 reads CustomAttributes. The Ray `route=/predict` path stays the same (M0 (a)).
  - **Change 4:** Task 15's vLLM env sets `HF_ENABLE_LMCACHE=0`, because LMCache's default takes about 7 GB of ml.g6.xlarge's 16 GiB host. Task 15's T2 run is the first with it off.
  - **Changes 5 and 15:** Task 1's table and tests pin vLLM (cu130) to gpu-4-1 only, with no gpu-3-1 fallback (NVIDIA's compat matrix). They pin Ray CUDA to gpu-3-1 (M0 (e)). A test checks every cu130 tag.
  - **Change 14:** Task 1 records `serve-ml-sagemaker-{cpu,cuda}-v1.5.0` next to the same digests, because ECR lists M0's `-v1` digests under `-v1.5.0`.
  - **Change 17:** Task 3's Ray env adds `RAY_prestart_worker_first_driver=0`. MinMemoryRequiredInMb stays at 4096, because larger reservations failed placement in M0.
  - **Change 26:** Task 3 sets `DataCacheConfig {EnableCaching: true}` on every IC, and Task 8's (and Task 9's) T2 deploy test reads it back from the created IC. Task 8 Step 19 has the fallback in case CPU types refuse it, which the research lists as unverified.
  - **Change 27:** Task 5's quota error names each quota code. It says new accounts default to 0 for every x86 type, so a fresh account knows why.
  - **Change 24:** Global Constraints say M1a is us-east-1 only, and the per-region image-account map waits for multi-region support. There's no code for it now.
  - **Bootstrap scaling statement:** Task 8 Steps 21 to 24 replace `Scaling` (all writes on `*`) with `ScalingCreateTagged` and `ScalingChangeOwnTagged`. They keep TagResource only under `aws:RequestTag/gpubox:app`, because AWS authorizes a tagged RegisterScalableTarget as TagResource too, and gpubox always registers with tags. They also move the template to 0.6-draft. `test_t2_scaling_iam.py` (simulator, $0) and real operator calls in the deploy test check it. The real run decides any action kept on `*` (`BROADENED`), and Task 16 writes that into spec 9.7 and interfaces 7. Why: the old statement contradicted spec 9.7, part 2 S2 and spec 7. Tag-scoping blocks accidental changes to untagged foreign targets (a mistyped `stop` or `down`), not deliberate tagging into scope. `RESIDUAL` pins the residual (a tagged RegisterScalableTarget, or a TagResource that sends `gpubox:app`, on a foreign target), and the docs record it. The plan doesn't claim it closed.
  - **Minor (a), logs.tail:** it now returns the newest lines. It uses GetLogEvents with `startFromHead=False` on each group's newest streams. The T0 test `test_logs_tail_keeps_the_newest_lines_across_streams` covers it. Why: FilterLogEvents' `limit` returned the oldest lines.
  - **Minor (b), refusal test:** `test_apply_refuses_a_changed_plan` (Tasks 8 and 9) runs in try/finally with the reaper, so a regression can't leave a billing endpoint. It compares leftovers before and after, because the shared weights prefix may predate it. The plan-only tests can't deploy, so they stay the same.
  - **Minor (c), Updating IC:** the stuck-IC rule covers Updating as well as Creating (`teardown.STUCK_IC`, `endpoint_first`, plus a T0 test). `h-attempt4.json` records the `UPDATE_RC_IN_PROGRESS` refusal on UpdateInferenceComponentRuntimeConfig, and `down` treats a Delete in that state the same way.
  - **Minor (d), IC name reuse:** the GPU placement retry and the redeploy reuse `gpubox-<id>` (interfaces 5.7 keeps it) only after `delete` confirms "not found". `create_fresh` retries an "already exists" answer and never records it as created (`adopts`, plus a T0 test). A per-attempt suffix would have broken the fixed IC name that the scalable target, the alarm and the interfaces doc use.
  - **Minor (e), per-test reaper:** `T2.reap` drops `weights/` (`harness.reapable`, plus a T0 harness test), so only the session-end `aws_stack` sweep deletes the shared weights prefix. `T2.leftovers` still checks `down`'s own weights delete.

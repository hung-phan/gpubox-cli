# M2c: SageMaker rates by region from the AWS Pricing API, and us-west-2 as a second region (plan, 2026-10-20)

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax. Every
> implementer brief says: **make the smallest complete change.**

**Goal:** a person whose `[aws] region` (or `--region`) is us-west-2 can bootstrap, plan, deploy, invoke, train, use
Bedrock and take down in us-west-2. The work runs at us-west-2's own SageMaker rates, from the region's own image
registries. The second region's stack sits beside a us-east-1 one in the same account. Every SageMaker rate gpubox
ships is dated. A maintainer script reads it from the AWS Pricing API, and a T2 fails when AWS lists another rate.

**Architecture:**
- **Rates (spec A1):** `instances.json` keeps the type rows and moves every rate into `rates[<region>][hosting|training]
  [<type>] = {usd, as_of}`. `allowlist.price(type, region, *, training=False)` reads the plan's region. For us-east-1
  it returns exactly what it returns today. `scripts/sagemaker_rates.py` reads `AmazonSageMaker` products with
  `GetProducts` (`check`, `write <region>...`). No IAM change, no call at plan or approval, `recommend` stays offline.
- **Images:** `engines.lock.json` keeps one URI per image (us-east-1's) and gains `regions`. It holds, per region, the
  registry accounts that differ from us-east-1's. SageMaker's TEI registry is per region. The DLC one isn't. The repository
  and the digest are the same in every region. `images.in_region(engine, region)` builds the region's URI, and plan
  and train apply it to the engine they render.
- **Bootstrap 0.13.0-draft:** IAM names are account-wide, so outside us-east-1 the three roles are
  `gpubox-<region>`, `gpubox-runtime-<region>` and `gpubox-train-<region>` (a template condition, `FirstRegion`). The code's one
  copy of the rule is `session_policy.role_suffix`. us-east-1's names don't change, so its kept stacks update in
  place. The runtime role also pulls from 246618743249, SageMaker's TEI registry in us-west-2.
- **The gate:** `aws.REGIONS = ("us-east-1", "us-west-2")`.
- **Tests:** one region per T2 session, chosen by `GPUBOX_AWS_REGION` (the shell beats `.env`), as the harness and the
  reaper already read it. The session stack in us-west-2 is the harness's own, kept between sessions and deleted at
  the end of M2c's testing.
- Bedrock needs no code change: us-west-2 calls `us.` profiles, which gpubox already accepts.

**Tasks and size:** 8 tasks.
- **Offline (unit, local, Hub):** Tasks 1, 3, 4, 5, 6. Each merges into the branch on `make lint`, `make test` and
  review.
- **Main session, read-only AWS, $0:** Task 2, the facts Tasks 3-7 rest on (digests, rates, quotas, Bedrock access,
  free names).
- **Main session, real AWS, end of branch:** Task 7 (the T2s, about $1.60 for one pass). Also Task 8 (coverage gate,
  us-west-2 teardown and verify, merge).

**Line budget:** product code at most 120 lines net (`scripts/` not counted). Tests at most 450. Skill and docs at most
80.

**Tech stack:** Python 3.12 (floor 3.10), boto3/botocore (Pricing `get_products`, ECR `batch_get_image`, Service
Quotas, Bedrock), CloudFormation YAML, Typer, pytest with xdist, python-dotenv, uv.

**Spec:** `docs/research/2026-10-20-m2c-pricing-regions.md` (sections 3, 6 and the closing "Update: the human picked
us-west-2"), and `docs/product-decisions.md` "The skill's precedence, and the second region (human, 2026-10-20)".
Read `docs/working-rules.md` and `docs/verification.md`: their testing and AWS safety rules are mandatory.

**Branch:** `m2c-second-region` from `main` (c06f1e7 or later), worktree `.worktrees/m2c-second-region`.

## The human's decisions (binding)

- **D1. The second region is us-west-2** ("try us-west-2"), not eu-west-1.
- **D2. Real-AWS limits:** a kept gpubox test stack in us-west-2 of the shared test account, torn down and verified at
  the end of testing. At most 2 CPU instances at a time, and at most 1 GPU, inside the account's GPU cap. No p4d.
  About $10 of M2c real-AWS spend. Quotas and Bedrock access in us-west-2 checked read-only first. Anything to
  file goes to the human.
- Already read on 2026-10-20 (spec, "Update"): endpoint quotas ml.c6i.xlarge 8, ml.c7i.xlarge 0, ml.g6.xlarge 1,
  ml.g6e.xlarge 1, ml.g5.xlarge 4, ml.p4d.24xlarge 0. `openai.gpt-oss-20b-1:0` AUTHORIZED and AVAILABLE. The TEI
  registry 246618743249. No gpubox stack in us-west-2.

## Rulings (the worker's; the human can override any)

Format: **Ruling.** Why. Cost if wrong.
- **W1. A1, not A2** (spec section 5). A refreshed, dated table and a drift T2. Live rates at plan wait for the first
  drift. Cost if wrong: a stale rate shows its date until the next wheel. The T2 catches it on its next run.
- **W2. Role names come from the region, not a `RoleSuffix` parameter** (refines the spec's W2). The template's
  `FirstRegion` condition names the roles, and `session_policy.role_suffix(region)` is the same rule for the code. With
  no parameter, there is no option to set wrong, and no stack whose names disagree with the session policy. `connect`
  keeps reading the ARNs from the stack outputs (`aws.py:335-354`). The session policy and `bootstrap print`'s profile
  block have no stack to read, so they use `role_suffix`. Cost if wrong: an admin who wanted other names can't pick
  them (nobody asked).
- **W3. One more account in the runtime role's pull list, no `Mappings`** (refines the spec's W3). The two existing
  registry ARNs already use `*` for the region (`gpubox.yaml:85`). The lock's `regions` map holds the registry by
  region. The digests are the same everywhere. Task 2 checks every one read-only, and `test_t2_regions` checks them again live. A
  Ray image's pip freeze is keyed to its digest (`ship/vendor.py:220-225`), so a region with another digest would be a
  design change, not a data row. Cost if wrong: none for IAM (AWS-owned registries, pull only).
- **W4. No `instance-not-in-region` refusal** (cuts the spec's W4). Every allowlisted type has a rate of each kind in
  both regions (Task 2's `write` fails otherwise), and `test_regions` makes that a rule for every supported region.
  Cost if wrong: a third region without a type needs the refusal then.
- **W5. Bedrock unchanged.** us-west-2 is a source Region for `us.` profiles (spec, "Update"). The code already reads
  each profile's destinations and warns `bedrock-cross-region`.
- **W6. One region per T2 session** (refines the spec's W6). `GPUBOX_AWS_REGION` already picks the harness's, the
  spikes' and the reaper's region (`t2.py:44`, `tests/spike/sm.py:24`, `tests/reaper/reap.py:61-64`), and `.env` is
  loaded with `override=False`. Sessions of the two regions never run at once: the session locks are shared, not per
  region. The verify sweep runs per region. Cost if wrong: none. A sweep of both regions in one run is more code.
- **W7. Every rate carries its own date, and us-east-1's stay as they are.** `price()` labels a rate `static <region>
  rate` (and `training rate`), so a us-east-1 plan, its hash and every golden test are unchanged. `write` names the
  regions it re-reads, so the other regions keep their rates and dates.
- **W8. Init's hint and select's cheaper-TEI note quote `allowlist.HINT_REGION` (us-east-1)**: neither knows the plan's
  region. A unit test holds every region's rate equal to it. Once one differs, those two pass the region. Plan,
  consent, the receipt, training and recommend use the plan's region. Cost if wrong: a hint off by the regional
  difference, labelled a hint.
- **W9. The S3 Standard and training-volume rates stay one constant each** (`target.py:811`, `receipt.py:102`). This
  holds if Task 2 reads the same rate in both regions. Their texts then name both regions. Cost if wrong: Task 2 stops
  before they ship (below).
- **W10. `gpubox recommend` ranks at the configured region's rates** (`--region`, `gpubox.toml`, `[aws] region`), else
  at `HINT_REGION`'s, labelled. An unsupported region is `region-unsupported`. No AWS call.
- **W11. The T2s are a named subset, not the selector's set.** `tests/t2_select.py` `RULES["all"]` selects every T2
  whenever `gpubox.yaml` changes (`t2_select.py:45-56`), the p4d GPU ones included. The us-east-1 requests are byte for
  byte as before. Tasks 1, 3 and 4 pin it offline. So us-east-1 runs only the $0 IAM and stack T2s, against the
  updated kept stack. The selector's set is the human's call (H1).

## Scope

**Cut (named):**
- A2, live rates at plan (W1).
- The `RoleSuffix` parameter and the template `Mappings` (W2, W3).
- The `instance-not-in-region` refusal (W4).
- A reaper or harness that sweeps several regions in one run (W6).
- Per-region S3 and training-volume rates (W9), and per-region hint rates (W8).
- A bootstrap version floor for stacks outside us-east-1: no gpubox ever printed a pre-0.13 stack there.
- Bedrock `eu.`, `apac.` and other geographic prefixes (us-west-2 uses `us.`).
- The vLLM T2 in us-west-2: its rolled swaps hold a second GPU, over D2's one.
- Reseeding the T2 selector's contexts from M2c's runs.

## Global Constraints

- **Smallest change** (human, 2026-10-18): the smallest complete change. Grep first and reuse the helpers each task names.
  No option, abstraction or config a task doesn't name. End each task's report with one line naming what it skipped.
- **Nothing public or reachable:** private endpoints only, no public API, local servers on loopback only.
- **No mocks** (2026-10-11): no moto, no botocore Stubber, no `unittest.mock`. A Price List document built in a unit
  test is a value (as `tests/unit/test_ship_errors.py` builds Hub errors). `tests/stand_in.py` is allowed.
- **No account info in git:** no account IDs, ARNs, profiles, cluster names or tokens. `.env` comes through
  python-dotenv. Evidence is redacted (`tests/spike/perf/common.redact`). Docs write `<account-id>`. AWS-owned registry IDs live in
  `tests/data/allowed_account_ids.txt` with a reason (246618743249 is already there). `make lint` runs the guard.
- **No model-specific code:** nothing under `src/gpubox/`, `skills/` or `README.md` names a model
  (`tests/unit/test_no_model_specific_code.py`). Bedrock and Hub model IDs appear only under `tests/` and `docs/`.
- **The skill core** `skills/gpubox-deploy/SKILL.md` has 37 bytes left under its 12,288-byte cap: M2c changes only
  references (`setup.md`, `engines.md`, `bedrock.md`).
- **No AWS in implementer tasks:** implementers set no `GPUBOX_T2` or `GPUBOX_SPIKE`, run no reaper and make no AWS
  call. `make test-network` (the Hub) is free and allowed.
- **Gate per implementer task:** `make lint 2>&1 | tail -3`, then `make test 2>&1 | tail -8`, then the task's named
  tests. Run `make test-network 2>&1 | tail -5` when the task touches a Hub test. No `make covgate` per task (Task 8 runs it).
- **Coverage:** every line M2c adds to `src/` runs in a unit, local, Hub or T2 test. No `# pragma: no cover`.
- **Commits:** only the main session commits. Implementers don't commit, branch or make worktrees, and edit only
  their task's files.
- **Reading and scratch:** Filter output with `rg`, `tail` or `head`. Read big files by
  slices (`sed -n`, `rg -n`). Scratch goes in `<worktree>/.scratch/<agent-name>/`, never `/tmp`, and is
  deleted when done. Never print, `cat` or grep `.env`.
- **Errors:** `GpuboxError(class, code, cause, fix)`. `preflight` exits 10.
- **Lint:** imports at the top of a test file (ruff E402). Narrow an Optional before use (pyrefly checks tests). Run
  `uv run --group dev ruff format` on what you touch.

## Review Focus

Each line is an input the spec implies and no happy-path test meets. The named test pins it in its task.
1. **A us-west-2 plan prices every number at us-west-2's rates, labelled so:** the card, the recommendation rows and
   the update's surge cost. Also the billed-whole warning, the training cap and a job's record. Task 1 threads the
   region. Task 5: `test_a_us_west_2_plan_prices_and_labels_every_number_at_its_own_rates`.
2. **`gpubox recommend` with a region gpubox has no rates for** is `region-unsupported` (exit 10), not a KeyError
   traceback. With no region at all it ranks at us-east-1's labelled rates. Task 1:
   `test_recommend_refuses_a_region_gpubox_has_no_rates_for` (and the existing text test).
3. **The us-west-2 copy of a gpubox engine image named as `image =`** is `image-is-an-engine`, not
   `image-foreign-repo`. A us-west-2 engine Model is never recorded as the person's own image (the receipt's
   `images`). Task 3: `test_the_us_west_2_copy_of_an_engine_image_is_still_gpuboxs_own`.
4. **us-east-1 is byte for byte as before:** each rate dict, each engine URI, the session policy text S8 ran, the three
   role names. Task 1 (`test_config.py`'s price pin, unchanged), Task 3
   (`test_every_pinned_image_has_the_same_digest_in_every_region`), Task 4
   (`test_role_names_carry_the_region_outside_us_east_1`, and `test_the_policy_is_the_text_s8_ran` unchanged).
5. **A second region's admin follows `bootstrap print`:** its command sets `AllowedRegions=us-west-2`, its quota lines
   name us-west-2, and its profile block assumes `gpubox-us-west-2`. Task 4:
   `test_print_doc_in_us_west_2_names_that_regions_operator_role`.

## File structure

| File | Change | Task |
|---|---|---|
| `src/gpubox/targets/sagemaker/instances.json` | rates by region (1). us-west-2's rates (2, by the script) | 1, 2 |
| `src/gpubox/targets/sagemaker/allowlist.py` | `price(type, region)`, `HINT_REGION`, `Instance` without a rate | 1 |
| `src/gpubox/recommend.py`, `src/gpubox/contracts/select.py`, `src/gpubox/cli.py` | the region (or `HINT_REGION`) at each price | 1 |
| `src/gpubox/targets/sagemaker/target.py` | the region at each price (1). `in_region` in plan_deploy (3). The S3 text (5) | 1, 3, 5 |
| `src/gpubox/targets/sagemaker/train.py`, `teardown.py`, `idle.py` | the region at each price (1). `in_region` in plan_train (3) | 1, 3 |
| `scripts/sagemaker_rates.py` | create: `check`, `write` | 1 |
| `tests/spike/test_m2c_precheck.py`, `docs/spikes/m2c/precheck.json`, `tests/spike/perf/common.py` | create, create (by the run), one public registry | 2 |
| `src/gpubox/engines.lock.json`, `src/gpubox/targets/sagemaker/images.py`, `own_image.py` | `regions`, `in_region`, the engine-image checks | 3 |
| `src/gpubox/bootstrap/gpubox.yaml`, `aws.py` (`TEMPLATE_VERSION`), `session_policy.py`, `bootstrap.py` | bootstrap 0.13.0-draft | 4 |
| `aws.py` (`REGIONS`, `check_region`), `receipt.py` (the volume text) | open us-west-2 | 5 |
| `README.md`, `skills/gpubox-deploy/references/{setup,engines,bedrock}.md`, `docs/specs/*`, `docs/product-decisions.md`, `.env.example` | docs | 5 |
| `tests/spike/conftest.py`, `tests/integration/aws/*`, `tests/t2_select.py`, `docs/verification.md` | the harness by region, the new T2 file | 6 |
| tests | per task | 1-6 |

---

### Task 1: SageMaker rates by region, read by a maintainer script

**Brief:** make the smallest complete change. Move every rate in `instances.json` under `rates[<region>]`, each
with its own date, without changing a us-east-1 number or date. `allowlist.price` takes the region, and every caller
passes the region it already holds (W7, W8, W10). Write the script that reads and checks the rates.

**Files:**
- Modify: `src/gpubox/targets/sagemaker/instances.json`, `allowlist.py:21-85`, `src/gpubox/recommend.py:73-92`,
  `src/gpubox/targets/sagemaker/target.py` (`update_facts` :379-386, `billed_whole_warning` :769-780,
  `plan_warnings` :864-887, plan_deploy's `update_facts` call :1499, `recommended_rows` :1565-1606, `recommend_for`
  :1609-1622, `finish` :1662-1691), `train.py:330` and `:458-470`, `teardown.py:702`, `idle.py:115`,
  `src/gpubox/contracts/select.py:855-858`, `src/gpubox/cli.py:925-940` (`_hint`) and `:2745` (`recommend_cmd`)
- Create: `scripts/sagemaker_rates.py`, `tests/unit/test_sagemaker_rates.py`
- Modify (tests, add the region argument): `tests/unit/test_config.py:106-111`, `test_multi_gpu.py:44-46` and
  `:318-322`, `test_select.py:942`, `test_cli_render_paths.py:101`, `test_config_train.py:75`,
  `test_train_teardown.py:61-74,119`, `test_train_apply.py:43`, `test_recommend.py:8`,
  `test_recommend_plan.py:37-48,144-222`, `test_network.py:83`, `test_plan_engine_lines.py:334,347,634,774,786`,
  `test_rolling_render.py:76,455,458`, `tests/stand_in.py:247`, `tests/integration/hub/test_recommend_hub.py:40`,
  `tests/integration/aws/test_t2_vllm_tp.py:316`, `tests/integration/local/test_recommend_cli.py`

**Interfaces:**
- Consumes: `config.resolve_region(cli, app, user)` (`config.py:943`), `aws.check_region`.
- Produces:
  - `allowlist.price(instance_type: str, region: str, *, training: bool = False) -> dict` (`{usd, source, as_of}`).
  - `allowlist.HINT_REGION = "us-east-1"`. `allowlist.Instance` loses `usd_per_hour` and `as_of`.
  - `instances.json` `rates: {region: {"hosting": {type: {usd, as_of}}, "training": {type: {usd, as_of}}}}`, written
    as `json.dumps(table, indent=1) + "\n"`.
  - `recommend.rank(*, goal, region, ...)`, `target.recommended_rows(..., *, region, ...)`,
    `target.recommend_for(cfg, detection, region)`, `target.plan_warnings(..., *, region, ...)`,
    `target.billed_whole_warning(instance, eng, region)`, `target.update_facts(mode, *, instance, region, ...)`,
    `train.job_record(d, region)`.
  - `scripts/sagemaker_rates.py`: `TABLE`, `rate_of(products, kind, itype) -> float`,
    `products(pricing, region, itype) -> list[dict]`, `read(pricing, table, region) -> dict`,
    `differences(pricing, table) -> list[str]`, `write(pricing, regions, today)`.

- [ ] **Step 1: Write the failing tests.** `tests/unit/test_sagemaker_rates.py`:

```python
"""scripts/sagemaker_rates.py's pure parts (M2c Task 1), and the table's rates: the one OnDemand hourly rate of a type
and kind in a GetProducts answer, the file format `write` keeps, and a dated rate of each kind for every type in every
region of the table. The live read is tests/integration/aws/test_t2_regions.py's."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from gpubox.targets.sagemaker import allowlist

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("sagemaker_rates", REPO / "scripts" / "sagemaker_rates.py")
assert _SPEC is not None and _SPEC.loader is not None
rates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rates)
C6I = "ml.c6i.xlarge"


def product(usage: str, usd: str = "0.204", unit: str = "Hrs") -> dict:
    """One PriceList document in the Price List API's shape (a value, not a stub)."""
    dim = {"unit": unit, "pricePerUnit": {"USD": usd}, "description": "rate"}
    term = {"effectiveDate": "2026-10-01T00:00:00Z", "priceDimensions": {"SKU.T.D": dim}}
    return {"product": {"attributes": {"usagetype": usage, "instanceName": C6I}}, "terms": {"OnDemand": {"SKU.T": term}}}


def test_the_rate_is_the_one_hourly_price_of_its_kind():
    docs = [product(f"USW2-Host:{C6I}"), product(f"USW2-Train:{C6I}", "0.2"), product(f"USW2-Processing:{C6I}", "9"),
            product(f"USW2-Host-Spot:{C6I}", "8")]  # fmt: skip
    assert rates.rate_of(docs, "hosting", C6I) == 0.204
    assert rates.rate_of(docs, "training", C6I) == 0.2
    assert rates.rate_of([product(f"Host:{C6I}")], "hosting", C6I) == 0.204  # a usagetype with no region prefix


@pytest.mark.parametrize(
    "docs",
    [[], [product(f"USW2-Host:{C6I}")] * 2, [product(f"USW2-Host:{C6I}", "0.0000000000")],
     [product(f"USW2-Host:{C6I}", unit="Hours")], [product(f"USW2-Host:{C6I}", "nan")]],  # fmt: skip
)
def test_anything_but_one_positive_hourly_price_is_refused(docs):
    with pytest.raises(ValueError):
        rates.rate_of(docs, "hosting", C6I)


def test_the_table_is_in_the_format_write_keeps():
    text = rates.TABLE.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=1) + "\n"


def test_every_type_has_a_dated_rate_of_each_kind_in_every_region_of_the_table():
    table = allowlist._data()["rates"]
    assert "us-east-1" in table
    for region, kinds in table.items():
        assert list(kinds["hosting"]) == list(allowlist.load()), region
        assert list(kinds["training"]) == list(allowlist.training()), region
        for kind, types in kinds.items():
            for t in types:
                p = allowlist.price(t, region, training=kind == "training")
                assert p["usd"] > 0 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["as_of"]), (region, kind, t)
                assert p["source"].startswith(f"static {region} "), p


def test_us_east_1_keeps_its_training_rate_and_date():
    want = {"usd": 0.204, "source": "static us-east-1 training rate", "as_of": "2026-10-12"}
    assert allowlist.price("ml.c5.xlarge", "us-east-1", training=True) == want


def test_the_hints_rate_is_every_regions_rate():
    """W8: init's hint and select's cheaper-TEI note quote HINT_REGION's rate for a plan in any region. That holds only
    while each type's rate is the same in every region; when one differs, those two must take the plan's region."""
    for region in allowlist._data()["rates"]:
        for t in allowlist.load():
            assert allowlist.price(t, region)["usd"] == allowlist.price(t, allowlist.HINT_REGION)["usd"], (region, t)
```

  And in `tests/integration/local/test_recommend_cli.py`:

```python
def test_recommend_refuses_a_region_gpubox_has_no_rates_for(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--region", "eu-west-1", "--json")
    assert r.exit_code == 10, r.stdout
    assert json.loads(r.stdout)["error"]["code"] == "region-unsupported"
```

- [ ] **Step 2: Run them to see them fail.**
  `uv run --group dev pytest tests/unit/test_sagemaker_rates.py tests/integration/local/test_recommend_cli.py -q 2>&1 | tail -8`:
  the script is missing, and `price()` takes no region.
- [ ] **Step 3: Move the rates.** Run it once from the worktree root. It rewrites the file in place, and leaves nothing to delete:

```bash
uv run --group dev python - <<'EOF'
import json
from pathlib import Path
p = Path("src/gpubox/targets/sagemaker/instances.json")
d = json.loads(p.read_text())
hosting = {i["type"]: {"usd": i.pop("usd_per_hour"), "as_of": i.pop("as_of", d["as_of"])} for i in d["instances"]}
training = {r["type"]: {"usd": r.pop("usd_per_hour"), "as_of": d["training_as_of"]} for r in d["training"]}
new = {"v": 2,
       "rates_source": "SageMaker's OnDemand hosting and training rates per region, each with the date it was read "
                       "from the AWS Pricing API (scripts/sagemaker_rates.py check and write)",
       "named_only": d["named_only"], "rates": {"us-east-1": {"hosting": hosting, "training": training}},
       "training": d["training"], "account_quotas": d["account_quotas"], "instances": d["instances"]}
p.write_text(json.dumps(new, indent=1) + "\n")
EOF
```

  `rg -n '"as_of"' src/gpubox/targets/sagemaker/instances.json` then shows c6i, c7i and g6 at 2026-10-11, p4d at
  2026-10-15 and both training rows at 2026-10-12.
- [ ] **Step 4: `allowlist.py`.** Drop `usd_per_hour` and `as_of` from `Instance`. `load()` builds
  `Instance(**{k: i[k] for k in ("type", "arch", "vcpu", "memory_gib", "gpu")}, quota_code=i["endpoint_quota_code"])`.
  Replace `price`:

```python
# shortcut: init's hint and select's cheaper-TEI note quote this region's rate, since neither knows the plan's region
# (W8); plan, consent, the receipt, training and recommend use the plan's. test_the_hints_rate_is_every_regions_rate
# fails once a region's rate differs: then pass the region to those two.
HINT_REGION = "us-east-1"


def price(instance_type: str, region: str, *, training: bool = False) -> dict:
    """The static rate in `region`, with its source and date (scripts/sagemaker_rates.py reads them from the AWS
    Pricing API). It is the whole instance's: on a multi-GPU type the source says so, since a copy may reserve fewer
    of its GPUs than it bills for. `training`: the type's training rate."""
    r = _data()["rates"][region]["training" if training else "hosting"][instance_type]
    if training:
        return {"usd": r["usd"], "source": f"static {region} training rate", "as_of": r["as_of"]}
    count = gpu_count(instance_type)
    whole = f", for the whole instance ({count} GPUs)" if count > 1 else ""
    return {"usd": r["usd"], "source": f"static {region} rate{whole}", "as_of": r["as_of"]}
```

- [ ] **Step 5: Every caller passes its region.**
  - `recommend.py`: `rank(*, goal: str, region: str, accelerator_hint: ...)`. Line 92: `price = allowlist.price(t, region)`.
  - `target.py`:
    - `update_facts(mode, *, instance: str, region: str, ic_req, max_copies, live_max=0)`, line 386
      `usd = float(allowlist.price(instance, region)["usd"])`. plan_deploy's call (:1499) adds `region=aws.region`.
    - `billed_whole_warning(instance: str, eng: EngineRender, region: str)`, line 780 `allowlist.price(instance, region)`.
    - `plan_warnings(dep, sel, eng, instance, reqs, contract, engine_args, *, region: str, v=..., ...)`, and its call
      `billed_whole_warning(instance, eng, region)`.
    - `recommended_rows(cfg, sel, files, size, cpu_size, *, region: str, meta=None, accept=True, quotas=None)` passes
      `region=region` to `recommend.rank`. `recommend_for(cfg: AppConfig, detection, region: str)` passes it to both
      of its `recommended_rows` calls.
    - `finish`: `plan_warnings(..., region=target_fields["region"], v=cfg.v, ...)`,
      `recommended_rows(..., region=target_fields["region"], meta=meta, ...)` and
      `price_per_hour=allowlist.price(instance, target_fields["region"])`. (The smoke-shape refusal before them needs no
      region: `test_plan_engine_lines.py:667` passes `{}`.)
  - `idle.py:115`: `allowlist.price(facts["instance_type"], st.header["region"])`.
  - `train.py:330`: `allowlist.price(p.instance, sess.region, training=True)`. `job_record(d: dict, region: str)`
    uses `allowlist.price(itype, region, training=True)`. Its docstring says "its own type's training rate in its
    region". `teardown.py:702`: `train.job_record(d, aws.region)`.
  - `select.py:855-858`:

```python
    gpu = allowlist.of_accelerator("gpu")[0]
    cpu_usd, gpu_usd = (allowlist.price(t, allowlist.HINT_REGION)["usd"] for t in (fits[0], gpu))
    return (f"TEI on CPU serves this model at about ${cpu_usd}/h ({fits[0]}), against "
            f'${gpu_usd}/h for vLLM on {gpu}: set [scale] goal = "cost" in gpubox.toml for it')  # fmt: skip
```

  - `cli.py` `_hint` (:933, :939): `allowlist.price(named, allowlist.HINT_REGION)` and
    `allowlist.price(first, allowlist.HINT_REGION)`.
  - `cli.py` `recommend_cmd` (:2745), with `check_region` imported beside `recommend_for`:

```python
        region = resolve_region(g.region, cfg, load_user())  # W10: no AWS call, the rates of the region plan would use
        rows, note = recommend_for(cfg, found, check_region(region) if region else allowlist.HINT_REGION)
```

  - The tests in **Files** add `"us-east-1"` (or `region="us-east-1"`), `tests/integration/aws/test_t2_vllm_tp.py:316`
    adds `harness.REGION`, `test_select.py:942` and `test_cli_render_paths.py:101` use `allowlist.HINT_REGION`, and
    `test_config.py:106-107` read `allowlist.price(t, "us-east-1")["usd"]` instead of `.usd_per_hour`.
    `test_recommend_plan.py`'s `planned` gains `region="us-east-1"` and uses it for its `PlanContext` and its
    `target_fields` (`{"region": region, "account": "1"}`). Task 5 calls it with us-west-2.
- [ ] **Step 6: The script** `scripts/sagemaker_rates.py`:

```python
"""SageMaker's hosting and training rates from the AWS Pricing API, for src/gpubox/targets/sagemaker/instances.json
(M2c, docs/research/2026-10-20-m2c-pricing-regions.md A1). $0: Price List reads only (pricing:GetProducts, in
us-east-1, the API's own region), with the identity-pinned read-only session (tests.spike.sm: GPUBOX_AWS_RO_PROFILE
from .env, through tests.testenv's AWS config files). Never writes to AWS.

  uv run --group dev --group spike python scripts/sagemaker_rates.py check
  uv run --group dev --group spike python scripts/sagemaker_rates.py write us-west-2 [<region> ...]

`check` exits 1 naming each rate the table holds that AWS now lists otherwise (tests/integration/aws/test_t2_regions.py
runs it as a T2). `write` re-reads the regions it names, dated today, and keeps every other region's rates and dates.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # tests.spike.sm and tests.testenv (a worktree searches up for .env)
TABLE = REPO / "src/gpubox/targets/sagemaker/instances.json"
USAGE = {"hosting": "Host", "training": "Train"}  # usagetype "<region code>-Host:<type>"


def rate_of(products: list[dict], kind: str, itype: str) -> float:
    """The one OnDemand hourly USD rate of `itype` for `kind` (pure): the price dimension of the product whose
    usagetype is <Host|Train>:<itype> after its region code. Anything but one dimension in Hrs above 0 raises, so a
    changed price list never writes a wrong rate."""
    want = f"{USAGE[kind]}:{itype}"
    found = [d for p in products if p.get("product", {}).get("attributes", {}).get("usagetype", "").split("-", 1)[-1]
             == want for t in p.get("terms", {}).get("OnDemand", {}).values()
             for d in t.get("priceDimensions", {}).values()]  # fmt: skip
    if len(found) != 1 or found[0].get("unit") != "Hrs":
        raise ValueError(f"{len(found)} OnDemand {kind} prices for {itype}, want one in Hrs")
    usd = float(found[0]["pricePerUnit"]["USD"])
    if not (math.isfinite(usd) and usd > 0):
        raise ValueError(f"{itype}'s {kind} rate is {usd}")
    return usd


def products(pricing, region: str, itype: str) -> list[dict]:
    pages = pricing.get_paginator("get_products").paginate(ServiceCode="AmazonSageMaker", Filters=[
        {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
        {"Type": "TERM_MATCH", "Field": "instanceName", "Value": itype}])  # fmt: skip
    return [json.loads(x) for page in pages for x in page["PriceList"]]


def read(pricing, table: dict, region: str) -> dict:
    """`region`'s rate of every type the table lists, by kind, as the Pricing API lists it now."""
    kinds = {"hosting": [i["type"] for i in table["instances"]], "training": [r["type"] for r in table["training"]]}
    got = {t: products(pricing, region, t) for types in kinds.values() for t in types}
    return {kind: {t: rate_of(got[t], kind, t) for t in types} for kind, types in kinds.items()}


def differences(pricing, table: dict) -> list[str]:
    """Each rate the table holds that the Pricing API now lists otherwise (empty: none)."""
    out = []
    for region, kinds in table["rates"].items():
        live = read(pricing, table, region)
        out += [f"{region} {kind} {t}: the table has {r['usd']}, the Pricing API {live[kind][t]}"
                for kind, rates in kinds.items() for t, r in rates.items() if live[kind][t] != r["usd"]]  # fmt: skip
    return out


def write(pricing, regions: list[str], today: str) -> None:
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    for region in regions:
        table["rates"][region] = {kind: {t: {"usd": usd, "as_of": today} for t, usd in rates.items()}
                                  for kind, rates in read(pricing, table, region).items()}  # fmt: skip
    TABLE.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str]) -> int:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # GPUBOX_AWS_* before tests.spike.sm reads them
    from tests.spike import sm

    pricing = sm.session(read_only=True).client("pricing", region_name="us-east-1")  # the API's own region
    if argv == ["check"]:
        diffs = differences(pricing, json.loads(TABLE.read_text(encoding="utf-8")))
        print("\n".join(diffs) or "every rate matches the Pricing API")
        return 1 if diffs else 0
    if len(argv) > 1 and argv[0] == "write":
        write(pricing, argv[1:], datetime.now(timezone.utc).date().isoformat())
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

- [ ] **Step 7: Run the gate.** The Step 1 tests pass. Then run `make lint` (pyrefly refuses any call left without its
  region), `make test` and `make test-network` (`test_recommend_hub.py` changed).
- [ ] **Step 8:** report. The main session commits `feat(rates): SageMaker rates by region, read by
  scripts/sagemaker_rates.py (M2c Task 1)`.

---

### Task 2 (MAIN SESSION, read-only AWS, $0): the facts M2c rests on

**Brief:** the main session writes and runs this. No implementer does. It makes no write to AWS and costs $0. Its
results decide Tasks 3-7 (the table below), so it runs before Task 3.

**Files:**
- Create: `tests/spike/test_m2c_precheck.py`. By the run, `docs/spikes/m2c/precheck.json` (redacted)
- Modify: `tests/spike/perf/common.py:43` (`PUBLIC_ACCOUNTS` gains `"246618743249"`, so redaction keeps the TEI
  registry). By the script, `src/gpubox/targets/sagemaker/instances.json` (us-west-2's rates)

**Interfaces:**
- Consumes: Task 1's script, `images.lock()`, `allowlist`, `tests.spike.sm.session(read_only=True)`.
- Produces: `docs/spikes/m2c/precheck.json` with `images`, `storage`, `bedrock`, `quotas` and `free`. Also `instances.json`
  `rates["us-west-2"]`.

- [ ] **Step 1: Write the spike.**

```python
"""M2c pre-check, read-only and $0 (docs/plans/2026-10-20-m2c-second-region.md, Task 2), in us-west-2 of the test
account: every pinned image's digest in us-west-2's registries (ECR BatchGetImage on AWS's own registries); the S3
Standard and SageMaker ML storage (gp2) rates in both regions (Pricing API); the T2 Bedrock models' availability and
the us. Llama profile's destinations from us-west-2; the quotas M2c's T2s need there; and that the names a us-west-2
stack makes are free (the stack, the bucket, the three roles). Makes no write. Writes docs/spikes/m2c/precheck.json,
redacted. The hosting and training rates are scripts/sagemaker_rates.py's (Step 3)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from gpubox.config import ECR_URI
from gpubox.targets.sagemaker import allowlist, images
from tests.spike import sm
from tests.spike.perf.common import redact

OUT = Path("docs/spikes/m2c/precheck.json")
WEST = "us-west-2"
TEI_WEST = {"683313688378": "246618743249"}  # sagemaker-python-sdk image_uri_config/huggingface-tei.json
LLAMA = "meta.llama3-1-8b-instruct-v1:0"
MODELS = ("openai.gpt-oss-20b-1:0", "ai21.jamba-1-5-mini-v1:0", LLAMA)  # tests/integration/aws/test_t2_bedrock.py's
ROLES = ("gpubox-us-west-2", "gpubox-runtime-us-west-2", "gpubox-train-us-west-2")


def dims(pricing, service: str, filters: list[dict]) -> list[dict]:
    out = []
    for page in pricing.get_paginator("get_products").paginate(ServiceCode=service, Filters=filters):
        for x in page["PriceList"]:
            doc = json.loads(x)
            for term in doc.get("terms", {}).get("OnDemand", {}).values():
                out += [{"usagetype": doc["product"]["attributes"].get("usagetype"), "unit": d.get("unit"),
                         "begin": d.get("beginRange"), "usd": d.get("pricePerUnit", {}).get("USD"),
                         "description": d.get("description")} for d in term.get("priceDimensions", {}).values()]
    return out  # fmt: skip


def quota(sq, code: str) -> float | None:
    for read in (sq.get_service_quota, sq.get_aws_default_service_quota):
        try:
            return read(ServiceCode="sagemaker", QuotaCode=code)["Quota"]["Value"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchResourceException":
                raise
    return None


def absent(fn) -> bool:
    try:
        fn()
    except ClientError as e:
        return e.response["Error"]["Code"] in {"NoSuchEntity", "404", "NoSuchBucket", "ValidationError"}
    return False


@pytest.mark.aws
def test_m2c_precheck():  # a spike: one linear script, read-only
    s = sm.session(read_only=True)
    rec: dict = {"date": datetime.now(timezone.utc).date().isoformat(), "region": WEST, "images": {}}
    ecr = s.client("ecr", region_name=WEST)
    for key, e in images.lock()["sagemaker"].items():
        m = ECR_URI.match(e["uri"])
        assert m is not None
        acct = TEI_WEST.get(m["account"], m["account"])
        got = ecr.batch_get_image(registryId=acct, repositoryName=m["repo"], imageIds=[{"imageDigest": m["digest"]}])
        row = {"registry": acct, "same_digest": bool(got["images"]), "failures": [f["failureCode"] for f in got["failures"]]}
        if not got["images"]:
            tag = ecr.batch_get_image(registryId=acct, repositoryName=m["repo"], imageIds=[{"imageTag": e["tag"]}])
            row["tag_digests"] = [i["imageId"]["imageDigest"] for i in tag["images"]]
        rec["images"][key] = row
    pricing = s.client("pricing", region_name="us-east-1")
    rec["storage"] = {r: {
        "s3_standard": dims(pricing, "AmazonS3", [{"Type": "TERM_MATCH", "Field": "regionCode", "Value": r},
                                                  {"Type": "TERM_MATCH", "Field": "storageClass", "Value": "General Purpose"},
                                                  {"Type": "TERM_MATCH", "Field": "volumeType", "Value": "Standard"}]),
        "ml_storage_gp2": dims(pricing, "AmazonSageMaker", [{"Type": "TERM_MATCH", "Field": "regionCode", "Value": r},
                                                            {"Type": "CONTAINS", "Field": "usagetype", "Value": "VolumeUsage.gp2"}]),
    } for r in ("us-east-1", WEST)}  # fmt: skip
    br = s.client("bedrock", region_name=WEST)
    keep = ("agreementAvailability", "authorizationStatus", "entitlementAvailability", "regionAvailability")
    rec["bedrock"] = {m: {k: v for k, v in br.get_foundation_model_availability(modelId=m).items() if k in keep}
                      for m in MODELS}  # fmt: skip
    rec["bedrock"]["us_profile_models"] = sorted(
        x["modelArn"] for x in br.get_inference_profile(inferenceProfileIdentifier=f"us.{LLAMA}")["models"])
    sq = s.client("service-quotas", region_name=WEST)
    codes = {f"{t} endpoint": i.quota_code for t, i in allowlist.load().items()}
    for t, r in allowlist.training().items():
        codes |= {f"{t} training": r["quota_code"], f"{t} spot training": r["spot_quota_code"]}
    codes |= dict(allowlist.account_quotas())
    rec["quotas"] = {name: quota(sq, code) for name, code in codes.items()}
    account = s.client("sts").get_caller_identity()["Account"]
    cfn, s3, iam = s.client("cloudformation", region_name=WEST), s.client("s3", region_name=WEST), s.client("iam")
    rec["free"] = {"stack gpubox": absent(lambda: cfn.describe_stacks(StackName="gpubox")),
                   "bucket gpubox-<account-id>-us-west-2": absent(lambda: s3.head_bucket(Bucket=f"gpubox-{account}-{WEST}")),
                   **{f"role {n}": absent(lambda n=n: iam.get_role(RoleName=n)) for n in ROLES}}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(redact(rec), indent=1, sort_keys=True) + "\n", encoding="utf-8")
```

  Adjust only what the run shows wrong. The read-only role may not read an attribute. Then rerun that one read with
  the admin profile, still read-only, and say so in the commit message.
- [ ] **Step 2: Run it** from the worktree, with nothing else running on AWS:
  `AWS_REGION=us-west-2 GPUBOX_SPIKE=1 uv run --group dev --group spike pytest -m aws tests/spike/test_m2c_precheck.py -q 2>&1 | tail -5`,
  then `rg -n "same_digest|failures|tag_digests" docs/spikes/m2c/precheck.json | head -20`.
- [ ] **Step 3: The rates.**
  `uv run --group dev --group spike python scripts/sagemaker_rates.py write us-west-2 2>&1 | tail -3`, then
  `uv run --group dev --group spike python scripts/sagemaker_rates.py check 2>&1 | tail -5` prints `every rate matches
  the Pricing API`, and `git diff --stat src/gpubox/targets/sagemaker/instances.json` shows only us-west-2's block
  added. `rate_of` raises when the usagetype or the `instanceName` field isn't what Task 1 assumed. Then fix `USAGE` or
  the filter in the script from what the price list shows. Add that real usagetype to `test_the_rate_is_the_one_hourly_price_of_its_kind`,
  and note it.
- [ ] **Step 4: Decide, from `precheck.json` and the table:**

| Fact | Go | Otherwise |
|---|---|---|
| Every image `same_digest` in us-west-2 | Task 3's map is `{"683313688378": "246618743249"}` | Stop: a region whose digest differs is a design change (W3), because a Ray image's freeze is keyed to it. Re-plan Task 3 before it runs. |
| `write` read a rate of each kind for every type | W4 holds | Stop: re-plan with the refusal W4 cut. |
| `test_the_hints_rate_is_every_regions_rate` passes | W8 holds | Stop: re-plan W8 (init's hint and select's note take the plan's region) before Task 3. |
| The S3 Standard first-tier rate and the `Train:VolumeUsage.gp2` rate equal us-east-1's ($0.023, $0.14) | W9 holds | Stop: re-plan W9 (a per-region `storage` entry in `instances.json`). |
| `role gpubox-*-us-west-2`, the stack and the bucket all `true` (free) | Task 7 may create the stack (D2) | Stop: someone else's resource in the shared account. **The human's (H4).** |
| `ml.c5.xlarge spot training` at least 1 | Task 7 runs `test_t2_train_cli.py` there | Skip it there. Filing a request is **the human's (H2)**. |
| jamba `authorizationStatus` AUTHORIZED and `regionAvailability` AVAILABLE | Task 7 runs `test_bedrock_refusals` | Skip it there, or **the human (H3)** grants access. |
| Llama the same, and `us_profile_models` lists its destinations | Task 6 writes those destinations. Task 7 runs `test_bedrock_us_profile_end_to_end` | Skip it there, or **H3**. |
| `ml.c6i.xlarge endpoint` at least 2, `ml.g6.xlarge endpoint` at least 1 | D2's caps fit | Stop: **the human's (H2)**. |

- [ ] **Step 5:** `make lint` (the account guard reads the evidence). The main session commits
  `test(spike): M2c pre-check in us-west-2, read-only, and its rates (M2c Task 2)` with `precheck.json`, the spike,
  `common.py` and `instances.json`.

---

### Task 3: Every pinned image in its region's registry

**Brief:** make the smallest complete change. The lock maps each region's registry accounts (W3). Plan and
train render the engine's URI for their region. gpubox still knows its own engine images in us-west-2.

**Files:**
- Modify: `src/gpubox/engines.lock.json`, `src/gpubox/targets/sagemaker/images.py`, `target.py:1410-1421`
  (plan_deploy), `train.py:339` (plan_train), `own_image.py:22`, `:106-112`, `:163-166`
- Test: `tests/unit/test_engines_lock.py`, `tests/unit/test_own_image.py`, `tests/unit/test_image_ledger.py`

**Interfaces:**
- Consumes: Task 2's map (`{"683313688378": "246618743249"}` for us-west-2).
- Produces: `images.in_region(e: Engine, region: str) -> Engine`. Also `engines.lock.json` `regions: {region: {account:
  account}}`; `own_image.DLC_ACCOUNTS` with 246618743249.

- [ ] **Step 1: Write the failing tests.** In `tests/unit/test_engines_lock.py` (with `from dataclasses import replace`):

```python
def test_every_pinned_image_has_the_same_digest_in_every_region():
    """W3: a region's URI is the same repository and digest from that region's registry (lock `regions`); only the
    URI changes, and us-east-1's is the lock's own."""
    keys = images.lock()["sagemaker"]
    for region in images.lock()["regions"]:
        for key in keys:
            e = images.engine(key)
            there = images.in_region(e, region)
            assert images.DIGEST_URI.match(there.uri) and f".dkr.ecr.{region}.amazonaws.com/" in there.uri, there.uri
            assert there.uri.split("/", 1)[1] == e.uri.split("/", 1)[1] and replace(there, uri=e.uri) == e
    assert all(images.in_region(images.engine(k), "us-east-1") == images.engine(k) for k in keys)
    assert images.in_region(images.engine("tei-cpu"), "us-west-2").uri.startswith("246618743249.dkr.ecr.us-west-2.")
    assert images.in_region(images.engine("ray-cpu"), "us-west-2").uri.startswith("763104351884.dkr.ecr.us-west-2.")
```

  In `tests/unit/test_own_image.py`:

```python
@pytest.mark.parametrize("key", sorted(images.lock()["sagemaker"]))
def test_the_us_west_2_copy_of_an_engine_image_is_still_gpuboxs_own(key):
    uri = images.in_region(images.engine(key), "us-west-2").uri
    assert oi.locked_engine(oi.parse(uri)) == key and oi.parse(uri).dlc
    with pytest.raises(GpuboxError) as e:
        oi.check_location(oi.parse(uri), account="123456789012", region="us-west-2")
    assert e.value.code == "image-is-an-engine"
    model = {"kind": "model", "name": "gpubox-a", "action": "create", "request": {"PrimaryContainer": {"Image": uri}}}
    assert oi.own_models([model]) == []  # the receipt never records it as the person's image
```

- [ ] **Step 2:** `uv run --group dev pytest tests/unit/test_engines_lock.py tests/unit/test_own_image.py -q 2>&1 | tail -5` fails.
- [ ] **Step 3: The lock.** After `"region": "us-east-1",` add
  `"regions": {"us-east-1": {}, "us-west-2": {"683313688378": "246618743249"}},` and append to `"source"`: ` regions:
  each region's registry accounts where they differ from us-east-1's (SageMaker's TEI registry is per region, the DLC
  one isn't); the repository and digest are the same in every region (M2c, docs/spikes/m2c/precheck.json).`
- [ ] **Step 4: `images.py`** (`from dataclasses import dataclass, replace`):

```python
def in_region(e: Engine, region: str) -> Engine:
    """The pinned image as `region`'s registry serves it (pure): the same repository and digest, from that region's
    registry account (the lock's `regions`; Task 2 of M2c read every digest there, test_t2_regions checks them)."""
    account, rest = e.uri.split(".", 1)
    path = rest.split("/", 1)[1]
    return replace(e, uri=f"{lock()['regions'][region].get(account, account)}.dkr.ecr.{region}.amazonaws.com/{path}")
```

- [ ] **Step 5: Plan and train use it.**
  - `target.py`, after the `eng = engine_render(...)` call in plan_deploy's `else:` branch (before `run_source`, which
    compares the run's image with `eng.engine.uri`):
    `eng = replace(eng, engine=images.in_region(eng.engine, aws.region))  # the region's copy of the pinned image`.
    Vendoring (:1191) keeps the lock's engine: its freeze is keyed to the digest, the same in every region.
  - `train.py:339`: `reqs = requests(cfg, dataclasses.replace(p, engine=images.in_region(p.engine, sess.region)), bucket=sess.stack.bucket, role_arn=sess.stack.train_role_arn)`.
  - `own_image.py`:

```python
DLC_ACCOUNTS = ("763104351884", "683313688378", "246618743249")  # AWS's DLC and TEI registries (bootstrap PullDlcImages)
```

```python
def locked_engine(ref: ImageRef) -> str | None:
    """The engines.lock.json key whose image `ref` is (pure): the same account, repo and digest as the lock's image in
    ref's region (images.in_region); None for any other image, and in a region the lock doesn't map."""
    if ref.region not in images.lock()["regions"]:
        return None
    for key in images.lock()["sagemaker"]:
        m = ECR_URI.match(images.in_region(images.engine(key), ref.region).uri)
        if m and (m["account"], m["repo"], m["digest"]) == (ref.account, ref.repo, ref.digest):
            return key
    return None
```

    and in `own_models`:
    `ours = {images.in_region(images.engine(k), r).uri for k in images.lock()["sagemaker"] for r in images.lock()["regions"]}`.
- [ ] **Step 6: Gate:** the Step 1 tests pass. Then `make lint` and `make test`.
- [ ] **Step 7:** report. The main session commits `feat(images): every pinned image from its region's registry (M2c Task 3)`.

---

### Task 4: Bootstrap 0.13.0-draft: role names by region, and us-west-2's TEI registry

**Brief:** make the smallest complete change. A second region's stack in the same account names its roles
`gpubox-<region>`, `gpubox-runtime-<region>` and `gpubox-train-<region>`. us-east-1's names stay, so its stacks update
in place (W2). The runtime role pulls from us-west-2's TEI registry too (W3).

**Files:**
- Modify: `src/gpubox/bootstrap/gpubox.yaml` (:2-5, :14-16, :61, :85, :103, :157, :451),
  `src/gpubox/targets/sagemaker/aws.py:57-62`, `session_policy.py:17`, `:53-70`, `:85`, `bootstrap.py:16`, `:133`
- Test: `tests/unit/test_template.py` (:1, :499, :678-681, :704), `tests/unit/test_session_policy.py`,
  `tests/unit/test_bootstrap_print.py`

**Interfaces:**
- Consumes: Task 3's `own_image.DLC_ACCOUNTS`.
- Produces: `session_policy.role_suffix(region: str) -> str`. Also `aws.TEMPLATE_VERSION == "0.13.0-draft"` and the
  template condition `FirstRegion`.

- [ ] **Step 1: Write the failing tests.** In `tests/unit/test_template.py` (`from gpubox.targets.sagemaker import
  allowlist, aws, own_image, session_policy`):

```python
def test_role_names_carry_the_region_outside_us_east_1():
    """W2: IAM names are account-wide, so a second region's stack in the same account ends each role name in
    -<region> (session_policy.role_suffix is the code's copy of the rule); us-east-1 keeps 0.12's names, so a kept
    stack updates in place (11.3-1)."""
    assert DOC["Conditions"]["FirstRegion"] == {"Fn::Equals": [{"Ref": "AWS::Region"}, "us-east-1"]}
    for region in ("us-east-1", "us-west-2"):
        true = {"FirstRegion"} if region == "us-east-1" else set()
        for key, base in (("Role", "gpubox"), ("RuntimeRole", "gpubox-runtime"), ("TrainRole", "gpubox-train")):
            name = resolve(DOC["Resources"][key]["Properties"]["RoleName"], true)
            got = name if isinstance(name, str) else sub_value(name).replace("${AWS::Region}", region)
            assert got == base + session_policy.role_suffix(region), (region, key)


def test_the_runtime_role_pulls_from_every_registry_own_image_calls_aws_owned():
    pull = next(s for s in DOC["Resources"]["RuntimeRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
                if s["Sid"] == "PullDlcImages")  # fmt: skip
    assert sorted(a.split(":")[4] for a in pull["Resource"]) == sorted(own_image.DLC_ACCOUNTS)
```

  Update the pins: `:1` and `:704` say 0.13.0-draft. `:499` becomes
  `assert plain == ["arn:aws:ecr:*:246618743249:repository/*", "arn:aws:ecr:*:683313688378:repository/*", dlc, dlc]`.
  `:678-681` become `out["BootstrapVersion"]["Value"] == "0.13.0-draft" == aws.TEMPLATE_VERSION`,
  `"0.13.0-draft" in DOC["Description"]`, and
  `resolve(DOC["Resources"]["Role"]["Properties"]["RoleName"], {"FirstRegion"}) == "gpubox"`.

  In `tests/unit/test_session_policy.py`:

```python
def test_outside_us_east_1_the_policy_names_that_regions_roles_and_fits():
    west = {"bucket": f"gpubox-{ACCOUNT}-us-west-2", "account": ACCOUNT, "region": "us-west-2"}
    deploy = json.loads(session_policy.build(A, **west))["Statement"][0]["Resource"]
    train = json.loads(session_policy.build(A, **west, train=True))["Statement"][0]["Resource"]
    assert f"arn:aws:iam::{ACCOUNT}:role/gpubox-runtime-us-west-2" in deploy
    assert f"arn:aws:iam::{ACCOUNT}:role/gpubox-train-us-west-2" in train
    assert not [r for r in deploy + train if r.endswith(("role/gpubox-runtime", "role/gpubox-train"))]
    runs = "runs/" + LONGEST + "/" + "j" * 47 + "/output/model/"
    for kw in ({}, {"train": True}, {"runs": runs}, {"bedrock": True}):
        assert len(session_policy.build(LONGEST, **west, **kw)) <= session_policy.MAX_CHARS, kw
    assert (session_policy.role_suffix("us-east-1"), session_policy.role_suffix("us-west-2")) == ("", "-us-west-2")
```

  In `tests/unit/test_bootstrap_print.py`:

```python
def test_print_doc_in_us_west_2_names_that_regions_operator_role():
    doc = print_doc(account="123456789012", region="us-west-2", caller_arn="arn:aws:iam::123456789012:user/alice",
                    profile="work", stack="gpubox")  # fmt: skip
    validate_doc("bootstrap-print", doc)
    assert doc["commands"][0].endswith("DeployPrincipals=arn:aws:iam::123456789012:user/alice AllowedRegions=us-west-2")
    assert all(q["command"].endswith("--region us-west-2") for q in doc["quota_requests"])
    assert doc["aws_config_profile"] == (
        "[profile gpubox]\nrole_arn = arn:aws:iam::123456789012:role/gpubox-us-west-2\nsource_profile = work\n"
        "region = us-west-2\n"
    )
```

- [ ] **Step 2:** `uv run --group dev pytest tests/unit/test_template.py tests/unit/test_session_policy.py tests/unit/test_bootstrap_print.py -q 2>&1 | tail -5` fails.
- [ ] **Step 3: The template.**
  - `Description`: `gpubox bootstrap 0.13.0-draft.` ... and append `Outside us-east-1 each role name ends in -<region>
    (IAM names are account-wide).`
  - `Conditions`, after `RequireIsolation`:

```yaml
  # IAM names are account-wide: us-east-1 keeps the names 0.12 made (its stacks update in place), and a stack in
  # another region ends each role name in -<region>, so it can sit beside the first (session_policy.role_suffix)
  FirstRegion: !Equals [!Ref AWS::Region, us-east-1]
```

  - `RuntimeRole` (:61) `RoleName: !If [FirstRegion, gpubox-runtime, !Sub "gpubox-runtime-${AWS::Region}"]`.
    `TrainRole` (:103) `RoleName: !If [FirstRegion, gpubox-train, !Sub "gpubox-train-${AWS::Region}"]`.
    `Role` (:157) `RoleName: !If [FirstRegion, gpubox, !Sub "gpubox-${AWS::Region}"]`.
  - `PullDlcImages` (:84-85): the comment says `AWS's own DLC registry and SageMaker's TEI registries (683313688378
    in us-east-1, 246618743249 in us-west-2)`, and `Resource` gains `"arn:aws:ecr:*:246618743249:repository/*"`.
  - `BootstrapVersion: {Value: "0.13.0-draft"}`.
- [ ] **Step 4: The code.**
  - `aws.py`: `TEMPLATE_VERSION = "0.13.0-draft"`. The comment above it adds `, 0.13.0-draft (M2c: role names by region,
    us-west-2's TEI registry; no apply needs it in us-east-1)`.
  - `session_policy.py`:

```python
def role_suffix(region: str) -> str:
    """The end of each role name in a region's stack (bootstrap 0.13.0-draft, the template's FirstRegion): none in
    us-east-1, whose names earlier bootstraps made, and -<region> elsewhere, because IAM names are account-wide."""
    return "" if region == "us-east-1" else f"-{region}"
```

    `deploy_first` (:68): `f"arn:aws:iam::{account}:role/gpubox-runtime{role_suffix(region)}"`. `build` (:85):
    `f"arn:aws:iam::{account}:role/{TRAIN_ROLE}{role_suffix(region)}"`. In us-east-1 the text is byte for byte S8's.
  - `bootstrap.py`: import `session_policy` beside `allowlist`. At :133 write
    `f"role_arn = arn:aws:iam::{account}:role/gpubox{session_policy.role_suffix(region)}"`.
- [ ] **Step 5: Gate:** the Step 1 tests and `test_the_policy_is_the_text_s8_ran` pass unchanged. Then `make lint` and `make test`.
- [ ] **Step 6:** report. The main session commits `feat(bootstrap): 0.13.0-draft, role names by region and
  us-west-2's TEI registry (M2c Task 4)`.

---

### Task 5: Open us-west-2, and say so

**Brief:** make the smallest complete change. Add us-west-2 to the region gate, pin that every supported region
has its rates and images, and pin a us-west-2 plan's labels (Review Focus 1). Update the texts that name us-east-1
alone. Docs say only what changed.

**Files:**
- Modify: `src/gpubox/targets/sagemaker/aws.py:51`, `:150-156`. Then `target.py:811`, `:828`. Then `receipt.py:102-106`
- Create: `tests/unit/test_regions.py`
- Modify (tests): `tests/integration/local/test_recommend_cli.py`
- Modify (docs): `README.md:21`, `:47`. Then `skills/gpubox-deploy/references/engines.md:4`, `bedrock.md:3`, `setup.md`.
  Then `docs/specs/2026-10-11-gpubox-design.md:96`. Then `docs/specs/2026-10-11-gpubox-interfaces.md` (§5.8's header, §7 after
  "Resources", :255). Then `docs/product-decisions.md` (a new section) and `.env.example:6`

**Interfaces:**
- Consumes: Tasks 1-4 (`allowlist.price`, the table's us-west-2 rates, `images.in_region`, `role_suffix`), and
  `test_recommend_plan.planned(tmp_path, region=...)`.
- Produces: `aws.REGIONS == ("us-east-1", "us-west-2")`.

- [ ] **Step 1: Write the failing tests.** `tests/unit/test_regions.py`:

```python
"""M2c: us-west-2, gpubox's second region. Every region check_region accepts has a rate of each kind for every type
and every pinned image (the same digest, from its registry), and a plan there prices and labels every number at its
own rates (Review Focus 1)."""

from gpubox.targets.sagemaker import allowlist, aws, images
from tests.unit.test_recommend_plan import planned


def test_every_supported_region_has_its_rates_and_images():
    assert aws.REGIONS == ("us-east-1", "us-west-2")
    assert set(aws.REGIONS) == set(allowlist._data()["rates"]) == set(images.lock()["regions"])
    for region in aws.REGIONS:
        assert aws.check_region(region) == region
        rates = allowlist._data()["rates"][region]
        assert list(rates["hosting"]) == list(allowlist.load()) and list(rates["training"]) == list(allowlist.training())
        assert all(images.DIGEST_URI.match(images.in_region(images.engine(k), region).uri)
                   for k in images.lock()["sagemaker"])  # fmt: skip


def test_a_us_west_2_plan_prices_and_labels_every_number_at_its_own_rates(tmp_path):
    tp, doc = planned(tmp_path, region="us-west-2")
    assert doc["region"] == "us-west-2"
    assert doc["price_per_hour"] == allowlist.price("ml.c6i.xlarge", "us-west-2")
    assert doc["price_per_hour"]["source"] == "static us-west-2 rate"
    assert tp.recommendation is not None and tp.recommendation["price_source"] == "static us-west-2 rate"
```

  In `tests/integration/local/test_recommend_cli.py`:

```python
def test_recommend_in_us_west_2_ranks_at_its_rates(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--region", "us-west-2")
    assert r.exit_code == 0, r.stderr
    assert "goal balanced: prices are static us-west-2 rate" in r.stdout.splitlines()[0]
```

- [ ] **Step 2:** `uv run --group dev pytest tests/unit/test_regions.py tests/integration/local/test_recommend_cli.py -q 2>&1 | tail -5` fails.
- [ ] **Step 3: The gate.** `aws.py:51`:
  `REGIONS = ("us-east-1", "us-west-2")  # the regions with rates (instances.json) and image registries (engines.lock.json)`.
  `check_region`'s cause `f"gpubox deploys to {' and '.join(REGIONS)} only, not {region}"` and fix
  `f"pass --region {' or '.join(REGIONS)}, or set [aws] region in ~/.gpubox/config.toml"`.
- [ ] **Step 4: The texts that name us-east-1 alone (W9).**
  - `target.py:811`: `S3_STANDARD_GB_MONTH = 0.023  # shortcut: S3 Standard's first 50 TB in us-east-1 and us-west-2 (one rate, M2c Task 2); a region with another one moves it into instances.json`.
    `:828`: `f"${S3_STANDARD_GB_MONTH} per GB-month in us-east-1 and us-west-2), once for ..."`.
  - `receipt.py:102`: `TRAIN_VOLUME_GB_MONTH = 0.14  # shortcut: a training job's ML storage (gp2) in us-east-1 and us-west-2 (one rate: the AWS Pricing API, 2026-10-19 and M2c Task 2); a region with another one moves it into instances.json`.
    `TRAIN_BASIS`'s `(us-east-1; 30 GB` becomes `(us-east-1 and us-west-2; 30 GB`.
- [ ] **Step 5: Docs.** Each is the whole change:
  - `README.md:21`: `private endpoint in us-east-1 (` → `private endpoint in us-east-1 or us-west-2 (`. Then `:47`:
    `region = "us-east-1"     # or "us-west-2"; each region has its own stack (gpubox bootstrap print --region)`.
  - `references/engines.md:4`: `endpoint in us-east-1,` → `endpoint in us-east-1 or us-west-2,`.
  - `references/bedrock.md:3`: `on demand in us-east-1:` → `on demand in us-east-1 or us-west-2:`.
  - `references/setup.md`, a new section before `## Profiles`:

```markdown
## Regions
gpubox deploys to us-east-1 and us-west-2 (`[aws] region` or `--region`); any other is `region-unsupported`. Each
region needs its own stack: an admin runs `gpubox bootstrap print --region <region>` once there. Outside us-east-1 the
stack's roles end in `-<region>`, so a second region's stack sits beside the first. Quotas start at 0 in each region.
```

  - `design.md:96`: `- gpubox deploys to us-east-1 and us-west-2 (M2c): instances.json holds each region's rates (read
    from the AWS Pricing API by scripts/sagemaker_rates.py) and engines.lock.json each region's registries. Another
    region stops with preflight/region-unsupported.`
  - `interfaces.md`: §5.8's header `Static $/h (us-east-1, 2026-10-11)` → `Static $/h (us-east-1, 2026-10-11;
    us-west-2's in instances.json)`; after the §7 "Resources" bullet: `- **0.13.0-draft (M2c):** outside us-east-1 the
    three roles are gpubox-<region>, gpubox-runtime-<region> and gpubox-train-<region> (IAM names are account-wide;
    FirstRegion keeps us-east-1's), and the runtime role also pulls from 246618743249, SageMaker's TEI registry in
    us-west-2.`; :255's comment `# default from config.toml; us-east-1 or us-west-2`.
  - `product-decisions.md`, after "The skill's precedence, and the second region": add `## M2c: rates by region, and
    us-west-2 (worker's rulings; the human may override)`. Give one line each for this plan's W1-W11. Name its known
    limits (W8's hints, W9's two constants, W11's subset).
  - `.env.example:6`: `# The region of the test account's gpubox stack: us-east-1, or us-west-2 for a session in the
    second region (set GPUBOX_AWS_REGION in the shell: it beats this file).`
- [ ] **Step 6: Gate:** the Step 1 tests. Then `make lint` (the skill tests and both guards) and `make test`.
- [ ] **Step 7:** report. The main session commits `feat(regions): us-west-2 is gpubox's second region (M2c Task 5)`.

---

### Task 6: The T2 harness by region, and the drift T2

**Brief:** make the smallest complete change. The session stack takes the session's region (`AllowedRegions`,
the Bedrock ARNs). The T2s Task 7 runs in us-west-2 read role names and image URIs for the harness's region. A new
T2 file checks the shipped rates and images against AWS ($0). No AWS call here: Task 7 runs them.

**Files:**
- Modify: `tests/spike/conftest.py:66-93` (`wanted_parameters`), `:157`. Then `tests/spike/test_stack_lock.py:75-92`
- Modify: `tests/integration/aws/test_t2_aws.py:16,19,47,63`, `test_t2_bootstrap.py:14`, `test_t2_plan.py:57`,
  `test_t2_e2e_cli.py:101`, `test_t2_p6_instance_cap.py:36`, `test_t2_ray_cuda.py:51-52`, `test_t2_train_iam.py:63`
- Create: `tests/integration/aws/test_t2_regions.py`
- Modify: `tests/t2_select.py:88-95` (`READERS`), `docs/verification.md` (Variables, and a "Second region" bullet in T2 in
  practice)

**Interfaces:**
- Consumes: `session_policy.role_suffix`, `images.in_region`, `allowlist.price(type, region)`, the script's
  `differences`, Task 2's Llama destinations.
- Produces: `wanted_parameters(admin: str, region: str) -> list[dict]`. Also the T2s `test_every_shipped_rate_is_the_pricing_apis`
  and `test_every_pinned_image_is_in_every_regions_registry`.

- [ ] **Step 1: The session stack by region.** `wanted_parameters(admin: str, region: str)` (its docstring adds: the
  session's region is its `AllowedRegions` and the Region of its in-region Bedrock ARNs):

```python
    account = admin.split(":")[4]  # the admin role's, read at run time: never written here
    llama = "meta.llama3-1-8b-instruct-v1:0"
    return [
        {"ParameterKey": "DeployPrincipals", "ParameterValue": admin},
        {"ParameterKey": "AllowedInstanceTypes", "ParameterValue": ",".join(allowlist.load())},
        {"ParameterKey": "AllowedRegions", "ParameterValue": region},
        # M2a's W11, C6: B8's test model, a LEGACY on-demand model, and the us. Llama system profile by its own ARN in this
        # account and Region (a2, a3), with its three destination models (docs/spikes/m2c/precheck.json for us-west-2)
        {"ParameterKey": "BedrockModelArns", "ParameterValue": ",".join([
            f"arn:aws:bedrock:{region}::foundation-model/openai.gpt-oss-20b-1:0",
            f"arn:aws:bedrock:{region}::foundation-model/ai21.jamba-1-5-mini-v1:0",
            f"arn:aws:bedrock:{region}:{account}:inference-profile/us.{llama}",
            *(f"arn:aws:bedrock:{r}::foundation-model/{llama}" for r in ("us-east-1", "us-east-2", "us-west-2")),
        ])},
    ]  # fmt: skip
```

  If Task 2's `us_profile_models` lists other destinations from us-west-2, use those Regions. `_ensure_stack` (:157)
  passes `wanted_parameters(admin, sm.REGION)`. In `test_stack_lock.py`, every call passes `"us-east-1"` and the test
  adds, for `wanted_parameters(ARN, "us-west-2")`: `AllowedRegions` is `us-west-2`, and the first and third Bedrock
  ARNs are `arn:aws:bedrock:us-west-2::foundation-model/openai.gpt-oss-20b-1:0` and
  `arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.meta.llama3-1-8b-instruct-v1:0`.
- [ ] **Step 2: The T2s read the harness's region.**
  - `test_t2_aws.py`: `OP = "gpubox" + role_suffix(harness.REGION)` (import from `gpubox.targets.sagemaker.session_policy`).
    `:16`, `:47` and `:63` read `f":assumed-role/{OP}/..."`, and `:19` `endswith(f":role/gpubox-runtime{role_suffix(harness.REGION)}")`.
  - `test_t2_bootstrap.py:14`: `OPERATOR_ROLE = f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox{role_suffix(harness.REGION)}"`.
  - `test_t2_plan.py:57`: `assert doc["price_per_hour"] == allowlist.price("ml.c6i.xlarge", harness.REGION)`.
  - `test_t2_e2e_cli.py:101`: `role/gpubox{role_suffix(harness.REGION)}\n`.
  - `test_t2_p6_instance_cap.py:36`: `role/gpubox-runtime{role_suffix(harness.REGION)}`.
  - `test_t2_ray_cuda.py:51`: `cuda = images.in_region(images.engine("ray-cuda"), harness.REGION)`.
  - `test_t2_train_iam.py:63`: `image_uri=images.in_region(images.variant("ray", "cpu"), harness.REGION).uri`.
- [ ] **Step 3: The drift T2** `tests/integration/aws/test_t2_regions.py`:

```python
"""T2, $0: what gpubox ships about each region still matches AWS (M2c). Every rate instances.json holds is the Pricing
API's (scripts/sagemaker_rates.py differences: GetProducts in us-east-1, the API's own region), and every pinned image
is in every region's registry by its digest (images.in_region; ECR BatchGetImage on AWS's own registries). Read-only:
no instance slot, nothing created. Run it in any region's session; it checks every region."""

import importlib.util
from pathlib import Path

import pytest

from gpubox.config import ECR_URI
from gpubox.targets.sagemaker import allowlist, aws, images

pytestmark = pytest.mark.aws
_SPEC = importlib.util.spec_from_file_location(
    "sagemaker_rates", Path(__file__).resolve().parents[3] / "scripts" / "sagemaker_rates.py"
)
assert _SPEC is not None and _SPEC.loader is not None
rates = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rates)


def test_every_shipped_rate_is_the_pricing_apis(t2):
    pricing = t2.admin.client("pricing", region_name="us-east-1")
    assert rates.differences(pricing, allowlist._data()) == []


def test_every_pinned_image_is_in_every_regions_registry(t2):
    missing = []
    for region in aws.REGIONS:
        ecr = t2.admin.client("ecr", region_name=region)
        for key in images.lock()["sagemaker"]:
            m = ECR_URI.match(images.in_region(images.engine(key), region).uri)
            assert m is not None
            got = ecr.batch_get_image(registryId=m["account"], repositoryName=m["repo"],
                                      imageIds=[{"imageDigest": m["digest"]}])  # fmt: skip
            if not got["images"]:
                missing.append(f"{region} {key}: {[f['failureCode'] for f in got['failures']]}")
    assert missing == []
```

- [ ] **Step 4: The selector and the docs.** `tests/t2_select.py` `READERS`: the `engines.lock.json` and
  `instances.json` entries gain `"tests/integration/aws/test_t2_regions.py"`. In `docs/verification.md`, Variables gains
  `GPUBOX_AWS_REGION` (default `us-east-1`). `us-west-2` in the shell runs a session in the second region, whose
  kept stack is the harness's own there. Add a bullet "**The second region (M2c):**" that says: one region per session
  (W6, never two at once: the session locks are shared). Set `AWS_REGION` with it for read-only checks. The verify
  sweep and `--delete-stack` take the region from `GPUBOX_AWS_REGION`. The bullet also gives the us-west-2 stack's role
  names and the cost table Task 7 fills.
- [ ] **Step 5: Gate:** `make lint`, then `make test`, then `make test-tooling 2>&1 | tail -5` (the harness and stack-lock
  self-tests). Then
  `uv run --group dev --group spike --group models pytest -m aws tests/integration/aws/test_t2_regions.py --collect-only -q 2>&1 | tail -3`
  lists two tests.
- [ ] **Step 6:** report. The main session commits `test(t2): the harness by region, and the rates and images drift T2
  (M2c Task 6)`.

---

### Task 7 (END OF BRANCH, MAIN SESSION, real AWS): the T2s in us-west-2, then us-east-1's kept stack

**Brief:** the main session runs this after Tasks 1-6 are reviewed, from the branch's worktree, with no other T2 or
spike running anywhere (W6). One region per session. Every run ends with the verify sweep (the `verified` macro inside
`make coverage-rerun`) and a read-only check. Spend is tallied after each step. At $8 cumulative, stop and ask (H5).

**Spend estimate** (us-west-2 rates as Task 2 read them, equal to us-east-1's if W8 held: ml.c6i.xlarge $0.204/h,
ml.g6.xlarge $1.1267/h, ml.c5.xlarge training $0.204/h, less on spot):

| Step | Tests | Resources at most | Time | Cost |
|---|---|---|---|---|
| 2, us-west-2, $0 | `test_t2_regions.py`, `test_t2_aws.py`, `test_t2_bootstrap.py`, `test_t2_doctor.py`, `test_t2_plan.py`, `test_t2_train_iam.py`, `test_t2_bedrock.py::test_bedrock_iam_in_the_simulator` | none (the stack's first create) | about 15 min | $0 |
| 3, us-west-2, CPU | `test_t2_deploy.py` (the hero serves, then two refusals), `test_t2_tei.py::test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3`, `test_t2_train_cli.py` (if H2 allows), `test_t2_bedrock.py::test_bedrock_end_to_end_through_the_cli` (plus `::test_bedrock_refusals` and `::test_bedrock_us_profile_end_to_end` if H3 allows) | 2 x ml.c6i.xlarge (the reranker's surge), serially. 1 x ml.c5.xlarge spot job | about 1.5-2 h | about $0.30 |
| 4, us-west-2, GPU | `test_t2_ray_cuda.py`, `test_t2_tei.py::test_tei_on_gpu_matches_the_reference_with_the_throughput_goal` | 1 x ml.g6.xlarge, one at a time | about 1-1.5 h | about $1.30 |
| 6, us-east-1, $0 | `test_t2_aws.py`, `test_t2_bootstrap.py`, `test_t2_plan.py`, `test_t2_p6_iam.py`, `test_t2_m1b_iam.py`, `test_t2_scaling_iam.py`, `test_t2_train_iam.py`, `test_t2_p6_instance_cap.py`, `test_t2_bedrock.py::test_bedrock_iam_in_the_simulator` | none (the kept stack's in-place update) | about 20 min | $0 |
| total | | | about 3-4 h | about $1.60 a pass. $10 allows a full rerun with margin |

**Files:** none (`docs/verification.md`'s cost rows at the end).

**Interfaces:**
- Consumes: Tasks 1-6. Also Task 2's decisions (which optional tests run).
- Produces: `build/aws-m2c.coverage` (with contexts), the measured costs.

- [ ] **Step 1: Read-only pre-checks.** The read-only shell checks run from the **main checkout's root**, where `.env` and
  `.integration/` are. A relative `GPUBOX_AWS_CONFIG_FILE` is relative to it. Every `make` runs from the
  **branch's worktree** (`find_dotenv` finds the main checkout's `.env` from there). Never print `.env`:

```bash
set -a; . ./.env; set +a   # GPUBOX_AWS_* into this shell; prints nothing
ro() { r=$1; shift; AWS_CONFIG_FILE="${GPUBOX_AWS_CONFIG_FILE:-${AWS_CONFIG_FILE:-$HOME/.aws/config}}" AWS_REGION=$r \
  aws --profile "$GPUBOX_AWS_RO_PROFILE" "$@"; }
ro us-west-2 sts get-caller-identity --query Account --output text | rg -c "^$GPUBOX_AWS_ACCOUNT$"   # 1
for r in us-east-1 us-west-2; do
  ro $r sagemaker list-endpoints --name-contains gpubox- --query 'Endpoints[].[EndpointName,EndpointStatus]' --output text
done   # no gpubox-test-* left from an earlier run; note the count of others' GPU endpoints (D2's account cap)
mkdir -p .scratch/m2c-t2
for n in gpubox gpubox-runtime gpubox-train; do ro us-east-1 iam get-role --role-name $n --query Role.CreateDate --output text; done \
  > .scratch/m2c-t2/roles-before.txt   # the us-east-1 roles' creation dates, for Step 6
```

  Re-read the us-west-2 quotas Task 2 needed (`ro us-west-2 service-quotas get-service-quota --service-code sagemaker --quota-code L-28FF72CA`, `L-D470D954`):
  at least 2 and 1 free after counting live endpoints. Then preview the us-east-1 update before any us-east-1 session
  makes it:

```bash
adm() { AWS_CONFIG_FILE="${GPUBOX_AWS_CONFIG_FILE:-${AWS_CONFIG_FILE:-$HOME/.aws/config}}" AWS_REGION=us-east-1 \
  aws --profile "$GPUBOX_AWS_PROFILE" "$@"; }
params=$(adm cloudformation describe-stacks --stack-name gpubox --query 'Stacks[0].Parameters[].ParameterKey' --output text \
  | tr '\t' '\n' | sed 's/.*/ParameterKey=&,UsePreviousValue=true/' | tr '\n' ' ')
adm cloudformation create-change-set --stack-name gpubox --change-set-name m2c-preview --capabilities CAPABILITY_NAMED_IAM \
  --template-body file://.worktrees/m2c-second-region/src/gpubox/bootstrap/gpubox.yaml --parameters $params >/dev/null
adm cloudformation wait change-set-create-complete --stack-name gpubox --change-set-name m2c-preview
adm cloudformation describe-change-set --stack-name gpubox --change-set-name m2c-preview \
  --query 'Changes[].ResourceChange.[LogicalResourceId,Action,Replacement]' --output text
adm cloudformation delete-change-set --stack-name gpubox --change-set-name m2c-preview
```

  Expected: `RuntimeRole Modify False` (its pull list) and nothing else replaced. A change set changes no resource.
  It is on the harness's own kept stack (`gpubox:app=test-fixtures`). **Any `Replacement` of `True` or `Conditional` on a
  role: stop, delete the change set, and re-plan W2** (a replaced role would break every live deployment's
  `ExecutionRoleArn`).
- [ ] **Step 2: us-west-2, the $0 leg** (its session creates the kept stack there, D2):

```bash
export GPUBOX_AWS_REGION=us-west-2 AWS_REGION=us-west-2 GPUBOX_AWS_MAX_INSTANCES=2
A=tests/integration/aws
make coverage-rerun COV_AWS=build/aws-m2c.coverage T="$A/test_t2_regions.py $A/test_t2_aws.py $A/test_t2_bootstrap.py \
  $A/test_t2_doctor.py $A/test_t2_plan.py $A/test_t2_train_iam.py $A/test_t2_bedrock.py::test_bedrock_iam_in_the_simulator" \
  2>&1 | rg -n "passed|failed|error|FINDING|MEASURED|left" | tail -20
```

  Expected: all pass. The verify sweep reports no test-* resource left.
- [ ] **Step 3: us-west-2, the CPU leg.** The same exports, then
  `make coverage-rerun COV_AWS=build/aws-m2c.coverage T="$A/test_t2_deploy.py $A/test_t2_tei.py::test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3 $A/test_t2_train_cli.py $A/test_t2_bedrock.py::test_bedrock_end_to_end_through_the_cli" 2>&1 | rg -n "passed|failed|error|FINDING|MEASURED|left" | tail -20`,
  leaving out what Task 2's table skipped and adding what it allowed. A failure that is AWS's (capacity, a throttle,
  CloudWatch's lag) is recorded, not fixed. Only what gpubox controls gets fixed, re-reviewed and rerun alone.
- [ ] **Step 4: us-west-2, the GPU leg,** one ml.g6.xlarge at a time (`aws_gpu` holds `gpu.lock`, and it is serial anyway):
  `GPUBOX_AWS_LLM_INSTANCE=ml.g6.xlarge make coverage-rerun COV_AWS=build/aws-m2c.coverage T="$A/test_t2_ray_cuda.py $A/test_t2_tei.py::test_tei_on_gpu_matches_the_reference_with_the_throughput_goal" 2>&1 | rg -n "passed|failed|error|FINDING|MEASURED|left" | tail -20`.
  These are the only proof of the two GPU AMIs (`al2-ami-sagemaker-inference-gpu-3-1`,
  `al2023-ami-sagemaker-inference-gpu-4-1`) in us-west-2. Capacity that never comes is a finding: the test's own
  timeout and `down` end it.
- [ ] **Step 5: Read-only, nothing left in us-west-2** (after each leg, and now). Run it from the main checkout's root
  with Step 1's `ro`. Every list is empty of this run's IDs:

```bash
w() { ro us-west-2 "$@"; }
w sagemaker list-endpoints --name-contains gpubox-test --query 'Endpoints[].EndpointName' --output text
w sagemaker list-endpoint-configs --name-contains gpubox-test --query 'EndpointConfigs[].EndpointConfigName' --output text
w sagemaker list-models --name-contains gpubox-test --query 'Models[].ModelName' --output text
w sagemaker list-inference-components --name-contains gpubox-test --query 'InferenceComponents[].InferenceComponentName' --output text
w sagemaker list-training-jobs --name-contains gpubox-test --status-equals InProgress --query 'TrainingJobSummaries[].TrainingJobName' --output text
w bedrock list-inference-profiles --type-equals APPLICATION --query "inferenceProfileSummaries[?starts_with(inferenceProfileName, 'gpubox-test')].inferenceProfileName" --output text
w cloudwatch describe-alarms --alarm-name-prefix gpubox-test --query 'MetricAlarms[].AlarmName' --output text
w application-autoscaling describe-scalable-targets --service-namespace sagemaker --query "ScalableTargets[?contains(ResourceId, 'gpubox-test')].ResourceId" --output text
w logs describe-log-groups --log-group-name-prefix /aws/sagemaker/Endpoints/gpubox-test --query 'logGroups[].logGroupName' --output text
```

  Other people's resources are never touched. The bucket's `weights/` and `bundles/` caches are fixtures, kept until
  Task 8.
- [ ] **Step 6: us-east-1, the $0 leg** (its first session updates the kept stack in place to 0.13.0-draft):
  `unset GPUBOX_AWS_REGION; export AWS_REGION=us-east-1`, then
  `make coverage-rerun COV_AWS=build/aws-m2c.coverage T="$A/test_t2_aws.py $A/test_t2_bootstrap.py $A/test_t2_plan.py $A/test_t2_p6_iam.py $A/test_t2_m1b_iam.py $A/test_t2_scaling_iam.py $A/test_t2_train_iam.py $A/test_t2_p6_instance_cap.py $A/test_t2_bedrock.py::test_bedrock_iam_in_the_simulator" 2>&1 | rg -n "passed|failed|error|left" | tail -15`.
  Then the three roles' `CreateDate`s, read as in Step 1, equal `roles-before.txt`, so no role was replaced. Step 5's
  lists in us-east-1 hold none of this run's IDs.
- [ ] **Step 7: The record.** `uv run --group dev python -m tests.t2_select --base main 2>&1 | tail -3` (it runs nothing)
  prints the selector's count, for H1. Tally the spend from the runs' receipts
  (`rg -n "usd_upper_bound|MEASURED" <the run logs>`), or CloudTrail's CreateEndpoint/DeleteEndpoint pairs in
  us-west-2 as `docs/verification.md` did, and write the measured rows into `docs/verification.md`'s second-region bullet. Delete
  `.scratch/m2c-t2/`. The main session commits `test(t2): M2c in us-west-2 and the kept us-east-1 stack
  at 0.13.0-draft (M2c Task 7)`.

---

### Task 8 (END OF BRANCH, MAIN SESSION): the coverage gate, us-west-2's teardown, and the merge

**Brief:** the main session runs this after Task 7 passed and nothing changed in `src/` since.

**Files:** `docs/progress.md`, `.scratch/archive/m2c-sdd/` (git-ignored).

**Interfaces:**
- Consumes: `build/aws-m2c.coverage`. Also `.scratch/archive/m2a-sdd/aws-m2a.coverage` (M2a's real-AWS data on
  4e0ae33's `src`, paths under `.worktrees/m2a-bedrock/`) and its `covcarry/carry.py`.
- Produces: the merge.

- [ ] **Step 1: Offline data at HEAD.** `make lint 2>&1 | tail -3`, then `make coverage-offline 2>&1 | tail -10` (unit,
  local, Hub, containers, $0).
- [ ] **Step 2: Carry M2a's AWS data onto HEAD.** Copy the main checkout's
  `.scratch/archive/m2a-sdd/covcarry/carry.py` to the worktree's `.scratch/m2c-cov/carry.py`. Then change
  three places. `rel` is the path after `.worktrees/m2a-bedrock/`
  (`rel = str(Path(f)).split(".worktrees/m2a-bedrock/", 1)[-1]`). Both `add_arcs` calls write
  `{str(root / rel): ...}`, so each file is measured under this worktree's path. Then, from the worktree (the archive
  path is the main checkout's, `../../.scratch/...`):

```bash
uv run --group dev python .scratch/m2c-cov/carry.py 4e0ae33 build/aws-carried.coverage \
  ../../.scratch/archive/m2a-sdd/aws-m2a.coverage 2>&1 | tail -2
uv run --group dev coverage combine -q --keep --data-file=build/aws.coverage build/aws-carried.coverage build/aws-m2c.coverage
```

  A changed line counts only from M2c's own runs and the offline tiers.
- [ ] **Step 3: The gate.** `make coverage-finish 2>&1 | tail -15`: every file, the total line and the total function
  coverage at least 95%. A file below it: `uv run --group dev coverage report -m --include=<file> | tail -3` names the
  lines. Rerun only the T2 that runs them, in its region (`make coverage-rerun COV_AWS=build/aws-m2c.coverage T=...`),
  then Steps 2-3 again. Within D2's spend.
- [ ] **Step 4: Archive** `build/aws-m2c.coverage`, `build/aws.coverage` and the carry script in
  `.scratch/archive/m2c-sdd/`, with a README for the next gate. The README gives the commit the data ran at, and how to carry it.
- [ ] **Step 5: Tear down the us-west-2 stack and verify** (D2: end of testing). The reaper from the worktree, the
  read-only checks from the main checkout's root with Task 7's `ro`:

```bash
GPUBOX_AWS_REGION=us-west-2 AWS_REGION=us-west-2 uv run --group dev --group spike python -m tests.reaper.reap \
  --all-test --include-fixtures --apply --delete-stack 2>&1 | tail -10
ro us-west-2 cloudformation describe-stacks --stack-name gpubox 2>&1 | rg -c "does not exist"            # 1
ro us-west-2 s3api head-bucket --bucket "gpubox-$GPUBOX_AWS_ACCOUNT-us-west-2" 2>&1 | rg -c "404|Not Found" # 1
for n in gpubox-us-west-2 gpubox-runtime-us-west-2 gpubox-train-us-west-2; do
  ro us-east-1 iam get-role --role-name $n 2>&1 | rg -c NoSuchEntity; done                                # 1, 1, 1
```

  Then Task 7 Step 5's lists in us-west-2, by the `gpubox-` prefix, hold nothing of ours. The us-east-1 stack stays
  (kept, as before). Delete `.scratch/m2c-cov/`.
- [ ] **Step 6: Merge.** The main session merges the branch and commits `docs(progress): M2c merged` with the
  coverage line, the measured spend, which optional T2s ran, and the teardown's result.

---

## Self-review notes

**Spec coverage:**
- A1 (refreshed table, `price(type, region)`, the callers, the script, the drift T2): Tasks 1, 2 and 6. A2: cut (W1).
- B, region gate and messages: Task 5. Images (registry map, `in_region`, `locked_engine`, the digest check): Tasks 2,
  3 and 6. Bootstrap (TEI registry, the role-name fix, the version bump): Task 4 (W2, W3 refine the spec's form).
  Quotas: no code (already per region, `preflight.py:21-22`). Task 2 reads them. Instance availability: W4. Bedrock:
  W5, with Task 2's access check and Task 6's region-aware ARNs. Tests and the reaper: Task 6, W6.
- D2's limits: Task 7's caps (`GPUBOX_AWS_MAX_INSTANCES=2`, one GPU, no p4d), spend table and stop rule. Also Task 2's
  read-only first, Task 8's teardown and verify, and Task 7 Step 5's read-only lists.

**Names used across tasks:** `allowlist.price(type, region, *, training)`, `allowlist.HINT_REGION` (1).
`rates.rate_of`, `products`, `read`, `differences`, `write`, `TABLE` (1, used in 2 and 6). `images.in_region` (3, used in
5 and 6). `own_image.DLC_ACCOUNTS` (3, used in 4). `session_policy.role_suffix` (4, used in 6).
`aws.TEMPLATE_VERSION` 0.13.0-draft (4). `aws.REGIONS` (5). `wanted_parameters(admin, region)` (6).
`planned(tmp_path, region=...)` (1, used in 5).

**Facts this plan rests on** (read in the repo at c06f1e7, unless marked):
- The region gate: `REGIONS = ("us-east-1",)` at `targets/sagemaker/aws.py:51`. `check_region` at `:142-157`.
  `connect` (:487) and `connect_operator` (:539) call it. `doctor.region_check` and `bootstrap.print_doc_for` /
  `status_doc_for` (`bootstrap.py:206`, `:224`) do too. The unsupported-region tests use eu-west-1, which stays
  unsupported (`tests/unit/test_sagemaker_aws.py:99,164,549`, `tests/integration/local/test_cli_sagemaker.py:641`).
- Stack outputs already carry every role ARN (`aws.py:117-125`, `:335-354`). `connect` assumes `stack.role_arn`. The
  hard-coded names are the session policy's (`session_policy.py:17`, `:68`, `:85`) and `bootstrap print`'s profile
  block (`bootstrap.py:133`). PassRole uses `!GetAtt` (template `PassOnlyRuntimeRole`, `TrainPassRole`).
- Role names: `gpubox.yaml:61`, `:103`, `:157`. Registries `:85`. Version `:451`. Conditions `:14-16`. The operator's
  changes, deletes and invokes are on `sagemaker:*:<account>:...gpubox-*` with no Region condition. Creates go on
  `AllowedRegions` (`:180-252`). So each region's operator can also delete or invoke the other's gpubox-tagged
  resources, as before (one account, one person, not changed).
- Prices: `allowlist.price` at `allowlist.py:75-85`, labels `static us-east-1 rate`. Its callers are at `target.py:386`,
  `:780`, `:1691`, `idle.py:115`, `train.py:330`, `:468`, `recommend.py:92`, `cli.py:933`, `:939`, and
  `select.py:856-858` reads `Instance.usd_per_hour`. The constants: `target.py:811`, `receipt.py:102`. Length margin: the
  longest us-east-1 session policies are 1510/1243/1709/883 characters (deploy, train, runs, Bedrock) of 2048,
  measured offline at c06f1e7. us-west-2 adds 10 per role ARN.
- Images: every lock URI is in us-east-1 (`engines.lock.json:7-24`). The URI reaches requests through
  `render.py:284`, `:293`, `:346`, `:357` (from `Inputs.engine`, built in `target.py` plan_deploy) and `train.py:282`.
  `own_image.locked_engine` (`:106-112`) and `own_models` (`:163-166`) compare lock URIs. `DLC_ACCOUNTS` is at `:22`.
  Vendoring keys the freeze to the digest (`ship/vendor.py:220-225`).
- Tests and tools: `GPUBOX_AWS_REGION` picks the region of the harness (`t2.py:44`, config at `:753`), the spikes
  (`tests/spike/sm.py:24`) and the reaper (`reap.py:61-64`). `.env` loads with `override=False`
  (`tests/conftest.py:14`, `reap.py:58`). `wanted_parameters` sets no `AllowedRegions` and writes us-east-1 Bedrock
  ARNs (`tests/spike/conftest.py:66-93`). The session locks are one set for every region (`testenv.locks_dir`). The
  selector selects every T2 for a template change (`tests/t2_select.py:45-56`). `PUBLIC_ACCOUNTS` lacks 246618743249
  (`tests/spike/perf/common.py:43`). `tests/data/allowed_account_ids.txt` has it.
- The skill core is 12,251 bytes of 12,288. The pack is 97 KB of 120 KB (`wc -c`, `test_skill.py:36-37`).
- From the spec's read-only check (2026-10-20, not repeated here): us-west-2's quotas, gpt-oss-20b's access, the TEI
  registry and no stack. **Not known yet (Task 2 reads them):** us-west-2's rates, the digests there, and the S3 and
  volume rates there. Also the c5 training quota, and jamba's and Llama's access. Also whether the three role names are
  free, and the Pricing API's SageMaker `usagetype` and `instanceName` forms.

**ML choices (ml-review, 2026-10-20):**
- The same digest per region is right. The same build means the same numerics, tokenizer and measured rates
  (`REF_IPS`, start times). The Ray freeze stays true (heuristic). Refusing a mismatch is right too.
- The allowlist is unchanged. The c7i quota of 0 just makes plan pick c6i (`preflight.choose`). The measured figures
  are per type, not per region, so they carry over (heuristic).
- The GPU T2s, Ray CUDA and TEI on GPU, cover both AMIs. vLLM's image is checked by digest, and its AMI is TEI CUDA's.
  The risks left are g6 capacity in us-west-2 and TEI's GPU rate band on L4, which re-pins nothing: it is a finding,
  not a failure.

**Risks left:**
1. The SageMaker price list's `usagetype` and `instanceName` forms are assumed from the Price List format, since
   planning made no AWS call. Task 2 Step 3 runs the parser on live data before anything ships it.
2. The kept us-east-1 stack's update: if CloudFormation treated the `!If` RoleName as a change, it would replace all
   three roles. Task 7 Step 1's change set shows this before any update, and Step 6 compares `CreateDate`s.
3. A digest, an AMI or g6 capacity that differs in us-west-2. Task 2 checks the digests, and Task 7's GPU leg checks
   the AMIs. Capacity is AWS's (a finding).
4. Two regions' T2 sessions at once would share the session locks, and the last-one-out reap would sweep one region
   only. W6 forbids it, and Task 7 runs the regions one after the other.

**The human's decisions** (Task 2 or 7 stops for these, and none is decided here):
- **H1.** The selector selects every T2 (the template changed), p4d GPU ones included. The plan runs W11's subset
  (about $1.60). The full set costs more than the $10 cap.
- **H2.** If us-west-2's ml.c5.xlarge spot training quota is 0, file a request, or skip `test_t2_train_cli.py` there
  (the default). The same goes if the c6i or g6 endpoint quota is short of D2's caps.
- **H3.** If jamba or Llama 3.1 8B isn't accessible in us-west-2, grant access or accept terms, or skip those two
  Bedrock T2s (the default).
- **H4.** If a name the us-west-2 stack makes (the stack, the bucket, the three roles) already exists in the shared
  account, stop.
- **H5.** Spend past $8 of the $10: stop and ask.

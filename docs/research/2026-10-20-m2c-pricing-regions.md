# M2c scoping: SageMaker rates from the Pricing API, and a second region (2026-10-20)

This is read-only research, and it made no AWS calls. It read the repo, AWS's docs, the DLC region table and Hugging Face's FAQ. It also read a third-party copy of the AWS price list (cloudprice.net, updated 2026-10-19, called "the mirror" below). It scopes the M2b doc's second choice (`research/2026-10-20-m2-next-slice.md`, row 3 and line 63).

## 1. Today, region

gpubox refuses a user outside us-east-1 before any call that matters:
- The SageMaker and Bedrock sessions all start in `connect()` (`targets/sagemaker/aws.py:493`), and so do the apply's session (`aws.py:557`), `bootstrap print` (`bootstrap.py:206`, `:224`) and `doctor` (`doctor.py:88`). Each one calls `check_region` (`aws.py:142-157`), and `REGIONS = ("us-east-1",)` (`aws.py:51`). The result is `preflight`/`region-unsupported`: "M1a deploys to us-east-1 only, not eu-west-1", with the fix "pass --region us-east-1; other regions come with Pricing API rates in M2".
- Bedrock is blocked too, although its prices already come per region: its plan uses the same `connect` (`targets/bedrock/target.py:219`).
- So a team whose data has to stay in the EU can't use gpubox at all. The one workaround, us-east-1, is the thing that team can't do.

Behind that check, these parts are us-east-1 only (B has to change them):
- **Images:** every URI in `engines.lock.json` is `<account>.dkr.ecr.us-east-1…` (`:4-24`), and SageMaker pulls only from its own region (`own_image.py:84-86`). TEI comes from SageMaker's algorithm registry, which has a different account in each region (683313688378 is us-east-1's). `own_image.locked_engine` matches lock entries by account (`own_image.py:106-112`).
- **Bootstrap:** the runtime role can pull only from 763104351884 and 683313688378 (`bootstrap/gpubox.yaml:85`), so TEI would fail to pull in any other region. The three role names are fixed: `gpubox-runtime`, `gpubox-train` and `gpubox` (`:61`, `:103`, `:157`). IAM names are account-wide, so creating a second region's stack in the same account fails (already noted in `specs/2026-10-11-sagemaker-build-vs-reuse.md:105`). The code hard-codes those names too (`session_policy.py:17`, `:68`, `:85` and `bootstrap.py:133`).
- **Rates:** `instances.json` holds us-east-1 rates only (`:3`). Two constants are us-east-1 prices: S3 (`target.py:811`) and the training volume (`receipt.py:102`).
- **Bedrock IDs:** only the `us.` prefix is accepted (`ids.py:19-22`). `us.` is also hard-coded in `bedrock/target.py:71`, `:131`, `:227`, `:292` and `:326`, and in `bootstrap.py:178`, `cli.py:720` and `config.py:760`.
- **Tests:** `.env` names one region (`GPUBOX_AWS_REGION`, `verification.md:115`), and the reaper sweeps only that region (`tests/reaper/reap.py:63`).
- **Already per region:** the quota links (`preflight.py:21-22`), the bucket name (`gpubox.yaml:22`), `AllowedRegions` as `bootstrap print` writes it (`bootstrap.py:105`), and Bedrock's token prices (`bedrock/target.py:176-187`). Quota codes are the same in every region.

## 2. Today, prices

- SageMaker hosting and training rates come from a static table that ships in the wheel: `instances.json`, dated 2026-10-11 (p4d 2026-10-15, training 2026-10-12). `allowlist.price` (`allowlist.py:76-85`) labels each rate "static us-east-1 rate" and adds its date.
- That one table feeds:
  - the plan's `price_per_hour` (`target.py:1691`), which is part of the plan hash (`plan.py:45`) and shows on the consent card.
  - the receipt, an upper bound at the plan's rate (`receipt.py:15-20`).
  - an update's surge cost (`target.py:386`) and the idle hold (`idle.py:115`).
  - training's cost cap (`train.py:330`).
  - `recommend`, which makes no AWS call (`recommend.py:92`).
  - the init and selection hints (`cli.py:933`, `:939`, `contracts/select.py:856`).
- Bedrock works differently: plan reads the Pricing API live, in us-east-1, the API's own region. It shows a dated rate on an exact name match, and "rate unknown" otherwise (`bedrock/target.py:176-187`, `:238-240`, B6). The operator role has `pricing:GetProducts` only when the stack allows a Bedrock model (`gpubox.yaml:439-444`).
- **How the rates go stale:** only a hand edit plus a new wheel changes them. Nothing compares them with AWS, and a user on an old wheel keeps the old rates. The card shows each rate's date, so staleness is visible, but nothing catches it.
- **Drift so far:** none. On 2026-10-19, the mirror's four us-east-1 hosting rates matched the table exactly.
- **The bigger error is the region.** Rates differ by region. The mirror's real-time inference rates, in $/h:

| Type | us-east-1 | eu-west-1 | eu-central-1 |
|---|---|---|---|
| ml.c6i.xlarge | 0.204 | 0.2189 | not listed |
| ml.c7i.xlarge | 0.214 | 0.2300 | not listed |
| ml.g6.xlarge | 1.1267 | 1.2578 | 1.4090 |
| ml.p4d.24xlarge | 25.2513 | 27.2730 | 31.5479 |

## 3. The two pieces

### A. SageMaker rates from the Pricing API
- **A1, a refreshed table (proposed).** A maintainer script in `scripts/`, next to `probe_engines.py`, reads `AmazonSageMaker` products with `GetProducts`. It filters by region code and instance name, and it reads both hosting and training rows. It writes each region's rates and their date into `instances.json`. `allowlist.price(type, region)` then reads the plan's own region.
  - What it avoids: no IAM change, no new call at plan or approval, and `recommend` stays offline. The plan hash stays deterministic.
  - **Files:** `instances.json`, with rates keyed by region. A type with no row in a region isn't offered there. Then `allowlist.py`, and the callers in section 2, which pass the region they already hold. Then the two constants (`target.py:811`, `receipt.py:102`), which move into the table. Then the script and the unit tests.
  - **T2:** one read-only test that costs $0 (the Pricing API is free) and uses no instance slot. It reads the live rate of every allowlisted type in every supported region, and fails when the shipped table differs. Staleness that goes unnoticed today becomes a failing test.
  - **Size: S.**
- **A2, live rates at plan.** Plan reads its own type's rate, records the source and time, and falls back to the table.
  - **What it adds:** an unconditional `pricing:GetProducts` statement in the template, and a bootstrap version bump (every existing stack updates, or plan falls back on AccessDenied). It also adds one more call to every plan and every approval re-render. That call has its own failure path. A failed read fails the plan, as Bedrock's does through `reads`.
  - **Size: M.** While prices hold still, it adds little over A1.

### B. A second region (eu-west-1; see section 4)
- **Region gate:** `REGIONS` and `check_region`'s message (`aws.py:51`, `:142-157`), `doctor`, and SKILL.md (`:31`, `:278`).
- **Images:**
  - Keep one digest per image in `engines.lock.json`, and add a per-region account map for its two registries ([dlc-regions]). The DLC registry is 763104351884 in both eu-west-1 and eu-central-1. The TEI registry is 141502667606 in eu-west-1 and 492215442770 in eu-central-1.
  - `images.py` builds the URI for the plan's region, and `own_image.locked_engine` uses the map.
  - AWS doesn't document that a DLC keeps its digest in every region. The worker checks each pinned digest in the new region, read-only, with `probe_engines.py`, before relying on it. The same check covers the `InferenceAmiVersion` names.
- **Bootstrap template:**
  - Add the region's TEI registry to the runtime role's pull statement, through a `Mappings` row per region.
  - Add a `RoleSuffix` parameter. It defaults to empty, so us-east-1 stacks keep their roles. A second region's stack sets it to `-<region>`. The code then reads the role ARNs from the stack outputs (`RoleArn`, `RuntimeRoleArn`, `TrainRoleArn`) instead of building them from names.
  - Bump `BootstrapVersion`. Only stacks outside us-east-1 need the new version.
- **Quotas:** no code change, since the checks are already per region. Every allowlisted type's quota defaults to 0 in each region (`product-decisions.md:265`), and `bootstrap print` already prints the quota requests for its region.
- **Instance availability:**
  - A1's per-region rows decide which types a region offers. Plan refuses a type with no row there and lists that region's other types (a new code, `instance-not-in-region`).
  - In the mirror, eu-west-1 lists all four allowlisted types. eu-central-1 lists no ml.c6i or ml.c7i real-time rate, which would leave Frankfurt without gpubox's CPU path (Ray CPU and TEI on CPU). A1 checks this with the Pricing API.
  - The training types (ml.c5.xlarge and ml.g6.xlarge, spot included) get the same check.
- **Bedrock:**
  - eu-west-1 supports application inference profiles ([profiles]). AWS's model card lists gpt-oss-20b, B8's test model, in eu-west-1 and eu-central-1 ([gpt-oss]).
  - Many models reach the EU only through `eu.` profiles. For example, Llama 3.2 1B and 3B are `eu.meta…`: they are called from eu-central-1, eu-west-1 or eu-west-3, and routed only to those three ([llama32]). AWS also has `apac.`, `au.`, `jp.`, `us-gov.` and `global.` profiles ([503], [nz]).
  - **Change:** accept the plan region's geographic prefix (today only `us.`, `ids.py:22`), and strip the prefix generically wherever the code strips `us.`.
  - Keep `global.` refused: it routes to any commercial region, the opposite of residency.
  - AWS says not to trust the prefix alone. gpubox already doesn't: it reads the destinations and warns `bedrock-cross-region` (`bedrock/target.py:105-109`). An `eu.` model takes 4 ARNs in IAM, the same as a `us.` one (`product-decisions.md:286`).
- **Tests and the reaper:** a second region in `.env`, a reaper that sweeps every listed region, and a harness that pins each test to its region.
- **T2s, at the end (E2E rule):**
  - One CPU deploy end to end in eu-west-1: TEI on ml.c6i.xlarge, a plan at the eu-west-1 rate, deploy, invoke and down. Then the receipt and a clean reaper. About $0.10 a run.
  - The Bedrock T2s in eu-west-1: gpt-oss-20b in-region, plus one `eu.` profile, each capped at 64 output tokens. Under $0.01.
  - GPU: the read-only digest check for ray-cuda, vllm and tei-cuda ($0). One vLLM run on ml.g6.xlarge ($1.2578/h, about $2) only if the human allows the quota. No p4d there ($27.27/h).
  - A1's drift test, now over two regions ($0).
- **Size: M.** About 15 files, mostly data. The riskiest part is the role suffix, because it touches IAM for new stacks.

## 4. Which region first
Proposed: **eu-west-1 (Ireland).**
- **Demand:** no evidence shows a user asking for any region yet (market-fit F21). The case for the EU is data residency. It is ICP A's stronger reason (market-fit:255, :332), and vendors that deploy into the customer's own account cite it (F23). A GDPR-bound EU team can't use us-east-1 at all, while a US team on us-west-2 still can (opinion). So the second region should be in Europe.
- **Parity:** Hugging Face Inference Endpoints, the product gpubox follows, runs on AWS in exactly two regions: us-east-1 and eu-west-1 ([hf-faq]).
- **Instances:** eu-west-1 lists all four allowlisted types. Frankfurt may lack both CPU types (mirror).
- **Cost:** eu-west-1 is about 7-12% above us-east-1. Frankfurt is 25% above on ml.g6.xlarge (section 2's table).
- **DLC and Bedrock: a tie.** Both regions use 763104351884 and have their own TEI registry. Both are source regions for `eu.` profiles, and both list gpt-oss-20b.
- **Against:** German regulated buyers may ask for Frankfurt by name (opinion, no evidence found). Most of B's work applies to a third region: the map, the suffix and the prefixes. A third region then needs mostly data rows and a T2.

## 5. Recommendation
**Do both as M2c, in this order: A1 first (the refreshed table and its drift test, S), then B for eu-west-1 (M). A2, live rates at plan, waits until the drift test fails for the first time.**
- **Why B:** it is the only piece that brings a new kind of user. A alone changes no user's outcome, and the us-east-1 rates haven't drifted.
- **Why A1 first:** B needs per-region rates anyway, and A1 is the cheapest correct source. It also gives the "offered in this region" data that B's instance check needs.
- **Why not A2:** it adds IAM, a bootstrap bump and a call on every plan and approval, all to fix staleness that nobody measured.
- **Cost if wrong:** if interviews show no EU demand, M2c costs about 1-1.5 weeks of M-size work. It also costs a second test stack to keep and reap. Any second region needs most of that work: the map, the suffix and the prefixes. A different region later then costs a data row and a T2. If prices change between releases, cards show a dated, stale rate until the next wheel. The drift test catches that rate on its next run.

## 6. Decisions
**The human's** (each one is an account change, spend or product direction):
- **H1. Is eu-west-1 the second region?** Proposed: yes, for section 4's reasons. Frankfurt waits for a user who names it.
- **H2. May the T2 harness create a gpubox test stack in eu-west-1 of the shared test account?** The `aws_stack` fixture creates a missing stack by itself (working-rules), so this is an account change. Proposed: yes, after the role-suffix change merges (a second stack with the same role names can't be created today). Keep it between sessions as in us-east-1, and tear it down and verify at the end of testing.
- **H3. Will you file the eu-west-1 quotas?** Proposed: ml.c6i.xlarge for endpoint usage, 2. ml.g6.xlarge for endpoint usage, 1, only if H4 allows a GPU. Nothing for p4d or training.
- **H4. What is the instance cap in eu-west-1?** Proposed: 2 CPU instances at a time, and at most 1 GPU (ml.g6.xlarge), counted inside the account's existing GPU cap of 2-4. No p4d.
- **H5. How much may M2c's T2s spend?** Proposed: up to $10 in total. The CPU runs come to about $0.50, one g6 vLLM run to about $2, Bedrock to under $0.01, and the Pricing API to $0.
- **H6. If Bedrock in eu-west-1 asks for model access or terms for the test models, will you accept them?** Proposed: yes, for gpt-oss-20b and one `eu.` Llama 3.2 model only.

**The worker's** (built as the default, and the human can override any of them):
- W1. A1, not A2 (section 5).
- W2. `RoleSuffix` defaults to empty, and the code reads role ARNs from the stack outputs.
- W3. TEI registries per region in a template `Mappings`, the registry map in the lock, and a digest check in the new region before relying on it.
- W4. A type the region doesn't offer is refused, with that region's other types listed.
- W5. Bedrock accepts the region's geographic prefix, refuses `global.`, and keeps the cross-region warning.
- W6. The reaper and the harness sweep and pin every listed region.

## Sources
- [dlc-regions] https://aws.github.io/deep-learning-containers/reference/region_availability/ (DLC and SageMaker algorithm registry accounts by region)
- [profiles] https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html (source and destination regions, "Don't rely on the geographic prefix … alone", and regions with application profiles)
- [llama32] https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-meta-llama-3-2-3b-instruct.html; [gpt-oss] …/model-card-openai-gpt-oss-20b.html
- [503] https://repost.aws/knowledge-center/bedrock-service-unavailable-error (US, EU, Australia and Japan geographies). [nz] https://aws.amazon.com/blogs/machine-learning/run-generative-ai-inference-with-amazon-bedrock-in-asia-pacific-new-zealand/
- [hf-faq] https://huggingface.co/docs/inference-endpoints/support/faq ("available on AWS in us-east-1 (N. Virginia) & eu-west-1 (Ireland)")
- Mirror: https://cloudprice.net/aws/sagemaker?region=us-east-1 (also `eu-west-1` and `eu-central-1`), updated 2026-10-19. It's third-party and "may not be accurate", so A1's script checks every number above.
- Price List API endpoints: https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/using-price-list-query-api.html; `research/2026-10-12-aws-ai-ml-lessons.md:372` (the API lives in us-east-1, eu-central-1 and ap-south-1).
- Repo: the files cited inline. Also `research/2026-10-12-gpubox-market-fit.md` (F21, F23, :255, :332), `product-decisions.md` (:244, :265, :286, B6, B8), `working-rules.md` (test account) and `verification.md` (:115, :245).

## Update: the human picked us-west-2 (2026-10-20)

The human answered "try us-west-2", not eu-west-1 (`docs/product-decisions.md`, "The skill's precedence, and the second region"). Read-only checks in the test account's us-west-2, the same day:
- **SageMaker endpoint quotas:** ml.c6i.xlarge 8, ml.c7i.xlarge 0, ml.g6.xlarge 1, ml.g6e.xlarge 1, ml.g5.xlarge 4, ml.p4d.24xlarge 0. Training: ml.c6i.xlarge 30, ml.g6.xlarge 1. The proposed cap (2 CPU, at most 1 GPU) needs no quota request. c7i would need one.
- **Bedrock:** `openai.gpt-oss-20b-1:0` is AUTHORIZED and AVAILABLE. `us.` cross-region profiles cover us-west-2, so no `eu.` prefix work is needed for this region.
- **TEI images:** us-west-2's registry is 246618743249 (sagemaker-python-sdk image_uri_config/huggingface-tei.json). The DLC registry is 763104351884, as in us-east-1.
- **No gpubox stack** exists there yet. The role-name fix (H2's `RoleSuffix`) is still needed before one can be created in the same account.

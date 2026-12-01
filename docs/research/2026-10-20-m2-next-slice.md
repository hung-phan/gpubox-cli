# M2's next slice after Bedrock (M2a): scoping (2026-10-20)

This is read-only research. It made no AWS calls. It read the repo, the public Hugging Face Hub API (anonymous, 30-day download counts, read today), the HF docs and the ml-review wiki. It answers one question: what M2b should be.

## 1. What is left in M2

Three M2 items from design.md:475 are already done:
- **The KV-cache sizer** is built (`contracts/sizing.py`). It uses the standard formula (wiki: ml-architectures/attention §"KV-Cache Memory Formula"), and it sets `max_model_len` explicitly, which avoids vLLM's long-context OOM (wiki: ml-libraries/vllm, gotcha 2). Two things are left: calibrating the overhead heuristic (PS5), and counting MLA caches. Neither blocks a user, because an uncounted model gets the default cap. The GPU time to calibrate costs more than it buys until a user hits a wrong refusal (opinion).
- **The TEI branch for classifiers** is built. `catalog.json:39-41` lists TEI before Ray for text-classification, behind the TEI guard. Multi-label models stay on Ray, as designed (design.md:225).
- **Drain-then-swap** (design.md:161-169) is superseded. M1b updates a serving component in place through one more instance, and recreates at zero copies (D3, product-decisions).

The pieces still left, one line each:
1. **Gated and private Hub repos, from the person's own HF login.** Today `init` warns `gated-repo` and `plan` refuses it (`targets/__init__.py:133`). A private repo reads as `model-not-found` (`detect/hub.py:103`). This also blocks `gpubox train` on a gated base.
2. **The Processing-job stager with Secrets Manager.** It stages weights inside the account from a stored HF token. Today every repo is staged from the person's machine, so a 140 GB model rides their uplink.
3. **Pricing API rates, and with them other regions.** Today plan refuses `region-unsupported` outside us-east-1 ("other regions come with Pricing API rates in M2", `aws.py:153`). The receipt is an upper bound at a static, dated rate.
4. **The dashboard:** deployment list, phase timeline, logs, cost so far and the receipt. Today `gpubox ui` has the consent page and one page per deployment. The rest is CLI only (`ls`, `status`, `logs`, `events`).
5. **In-place endpoint changes**, such as a new instance type. Today plan refuses `endpoint-change`, so the fix is `down`, then `deploy` (`render.py:1094`).
6. **More providers:** Together, Fireworks and Groq, plus Bedrock embeddings and rerank (M2a's B7). Today Bedrock serves chat only.
7. **The DLC bump script.** Today the maintainer pins new image digests by hand, with help from `scripts/probe_engines.py`. No user hits this.

## 2. Evidence and comparison

**Demand for gated models** (Hub API, 30-day downloads, 2026-10-20):
- Of the 50 most-downloaded text-generation models, 3 are gated, with 5.4% of the downloads: Llama-3.1-8B-Instruct (#11), Llama-3.2-1B-Instruct (#14) and gemma-3-1b-it (#45). In the top 100, 4 are gated, with 4.8%.
- Of the 50 most-liked text-generation models, 14 are gated: 12 Llama, 1 Gemma and 1 StarCoder. So Llama has mindshare beyond its downloads.
- By family: all 15 of meta-llama's most-downloaded repos are gated (manual approval). Mistral has 0 of 15. For Google, Gemma 3 and embeddinggemma are gated, but Gemma 4 is not.
- Across all tasks, 9 of the top 200 are gated, with 2.5% of the downloads. **5 of those 9 are not LLMs**: pyannote speaker-diarization-3.1 (the most-downloaded gated model), segmentation-3.0, speaker-diarization-community-1, facebook/sam3 and embeddinggemma-300m. pyannote gates 11 of its 15 top repos (77% of the family's downloads). Speaker diarization was a candidate for interviews (market-fit P3).
- Ungated mirrors exist for LLMs (unsloth/Llama-3.2-1B-Instruct has 819k downloads, ungated). A regulated buyer may refuse a third-party copy (opinion).
- Bedrock (M2a) already serves Llama 3.x and Gemma 3 with no weights to stage (bedrock-provider research). So gated support matters most for non-LLM models, for fine-tuning a gated base, and for private repos.
- There is no public count of private repos. They hold a team's own fine-tunes, which is the "own model" in ICP A (market-fit §4) (opinion).
- Download counts include CI traffic (gpt2 and tiny test models), so they over-count small models (opinion).
- Market fit: no first-hand demand was found for any piece (market-fit F21). For the extra providers, P8 says "defer until someone asks".

**How HF gating works** ([gated models](https://huggingface.co/docs/hub/models-gated), [tokens](https://huggingface.co/docs/hub/security-tokens)):
- Access is granted to individual users, never to organizations.
- Access can be requested only in a browser.
- A script needs a user token, from `hf auth login` or `HF_TOKEN`. HF recommends fine-grained tokens for production.
- `HfApi.auth_check` uses "the locally saved token" when none is passed (huggingface_hub 2.2). gpubox passes no token today (`detect/hub.py:88`, `ship/weights.py:603`), so the library already sends the person's login on every Hub call.

| # | User value (who, how often, evidence) | Size (files, layers) | Risk | Depends on | The human's call |
|---|---|---|---|---|---|
| 1 Gated and private repos, local login | Anyone naming Llama, Gemma 3, pyannote, SAM 3, embeddinggemma, FLUX or their own private repo. They hit it at `init`, every time. About 5% of LLM downloads, but the top gated models overall are non-LLM wedge models. | **S.** `detect/hub.py`, `detect/__init__.py`, `detect/configs.py`, `targets/__init__.py`, `cli.py` (the init warning), one licence line on the plan and consent card, `SKILL.md`. Unit tests and T1 (real Hub). No AWS layer. | Security: the token stays on the host, as today. Licence: gated weights land in the account's shared bucket. No new AWS resource or IAM change. | None. It needs a test HF identity with access. | **Yes:** who stages, the licence stance and the test identity (Q1, Q3, Q6). |
| 2 Processing-job stager with Secrets Manager | Only people whose machine or link can't move the weights (70B and up, about 140 GB). No evidence yet. | **L.** Bootstrap (a role, secret read, processing rights), a stager image, an apply phase, teardown, the reaper, T2s. | Security: the HF token is stored in the account, and a role can read it. Cost: processing jobs. AWS: every account's processing quota defaults to 0 (design.md:99). | Row 1, plus a quota increase in every user's account. | **Yes:** whether to store the token at all, and who creates the secret (design.md:338). |
| 3 Pricing API and other regions | Every team outside us-east-1, on every deploy. Data residency is ICP A's strongest reason (market-fit, line 255). Receipts are upper bounds today. | **M.** `aws.py` REGIONS, `instances.json`, `receipt.py`, a per-region image map (`engines.lock.json`, `images.py`), bootstrap (`pricing:GetProducts`), preflight quotas. T1 for prices, and a real deploy in a second region. | Cost: a wrong rate shown at consent (falls back to "unknown", as B6 does). AWS: stacks in more regions, which the reaper must sweep. | Quota in a second region of the test account (defaults to 0). | **Yes:** which regions come first, and filing the test quota (an account change). |
| 4 Dashboard | The human approver, not the agent. A convenience, since the CLI covers it. Evidence is opinion. HF Endpoints has one (parity). | **L.** A new `frontend/` (React 19, Vite, TS), the wheel build, node in CI, new read routes in `ui/server.py`, Playwright against real deployments. | Security: more loopback routes, and logs need redaction. No AWS writes. | None. | Only the licences of the bundled JS dependencies, at publish. |
| 5 In-place endpoint change | Someone who changes the instance type, for example after `recommend --benchmark`. Today it takes two commands, with the same outage. | **M.** `render.py`, `apply.py`, the teardown order, the outage line in plan. A CPU T2. | AWS: one consent deletes and recreates a live endpoint. | None. | No. Plan shows the outage, as D3 does. |
| 6 More providers | LLM users who have Together, Fireworks or Groq accounts. Not the wedge (P8). Bedrock embeddings and rerank would serve RAG users, but TEI on CPU already serves them at $0.204/h. | **M** for each new provider (plus key handling in the keychain). Bedrock embeddings are S to M on top of M2a. | Security: provider keys (keychain only, design §7). Cost: per-token spend with no cap. | M2a merged, and provider accounts. | **Yes:** creating the accounts and keys (human, 2026-10-18). |
| 7 DLC bump script | The maintainer only. Image patches would land faster. | **M.** `scripts/`, `engines.lock.json`. Each bump runs that image's T2s. | A bad digest breaks deploys, but the T2s gate it. A vLLM bump reruns the p4d T2s ($44.53 for four endpoints on 2026-10-16). | None. | Only the T2 spend per bump. |

## 3. Recommendation

**M2b: row 1, gated and private Hub repos, staged from the person's machine with their own Hugging Face login.** There is no stored token, no Processing job and no AWS change.

Why:
- It turns a hard refusal into a deploy for well-known models, on both `deploy` and `train`. It reaches non-LLM wedge models (pyannote, SAM 3, embeddinggemma) that Bedrock doesn't serve.
- It is the smallest user-facing row. Staging already downloads with huggingface_hub on the host, and huggingface_hub already uses the person's login. gpubox refuses by its own rule, not because it lacks a way to read the files (`detect/__init__.py:36`).
- It adds no cloud risk: no new resource, role or quota. The token never leaves the host.
- It keeps row 2 open. A stager can come later, for repos too big for a laptop.
- Private repos may already work when the person is logged in, because detect never checks `private`. No test covers this. This slice makes it explicit and tested.

**Cost if wrong:** a few days (an S slice) spent on a feature for about 5% of LLM downloads. That is the cost if interviews show nobody needs gated models. The licence risk is real but small: the person already accepted the terms, and plan would show the licence.

**Second choice: row 3, Pricing API rates and one more region.** Data residency is ICP A's stronger reason, and a team outside us-east-1 can't use gpubox at all today. It isn't first for three reasons. It is M-size. It needs a test quota in a second region, and the human files it. Region demand is only opinion until interviews.

**Not now:** the dashboard, because it is L and the evidence is only opinion. Also more providers, because of P8 and because they need accounts. Also the Processing-job stager, because there is no evidence and every account's quota is 0.

## 4. Open design questions for M2b

- **Q1. Who stages gated weights? (the human's)** Proposed: the CLI host, with huggingface_hub's own login (`HF_TOKEN`, then the `hf auth login` file), exactly as for ungated repos. No Secrets Manager. Why it's the human's: the design leaves "who stages gated weights" to M2 (design.md:107, :338). This answer replaces a planned secret, stored once by the human, with the person's laptop login, so it decides where a credential lives.
- **Q2. Does gpubox ever hold the token?** Proposed: never. There is no flag, config key or env pass-through. The token never goes into the ledger, events, plan, bundle or endpoints. gpubox calls `HfApi.auth_check(repo)` and `hf_hub_download` with no token argument, and the library reads the login. The existing `hf_` redaction stays. (Worker's: it follows from Q1.)
- **Q3. Licences. (the human's)** Proposed: gpubox never accepts terms, which is only possible in a browser anyway. Plan and the consent card show "gated (auto or manual), licence <name>" from the model card, for example FLUX.1-dev's `flux-1-dev-non-commercial-license`. Nothing is refused by licence. Why it's the human's: HF grants access to one person, not an organization. The weights land in the account's shared bucket, where a teammate's deployment can reuse them. Whether that is acceptable, and whether to refuse non-commercial licences, is a licence stance.
- **Q4. Reusing staged gated weights.** Proposed: every plan runs `auth_check` again as the planner, even when the prefix is already staged. Then a person without access can't deploy from the cache. (This is the worker's default, but it carries out Q3, so the human may loosen or tighten it.)
- **Q5. When access is missing.** Proposed: plan refuses `gated-repo` with this fix: "request access on the model's Hub page in your browser (manual approval can take days), then run `hf auth login` yourself; a fine-grained read token for this repo is enough." The skill relays it and never asks for a token (SKILL.md:575). (Worker's.)
- **Q6. The test identity. (the human's)** Real T1 tests need an HF login, in the git-ignored `.env`, with access to one small gated repo and to one private repo. Proposed: accept the terms of a small repo with automatic approval, such as pyannote/segmentation-3.0 (MIT), and have the human create one tiny private repo. Why it's the human's: accepting shares their HF username and email with a third party. A gated repo of our own would be public under their name. It also puts a token in `.env`.
- **Q7. Private repos.** Proposed: the same path, made explicit. Detect reads `private`, and without access the message says "private or not found: run `hf auth login`". (Worker's.)
- **Q8. `gpubox train` on a gated base.** Proposed: included. `make_plan` is shared (`train.py:228`), so it needs no extra code. (Worker's.)
- **Q9. Pipelines that span several repos.** pyannote's diarization pipeline loads other gated repos (segmentation and a speaker-embedding model). This is working knowledge: its config is gated, so this doc didn't read it. A deployment stages one repo, and endpoints have no egress. Proposed: out of M2b, recorded as a known limit, and revisited if an interview names diarization. (Worker's.)
- **Q10. Large repos.** Proposed: no change. They are staged from the host, as ungated repos are, and plan already prints the size. Row 2 waits for a user who can't stage that way. (Part of Q1.)

The human's questions are Q1, Q3 (with Q4 as its default) and Q6.

## Sources
- Hub API, read 2026-10-20: `https://huggingface.co/api/models?pipeline_tag=text-generation&sort=downloads&limit=100&expand[]=gated`, the same sorted by likes, all tasks (limit 200), and `?author=` for meta-llama, google, mistralai, pyannote, black-forest-labs and stabilityai.
- HF docs: [gated models](https://huggingface.co/docs/hub/models-gated), [user access tokens](https://huggingface.co/docs/hub/security-tokens). Also the huggingface_hub 2.2 `HfApi.auth_check` docstring.
- Repo: design.md:97-107, :161-169, :225, :261-267, :338, :475. Also product-decisions D3 and the 2026-10-18 order. Also research/2026-10-12-gpubox-market-fit.md (F21, P3, P8, §4, line 255) and research/2026-10-20-bedrock-provider.md.
- ml-review wiki: ml-architectures/attention, ml-libraries/vllm.

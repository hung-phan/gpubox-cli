# Bedrock as M2's first provider target: facts and rulings (2026-10-20)

This was read-only research: ListFoundationModels, GetFoundationModelAvailability, the Pricing API and Service Quotas, run with the test account's read-only profile, plus AWS docs. No model was invoked and nothing was created. It plans M2's first slice. That follows the human's order of 2026-10-18: "for 4 M2, we can target bedrock or sagemaker first since other platform will require account".

## What the repo already has

- **Design** (design.md:36, :47, :60, :157, :265, :289, and interfaces.md:212, :511-517):
  - `--on bedrock` creates a provider deployment with no infrastructure.
  - The phases are `validate-access`, `smoke` and `ready`.
  - Calls run as the gpubox role.
  - `down` deletes the local record.
  - An HF-to-provider name map is planned in `targets/provider/models.json`.
  - "Do provider deploys need consent?" is an open question for M2 (design.md:548).
  - Custom Model Import is v1.1.
- **Code:**
  - The stack has a `BedrockModelArns` parameter and the `HasBedrock` condition, which together allow `bedrock:InvokeModel` and `InvokeModelWithResponseStream` on exactly those ARNs (`gpubox.yaml:10,15,406-409`, pinned in `test_template.py`). The operator has no Bedrock read action.
  - `config.py:39` and `cli.py:102` accept `bedrock`, but `targets/__init__.py` has no `BUILTIN` entry, so it fails with `target-unavailable`.
  - The consent card already has a `bedrock-route` kind (`plan.py:392,668,739`).
  - `snippets.py:14-16,100` is the snippet extension point.
  - Invoke, the ui proxy and the ui server call only SageMaker.

## Bedrock facts (us-east-1)

- **Models:** on-demand open-weight models include:
  - `openai.gpt-oss-20b-1:0` and `-120b-1:0`.
  - `qwen.qwen3-32b-v1:0`, `qwen3-coder-30b-a3b`, `qwen3-next-80b-a3b` and `qwen3-vl-235b-a22b`.
  - `deepseek.v3.2`.
  - Mistral Large 3, Devstral 2 and Ministral 3.
  - Gemma 3.
  - Nemotron.
  - GLM.
  - Kimi.

  Llama 3.1 to 4, DeepSeek R1 and Pixtral are called only through `us.` cross-region inference profiles.
- **Access:** serverless models are enabled automatically, and IAM or SCPs restrict them (AWS blog "Simplified Amazon Bedrock model access", 2025-10). `GetFoundationModelAvailability` reports `authorizationStatus` and the other availabilities, read-only. The IAM action it needs is still to be verified.
- **APIs:**
  - Converse and ConverseStream work for every text model and return `usage` token counts.
  - The OpenAI-compatible `/openai/v1/chat/completions` endpoint is supported per model only (gpt-oss and Qwen3, for example), and some names differ by API.
  - Embeddings use InvokeModel (Titan v2, Cohere v3 and v4).
  - Rerank in us-east-1 is only `cohere.rerank-v3-5:0`, and it needs `bedrock:Rerank` as well as InvokeModel.
- **Pricing:** service code `AmazonBedrock`, usage types `USE1-<name>-input-tokens` and `-output-tokens`, priced per 1K tokens. Example rates (input, then output):
  - gpt-oss-120b: $0.00015 and $0.0006.
  - Qwen3 32B: $0.00015 and $0.0006.
  - Llama 3.3 70B: $0.00072 and $0.00072.

  No attribute joins a price to a model ID. The price's `model` is a display name that doesn't always equal ListFoundationModels' `modelName`.
- **IAM:**
  - Converse needs `bedrock:InvokeModel`, and ConverseStream needs `InvokeModelWithResponseStream`.
  - A foundation-model ARN has no account (`arn:aws:bedrock:<region>::foundation-model/<id>`).
  - A `us.` profile needs its own ARN, which has the account, plus the foundation model in every destination Region (us-east-1, us-east-2, us-west-2), under `bedrock:InferenceProfileArn`.
- **Quotas:** a per-model on-demand TPM (input plus output) and RPM, and an account-wide tokens-per-day quota. For example, gpt-oss-120b has 100M TPM and 10k RPM, and Llama 3.3 70B cross-region has 600k TPM and 800 RPM.
- **What a deploy could create:**
  - Nothing, for on demand.
  - An **application inference profile** (CreateInferenceProfile copying a model or a `us.` profile, with tags), which costs nothing by itself.
  - Provisioned Throughput, which is a paid commitment and out of scope.

## Rulings for M2a (main session, 2026-10-20)

- **B1 Consent** (human, 2026-10-20: "Keep approval required for Bedrock deploys", and design.md:548's M2 question). A Bedrock deploy files a plan and exits 3, as every spending command does (P6). After approval, invoke needs no consent, as on SageMaker. Why: every call spends tokens with no cap. Cost if wrong: one approval per Bedrock deployment.
- **B2 The admin's allowlist stays:**
  - The operator can invoke only models in `BedrockModelArns`, a stack parameter the admin sets, as `AllowedInstanceTypes` is.
  - It is extended so that a `us.` profile's ARN and its destination models can be listed.
  - `gpubox bootstrap print` prints the parameter for a model.
- **B3 No curated model map:** the deployment names the Bedrock model ID itself (`model = "openai.gpt-oss-20b-1:0"` or a `us.` profile). The plan then checks it live (GetFoundationModel or GetInferenceProfile, plus GetFoundationModelAvailability, plus the allowlist). Why: the no-model-specific-code rule (human, 2026-10-13).
- **B4 One application inference profile per deployment**, tagged like every gpubox resource:
  - The operator invokes only gpubox-tagged application profiles of allowlisted models.
  - Its CloudWatch token counts give the receipt per deployment.
  - `down` deletes it.
  - Why: per-deployment cost, an IAM scope, and a verifiable teardown, for a resource that costs nothing by itself.
  - To verify in the spike: the IAM shape, and that the token metrics carry the profile.
- **B5 Converse everywhere:** `gpubox invoke`, the ui proxy's OpenAI chat route (translated to Converse) and the snippets. No dependency on the per-model Chat Completions endpoint.
- **B6 Prices:**
  - The Pricing API's per-1K-token rates are used only on an exact match of the normalized model name, with their source and date. Otherwise the price is "unknown", and the card keeps "per-token spend, no cap".
  - The receipt is tokens times the rates. When the rate is unknown, it gives the tokens alone and no dollar bound.
- **B7 Scope:** text generation (chat) only. Embeddings and rerank come in a later slice.
- **B8 Test model:** `openai.gpt-oss-20b-1:0`, the cheapest checked. Every T2 call is capped at a few hundred tokens, so a run costs well under $0.01.

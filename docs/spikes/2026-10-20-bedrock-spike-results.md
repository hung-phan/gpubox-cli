# M2a Task 1: the Bedrock spike, results (2026-10-20)

`tests/spike/test_m_bedrock_profiles.py` ran in the test account (us-east-1) and passed in 75 s, with 2 tests passed. Its record is `docs/spikes/bedrock/m.json` (redacted).
- **What it used:** the B8 model `openai.gpt-oss-20b-1:0`, copied as a foundation model, and `us.meta.llama3-1-8b-instruct-v1:0` as the `us.` source.
- **Cost:** about 30 Converse or ConverseStream calls of at most 16 output tokens, well under $0.001.
- **Cleanup:**
  - every profile was deleted and read back ResourceNotFound, and the role read back NoSuchEntity;
  - the reaper's verify left nothing;
  - a read-only listing found 0 `gpubox-*` application profiles and 0 `gpubox-test*` roles.

Run 1 (05:20Z) stopped at its `us.` copy. `us.meta.llama3-2-1b-instruct-v1:0` is still listed as a system profile, but CreateInferenceProfile answered AccessDeniedException "The provided model identifier is invalid", and its foundation model no longer resolves through GetFoundationModel. The spike now records a refused copy and goes on. The fix is in d1fac2a.

## Answers, against the plan's spike table

| Q | Answer (record field) | Plan |
|---|---|---|
| a1 | Converse through a foundation-model copy needs InvokeModel on **both** the profile and the model (`a["fm:profile-and-models"]` ok; `profile-only` and `models-only` AccessDenied). ConverseStream is the same with InvokeModelWithResponseStream. | As assumed. |
| a2 | A `us.` copy needs the profile plus the model in **every** destination Region (`one-region` denied), but **not** the system profile's ARN (`no-system-profile` allowed). | Fallback: `needed_arns` drops the system profile's ARN. |
| a3 | CreateInferenceProfile needs both the application profile and the copied source (`app-only` denied), and creating with tags needs `bedrock:TagResource` (`no-tag-resource` denied, on TagResource). Under the `tag-keys` shape (C2/P5: `aws:RequestTag/gpubox:app` present, `ForAllValues:StringLike aws:TagKeys gpubox:*`), `tagged` is allowed, while `untagged` and `foreign-key` are denied. | As assumed. C2's condition set holds. Its residual (TagResource of an untagged foreign application profile) goes to M2a's known limits. |
| a4 | `aws:ResourceTag/gpubox:app` is evaluated for Invoke and Delete on an application profile (`profile-wrong-tag` denied for both copies). | As assumed. |
| b1 | Both copies are `ACTIVE` at create (`status_at_create`), keep their tags, and list their routing in `models` (the `us.` copy lists us-east-1, us-east-2 and us-west-2). | As assumed. |
| b2 | GetInferenceProfile and DeleteInferenceProfile **don't** take the profile's name: ResourceNotFound even as admin (`b_fm.get_by_name`, `b_us.delete_by_name`). They take the ARN or the ID. | Fallback: `describe("inference-profile", name)` lists APPLICATION profiles (`bedrock:ListInferenceProfiles` on `*`) and matches the name. Ops use the ARN. |
| b3 | A second Create with the **same name succeeds** (`again.ok`), so Bedrock doesn't enforce unique names. | P12: the intent path looks the name up (the listing in b2) before any Create. An adopted profile takes its ARN from that lookup. |
| P13 | As the operator under the `deleting` policy, Get by ARN works before the delete and answers ResourceNotFound after it. Get by name answers **AccessDenied** both before and after (`a_delete_tagged`). | Reads after an intent use the ARN, or the listing in b2. Never a by-name Get. |
| c | `AWS/Bedrock` InputTokenCount and OutputTokenCount carry dimension `ModelId` = **the application profile's ID** (for example `3xajxx9vul46`, not the ARN). They were there on the first poll (`lag_s` 0). | As assumed. `DIMENSION = "ModelId"`, valued with the profile ID (the ARN's last segment). |
| d | GetFoundationModelAvailability needs `bedrock:GetFoundationModelAvailability`, on the model's ARN or on `*` (`get-model-only` denied). | As assumed (the model's ARN suffices). |
| e | Converse returns `usage.inputTokens/outputTokens/totalTokens`. ConverseStream's events are `messageStart`, `contentBlockDelta`, `contentBlockStop`, `messageStop` and `metadata`, and `metadata` carries `usage`. | As assumed. |
| f | The tagging API (`GetResources`) lists both application profiles with their tags at once (`after_s` 0). | As assumed. |
| g | The `AmazonBedrock` price rows for normalized name `gpt-oss-20b` (= `modelName`), unit `1K tokens`: `USE1-gpt-oss-20b-input-tokens` $0.00007 and `USE1-gpt-oss-20b-output-tokens` $0.0003 (on demand). The same name also has `-flex`, `-priority`, `-batch` and `openai.…-mantle-` rows. | As assumed. `rates` takes the bare `-input-tokens` and `-output-tokens` rows and skips the tier and mantle variants. `UNITS = "1K tokens"`. |

**For the later tasks:**
- **The profile ID's form:** a 12-character lowercase alphanumeric, the ARN's last segment (`application-inference-profile/<id>`). This feeds Task 7's `PROFILE_ARN`.
- **The metric dimension:** `ModelId` = that ID (Task 7's `DIMENSION`).
- **The metric lag:** none was seen. Task 12 still waits up to 5 min.

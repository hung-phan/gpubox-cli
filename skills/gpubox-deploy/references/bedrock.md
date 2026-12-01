# Bedrock (when the model is there)

**When:** the person wants a chat model that Bedrock serves on demand in the region: no instance, no cold start, no
hourly bill. Say it is "per-token spend, no cap": each call bills its tokens, and nothing stops a loop.

**When not:** a model Bedrock doesn't serve, a fine-tuned or custom model, or a task other than chat. Also not a
person who wants a hard cost ceiling. Use SageMaker for those.

**How:**
Deploy step 2 (the wake question) and the cold-start sentence in Deploy step 5 don't apply to Bedrock: skip them. A
Bedrock plan has no `time:` line either, because there is no instance to start: say the deploy takes seconds.
1. `gpubox init <bedrock-model-id> --on bedrock --json` writes `<dir>` (its `app_dir`): a `gpubox.toml` and a chat
   example, with no Hub or AWS call. The ID looks like `<provider>.<name>` or
   `us.`/`eu.`/`apac.`/`jp.`/`au.<provider>.<name>`. The person finds it in the Bedrock console. Do not look it up.
   **Ask them for the exact ID** when they name a model instead ("Nova Pro", "Claude"). Nothing in this chain
   checks it. A guess reaches their admin unchallenged and costs a round trip.
2. Relay the rate from `gpubox plan --dir <dir> --json` (read-only). Its `token_price` is `input_per_1k` and
   `output_per_1k` in USD with their `as_of` date, or "unknown" (say "rate unknown"). Relay a `bedrock-cross-region`
   warning too (a `us.` model may be served in other Regions). `price_per_hour` and `idle_tail` are `"unknown"`
   here because no instance runs: don't report them.
3. A `bedrock-model-not-allowed` refusal is the admin's step. Relay `gpubox bootstrap print --bedrock-model <id>`
   and its stack command, then stop. Never apply it yourself. Two things to get right, because each mistake costs
   another round trip to the admin:
   - gpubox cannot read the model's prices either until this is done (the same allowlist bounds both). If the
     person asked what a call costs, tell them it waits on the admin. Point them at
     aws.amazon.com/bedrock/pricing meanwhile.
   - `--bedrock-model` repeats. If the person may want the cross-region form, pass both the base ID and `us.<id>`
     in one command so the admin acts once.
   - That print also carries SageMaker quota requests and instance notes. They are for instance-backed
     deployments: tell the admin to run the command and ignore the rest.
4. `gpubox deploy --dir <dir> --json` (the same command as `gpubox request deploy`) files the plan and exits 3: ask
   for the approval as Deploy step 5 says. The deploy is consent-gated like any other.
5. Calls take an OpenAI chat body (`messages`, `max_tokens`) through `gpubox invoke`, `/r/` or the UI. Set
   `max_tokens` on every call. gpubox refuses tools and images. To stream, add `"stream": true` to the body (and
   `--stream` to `gpubox invoke`). A call's cost is its `usage` tokens times the plan's `token_price` (per 1K).
   Calculate it when asked: the reply has no cost. The text may start with blank lines.
6. `gpubox down` deletes the profile (the person approves). Then read the receipt from
   `gpubox status --dir <dir> --json`. Report its `input_tokens`, `output_tokens` and `usd` (tokens times the
   plan's rates). Null `usd` means the rate is unknown. Null tokens mean the count could not be read (see
   `warnings`). Its `usd_upper_bound` is always null. Say the count comes from CloudWatch and the last minutes
   may be missing. The count also holds the deploy's own smoke call, so never divide the receipt to get a per-call
   figure: take each call's own `usage`.

`logs`, `stop`, `start`, `idle` and `benchmark` don't apply (`not-for-bedrock`).

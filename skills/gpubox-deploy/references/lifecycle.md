# Stop, start, down

- `gpubox stop`, `gpubox start` and `gpubox down` are consent-gated like `deploy`. Run them with `--dir <dir> --json`.
  Ask for the approval as in Consent, and wait as in Deploy step 6. `stop` ends at phase `stop`, `start` at `smoke`,
  and `down` at `receipt`.
- An app that never reached the cloud (its plan declined or expired, none waiting): `gpubox down` removes it
  from `gpubox ls` at once, with nothing to approve. Its folder stays.
- On a `wake = "traffic"` deployment, a call that lands while `stop` runs is undone within the wake span, about 18 s
  (`late-wake` events, `late_wake_undone` in its result). A longer caller stall (a credential refresh, DNS) can still
  start a copy. `gpubox status` shows it, and target tracking scales it in. If calls were in flight, check
  `gpubox status --dir <dir> --json` after the stop. Tell the person what it says.
- An idle deployment scales to zero on its own, so `stop` is optional. A deploy or start that ends serving holds its
  copy until `idle_tail.to_zero_copies_s` after it finishes (14.7 min on CPU). On a multi-GPU type it holds one
  instance's copies. `gpubox status --json` shows `idle_from`, when that hold ends.
- `start` warms one instance's copies (one on most types), for example before a demo, through its smoke request
  and that idle tail. With a warm window (the default `"4h"`, under either wake) `start` sets a fresh window. Its
  end scales the copy in to 0 whatever the traffic. With `warm_window = "none"`, scale to zero releases it
  once idle. If its error says the hold can still be in place, the copy bills around the clock, or until about the
  time it names. Relay the fix as written. A result `warning idle-tail-not-held` means the copy can go sooner than
  the card said.
- A status `warnings` entry `past-idle-tail` means a copy is still up well after its idle tail ended. Maybe it
  serves calls. If the person made none, `gpubox stop` releases it (ask first).
- `gpubox idle off` keeps one copy warm around the clock (ask first). Its bill: [Keep warm](keep-warm.md). It is
  consent-gated like `start` and ends at phase `idle`. `gpubox idle on` scales to zero again, with a fresh warm
  window. Neither lifts a stop: a stopped deployment needs `gpubox start` first.
- `gpubox start --hold <time>`, `ends-hold`, and each keep-warm option and its bill: [Keep warm](keep-warm.md).
- `gpubox down --dir <dir> --plan --json` is read-only: show it before you ask for a teardown. It lists what can
  exist, so `deleted` can be shorter (a log group SageMaker never made).
- Down keeps the staged weights only while another deployment uses them (`kept`). The next deploy's plan `time` line
  says how long staging them again takes (the weights' size and the minutes).
- After `down`, read the receipt from `gpubox status --dir <dir> --json` (state `deleted`, field `receipt`). Report
  `deleted` (what gpubox removed), `kept` (what something else still uses, each with its `reason`), any `leftovers`
  and `warnings`, and `usd_upper_bound`. `usd_upper_bound` is a ceiling, not the bill: the max instances for the
  whole time, plus one more only while an update in place could run (`update_instances`, `update_hours`). A Bedrock
  receipt has `usd` instead: see [Bedrock](bedrock.md).
- State `deleted` means gone: nothing of it is left to bill. `gpubox ls` keeps a deleted deployment for its receipt,
  but does not list it: it counts them in `deleted_hidden`, and `gpubox ls --all --json` lists them. One still waiting
  for an approval is always listed. A down's
  `receipt` event counts `deleted`, `leftovers` and `billable`. A cluster delete's event counts those and `kept`:
  what gpubox did not make. `leftovers` 0 and `billable` 0 is "nothing left". A cluster's receipt (`-d <id>`) names
  them: `<kind> <name>`.
- A training run's receipt lists its `training_jobs`. Its `usd_upper_bound` is null when down could not price a job
  (`jobs_not_priced`), and `usd_priced` is then the at-least figure. A `sagemaker-lineage` warning is free AWS metadata.

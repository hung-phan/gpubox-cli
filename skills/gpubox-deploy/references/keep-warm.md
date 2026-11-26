# Keep warm

A cold start is a call that comes when nothing runs (the plan's `scale` line gives its length). These options trade
money for fewer cold starts. Each one goes in `<dir>/gpubox.toml` or is a command. It shows its price on the card
and needs approval like any deploy. Set one only after the person chooses it. On a live deployment, a change to
`gpubox.toml` takes effect only with `gpubox deploy` again (approval needed).

`init` writes no `wake` line, so an absent key is not a missing setting. No line means `wake = "start"`. A live
deployment keeps the last approved choice. `gpubox plan` always prints the wake in use. Read it there rather than in
the file (trial 24).

## Scale to zero (the default)
- Does: the copy goes after about 15 min without a call, and the instance a few minutes behind it. The next call
  waits for a cold start.
- Bills: nothing while at zero. Each burst of calls bills until the instance goes, not the copy (the default idle
  tail). Measured, it is about 25 min after the last call on a GPU type and about 27 min on a CPU one, at the
  hourly rate, plus the release. Never quote a remembered number. The plan's `idle tail` and `scale` lines, and
  `idle_basis` from `gpubox recommend --json`, give this deployment's own. They say "estimate, carried over from" a
  type when it is not measured on its type.
- Line: none, the default.

## Stay up between calls
- Does: stays up until no call comes for this long, then goes to zero. 15m to 24h. Suggest it when calls come
  now and then. A video every 20 to 30 minutes fits `idle_after = "45m"`.
- Bills: the card says "each burst of calls bills about $Z ($R/h for the 45m after the last call, then the instance
  release)".
- Line: `[scale]` then `idle_after = "45m"`.
- With the default wake (`wake = "start"`), the warm window still ends it. The card says "the warm window (4h) still
  ends it: then only gpubox start brings it back". Raise `warm_window` to the person's usual working session
  (`"8h"` for a workday). With `wake = "traffic"` and `warm_window = "none"`, a call wakes it.

## Wake on the first call
- Does: `wake = "traffic"`: a call at zero brings a copy back, with no `gpubox start`. Choose it when others call
  it, or for a person who calls it alone and does not want to run `gpubox start` first. Anyone who can
  invoke it can wake it.
- Bills: each wake bills. The card says "about $X a wake, $Y/month if it's called all the time".
- Line: `wake = "traffic"` at the top of `gpubox.toml`, with `warm_window = "none"` so no window ends it.

## Hold it warm for a while
- Does: stays up for this long after the deploy or the start ends (or the idle tail, if longer), whatever the calls.
  Then it goes back to scale to zero. 15m to 24h, never longer than the warm window (default 4h): for a longer hold,
  raise `warm_window` too (see Warm window).
- Bills: the card says "until 3h after the deploy is done (your hold), about $X" ("the start" for a start), the
  instance release included. With a warm window the approve line says "about $Y (the 3h hold included)".
- Line: `[scale]` then `hold = "3h"`. Or, for a deployment at zero or stopped: `gpubox start --hold 3h` (needs
  approval, like `start`). A plain `gpubox start` does not hold. A `--hold` outside 15m to 24h is a usage error
  (exit 2). gpubox plans nothing.
- `start --hold` refuses with `hold-on-warm` (it keeps a minimum already) or `hold-over-window` (the hold is longer
  than the warm window). Relay the fix.
- `gpubox idle on` during a hold ends it (the plan warns `ends-hold`).
- `[scale] hold` holds again on every later deploy until you remove it. Each card prices it.
- If a start fails with `copies-taken`, something scaled the copy back to 0 while it loaded. Run `gpubox start`
  again. Relay the fix.

## Keep a minimum
- Does: never goes below N instances, so calls to those have no cold start. Each instance runs as many copies as its
  GPUs hold, and bills whole.
- Bills: N instances at the hourly rate, around the clock. The card says "$X/month while deployed (1 always on; up
  to $Y/month at 3, as calls add copies)" ("instances" on a multi-GPU type). It bills until `gpubox idle on`,
  `gpubox stop` or `gpubox down`.
- Line: `[scale]` then `min = 1` (add `max = 3` to let calls add up to 3 instances). For one now, without a deploy:
  `gpubox idle off` (the card says "/month while deployed (idle = off: no window; calls add no copy)").
- Not with `hold` or `idle_after`: a minimum is warm already.

## Warm window
- Does: with the default wake (`wake = "start"`), the longest a deploy or a start stays up, whatever the calls.
  Then only `gpubox start` brings it back.
- Bills: it caps the others, because nothing runs past it. The card says "this approval costs about $X (... then
  the window, then the release)".
- Length: the person's usual working session, for example `"8h"` for a workday.
- Line: `warm_window = "8h"` at the top of `gpubox.toml`, above any `[scale]` table, never under it (15m to 24h,
  default 4h).

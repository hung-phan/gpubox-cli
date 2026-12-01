# SGLang speed options

Human, 2026-11-09: "Build the SGLang speed options in [engine_args] (enable_torch_compile, cache_dit_config,
attention_backend)". The gap: progress.md 2026-11-06 (montage's video jobs).

## What the pinned SGLang does (0.5.22, commit baa9befa, multimodal_gen/runtime/server_args/server_args.py)

- `--enable-torch-compile` (bool, default false): "Use torch.compile to speed up diffusion hot paths ... will likely
  cause precision drifts". With no warmup mode set, the flag turns server warmup on. The first request then pays no
  compile.
- `--attention-backend` (str, default none: SGLang picks per model). The native components treat the value as
  strict. `fa3`/`fa4` become `fa`. Ring parallel needs a ring-capable backend.
- `--cache-dit-config` takes a YAML/JSON path. Only the diffusers backend reads it (`diffusers_pipeline.py`). gpubox
  pins `--backend sglang` (adapter.argv). On that backend, `SGLANG_CACHE_DIT_ENABLED` (env) and a request's
  `enable_cache_dit` (`denoising.py`) switch Cache-DiT. So the flag does nothing on gpubox.

## Change

- `[engine_args] enable_torch_compile = true` (BOOL) and `attention_backend = "<name>"` (TEXT) pass to
  `sglang serve` as flags. Both change outputs. QUALITY gates them: torch.compile at any value but false, and
  attention_backend at any value. A plan then needs `--accept-quality-risk`, and the card shows the risk, as vLLM's
  `kv_cache_dtype` does.
- gpubox refuses `[engine_args] cache_dit_config` by name (`sglang-cache-dit-config`). The cause says the native
  backend ignores it. The fix names `[env] SGLANG_CACHE_DIT_ENABLED = "true"` and SGLang's `SGLANG_CACHE_DIT_*`
  tuning variables, or a job's `enable_cache_dit: true`.
- A truthy `[env] SGLANG_CACHE_DIT_ENABLED` on an SGLang deployment is a quality risk too, because Cache-DiT caches
  to skip compute. The same `--accept-quality-risk` rule applies.
- Skill (diffusion.md): the three options, what each one does, and that each one can change outputs. The person owns
  the eval, or the look at the output. Also the expected first-request compile time, and one example.

## Tests

- Unit: the keys' types, the flags in argv, the refusal, the quality gate for each (and the env one).
- Real (one p4d run, `tests/integration/aws/test_t2_sglang_speed.py`): the test uses a small diffusion model the
  SGLang T2s already use. It deploys the model twice, or updates it: first a baseline, then
  `enable_torch_compile = true` with `SGLANG_CACHE_DIT_ENABLED`. It times the same job. It records the step times
  and both outputs' sizes with harness.measured. It asserts that the second deploy starts and answers. It records a
  speed-up, and does not assert one. Then take the deployment down and reap.

# The LLM benchmark on every target, then one controlled comparison (plan, 2026-11-01)

> Implementers work in smallest-change mode (smallest complete change) and filter output.

**Goal:** answer "which target is faster for my model" with a measurement gpubox itself makes, the same way on each
target. Two parts:

1. **Product:** `gpubox recommend --benchmark` works on EKS and gpubox-made cluster deployments as well as SageMaker.
   For a generative (LLM) contract it reports output tokens/s, TTFT and inter-token latency, not only requests/s.
2. **Evidence:** one controlled run of that benchmark on the same model and the same GPU on each target.

**Why:** the human asked which target is faster and about inference time (2026-10-31, 2026-11-01). The numbers so far
come from different spikes, models and loads, so they can't be compared. `bench.py` only covers SageMaker
(InvokeEndpoint) and measures whole requests.

## Method (ml-review, 2026-11-01)

- **Load:** closed loop at 1, 4, 16 and 64 in flight. Each prompt is about 512 tokens with a random salt, so the
  prefix cache never helps. `max_tokens` is 256 with `ignore_eos`. Every reply's `usage.completion_tokens` must equal
  256. A reply below 256 counts as failed, not as fast. `ignore_eos` is vLLM's own sampling option and the
  same across 0.26, 0.27 and 0.31 (vLLM's `bench serve` docs recommend it for synthetic loads).
- **Metrics:** streamed replies give TTFT and inter-token latency per request, plus aggregate output tokens/s and
  request p50/p95. Percentiles only, never means (wiki: ml-training/inference-optimization §"metrics"). p95 needs at
  least 200 kept requests (bench's MIN_P95). At concurrency 1 the step reports p50 only (100 or more requests).
- **Engine settings (HIGH):** the first run uses each target's settings as gpubox ships them, because that is what a
  user gets. The run reads the effective `max_model_len`, `max_num_seqs`, `gpu_memory_utilization`, chunked prefill
  and prefix caching from each engine's startup log, and records them. It never assumes them. They can differ across
  0.26, 0.27 and 0.31. Only if a gap needs explaining does a second run pin them the same.
- **The client's path (HIGH):** the client reaches SageMaker through the runtime's HTTPS endpoint. It reaches EKS and
  HyperPod through the SSM forward. That path adds to TTFT, and the forward is one TCP stream that may cap tokens/s
  at 64 in flight. Each target gets a floor measurement first (max_tokens 1 at concurrency 1). Where the engine's own
  Prometheus metrics are reachable (`vllm:time_to_first_token_seconds`, `vllm:generation_tokens_total`, on EKS
  through the forward), the run reads them for the same window. A gap between client and server numbers means the
  path, not the engine.
- **Fairness:** the same model revision, BF16, and one A100 40 GB of a p4d (`gpus = 1`). The same seed and prompt set,
  and no other work on the node. The 64 step runs twice, to show run-to-run variance.
- **Readiness:** deploy-to-ready and wake-to-ready, timed from gpubox's own events.

## Targets for the evidence run

| Target | Engine |
|---|---|
| SageMaker IC | vLLM 0.31 (the HF/AWS DLC gpubox pins) |
| EKS Auto Mode, gpubox's default | Ray Serve LLM on AWS's `serve-llm` DLC (vLLM 0.26) |
| EKS Auto Mode, upstream image | `rayproject/ray-llm:2.59.1` (vLLM 0.27), through `image =` |
| HyperPod (EKS) | the same image as EKS's default |

## Tasks

- [ ] 1. `bench.py`: split the transport from the sweep. The transport is SageMaker's InvokeEndpoint today, and an
  HTTP POST through the forward for EKS. Add the streamed LLM measurements (TTFT, ITL, tokens/s, the
  `completion_tokens` check). Unit tests cover the pure parts. A local tier test runs against a real vLLM-free
  OpenAI-shaped stream server (the local tier's skeleton app).
- [ ] 2. `plan_benchmark` and `run` for the eks and cluster targets: the card names what runs, for how long, and that
  it bills only the deployment's own time. A real test in the k3d tier (CPU echo) and the EKS tier.
- [ ] 3. Skill: the option's paragraph in `skills/gpubox-deploy/` (what it does, what it bills, an example).
- [ ] 4. The evidence run (paid, cost pre-approved): the four targets above, one at a time under gpu.lock, each
  reaped and verified after. Results go to `docs/research/` with the effective engine settings.

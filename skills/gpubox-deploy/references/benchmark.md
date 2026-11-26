# Benchmark (only when the person asks)

`gpubox recommend --dir <dir> --benchmark --json` files a plan to measure the deployment as deployed (type,
engine, copies) with gpubox's own load. On SageMaker that is InvokeEndpoint. On EKS it is a short-lived pod in the
namespace (create and delete on pods), what in-cluster callers see.
Load: up to 20 warm-up calls, then a closed loop at 1, 2, 4 and 8 calls in flight. Each step: 15 s or 300
calls, at most 435 s of load. An LLM (an OpenAI chat contract) streams a chat completion of 256 output tokens
(`ignore_eos`) from a salted ~512-token prompt. Steps: 1, 4, 16 and 64 in flight, 400 s each, at most 2360 s.
On EKS the LLM steps double past 64, up to 64 per copy of `[scale] max` (40 copies: 2048). At least 16 calls per
call in flight. The pod takes 1 CPU per 256 in flight. Each step adds `ingress_replicas` of `ingress_max`.

It is consent-gated like `stop`: the person's `gpubox approve` or `gpubox ui` runs it, and a yes in chat doesn't run it.
1. File it only when the person asks for a benchmark or measured numbers. First run
   `gpubox recommend --dir <dir> --json` (free) and relay its `benchmark` block: `usd_up_to` with
   `cost_evidence` and `cost_basis`, in these words or close: "A benchmark of `<deployment>` on `<instance_type>` can
   cost up to about $`<usd_up_to>` (an estimate: `<cost_basis>`)." On EKS `usd_up_to` is null: relay `cost_basis`.
   Nothing deployed: no block.
2. `--benchmark` reads the state first and never wakes a deployment. One that is not `serving`, or whose
   warm window ends in the run, stops it with `not-serving` (exit 10), nothing filed: relay its `fix`. On
   SageMaker, deploy an LLM with `[scale] hold = "1h"` first (its run outlasts the idle tail). Else it files the
   plan and exits 3: continue from Deploy step 5, with `--command benchmark`. The card shows bound, caps and pod.
3. Approved, it runs in the person's `gpubox approve` or `gpubox ui`, about a minute (an LLM: 40 min).
   Deploy step 6's follow ends with its `benchmark` phase. `gpubox status` reads `updating`. It bills only the
   deployment's own time. Its calls keep the copy up, and `auto` can add copies under load.
4. Then run `gpubox recommend --dir <dir> --json` again: its `benchmark` block holds the run, with `at`. Relay each
   of `benchmark.steps` with its label:
   - `concurrency`, `in_flight`, `rps`, `p50_ms`, `p95_ms`, `ok` of `calls`, `failed` (code: count)
   - an LLM's `tokens_per_s`, `ttft_p50_ms`, `ttft_p95_ms` (time to first token), `itl_p50_ms` (inter-token latency),
     `itl_gap_p95_ms` (the 95th-percentile pause between two pieces of text, median over the calls). `itl_p50_ms` is
     each call's average pause. It stays the same when a server holds pieces back and sends them together, while
     `itl_gap_p95_ms` rises. A gap p95 far above the ITL p50 is text arriving in bursts, which reads as stutter even
     at the same tokens per second. A run from before gpubox measured gaps has no `itl_gap_p95_ms` at all: say so,
     rather than "n/a"
   - `evidence` (`measured`) and its `basis`: closed loop, client-side latency, and (not an LLM) the deploy's smoke
     request every call, which a cache can answer faster than real traffic.

   A null percentile: too few answered calls (100 for a p50, 200 for a p95): say "n/a", never a guess.
   `in_flight` well under `concurrency`: the client or endpoint held calls back, not the model.
   The sweep ends at its first failed call: past what the deployment serves without errors, unless the code is
   `zero-copies` or `waking` (the copy went away). `short-output`: the engine stopped before 256 tokens.
   The rows stay estimates (EKS has none).
5. To compare another type or target, deploy there (approved) and benchmark again. gpubox doesn't sweep types
   itself.
6. EKS LLM ingress: benchmark. Ingress at its max alone is normal. Only if, at the two top steps,
   `tokens_per_s` is flat or falls, `itl_p50_ms` climbs and `ingress_replicas` is at `ingress_max`: set
   `[eks] ingress_per_copy = 2`, deploy (all copies restart), benchmark again. Keep 2 if the top step's
   `tokens_per_s` is over 5% higher, else set 1.

## Video nodes
EKS, p4d.24xlarge, measured: one job of a 144 GB video model (15 s of 1344x768), the second after a deploy:

| Setup | Job | Speed | Node cost a job |
|---|---|---|---|
| 1 node, 50 steps + image condition | 903 s | 1x | 1x |
| `nodes = 2`, EFA, same job | 521 s | 1.73x | 1.15x |
| 1 node, 10 steps | 199 s | 1x | 1x |
| `nodes = 2`, EFA, 10 steps | 110 s | 1.8x | 1.1x |
| 2 nodes, TCP | 261 s | 0.8x | 2.6x |
| 4 nodes, EFA (first jobs, vs 282 s) | 570 s | 0.5x | 8x |

The same video on SageMaker `ml.p4d.24xlarge` takes 24.9 min (20 runs), so EKS over two nodes is 2.86x end to end.

1 replica: 18 jobs/h, 2: 35. A distilled 8-step model (5 s video): 16 s on 1 node or 2.

- One long job where time matters: `nodes = 2` in `[eks]`. Both nodes bill.
- Many jobs or low cost: more replicas (`[scale] max`).
- Never TCP: a type without EFA is refused. The deploy fails if NCCL does not use EFA.
- Not 4 nodes: its VAE decode takes minutes.
- Above one node gpubox sets the split itself (Ulysses in a node, ring across). Plan refuses
  `[engine_args] ulysses_degree`, `ring_degree`, `enable_cfg_parallel`, `performance_mode` and `use_fsdp_inference`
  with `nodes` set.
- A job WITH an input condition (`images`, `videos`, `audios`) over two nodes worked for the first time on
  2026-11-18. Before that the input existed on one pod only, and the job hung with every GPU idle. A conditioned
  job is refused outright (`nodes-not-ready`) if a node cannot take its input file.
- **On a gpubox cluster, `nodes = 2` makes its own node group** for that deployment: AL2023, 2 of your type in one
  Availability Zone. EFA works only inside one. It gets the EFA interfaces and a disk sized for your model. Auto Mode
  cannot: its nodes never configure that interface. EKS then calls them unhealthy and replaces them 30 min into a
  job. EKS also replaces a node whose GPU check cannot reach DCGM. Costs: ~5 min more on the first deploy, every node
  bills while deployed, `stop` scales it to 0, `down` deletes it. A cluster made before 2026-11-18 needs
  `gpubox request cluster create` on it again (it keeps the cluster).
- **On any other cluster**, its nodes must carry EFA, both device plugins and room for the weights. Node repair
  can replace a node 30 min into a job.

# LLM speed across targets: SageMaker and EKS on the same p4d (2026-11-02)

**Question (human, 2026-10-31 and 2026-11-01):** which target is faster, and what is the inference time?

**Answer:** on the same node they serve the same. An 8B dense chat model in BF16 (Qwen3-8B, a test fixture) was
deployed on one ml.p4d.24xlarge / p4d.24xlarge (8 A100 40 GB) with `gpus = 1`. gpubox filled the node with 8
one-GPU copies on both targets. Measured with `gpubox recommend --benchmark`:
- 256 streamed output tokens per call with `ignore_eos`, each reply checked to be exactly 256.
- a ~512-token salted prompt, so no prefix-cache hits.
- a continuous closed loop at each step.
- p50 from at least 100 answered calls.

| in flight | tok/s SageMaker / EKS | TTFT p50 | ITL p50 | request p50 |
|---|---|---|---|---|
| 1 | 72 / 73 | 139 / 114 ms | 13.4 / 13.2 ms | 3.55 / 3.49 s |
| 4 | 288 / 294 | 136 / 112 ms | 13.4 / 13.2 ms | 3.54 / 3.49 s |
| 16 | 1128 / 1146 | 153 / 114 ms | 13.4 / 13.3 ms | 3.57 / 3.52 s |
| 64 | 3892 / 3936 | 259 / 256 ms | 14.0 / 14.2 ms | 3.87 / 3.91 s |

- **Engines:** SageMaker ran AWS's vLLM 0.31 DLC. EKS ran Ray Serve LLM on AWS's Ray LLM DLC (vLLM 0.26).
- **Deploy to ready:** SageMaker 677 s, EKS 882 s.
- **Evidence:** `docs/spikes/bench/xtarget.json`, with the steps and achieved `in_flight`.

## What one A100 does
At 8 streams on one GPU, each token takes about 14 ms (70 tok/s a stream). At 64 streams on one GPU it takes 26 ms,
for about 2300 tok/s from that GPU. That held for the plain vLLM 0.26 and 0.31 servers, for SageMaker's own vLLM DLC, and for Ray Serve LLM.
The DLC's non-default args are only the port, its middleware, the model, dtype, max_model_len and memory.
It also held with tracing off, a bigger head and the upstream `rayproject/ray-llm:2.59.0` image (vLLM 0.27).
So neither the vLLM version, Ray's executor, tracing nor the image moves per-GPU speed for this model.

## What had to change for EKS to match
We found each one on a real cluster and fixed it in gpubox:
1. **The benchmark reached its steps.** SageMaker's client pool held 48 connections, and a copy-count read ran on
   every round. Now the pool covers the largest step, the count is read once, and each step reports `in_flight`.
2. **An LLM's Ray head is 4 CPU / 28 GiB.** On a 16 GB node the 11 GiB head thrashed on the Ray LLM image's page
   cache (IO pressure 93%, GCS timeouts). KubeRay then killed it. On HyperPod's 32 GB CPU groups, set
   `[eks] head_memory = "20Gi"`.
3. **EKS fills a pinned multi-GPU node.** `gpus = 1` on a p4d used to serve one copy while the node billed 8 GPUs. A
   worker pinned to a multi-GPU type now gets k = node GPUs // copy GPUs copies, starts all k, and keeps them on warm.
   Under scale to zero they follow load.
4. **The EKS benchmark measures from inside the cluster.** `kubectl port-forward` carries every connection over one
   stream through the API server and capped the same deployment at about 2700 tok/s (21.9 ms a token). From a pod
   in the namespace it served 4130 tok/s in the hold and 3936 in the benchmark.

## Limits
- **One model and one node type.** A bigger model, or one split over GPUs (the layout picker, docs/spikes/te/vllm-layout.json), changes the numbers. Bigger or split models are where TP or more copies pay.
- **HyperPod isn't measured here.** HyperPod nodes run on SageMaker's own ML capacity, so the account's EC2 p4d reservation can't serve them. They need on-demand, spot or a SageMaker training plan. The account's ml.p4d.24xlarge cluster-usage quota is also 0, and CreateCluster refused it on 2026-11-02. The human then dropped HyperPod from testing. HyperPod runs the same Ray Serve LLM stack on EKS, so the same per-GPU speed is expected, but it is not measured.
- **`gpubox invoke` and `gpubox ui` reach EKS through the port-forward,** so a client on the person's laptop sees that ceiling. Callers inside the VPC (other pods, an internal NLB) don't.

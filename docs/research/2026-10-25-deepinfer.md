# DeepInfer (deepseek-ai/DeepInfer), read 2026-10-25

The human asked (2026-10-25): "i discover this new repo recently https://github.com/deepseek-ai/DeepInfer. it will be cool to research it too, comparing to what we do and research so far".

Read from a read-only clone kept at `research/oss-study/repos/DeepInfer`, outside the gpubox repo. The human asked for it locally. Nothing of it was built or run. The licence is Apache-2.0. It has 5 commits, from "initial commit" on 2026-10-20 to 2026-10-25. It has about 46k lines of Python in `deepinfer/`, plus 33 C/CUDA sources in `csrc/`. A delegated research agent stopped early on an API error, so this is the main session's own read of the README, `doc/inference_deployment_qa.md` and the source tree. Benchmark claims were not checked.

## What it is

- **The engine behind DeepSeek's production serving, open-sourced as offline inference.** README: "This open-source release provides offline inference with the core features needed for serving at scale." There is no HTTP or OpenAI-compatible server in the release (`deepinfer/engine/` has an LLM engine and a profile server, and no API routes).
- **One model:** DeepSeek-V4.1-Flash.
- **Hardware:** NVIDIA SM100 (Blackwell) and Huawei Ascend 950 only. CUDA 13, Python 3.12, GCC 13, built from source (`csrc/`, `build.sh`).
- **Techniques.** DeepSeek's own kernels: FlashMLA, DeepGEMM, DeepEP, TileKernels, DeepSelect and TileLang ops. Attention DP with balanced context parallelism. MoE expert parallelism with EPLB (expert-parallel load balancing). "DSpark" speculative decoding with confidence-scheduled verification (MTP draft tokens). Sliding-window-attention bounded replay to cut prefill. An asynchronous zero-overhead batch scheduler. Batch-invariant inference and deterministic sampling (NVIDIA only). Structured outputs (regex, JSON schema, EBNF).
- **Its API is vLLM's offline one:** `deepinfer/entrypoints/llm.py` is "Derived from vLLM; modified by DeepSeek": `LLM(model=...)` and `LLM.generate(prompts, SamplingParams)`. The only HTTP listener is an optional profiling endpoint (`deepinfer/engine/profile_server.py`, FastAPI, `POST /profile`). It is off by default, and `DEEPINFER_PROFILE_HTTP_ENABLE=1` turns it on. When on, it binds `0.0.0.0` (line 149). An integration would keep it off.
- **Not included,** and needed for a full service (README): a KV cache system, vision-encoder/prefill/decode disaggregation, and load balancing across data-parallel replicas.

## How DeepSeek deploys it (doc/inference_deployment_qa.md)

- Disaggregated vision encoder / prefill / decode, plus dedicated KV-cache storage nodes (3FS, 10+2 erasure coding, about 14.4 TB of logical cache per GPU, 24 h retention).
- Prefill at EP2-8 / DP2-8. Decode at Wide-EP 64-128. "The smallest efficient deployment unit is 64 GPUs of prefill plus 64 GPUs of decode" (1P+1D works, but isn't efficient).
- Autoscaling: prefill by non-cached tokens, decode by running requests, rate-limited and bounded. Scale-in is forbidden while quota use is above 0.8. A decode engine given notice has a 1-minute grace period. It then hands its unfinished requests and their KV cache to other engines.
- Failover: a failed GPU breaks the whole EP domain, so a restarted instance re-sizes its EP to the healthy GPUs it gets. Restarts take minutes. Resilience comes from spare capacity and request rerouting.

## Compared with gpubox

- **Not a competitor.** It is an inference engine, like vLLM or SGLang, not a deploy-into-your-cloud tool for agents. gpubox's market (SkyPilot, dstack, HF Inference Endpoints, Northflank, Anyscale BYOC, in product-decisions' Market section) is unchanged.
- **Not an engine gpubox can add now.**
  - Offline only: gpubox's contracts are HTTP routes (OpenAI `/v1/...` for chat), and every engine it pins serves them. A DeepInfer engine would need its own server, plus the KV-cache and load-balancing parts the release omits. It would also need its own image, because no AWS DLC ships it.
  - One model, which vLLM and SGLang already serve for typical sizes. gpubox's rule is "any model, no model-specific code".
  - Blackwell only. The catalog has `ml.p6-b200.48xlarge` and `ml.p6-b300.48xlarge` (SM100-class). But the efficient unit is 128 GPUs (16 such nodes). That is far beyond the shared test account's caps and gpubox's single-node fill (M1 fill-the-node).
- **What's useful to us now:** the deployment Q&A is a primary source on running a large MoE at scale. Three ideas map onto gpubox's own work:
  - prefill sized on non-cached tokens and decode on running requests, a better autoscaling signal for LLMs than requests per copy (today's `target_ongoing_requests`).
  - a grace period that hands in-flight work to another copy before scale-in (gpubox's SGLang adapter drains on SIGTERM, but nothing hands work over).
  - EP re-sized to the healthy GPUs on restart, relevant to HyperPod's node-health work (M4c).
- **vLLM and SGLang** already carry the open versions of most of these techniques. Those are EP with EPLB, MTP speculative decoding, DP attention, and disaggregated prefill in progress. So a DeepSeek model deployed by gpubox today goes through those engines.

## Verdict

**Watch.** Re-check when a release adds an online server (OpenAI-compatible) or more models, or when AWS ships an image with it. A first spike would then cost $0. Pull the image, or build it in a container with no network. Read its routes and flags into an `engines/*.json` contract, the way `scripts/probe_engines.py` does for vLLM and SGLang. Then check that its server answers gpubox's chat contract on k3d without a GPU (no model weights).

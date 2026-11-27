# Best way to host models on SageMaker (2026-10-11)

**Answer.**
- **Images and mode.** Use AWS-maintained Deep Learning Containers (DLCs) from regional private ECR. Run each app as a real-time endpoint with one inference component (IC), scaled to zero. Nothing gets built in the user's account.
- **Three families cover v1.** vLLM serves LLMs. TEI serves the encoders it handles correctly. The Ray Serve SageMaker DLC runs everything else as a one-node app server.
- **LLM image.** Keep the HF vLLM image that M0 proved for now. Move to AWS's Amazon Linux 2023 vLLM image (`vllm:server-sagemaker-cuda-v2.6`) once one IC spike passes, because AWS won't guarantee security patches for Ubuntu vLLM images.
- **Media.** Add WhisperX for speech-to-text. Add vLLM-Omni for FLUX-class image and audio models after its IC spike.
- **Long jobs.** Async inference is the right mode for minute-long media jobs (v1.1).

**How to read this.**
- **Sources.** Every version, tag, date and limit carries a source key in brackets, defined in "Sources" at the end.
- **Verification.** The research and verification passes checked each item against its primary source on 2026-10-11, unless it's marked *(unverified)*. Everything that couldn't be checked is also collected under "Unverified".
- **Method.** We called no AWS API. M0 evidence comes from the real runs in [m0].
- **Image URIs** take the form `<account>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>`. Account 763104351884 serves only the 16 core regions. Other regions have their own accounts [sdk-ray]. TEI has a separate per-region map, with 683313688378 in us-east-1 [tei-index][regions].

**Checked in the main session (2026-10-11, read-only `ecr describe-images` on 763104351884 us-east-1).** This closes spike 9 for these images.

| Tag | Digest | Pushed | Size |
|---|---|---|---|
| `ray:serve-ml-sagemaker-cpu-v1.5.0` | `sha256:1034b43d…aa4cb2d` | 2026-10-08 | 4.7 GB |
| `ray:serve-ml-sagemaker-cuda-v1.5.0` | `sha256:751de62b…ff1e343` | 2026-10-08 | 6.9 GB |
| `vllm:server-sagemaker-cuda-v2.6` | `sha256:64fa565e…7c63c4f` | 2026-09-30 | 9.9 GB |
| `whisperx:3.8.6-cu128-amzn2023-sagemaker` | `sha256:dbc93dbb…ac791` | 2026-10-08 | 4.8 GB |

- **The Ray digests that M0 pinned under the floating `-v1` tags (`tests/spike/images.json`) are exactly the `-v1.5.0` digests.** So every Ray result in M0 ran on v1.5.0, and change 14 only needs the tag recorded next to the same digest.

**Given.** The human's decision of 2026-10-11 stands. On SageMaker the Ray image is only a single-node app server. Each IC copy is its own one-node Ray. SageMaker scales by adding copies and instances. Multi-node Ray belongs to the EKS target [m0].

## Recommendation by model class

| Model class | Best image (repo:tag) | Hosting mode | Instance | Why | Runner-up |
|---|---|---|---|---|---|
| LLM chat, 0.6B to 8B | **Now:** `huggingface-vllm:0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` [hfvllm-yml]. **Target:** `vllm:server-sagemaker-cuda-v2.6` (AL2023) [vllm-cl], after one IC spike. Both digest-pinned, both on AMI `al2023-ami-sagemaker-inference-gpu-4-1` | Real-time IC, scaled to zero. Chat streams through InvokeEndpointWithResponseStream (untested on ICs) | ml.g6.xlarge (1x L4 24 GB, 16 GiB host) [g6]. ml.g6e.xlarge (1x L40S 48 GB, 32 GiB host) for 8B with longer context [g6e] | **HF:** proven on an IC, InService in 397 s [m0]. **AL2023:** AWS-patched weekly under a CVE SLA [cve-sla], ships the route middleware [vllm-al2023-df], and AWS CI tests it on ml.g6.xlarge [vllm-ci] | Bedrock Custom Model Import (v1.1, supported architectures only) [cmi-docs]. llama.cpp on CPU for accounts with no GPU quota [llamacpp-sm] |
| LLM, 14B and up | Same vLLM image | Real-time IC. The wake takes longer because there are more weights to load | ml.g6e.xlarge: 14B in bf16 is about 28 GB of weights in 48 GB, and about 32B fits only as FP8 or AWQ (spike). Bigger models need multi-GPU instances with tensor parallel (not researched). M0 measured the GPU IC sizing rule only on ml.g6.xlarge [m0] | Same engine and contract as the small template, so no new code path | LMI `djl-inference:0.38.0-lmi29.0.0-cu130` [lmi-rel], only where Fast Model Loader pays off, which means large multi-GPU models [fml-blog]. Bedrock CMI, up to 200 GB of text weights [cmi-docs] |
| Embeddings | `tei-cpu:2.0.1-tei1.9.4-cpu-py310-ubuntu24.04` [tei-yml] | Real-time IC, scaled to zero | ml.c6i.xlarge, then ml.c7i.xlarge | Rust server with no pip and dynamic batching. Its `/ping` is honest: it loads the model before binding HTTP [tei-server]. Scale to zero proven in M0 (b) [m0] | `tei:2.0.1-tei1.9.4-gpu-py310-cu129-ubuntu24.04` on ml.g6.xlarge with AMI gpu-3-1, for 1B+ or CUDA-only embedders [tei-ci]. Ray CPU plus sentence-transformers for models TEI rejects |
| Cross-encoder reranker | Same tei-cpu tag, behind the TEI guard (change 9) | Same | Same | TEI binds `/invocations` to rerank when `id2label` has exactly one label [tei-server] | Ray with a sentence-transformers CrossEncoder. ForCausalLM rerankers go to the LLM image |
| Text classifier | Same tei-cpu tag, behind the TEI guard | Same | Same | Same server. Multi-label models need `raw_scores=true` plus a sigmoid, because TEI applies softmax [tei-infer] | Ray CPU transformers pipeline, which honors `problem_type`. Also the home for zero-shot and for MPNet, Qwen or Gemma classifiers |
| NER and token classification | `ray:serve-ml-sagemaker-cpu-v1.5.0`, resolved to a digest [ray-cl][ray-ci-run] | Real-time IC, scaled to zero | ml.c6i.xlarge | TEI has no token task. Given a token classifier it either crashes or answers wrongly (change 9). The token-classification pipeline with aggregation gets it right | `djl-inference:0.36.0-cpu-full` with a `model.py` [djl-cpu-yml] |
| GLiNER2-style custom encoder | Same Ray CPU digest | Same | Same | Any pip package works, and it's proven on an IC in M0 (a) [m0] | DJL CPU full |
| Text to image | `ray:serve-ml-sagemaker-cuda-v1.5.0` digest on AMI `al2-ami-sagemaker-inference-gpu-3-1`, running the SD 1.5 diffusers app | Real-time IC (PNG under 6 MB, under 60 s) | ml.g6.xlarge | Proven in M0 (e): IC InService in 198 s, returned a 517 KB PNG [m0] | `vllm:omni-sagemaker-cuda-v1.7` (vLLM-Omni 0.28.0) with FLUX.2-klein-4B, zero code, after an IC spike [omni-cl][omni-sm]. DJL as the contingency |
| Text to audio | Same Ray CUDA digest, running the Riffusion app | Real-time IC (WAV) | ml.g6.xlarge | Riffusion is an SD 1.5 UNet plus spectrogram-to-WAV. vLLM-Omni doesn't list it [omni-upstream] | vLLM-Omni v1.7 for stable-audio-open-1.0 (gated) and for TTS models [omni-models] |
| Speech to text | `whisperx:3.8.6-cu128-amzn2023-sagemaker` [wx-sm] | Real-time IC for short clips (IC untested). Async (v1.1) for long audio | ml.g6.xlarge, AMI `al2-ami-sagemaker-inference-gpu-3-1` | Zero code and an honest `/ping`. Word timestamps and diarization are built in, and weights are staged CTranslate2. It has a published end of patch (EOP) date, 2027-05-25 [policy] | Ray with the transformers Whisper pipeline: CPU for tiny/base, CUDA for large |
| User's own Python code | Ray CPU or CUDA `-v1.5.0` digest, chosen by the declared resources | Real-time IC. Async (v1.1) for jobs over 60 s | ml.c6i.xlarge or ml.g6.xlarge | The only AWS-maintained generic Python serving image with current torch (2.10) [ray-pyproject]. AWS sends TorchServe and PyTorch users to it [ray-blog][pt-sm] | DJL Python engine. As a v1.1 escape hatch, a custom image (BYOC) on `base:runtime-cu129-amzn2023`, built with CodeBuild [base-dlc] |

## AWS DLC catalog

"Catalog" means the `docs/src/data/` YAML in aws/deep-learning-containers [catalog]. Only rows marked "yes" for IC have gpubox evidence (M0) or AWS documentation behind them.

| Image | Latest tag and date | CPU/GPU and AMI | IC / serverless / async | Status |
|---|---|---|---|---|
| `huggingface-vllm` | `0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04`. Catalog 2026-10-06 (#6849). 0.28 landed 2026-08-28 and 0.29 on 2026-09-22 [hfvllm-yml] | GPU cu130, Ubuntu 24.04. Built FROM AWS's Ubuntu `vllm:0.30.0-gpu-py312-cu130-ubuntu24.04-sagemaker-v1.0` [hfvllm-cfg]. AMI gpu-4-1 [m0] | IC: yes (M0 c). Serverless: no. Async: generic contract, untested | Active, about every 2 weeks. Private ECR only. No route middleware [hfvllm-df]. The Ubuntu patching notice applies to its base [policy] |
| `vllm`, AL2023 line | `server-sagemaker-cuda-v2.6`. Released 2026-09-26. Catalog 2026-09-30. Engine `0.30.0+amzn2023.ec4a3a53`, which is upstream main commit ec4a3a5 (2026-09-16), not the v0.30.0 tag [vllm-cl][pr6775][vllm-compare] | GPU cu130 (CUDA 13.0.2). Arch list includes sm_89 (L4, L40S) [vllm-al2023-cfg]. AMI gpu-4-1 [ci-ami] | IC: no AWS test (spike). Single-model: AWS CI on ml.g6.xlarge [vllm-ci]. Async: untested. Serverless: no | Active and AWS-patched: weekly rebuilds, CVE fixes in 14/28/180 days [cve-sla]. Only the latest release is supported [policy]. Public and private ECR |
| `vllm`, Ubuntu line | `0.31.0-gpu-py312-cu130-ubuntu24.04-sagemaker`. Catalog 2026-10-09 (#6876). Upstream v0.31.0 shipped 2026-10-05 [vllm-031-yml][vllm-rel] | GPU cu130. AMI gpu-4-1 | IC: AWS's OpenAI-compatible doc deploys an older tag of this line on an IC [openai-doc] | Follows upstream within days. Same Ubuntu caveat. No route middleware [vllm-ubuntu-df] |
| `vllm-arm64` | `server-sagemaker-cpu-v1.0`, 2026-10-01 [vllm-cl] | Graviton CPU. Doc examples use ml.c7g and ml.c8g [vllm-sm] | IC: untested | New, AL2023 |
| `sglang` | AL2023 `server-sagemaker-cuda-v1.4`, 2026-09-24 (SGLang 0.5.19+amzn2023.0bcd822) [sglang-cl]. Ubuntu `0.5.21-gpu-py312-cu130-ubuntu24.04-sagemaker`, catalog 2026-10-05 | GPU cu130, AMI gpu-4-1. AWS's CI ladder starts at ml.g6.xlarge [sglang-ci] | IC: untested. `/invocations` takes chat requests only [sglang-http] | Active. Not for v1 (change 32) |
| `huggingface-sglang` | `0.5.8-transformers4.57.3-gpu-py312-cu129-ubuntu24.04`, catalog 2026-03-12 [hfsglang-yml] | GPU cu129 | n/a | Stale. HF's docs list a 0.5.12 cu130 tag that the AWS catalog doesn't have [hf-dlcs] |
| `djl-inference`, LMI | `0.38.0-lmi29.0.0-cu130`, 2026-09-21. Engine vLLM 0.28.0, 3 minors behind upstream [lmi-rel] | GPU cu130, AMI gpu-4-1 (the CUDA 13 rule, untested for DJL) | IC: yes, per AWS blogs [fml-blog]. Async: generic | Active. The only image that Fast Model Loader accepts [msc-api] |
| `djl-inference`, TensorRT-LLM | `0.33.0-tensorrtllm0.21.0-cu128`, 2025-06-24 [lmi-notes] | GPU cu128 | n/a | Stale and gone from the Available Images table [catalog]. Don't use |
| `huggingface-pytorch-tgi-inference` | `2.7.0-tgi3.3.6-gpu-py311-cu124-ubuntu22.04`, assembled from the SDK config [sdk-tgi] | GPU cu124 | n/a | Deprecated. The TGI repo is archived. Its last release was v3.3.7 (2025-12-19) [tgi-repo]. Never |
| `llama-cpp`, `llama-cpp-arm64` | `server-sagemaker-cpu-v1` and `-cuda-v1`: 1.0.0+b10433, 2026-08-21 [llamacpp-cl]. The floating `-v1` may now carry b10964 *(unverified)* [llamacpp-cfg] | x86 CPU, Graviton, or GPU cu130 | IC: untested. nginx maps `/invocations` to chat only and passes SSE through [llamacpp-sm] | In the support policy: GA 2026-08-21, EOP 2027-08-21 [policy] |
| `ray`, serve-llm | `serve-llm-cuda-v1.0`, catalog 2026-09-02. Bundles vLLM 0.26.0 [rayllm-cfg] | GPU cu130 | No SageMaker variant | For the EKS target only |
| `tei-cpu`, `tei` | `2.0.1-tei1.9.4-cpu-py310-ubuntu24.04` and `2.0.1-tei1.9.4-gpu-py310-cu129-ubuntu24.04`. Catalog 2026-09-23 (#6778). Upstream 1.9.4 shipped 2026-09-15 [tei-yml][tei-rel] | CPU: debian bookworm runtime despite the tag. GPU: cu129, AMI gpu-3-1 per AWS CI [tei-ci] | IC: tei-cpu yes (M0 b). GPU untested. Serverless: plausible for tei-cpu *(unverified)* | Active. HF builds it inside the AWS repo. Private ECR only, with its own per-region accounts [tei-index]. The SDK maps stop at 1.8.2 [sdk-tei] |
| `ray`, serve-ml-sagemaker | `serve-ml-sagemaker-cpu-v1.5.0` and `-cuda-v1.5.0` (also `-v1.5`), 2026-10-08. Ray 2.59.0, torch 2.10.0, transformers 5.19.0, Python 3.13 [ray-cl]. The release run pushed them to 763104351884 [ray-ci-run] | CPU needs no AMI. GPU is cu129 and needs an AMI: gpu-3-1 [ray-sm] | IC: CPU yes (M0 a, b, d, g, h), GPU yes (M0 e). Async: plausible. The backend timeout defaults to 300 s. Serverless: no. No streaming [ray-adapter] | Active, AL2023, rebuilt every Tuesday and Thursday [ray-autorel]. No GA/EOP row in the support policy [policy] |
| `huggingface-pytorch-inference` | `2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04` and `-gpu-py312-cu124-ubuntu22.04`. GPU tag 2026-04-30, CPU tag 2026-05-12 [pr6020] | CPU, or GPU cu124 | Real-time, serverless (CPU), async, batch, MME | The toolkit is in maintenance mode and will be deprecated [hf-toolkit]. MMS is archived [mms-repo]. GPU tags are field-reported broken *(unverified)*. Cut |
| `pytorch-inference` | `2.6.0-*-sagemaker`. EOP 2026-06-30 [policy] | CPU, or GPU cu124 | Classic framework contract | Unsupported, and TorchServe is archived [torchserve-repo]. Never |
| `pytorch`, AL2023 | `2.14.0-cu133-amzn2023-sagemaker`, GA 2026-09-28 | GPU cu133, or CPU | Training only [pt-sm] | Not a serving image. Its docs send inference to vLLM, vLLM-Omni or Ray |
| `sagemaker-tritonserver` | `26.05-py3`, catalog 2026-09-11. Triton 2.69.0, CUDA 13.2.1 [triton-yml][triton-rel] | GPU. Needs driver 580, so gpu-4-1 (untested) | Single-model, ensembles, GPU MME. IC: undocumented [triton-docs] | Active. Poor fit: tensor-shaped I/O plus a `config.pbtxt` per model |
| `djl-inference`, CPU | `0.36.0-cpu-full`. Catalog 2026-01-21. DJL v0.36.0 released 2026-03-12 [djl-cpu-yml] | x86 CPU. Python 3.11, torch 2.7.1 | Real-time. IC: unverified | Maintained, but an older stack than Ray. Contingency only |
| `vllm`, omni | `omni-sagemaker-cuda-v1.7` (vLLM-Omni 0.28.0, 2026-09-21) and `-v1.8` (0.29.0rc1 pre-release, 2026-09-26) [omni-cl]. Upstream's latest stable is v0.30.0 (2026-09-25) [omni-rel] | GPU cu130. AMI gpu-4-1, as AWS's own tests use [omni-test] | Real-time. Async is documented for video, plus bidirectional streaming. IC: untested | Active. No GA/EOP row |
| `huggingface-vllm-omni` | `0.20.0-transformers5.8.1-gpu-py312-cu130-amzn2023`, catalog 2026-06-10 [hfomni-yml] | GPU cu130 | Real-time, per HF's example [hf-flux] | 8 minors behind AWS's build |
| `whisperx` | `3.8.6-cu128-amzn2023-sagemaker`. GA 2026-05-25, EOP 2027-05-25 [policy]. The changelog's 2026-08-14 is marked "provisional" [wx-cl] | GPU cu128. AMI gpu-3-1 is required, and gpu-4-1 also fails per AWS's tests [wx-sm][wx-test] | Real-time and async are documented. IC: untested | Active, in the support policy |
| Neuron | `pytorch-inference-neuronx:2.9.0-neuronx-py312-sdk2.31.1-ubuntu24.04` (catalog 2026-08-13). `huggingface-vllm-inference-neuronx:0.11.0-optimum0.4.5-neuronx-py310-sdk2.26.1-ubuntu22.04` (catalog 2026-02-13) [neuron-hf-yml] | inf2 or trn. AMI neuron-2 (Neuron driver 2.19) | Real-time | Needs ahead-of-time compilation. The HF image is behind the Neuron SDK, which is now at 2.32.0 (2026-08-18) [neuron-dlc]. Not v1 |
| `base` | `runtime-cu129-amzn2023` (GA 2026-06-15, EOP 2028-06-30), `runtime-cu130`, `runtime-cu132` (GA 2026-07-31, EOP 2029-06-30) [base-dlc][policy] | Your choice. Catalog platform is "ec2" | n/a (a build base) | Only for a v1.1 BYOC escape hatch |
| Classic ML | `tensorflow-inference:2.20.0-*-amzn2023-sagemaker` (GA 2026-08-20), `sagemaker-xgboost` 3.2-0 (GA 2026-05-13), `sagemaker-scikit-learn` 1.9-0, `autogluon` 1.6 [tf-yml][xgb-yml][sklearn-cfg][autogluon-yml] | CPU, and GPU where offered | Classic contract. All of them support CPU MME | Out of v1 scope. The Ray image already bundles scikit-learn 1.9.1 |

## Hosting modes

**Interactive apps that idle a lot: a real-time endpoint with one IC per app, scaled to zero.**
- **Why:** it's the only real-time shape that reaches zero instances.
- **Requirements:** the endpoint must host ICs, with `ManagedInstanceScaling.MinInstanceCount` 0, the IC's scalable target at MinCapacity 0, target tracking, and a step policy on a `NoCapacityInvocationFailures` alarm [s2z-doc].
- **Measured in M0 (b):** 14.7 min of no traffic to 0 copies. 27.4 min to 0 instances, which is when billing stops. A 6.1 min CPU wake [m0].
- **At 0 copies,** an invoke returns HTTP 400 "no capacity" and fires the wake alarm [m0].
- **GPU wake from zero instances** is an estimate of about 9 min, not a measurement [m0].
- **Initial cost:** `InitialInstanceCount` is at least 1, so every create bills an instance until scale-in [pv-api].
- **Scale-in policy:** `ScaleInPolicy` is IDLE_RELEASE or CONSOLIDATION. `CooldownInMinutes` (default 20, range 5 to 1440) is documented only for consolidation [scalein-api].

**Long media jobs (minutes): an async endpoint with one single-model variant per app (v1.1).**
- **Scaling:** async scales `sagemaker:variant:DesiredInstanceCount` down to 0 and queues requests while it wakes. Without a `HasBacklogWithoutCapacity` step policy, it leaves 0 only once the backlog exceeds the target [async-scale-doc].
- **Payload and output:** input goes through S3 (up to 1 GB) or as an inline Body (up to 128,000 bytes, added June 2026). Output goes to S3 [async-api][ytd-blog].
- **No ICs:** `InvokeEndpointAsync` has no IC header, so async can't share an endpoint through ICs *(inferred)* [async-api].
- **Who documents it:** AWS documents async for WhisperX and for vLLM-Omni video [wx-sm][omni-sm].
- **Ray:** raise `RAYSERVE_BACKEND_TIMEOUT` above the job length. The default is 300 s [ray-adapter].

**Bursty batch: use the same async endpoint as a queue.** It scales to zero, accepts any GPU AMI and keeps the staged ModelDataSource weights.
- **Runner-up:** Batch Transform, CPU images only.
- **The real blockers** are that ModelDataSource isn't supported there (tar.gz only) and that the "for transform job usage" quotas default to 0 [containerdef-api][quotas].
- **Not the driver:** its AMIs offer only drivers 470 and 535 [transform-api], but cu130 images ship CUDA forward-compat libraries that NVIDIA supports on R535 [nv-compat][hfvllm-compat]. So "cu130 fails in batch" is plausible but untested.

**Not for gpubox.**
- **Serverless:** CPU only, 1 to 6 GB of memory, a 10 GB image, a 4 MB payload. No VPC, network isolation or ModelDataSource. Defaults are 5 endpoints and 10 total concurrency [serverless-doc][quotas]. A tiny tei-cpu encoder is worth a v1.1 spike, because billing stops at once rather than after about 27 min.
- **Multi-model endpoints (MME):** GPU only through Triton, on g4dn and g5. No scale to zero [mme-doc].
- **HyperPod inference:** needs a HyperPod EKS cluster plus an add-on and its dependencies, and gpubox never creates clusters [hp-setup].
- **Multi-container endpoints and serial pipelines:** neither scales to zero [hosting-faq].
- **Fast Model Loader:** LMI plus an optimization job, aimed at large multi-GPU models [msc-api][fml-blog].
- **Bidirectional streaming:** boto3 has no client for it [bidi-blog].

**Limits that matter.**

| Limit | Value | Source |
|---|---|---|
| Sync processing time | 60 s per request | [invoke-api][container-contract] |
| Real-time request and response body | 6,291,456 bytes each. The dev guide and FAQ say 25 MB. Keep the 6 MB cap until a spike settles it | [invoke-api][deploy-options][hosting-faq] |
| Streaming | Request body 6,291,456 bytes. Errors come back as ModelStreamError (ModelInvocationTimeExceeded, StreamBroken). The deployment-options guide gives 8 min for streaming responses. The API page gives no figure | [stream-api][deploy-options] |
| Async | S3 input up to 1 GB, or inline up to 128,000 bytes. InvocationTimeoutSeconds 1 to 3600 (default 900). RequestTTLSeconds 60 to 21600. SNS can inline a response of 128 KB or less | [async-api][async-notif-api] |
| Batch Transform | Up to 100 MB per request. AMIs batch-gpu-470 and batch-gpu-535 only. No ModelDataSource | [feature-matrix][transform-api][containerdef-api] |
| IC startup | ContainerStartupHealthCheckTimeoutInSeconds and ModelDataDownloadTimeoutInSeconds, each 60 to 3600 s | [ic-spec-api] |
| Capacity fallback | InstancePools: 1 to 5 types per variant, with priorities. VariantInstanceProvisionTimeoutInSeconds 300 to 3600. One InferenceAmiVersion per variant | [pv-api][instancepool-api] |
| Default endpoint quotas | 0 for ml.g6, g5, g6e, c6i, c7i, m5, m6i, c7g, c8g and inf2 xlarge. ml.t2.medium 2, ml.m6g.large 2, ml.m6g.xlarge 1. 4 instances across endpoints, 4 per endpoint | [quotas] |

**Streaming.** Only the vLLM, llama.cpp and vLLM-Omni templates should stream. The Ray adapter reads the whole response before returning it [ray-adapter]. Streaming through `/invocations` on an IC is untested on both vLLM images.

**AMI rules.**
- **The AMIs:** gpu-2 and gpu-2-1 run driver 535 (CUDA 12.2). gpu-3-1 runs 550 (CUDA 12.4). al2023 gpu-4-1 runs 580 (CUDA 13.0). neuron-2 has Neuron driver 2.19 [pv-api].
- **Defaults:** without an override, g4dn, g5 and p4d get driver 470, and g6, g6e and p5 get 535. SageMaker upgrades default drivers over time and never applies an override for you [gpu-drivers].
- **CUDA 13 images:** use gpu-4-1. NVIDIA supports cuda-compat-13-0 only on the R535 and R570 branches, so gpu-3-1 (R550) is outside support [nv-compat].
- **CUDA 12 images:** use gpu-3-1, which is what AWS CI tests [ci-ami]. WhisperX fails on gpu-4-1 [wx-test].
- **Packing limit:** the AMI is per variant, so CUDA 12 and CUDA 13 images can't share a GPU endpoint. v1 runs one IC per endpoint, so this only matters for later packing.

**Faster wakes, in order of value.**
1. Staged S3Prefix weights, which gpubox already uses.
2. Automatic container image caching. It covers accelerator instance types, needs no setup, and is "up to 2x faster" on scale-out [cache-whatsnew]. Its effect from zero instances is unverified.
3. `DataCacheConfig.EnableCaching` on the IC [ic-cache-api].
4. vLLM's runai streamer from S3, which needs container egress to S3 [vllm-sm].
5. `SM_VLLM_ENFORCE_EAGER`, which trades decode speed for startup time. Any vLLM flag can be set as an `SM_VLLM_*` env var [vllm-cfg].

**Private access.** Keep SigV4 through the local proxy.
- **OpenAI-compatible path:** it exists and forwards to `/v1/chat/completions`, bypassing `/invocations`. But it needs `sagemaker:CallWithBearerToken` on `*` [openai-doc].
- **PrivateLink:** exists, but private DNS reroutes every SDK caller in the VPC [vpce-doc].

**Also worth knowing.**
- **AL2023 vLLM extension points.** The image takes custom `/ping` and `/invocations` handlers through a `model.py`, auto-installs `requirements.txt`, and restarts a crashed process up to 3 times [vllm-sm]. That could serve gpubox's 503 "loading" without an image build.
- **Prefix-aware routing** (RoutingStrategy PREFIX_AWARE plus a PrefixAwareId header) [stream-api].
- **Inference recommendations** (April 2026) [ytd-blog][model-optimize].
- **Detailed observability** through ContainerMetricsConfig [containerdef-api][ytd-blog].
- **New GPU types** in ProductionVariant: ml.g7, ml.g7e, ml.p5.4xlarge [pv-api].
- **For the EKS target:** the HyperPod Inference Operator [ytd-blog].
- **A sizing oracle:** JumpStart's tested configs [jumpstart].
- **A watch item:** the repo holds Lambda GPU image configs in a "gamma" environment *(unverified as a product)* [lambda-cfg].

## Changes to the gpubox spec

These compare against the template map and rows S1 to S5 in `docs/specs/2026-10-11-sagemaker-build-vs-reuse.md`.

### LLM templates

1. **Keep HF vLLM as the v1 LLM default for now, and plan the flip to AWS AL2023 vLLM.**
   - **Now:** keep `huggingface-vllm:0.30.0-…`, because it's the only vLLM image with IC and scale-to-zero evidence [m0].
   - **Flip when:** make `vllm:server-sagemaker-cuda-v2.6` (digest-pinned) the default once its IC spike passes and the digest-bump job exists.
   - **For the flip:**
     - AWS "cannot guarantee security patching on Ubuntu-based vLLM and SGLang images" and recommends its Amazon Linux images. AWS added the notice on 2026-04-29 [policy][d4c72b29].
     - The HF image is built FROM AWS's Ubuntu vLLM image [hfvllm-cfg].
     - The AL2023 line gets weekly rebuilds and the CVE SLA [cve-sla].
     - AWS CI runs it on real ml.g6.xlarge endpoints with gpu-4-1 [vllm-ci][ci-ami].
     - gpubox installs into other people's accounts, so patching matters.
   - **Against hurrying:**
     - The AL2023 "0.30.0" is a relabelled main commit. It lacks 11 release-branch fixes from v0.30.0 [vllm-compare][pr6775].
     - The line skipped 0.28 and 0.29 and has no 0.31 yet [vllm-cl].
     - No AWS test covers ICs.
   - **Qualifiers:**
     - HF's Dockerfile runs `apt-get upgrade` at build time, so the gap is mostly Ubuntu Pro/ESM content [policy].
     - Whether the notice is meant to cover HF-contributed images is our reading, not stated.
     - Multi-value flags such as `--lora-modules` need `sagemaker_args.py`. Both AWS images ship it. The HF image maps each env var to one argv token [hfvllm-entry][vllm-ubuntu-df].
2. **Reword rule zero.**
   - **Keep:** "never TGI" and "not for freshness".
   - **Add:** the AWS AL2023 vLLM image is allowed for its patch posture and its route middleware.
   - **Note:** this is a deliberate divergence from HF's image-selection skill [hf-skill].
3. **Fix S3's `route=` claim and change how gpubox uses `route=`.**
   - **What S3 says:** the DLC's SageMakerRouteMiddleware maps `route=` to vLLM's handler.
   - **What the code says:** on the HF image and on AWS's Ubuntu vLLM, `sagemaker_serve.py` isn't in the image. Neither vLLM v0.30.0 nor model-hosting-container-standards reads CustomAttributes [hfvllm-df][vllm-ubuntu-df][vllm-router][mhcs]. `/invocations` picks a handler by body shape: for a generative model, chat first, then completions. HF's own docs claim otherwise. Their example works only because a `prompt` body goes to completions [hf-lora].
   - **On AL2023:** only `Dockerfile.amzn2023` copies the middleware [vllm-al2023-df]. It rewrites the path before routing, so `/invocations`' `inject_adapter_id` and session hooks never run. An adapter-IC request with `route=` would hit the base model [vllm-mw]. All of this is read from source, not run.
   - **New rule:**
     - Omit `route=` for chat and completions on both images.
     - On AL2023, send it only for paths `/invocations` can't reach: `/v1/rerank`, `/v1/score`, `/v1/tokenize`.
     - Never send it on adapter ICs.
   - **Close the spike item** "Route middleware in the pinned vLLM tag": source reading answers it (absent on HF, present on AL2023).
4. **On the HF image on ml.g6.xlarge, set `HF_ENABLE_LMCACHE=0`.**
   - **Default:** LMCache CPU KV offload is on at 50% of host RAM (minimum 5 GB). That's about 7 GB of the 16 GiB host after integer truncation, and it also disables the expandable_segments allocator [hfvllm-opt].
   - **Risk:** M0 (c) passed with it on, but that was a 0.6B model. The risk is with 7B to 8B models.
5. **For cu130 images, use only `al2023-ami-sagemaker-inference-gpu-4-1`.**
   - **Change:** drop gpu-3-1 as the documented cu130 fallback.
   - **Why:** NVIDIA lists cuda-compat-13-0 only for the R535 and R570 branches, and gpu-3-1 is R550 [nv-compat][pv-api].
   - **What M0 saw:** gpu-3-1 did reach InService in the sizing probe [m0], but that's outside NVIDIA support.
   - **vLLM-Omni too:** AWS tests it on gpu-4-1 [omni-test], while its doc example uses gpu-3-1 without the compat flag [omni-cfg].
6. **Generative reranker: plan the pooling path on AL2023.**
   - **What AWS CI does:** it serves Qwen3-Reranker-4B as `Qwen3ForSequenceClassification` and calls `/v1/rerank` through `route=` on real endpoints [vllm-ci]. The config is `SM_VLLM_RUNNER=pooling` plus `SM_VLLM_HF_OVERRIDES` with `architectures`, `classifier_from_token: [no, yes]` and `is_original_qwen3_reranker: true`.
   - **Why it's better:** it's cleaner than logprobs on raw `/v1/completions`, and it gives the proxy a rerank shape directly.
   - **Until then:** keep the logprobs path on the HF image until the AL2023 spike passes.
7. **LLM sizing: spike 7B to 8B in bf16 on ml.g6.xlarge rather than ruling it out.**
   - **Evidence:** HF serves Mistral-7B in bf16 on the same single L4 (ml.g6.2xlarge) at max_model_len 4096 [hf-lora].
   - **The real limit** is the 16 GiB host plus HF's LMCache default, not GPU memory.
   - **Longer context:** use ml.g6e.xlarge for 8B [g6e].
   - **14B and up:** add a template only after a g6e spike. FP8, AWQ and GPTQ all run on Ada [vllm-quant].

### Encoder templates

8. **Add InstancePools and a provisioning timeout to the GPU templates.**
   - **Why:** M0 (e) waited 27 min for an ml.g6.xlarge [m0].
   - **What's available:** pools take 1 to 5 types with priorities, plus VariantInstanceProvisionTimeoutInSeconds 300 to 3600 [pv-api]. They work with IC endpoints [hetero-doc][pools-blog].
   - **Constraints:**
     - One AMI covers every pool in a variant. gpu-4-1 is compatible with g4dn, g5, g6 and g6e [gpu-drivers].
     - Ladder only to the same or larger GPU memory (g6.xlarge, then g5.xlarge or g6e.xlarge). AWS's own CI helper warns that a model sized for L40S won't fit L4 [ci-capacity].
     - Per-type IC Specifications can set different sizing per type [ic-spec-api].
   - **Open question:** pools together with MinInstanceCount 0 are undocumented (spike).
9. **Make the TEI guard a mandatory preflight.** Route a model to TEI only when all of these hold [tei-lib][tei-candle]:
   - Architectures end exactly in `ForSequenceClassification`, or it's a plain encoder for embeddings.
   - For classifiers, `model_type` is one of: bert, roberta, xlm-roberta, camembert, distilbert, deberta-v2, new/gte, modernbert, jina-bert.
   - `id2label` and `label2id` are present.
   - A root `tokenizer.json` is staged.
   - `1_Pooling/config.json` exists, or POOLING is set, for non-BERT embedders.

   Why each check matters:
   - **TEI's own check is too loose:** it treats any architecture ending in "Classification" as a sequence classifier.
   - **Crash loops:** the spec's NER example, dslim/bert-base-NER, has no root `tokenizer.json` [ner-model]. TEI would panic at start, and a crash-looping IC stays in Creating until DeleteEndpoint (M0 f) [m0].
   - **Silent wrong answers:** BERT token classifiers that do ship `tokenizer.json` load and return sequence-level labels with no error. RoBERTa and XLM-R token classifiers fail at load. This is inferred from source.
10. **Multi-label classifiers: route them to Ray, or apply sigmoid in the proxy.**
    - **The problem:** the spec's go_emotions example is `multi_label_classification` with 28 labels [goemo-cfg]. With more than one label, TEI applies softmax unless `raw_scores=true`, and it ignores `problem_type` [tei-infer].
    - **Pick:** routing to the Ray pipeline is the simpler of the two fixes.
11. **Pin TEI's environment in every template.**
    - **AUTO_TRUNCATE:** set it explicitly. 1.9 defaults to true, the DLC page still describes 1.8.2's behavior, and `false` was broken until 1.9.2 [tei-rel][tei-sm].
    - **RAYON_NUM_THREADS:** set it to the IC's NumberOfCpuCoresRequired. The image bakes in 8, and ml.c6i.xlarge has 4 vCPU [tei-cpu-df].
    - **DistilBERT classifiers on GPU:** set DTYPE=float32 or USE_FLASH_ATTENTION=false [tei-candle].
    - **Request limits:** set PAYLOAD_LIMIT and MAX_CLIENT_BATCH_SIZE explicitly, or chunk in the proxy. The default values are unverified (see Unverified).
12. **TEI on GPU: pin `al2-ami-sagemaker-inference-gpu-3-1`.**
    - **Current spec:** "no AMI override ... on g6".
    - **Why change it:** AWS's TEI CI sets gpu-3-1 on every ml.g* and ml.p* instance and never tests the default AMI [tei-ci]. The g6 default is driver 535, and SageMaker upgrades defaults over time [gpu-drivers].
    - **The reason is "AWS tests this," not CUDA version:** neither 550 nor 535 natively covers cu129. Both rely on CUDA minor-version compatibility.
    - **Next:** spike gpu-4-1, whose 580 driver covers 12.9 natively. Also consider deferring tei GPU entirely, since vLLM pooling can cover GPU encoders: `/invocations` tries embedding, classification, rerank and score bodies for pooling models [vllm-router]. That needs a spike too.
13. **Write down the "exclude `onnx/` and `openvino/`" staging rule.**
    - **Why:** tei-cpu silently switches to ONNX Runtime if `model.onnx` or `onnx/model.onnx` is staged [tei-backends]. Excluding them keeps the backend deterministic (candle) and avoids staging a second full copy of bge-m3.
    - **Status:** M0's staging globs already left `onnx/` out [m0-b].

### Ray templates

14. **Pin Ray to `-v1.5.0` by digest.**
    - **Current spec:** "the catalog lists no -v1.5 tag".
    - **Evidence:**
      - The changelog lists `-v1.5` [ray-cl].
      - The 2026-10-08 release run pushed `serve-ml-sagemaker-cpu-v1.5` and `-v1.5.0` to 763104351884 in us-east-1 [ray-ci-run]. The GPU publish job also succeeded. We did not read its log.
      - `-v1` floats across Ray 2.57 and 2.59 [ray-autorel].
      - Patch tags v1.4.0 through v1.4.14 show how often images are rebuilt [ray-public-tags].
15. **Ray CUDA: pin `al2-ami-sagemaker-inference-gpu-3-1`, replacing "default AMI on g6".**
    - **Evidence:** the Ray docs say GPU deployments require an AMI version [ray-sm]. AWS CI uses gpu-3-1 for CUDA 12 [ci-ami][ray-gpu-test], and M0 (e) passed on it [m0].
    - **Also:** remove "spike-gated" from the text-to-image and text-to-audio rows, since M0 (e) passed.
16. **Vendor Ray dependencies in v1, not v1.1.**
    - **Why:** the entrypoint puts `/opt/ml/model:/opt/ml/model/code` ahead of site-packages, and it pip-installs `code/requirements.txt` at every start. A failure is fatal [ray-entry].
    - **How:** build a `code/` layer with `pip install --target` in the existing Processing stager, running the same Ray image.
    - **Rules:**
      - A vendored bundle ships no `code/requirements.txt`, or pip still runs.
      - Never vendor packages from the image freeze (torch, transformers), because they would shadow the image's copies.
    - **Gains:** no pip on wake, no PyPI dependency, and network isolation becomes possible.
    - **Costs:** a bigger Gzip bundle adds extraction time to every wake. `gliner2[local]` also installs peft, safetensors and numpy [gliner2-pypi].
17. **Ray environment defaults.**
    - **Add `RAY_prestart_worker_first_driver=0`.** The knob exists in Ray 2.59 [ray-config-def]. We measured its saving only locally, and only on hosts with many vCPUs.
    - **Don't raise MinMemoryRequiredInMb** for Ray's overhead until it's measured in an IC. Reservations aren't caps, and larger reservations caused placement failures in M0 [m0].
    - **Keep the 503 "loading" ingress.** Ray 2.59's proxy reports ready once routes exist, even with zero replicas running [ray-proxy-router].
    - **Watch Ray's OOM killer,** which acts at 95% of node memory, during diffusion loads on a 16 GiB host [ray-oom].
18. **Ray on async (v1.1): set `RAYSERVE_BACKEND_TIMEOUT` at or above InvocationTimeoutSeconds.** Otherwise the adapter returns 504 after its default of 300 s (added in v1.4.0) [ray-adapter][ray-cl].
19. **CodeArtifact (v1.1): grant `sts:GetServiceBearerToken` as well.**
    - **The gap:** the DLC doc lists only the two codeartifact actions [ray-sm], but CodeArtifact also requires the STS action [codeartifact].
    - **Behavior:** `--index-url` replaces PyPI, and a failed lookup exits the container.

### Media templates

20. **Text to image: keep SD 1.5 on Ray CUDA as the v1 default, because M0 (e) passed [m0].**
    - **Add in v1.x, after an IC spike:** a zero-code FLUX.2-klein-4B template on `vllm:omni-sagemaker-cuda-v1.7` with gpu-4-1, `SM_VLLM_MODEL=/opt/ml/model` and `route=/v1/images/generations` [omni-sm]. Use v1.7 (0.28.0 stable). v1.8 is 0.29.0rc1.
    - **The model:** Apache-2.0, ungated, and AWS-tested on ml.g6.xlarge [flux-hub][omni-models].
    - **Staging:** its diffusers parts total about 16 GB. The repo is 23.74 GB because of a duplicate 7.75 GB single-file checkpoint, which the stager must skip [flux-hub].
    - **Costs:** a fourth image family, a different AMI from Ray CUDA, and about 16 GB to stage.
    - **HF image:** HF's vLLM-Omni (0.20.0) is 8 minors behind [hfomni-yml]. If rule zero is meant to cover multimodal, note the divergence.
21. **Text to audio: keep Riffusion on Ray CUDA.**
    - **Riffusion staging:** its diffusers subfolders are `.bin`-only, and the repo carries a 14.6 GB `.ckpt` the stager must skip [riffusion-hub].
    - **Later, on the vLLM-Omni image:** stable-audio-open-1.0 and TTS models (Qwen3-TTS, CosyVoice3), through `route=/v1/audio/generate` or `/v1/audio/speech` [omni-sm]. Stable Audio is gated under a Stability license, so it needs M2's gated stager [stableaudio-hub].
22. **Add a speech-to-text template: `whisperx:3.8.6-cu128-amzn2023-sagemaker` on ml.g6.xlarge.**
    - **Settings:**
      - AMI gpu-3-1. The default AMI gives a zero-log CannotStartContainerError, and gpu-4-1 also fails [wx-sm][wx-test].
      - ContainerStartupHealthCheckTimeoutInSeconds 900 [wx-cfg].
      - Systran/faster-whisper-large-v3 (MIT, 3.1 GB) staged at `/opt/ml/model` [fw-hub].
    - **Proxy and scaling:**
      - The container runs one transcription at a time with a queue of 2, and sends 503 for anything more. So target tracking runs at about 1 concurrent request per copy, not 5 [wx-server].
      - The proxy builds the multipart body, and could expose `/v1/audio/transcriptions`.
      - The 6,291,456-byte cap is about 3.3 min of 16 kHz mono 16-bit WAV, so the proxy should transcode to Opus or MP3.
      - The 60 s cap limits it to short clips until async arrives.
    - **Aligner models:** the entrypoint sets `HF_HOME=/opt/ml/model`, so wav2vec2 aligners download there. Pre-stage them in HF-cache layout, or keep egress on. Whether `/opt/ml/model` is writable on an IC is unverified [wx-entry].
23. **Budget media output size.**
    - **The cap:** 6,291,456 bytes applies to the response too [invoke-api].
    - **Rules:** image and audio templates cap resolution and duration so base64 output fits, and the proxy reports a clear error when it doesn't.

### Platform

24. **Map image accounts per region for every image, not just TEI.**
    - **Where 763104351884 stops:** outside the 16 core regions the account changes. Examples: af-south-1 626614931356, ap-east-1 871362719292, ap-south-2 772153158452, eu-south-1 692866216735, il-central-1 780543022126, me-south-1 217643126080, me-central-1 914824155844, mx-central-1 637423239942 [sdk-ray].
    - **Source of the map:** the SDK's `image_uri_config` [sdk-maps].
    - **Triton:** the SDK maps it to 763104351884 in 16 regions, and the catalog's 007439368137 is a legacy us-east-2 account [sdk-triton].
25. **CI bump script.**
    - **TEI:** read the catalog YAML plus the per-region table. Never use the SDK (stops at 1.8.2) or HF's docs (1.9.3) [sdk-tei][hf-dlcs].
    - **AL2023 vLLM:** it lives under `docs/src/data/vllm-server/`, its filenames contain `+` (URL-encode them), and its tag is `server-sagemaker-cuda-v2.N` [vllm-v26-yml].
    - **Ray:** read the changelog as well as the catalog [ray-cl].
    - **Rebuilds:** refresh digests on rebuilds, not only when a new catalog YAML appears. In-support images rebuild about weekly [cve-sla], and Ray every Tuesday and Thursday [ray-autorel].
    - **vLLM support window:** only the latest vLLM release is supported, so v2.6 drops out of support when v2.7 ships [policy][d3e45c90].
26. **Set `DataCacheConfig.EnableCaching=true` on every IC.** It caches the image and artifacts on each instance for faster copy scale-out [ic-cache-api]. It's cheap to add. Its effect on CPU ICs and from zero instances isn't measured yet. **Answered by M1a part B (Task 8's T2 deploy, 2026-10-11):** `CreateInferenceComponent` refuses it on an IC whose Model has `AdditionalModelDataSources`. The message: "AdditionalModelDataSources are not supported for Inference Components with Data Caching Enabled". So gpubox sets it only on Models without them, and no Ray template caches (`docs/spikes/2026-10-11-m0-results.md`, (a)). **Superseded by spike K2 (2026-10-18):** gpubox sets it on no IC, since it broke a one-copy update in place (`docs/spikes/2026-10-16-m1b-spikes-results.md`).
27. **Preflight quota messages.**
    - **Defaults:** every x86 type checked defaults to 0. ml.t2.medium defaults to 2 [quotas].
    - **The exception:** ml.m6g.large (2) and ml.m6g.xlarge (1) also default above 0, but they're Graviton. They suit only the arm64 images (vllm-arm64, llama-cpp-arm64), not Ray or TEI.
28. **Optional zero-GPU-quota LLM template:** `llama-cpp:server-sagemaker-cpu-v1` with a Qwen 0.5B to 1.5B GGUF on c6i or c7i [llamacpp-sm]. Needs an IC spike.
29. **Bedrock Custom Model Import as a v1.1 alternate target (`--on bedrock-cmi`), for LLM chat only, with an architecture check in plan** [cmi-docs][cmi-invoke][bedrock-price].
    - **Where and what:** us-east-1, us-east-2, us-west-2 and eu-central-1. It takes Qwen3ForCausalLM and Qwen3MoeForCausalLM but not Qwen3.5 or Gemma. It's pinned to transformers 4.51.3, has no embedding models, and needs weights under 200 GB.
    - **Price:** $0.05718 per CMU-minute ($0.07144 in Frankfurt), billed in 5-minute windows starting at the first successful invocation.
    - **Scaling:** it scales to zero after 5 idle minutes, and cold starts take "tens of seconds". Expect ModelNotReadyException while a model restores.
    - **Copies:** "3 copies" is a default maximum (a raisable quota), not a default copy count.
    - **Converse** isn't supported for Qwen2.5, Qwen2-VL, Qwen2.5-VL, Qwen3 or GPT-OSS.

### Keep, with reason

30. **Keep one mode in v1, the real-time IC.** It's the only real-time shape that reaches zero, and M0 proved it on CPU and GPU [s2z-doc][m0]. Async stays in v1.1.
31. **Keep SigV4 through the local proxy, with no bearer `/openai/v1` path and no VPC endpoint.**
    - **Bearer path:** `CallWithBearerToken` can't be resource-scoped [openai-doc].
    - **VPC endpoint:** private DNS reroutes every caller in the VPC [vpce-doc].
32. **Keep the cuts.**
    - **HF PyTorch Inference toolkit:** now on transformers 5.5.3, not 4.51.3. It's in maintenance mode and MMS is archived [hf-toolkit][mms-repo][pr6020].
    - **AWS pytorch-inference:** past EOP (2026-06-30), and TorchServe is archived. The PyTorch 2.14 AL2023 DLC is training-only and points to vLLM, vLLM-Omni or Ray [policy][torchserve-repo][pt-sm].
    - **TGI:** archived [tgi-repo].
    - **Triton:** tensor contract [triton-docs].
    - **MME:** GPU only through Triton, on g4dn and g5 [mme-doc].
    - **HyperPod inference:** needs a HyperPod EKS cluster [hp-setup].
    - **SGLang:** `/invocations` takes chat only, and there are no adapter routes [sglang-http]. The worry about missing sm_89 kernels was wrong: the arch list only drives the FlashMLA and DeepEP source builds [sglang-df].
    - **Neuron:** needs compilation, and the HF image's SDK is stale.
    - **ModelBuilder and InferenceSpec:** heavy SDK dependency, archived back ends, and no Ray server type [sdk-serve].

## Needs a spike

1. **AL2023 vLLM v2.6 on an ml.g6.xlarge IC with gpu-4-1.** Use the 1 core + 512 MB + GPU reservation, with Qwen3-0.6B and then Qwen3-4B. Check:
   - placement, and IC InService time against 397 s.
   - whether `/ping` stays red until the model loads.
   - chat and completions with no `route=`.
   - `/v1/rerank` with the pooling Qwen3-Reranker config.
   - an adapter IC with and without `route=`.
   - the scale-to-zero wake.
2. **GPU wake from zero instances, measured.** Today's ~9 min is an estimate [m0]. Include the effect of image caching and `DataCacheConfig`.
3. **Streaming chat through InvokeEndpointWithResponseStream on an IC, on both vLLM images.** Check that SSE chunks arrive incrementally, and what happens on long generations.
4. **7B to 8B in bf16 on ml.g6.xlarge with the HF image.** Compare LMCache on and off (`HF_ENABLE_LMCACHE=0`): host memory, load time, and whether the IC reaches InService.
5. **LoRA adapter ICs with scale to zero.** Do adapters re-register after the base IC wakes from 0 copies? What does an adapter invoke return while the base is at 0?
6. **InstancePools with `MinInstanceCount` 0** on an IC endpoint.
7. **Network isolation on IC endpoints** for vLLM, TEI, and Ray with vendored dependencies. AWS CI already covers single-model isolation for AL2023 vLLM [vllm-ci].
8. **Ray CUDA and TEI GPU on gpu-4-1,** to see whether one AMI can serve all GPU images except WhisperX. Also TEI GPU placement under the GPU sizing rule.
9. **Read-only ECR `describe-images` in the main session,** for digests and compressed sizes. The images: Ray v1.5.0 (CPU and CUDA), TEI 1.9.4 GPU, vLLM server v2.6, vLLM-Omni v1.7, WhisperX 3.8.6.
10. **Local only, no AWS: TEI fixtures.** Run upstream TEI 1.9 on CPU with three models, and keep the outputs as golden fixtures for the guard (change 9):
    - dslim/bert-base-NER: expect a panic.
    - a BERT token classifier that ships `tokenizer.json`: expect wrong labels.
    - go_emotions with `raw_scores` plus sigmoid.
11. **tei-cpu on ml.c6i.xlarge.** Compare ORT and candle on p50/p95 latency and RSS (to set MinMemoryRequiredInMb), and measure RAYON_NUM_THREADS against cores and wake time.
12. **Ray inside an IC.** Check the CPU and memory Ray detects (cgroup), the `/dev/shm` size, per-copy memory, and port clashes when two copies share an instance.
13. **Vendored dependencies for gliner2 and diffusers.** Check that imports work with no runtime pip and under network isolation, and measure the wake time saved.
14. **vLLM-Omni v1.7 with FLUX.2-klein-4B on an IC,** from a staged S3Prefix on gpu-4-1. Check:
    - placement, and whether `/ping` is honest.
    - first-request time against 60 s (try `SM_VLLM_ENFORCE_EAGER`).
    - response size at 1024x1024.
    - the wake.
15. **WhisperX on an IC.** Use gpu-3-1 and a 900 s startup timeout. Check:
    - multipart requests through the proxy.
    - the longest clip that fits 60 s and 6 MB on an L4.
    - pre-staging the aligner.
    - whether `/opt/ml/model` is writable.
    - how a full queue's 503 looks to callers.
16. **Idle tail.** Compare a step scale-in on an `Invocations == 0` alarm against target tracking (14.7 min). Check whether a 5-minute ScaleInPolicy cooldown shortens IDLE_RELEASE.
17. **Request bodies between 6,291,456 bytes and 25 MB:** which limit does the runtime enforce?
18. **v1.1: tei-cpu on serverless** (tar.gz ModelDataUrl). Check that the image fits in 10 GB, and compare cold start against the 6.1 min IC wake.
19. **v1.1: an async endpoint with Ray CUDA** and `RAYSERVE_BACKEND_TIMEOUT=3600`. Measure the HasBacklogWithoutCapacity wake, and scope S3 output to a gpubox prefix.
20. **Optional: CPU LLMs.** The llama.cpp CPU template on an ml.c6i.xlarge IC, and vllm-arm64 on ml.m6g.
21. **Optional: TEI models AWS's CI doesn't cover.** SPLADE (`POOLING=splade`) and DeBERTa-v2 classification.
22. **Low priority: Batch Transform** with Ray CPU (tar.gz), and with Ray CUDA on batch-gpu-535.

## Unverified

**Image behavior.**
- **HF PyTorch Inference GPU tags fail with `undefined symbol: ncclCommResume`.** Our only source is the HF skill's field note from July 2026 [hf-skill]. A GitHub issue search found nothing.
- **`route=` on both vLLM images, streaming through `/invocations`, and vLLM pooling dispatch on the HF image.** All inferred from source, never run.
- **Whether AWS's Ubuntu patching notice is meant to cover HF-contributed images.** That's our reading.
- **cu130 images under Batch Transform's R535 AMI.** Forward compatibility makes it plausible. Untested.
- **The LMCache buffer being pinned up front.**
- **TEI's default request limits:** payload 2,000,000 bytes, client batch 32, batch tokens 16384. The verifier stated these without citing a line.
- **Ray's per-copy overhead,** about 931 MiB PSS and 22 to 25 s of start time. Measured only in a local benchmark.
- **WhisperX's `/opt/ml/model` being writable on an IC.**
- **How an adapter IC behaves while its base IC is at 0 copies.**
- **vLLM-Omni support for SD 1.5 or Riffusion.** Neither is on the upstream list.
- **vllm-arm64 on Graviton2 (ml.m6g).** The doc examples use c7g and c8g.
- **Triton on CPU instances,** and the "half of instance memory" cap on Python-backend shared memory (not found in AWS docs).
- **DJL `cpu-full`'s image release date and its `/ping` readiness.**
- **Whether SageMaker hosting uses the `-soci` (lazy loading) tags.**

**Platform behavior.**
- **Async endpoints can't host ICs.** Inferred from the missing header.
- **Image caching skips CPU types.** Inferred from "supports accelerator instance types". Its effect from zero instances is also unknown.
- **InstancePools combined with MinInstanceCount 0.**
- **The 8 min streaming limit.** Only the dev guide states it.
- **The 25 MB vs 6 MB body limit conflict.**
- **What `SAGEMAKER_ENABLE_LOAD_AWARE` does,** and whether AWS's OpenAI-compatible example (a cu130 image) runs on the default AMI [openai-doc].
- **Public ECR URIs as `ContainerDefinition.Image`.** The API documents only private ECR or a VPC registry [containerdef-api], so gpubox stays on private regional ECR.
- **Neuron SDK 2.31 on the neuron-2 AMI** (driver 2.19).

**Tags, dates and sizes.**
- **TEI GPU 1.9.4 in ECR.** Not checked. The Ray CUDA v1.5 publish log wasn't read either.
- **How rebuilds re-push minor tags** such as `-v2.6` and `-v1.5`. Pin digests regardless.
- **llama.cpp's floating `-v1`** may now carry b10964 (CI bump on 2026-09-23, and the SDK lists v1.0.1).
- **HF llama.cpp's repo name:** `huggingface-llamacpp` in the AWS catalog, `huggingface-llama.cpp` in HF's docs.
- **HF SGLang 0.5.12 cu130,** listed by HF but not in the AWS catalog.
- **WhisperX's release date:** GA 2026-05-25 in the policy, but 2026-08-14 "provisional" in the changelog.
- **HF vLLM-Omni 0.20.0's release date** (catalog entry 2026-06-10).
- **Image sizes.** LMI's 17.7 GB is for an earlier build. Ray CUDA, WhisperX and vLLM-Omni sizes are unknown.
- **ml.g6.xlarge at $1.1267/h.** Not rechecked today.

**Alternatives.**
- **Bedrock CMI:** control over prompt logprobs for rerankers. Bedrock's fully managed open-weight models appeared only in search results.
- **CodeBuild:** whether Docker builds need privileged mode, and the estimated 10 to 20 min CUDA image build.
- **Lambda GPU:** the repo's configs exist, but availability as a product is unknown.
- **HyperPod:** EKS cluster costs.

## Sources

Each key below appears in brackets in the text above. Unless noted otherwise, we read each one on 2026-10-11.

**Catalog, policy and accounts**
- [catalog] https://aws.github.io/deep-learning-containers/reference/available_images/
- [policy] https://aws.github.io/deep-learning-containers/reference/support_policy/
- [d4c72b29] https://github.com/aws/deep-learning-containers/commit/d4c72b29
- [d3e45c90] https://github.com/aws/deep-learning-containers/commit/d3e45c90
- [cve-sla] https://github.com/aws/deep-learning-containers/blob/main/docs/security/cve-patching-sla.md
- [regions] https://aws.github.io/deep-learning-containers/reference/region_availability/
- [sdk-ray] https://github.com/aws/sagemaker-python-sdk/blob/master/sagemaker-core/src/sagemaker/core/image_uri_config/ray-serve.json
- [sdk-maps] https://github.com/aws/sagemaker-python-sdk/tree/master/sagemaker-core/src/sagemaker/core/image_uri_config
- [ci-ami] https://github.com/aws/deep-learning-containers/blob/main/test/test_utils/constants.py
- [ci-capacity] https://github.com/aws/deep-learning-containers/blob/main/test/test_utils/instance_capacity.py
- [hf-dlcs] https://huggingface.co/docs/sagemaker/en/dlcs/available and https://huggingface.co/docs/sagemaker/en/get-started/dlcs

**vLLM (AWS)**
- [vllm-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm/changelog/index.md
- [vllm-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm/deployment/sagemaker.md
- [vllm-cfg] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm/configuration.md
- [vllm-v26-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/vllm-server/0.30.0%2Bamzn2023.ec4a3a53-v2.6-gpu-sagemaker.yml
- [vllm-al2023-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/vllm/sagemaker-amzn2023.yml
- [vllm-al2023-df] https://github.com/aws/deep-learning-containers/blob/main/docker/vllm/Dockerfile.amzn2023
- [vllm-ubuntu-df] https://github.com/aws/deep-learning-containers/blob/main/docker/vllm/Dockerfile
- [vllm-mw] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/vllm/sagemaker_serve.py
- [vllm-ci] https://github.com/aws/deep-learning-containers/blob/main/.github/config/model-tests/vllm-sagemaker-endpoint-tests.yml
- [pr6775] https://github.com/aws/deep-learning-containers/pull/6775
- [vllm-compare] https://github.com/vllm-project/vllm/compare/ec4a3a537068db40afbc9374a67da719c8c9b964...v0.30.0
- [vllm-031-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/vllm/0.31.0-gpu-sagemaker.yml
- [vllm-rel] https://github.com/vllm-project/vllm/releases
- [vllm-router] https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/entrypoints/serve/sagemaker/api_router.py
- [vllm-quant] https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/README.md
- [mhcs] https://github.com/aws/model-hosting-container-standards
- [nv-compat] https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html

**HF vLLM**
- [hfvllm-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/huggingface-vllm/0.30.0-gpu-sagemaker.yml
- [hfvllm-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/huggingface-vllm/sagemaker.yml
- [hfvllm-df] https://github.com/aws/deep-learning-containers/blob/main/docker/huggingface/vllm/Dockerfile
- [hfvllm-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/huggingface/vllm/sagemaker_entrypoint.sh
- [hfvllm-opt] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/huggingface/vllm/hf_optimizations.sh
- [hfvllm-compat] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/huggingface/vllm/start_cuda_compat.sh
- [hf-lora] https://huggingface.co/docs/sagemaker/main/en/examples/sagemaker-sdk-multi-lora-adapters-vllm
- [hf-skill] <home>/.claude/plugins/cache/claude-plugins-official/huggingface-skills/1.0.29/skills/hf-cloud-serving-image-selection/SKILL.md (local, field notes, July 2026)

**Other LLM engines and targets**
- [sglang-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/sglang/changelog/index.md
- [sglang-df] https://github.com/aws/deep-learning-containers/blob/main/docker/sglang/Dockerfile.amzn2023
- [sglang-ci] https://github.com/aws/deep-learning-containers/blob/main/test/sglang/sagemaker/test_sm_endpoint.py
- [sglang-http] https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/entrypoints/http_server.py
- [hfsglang-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/huggingface-sglang/0.5.8-gpu-sagemaker.yml
- [lmi-rel] https://github.com/aws/deep-learning-containers/releases/tag/v1.0-djl-0.38.0-inf-lmi-29.0.0-cu130
- [lmi-notes] https://github.com/deepjavalibrary/djl-serving/blob/master/serving/docs/lmi/release_notes.md
- [msc-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ModelShardingConfig.html
- [fml-blog] https://aws.amazon.com/blogs/machine-learning/introducing-fast-model-loader-in-sagemaker-inference-accelerate-autoscaling-for-your-large-language-models-llms-part-2/
- [tgi-repo] https://github.com/huggingface/text-generation-inference
- [sdk-tgi] https://github.com/aws/sagemaker-python-sdk/blob/master/sagemaker-core/src/sagemaker/core/image_uri_config/huggingface-llm.json
- [neuron-hf-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/huggingface-vllm-inference-neuronx/0.11-neuronx-sdk2.26.1.yml
- [neuron-dlc] https://github.com/aws-neuron/deep-learning-containers
- [llamacpp-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/llama-cpp/deployment/sagemaker.md
- [llamacpp-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/llama-cpp/changelog/index.md
- [llamacpp-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/llama_cpp/sagemaker-amzn2023.yml
- [rayllm-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/ray-llm/ec2-gpu.yml
- [cmi-docs] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html
- [cmi-invoke] https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
- [bedrock-price] https://aws.amazon.com/bedrock/pricing/
- [g6] https://aws.amazon.com/ec2/instance-types/g6/
- [g6e] https://aws.amazon.com/ec2/instance-types/g6e/
- [lambda-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/lambda/vllm/vllm.yml

**TEI**
- [tei-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/huggingface-tei/1.9.4-cpu-sagemaker.yml
- [tei-index] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/tei/index.md
- [tei-sm] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/tei/deployment/sagemaker.md
- [tei-cpu-df] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docker/tei/cpu/Dockerfile
- [tei-ci] https://raw.githubusercontent.com/aws/deep-learning-containers/main/test/tei/sagemaker/sagemaker_dlc_test.py
- [tei-rel] https://api.github.com/repos/huggingface/text-embeddings-inference/releases
- [tei-lib] https://raw.githubusercontent.com/huggingface/text-embeddings-inference/v1.9.4/router/src/lib.rs
- [tei-server] https://raw.githubusercontent.com/huggingface/text-embeddings-inference/v1.9.4/router/src/http/server.rs
- [tei-candle] https://raw.githubusercontent.com/huggingface/text-embeddings-inference/v1.9.4/backends/candle/src/lib.rs
- [tei-infer] https://raw.githubusercontent.com/huggingface/text-embeddings-inference/v1.9.4/core/src/infer.rs
- [tei-backends] https://raw.githubusercontent.com/huggingface/text-embeddings-inference/v1.9.4/backends/src/lib.rs
- [sdk-tei] https://raw.githubusercontent.com/aws/sagemaker-python-sdk/master/sagemaker-core/src/sagemaker/core/image_uri_config/huggingface-tei.json
- [ner-model] https://huggingface.co/api/models/dslim/bert-base-NER
- [goemo-cfg] https://huggingface.co/SamLowe/roberta-base-go_emotions/raw/main/config.json

**Generic serving images (cut or contingency)**
- [hf-toolkit] https://huggingface.co/docs/sagemaker/reference/inference-toolkit
- [mms-repo] https://github.com/awslabs/multi-model-server
- [torchserve-repo] https://github.com/pytorch/serve
- [pt-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/pytorch/deployment/sagemaker.md
- [pr6020] https://github.com/aws/deep-learning-containers/pull/6020
- [triton-yml] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/sagemaker-tritonserver/26.05-gpu-sagemaker.yml
- [triton-rel] https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-05.html
- [triton-docs] https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-models-frameworks-triton.html
- [sdk-triton] https://github.com/aws/sagemaker-python-sdk/blob/master/sagemaker-core/src/sagemaker/core/image_uri_config/sagemaker-tritonserver.json
- [djl-cpu-yml] https://raw.githubusercontent.com/aws/deep-learning-containers/main/docs/src/data/djl-inference/0.36-cpu.yml
- [sdk-serve] https://pypi.org/project/sagemaker/ and https://github.com/aws/sagemaker-python-sdk/blob/master/sagemaker-serve/src/sagemaker/serve/utils/types.py
- [base-dlc] https://github.com/aws/deep-learning-containers/blob/main/docs/base/index.md
- [tf-yml] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/tensorflow-inference/2.20-gpu-sagemaker.yml
- [xgb-yml] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/sagemaker-xgboost/3.2-0-cpu-sagemaker.yml
- [sklearn-cfg] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/sklearn/sagemaker-1.9-0.yml
- [autogluon-yml] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/autogluon/1.6-gpu-sagemaker.yml

**Ray Serve SageMaker DLC**
- [ray-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/ray/changelog/index.md
- [ray-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/ray/deployment/sagemaker.md
- [ray-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_entrypoint.sh
- [ray-adapter] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_serve.py
- [ray-pyproject] https://github.com/aws/deep-learning-containers/blob/main/docker/ray/pyproject.toml
- [ray-autorel] https://github.com/aws/deep-learning-containers/blob/main/.github/workflows/ray.autorelease-sagemaker.yml
- [ray-ci-run] https://github.com/aws/deep-learning-containers/actions/runs/37845338565
- [ray-public-tags] https://public.ecr.aws/v2/deep-learning-containers/ray/tags/list
- [ray-gpu-test] https://github.com/aws/deep-learning-containers/blob/main/test/ray/sagemaker/test_sm_endpoint_gpu.py
- [ray-proxy-router] https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/serve/_private/proxy_router.py
- [ray-config-def] https://github.com/ray-project/ray/blob/ray-2.59.0/src/ray/common/ray_config_def.h
- [ray-oom] https://docs.ray.io/en/latest/ray-core/scheduling/ray-oom-prevention.html
- [ray-blog] https://aws.amazon.com/blogs/machine-learning/simplify-and-support-your-torchserve-workloads-using-ray-serve-deep-learning-containers/
- [gliner2-pypi] https://pypi.org/pypi/gliner2/json
- [codeartifact] https://docs.aws.amazon.com/codeartifact/latest/ug/tokens-authentication.html

**Media images and models**
- [omni-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm-omni/deployment/sagemaker.md
- [omni-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm-omni/changelog/index.md
- [omni-models] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm-omni/models/index.md
- [omni-cfg] https://github.com/aws/deep-learning-containers/blob/main/docs/vllm-omni/configuration.md
- [omni-test] https://github.com/aws/deep-learning-containers/blob/main/test/vllm-omni/sagemaker/test_sm_omni_endpoint.py
- [omni-upstream] https://docs.vllm.ai/projects/vllm-omni/en/latest/models/supported_models/
- [omni-rel] https://github.com/vllm-project/vllm-omni/releases
- [hfomni-yml] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/huggingface-vllm-omni/0.20.0-gpu-sagemaker.yml
- [hf-flux] https://huggingface.co/docs/sagemaker/main/examples/sagemaker-sdk-flux-2-image-generation
- [flux-hub] https://huggingface.co/api/models/black-forest-labs/FLUX.2-klein-4B
- [riffusion-hub] https://huggingface.co/api/models/riffusion/riffusion-model-v1
- [stableaudio-hub] https://huggingface.co/api/models/stabilityai/stable-audio-open-1.0
- [fw-hub] https://huggingface.co/api/models/Systran/faster-whisper-large-v3
- [wx-sm] https://github.com/aws/deep-learning-containers/blob/main/docs/whisperx/deployment/sagemaker.md
- [wx-cfg] https://github.com/aws/deep-learning-containers/blob/main/docs/whisperx/configuration.md
- [wx-cl] https://github.com/aws/deep-learning-containers/blob/main/docs/whisperx/changelog/index.md
- [wx-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/whisperx/sagemaker_entrypoint.sh
- [wx-server] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/whisperx/server.py
- [wx-test] https://github.com/aws/deep-learning-containers/blob/main/test/whisperx/sagemaker/test_sm_model_data.py
- [jumpstart] https://docs.aws.amazon.com/sagemaker/latest/dg/jumpstart-foundation-models-latest.html

**SageMaker platform**
- [pv-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariant.html
- [instancepool-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InstancePool.html
- [gpu-drivers] https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html
- [transform-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_TransformResources.html
- [invoke-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
- [stream-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointWithResponseStream.html
- [async-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointAsync.html
- [async-scale-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-autoscale.html
- [async-notif-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_AsyncInferenceNotificationConfig.html
- [container-contract] https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html
- [deploy-options] https://docs.aws.amazon.com/sagemaker/latest/dg/deploy-model-options.html
- [hosting-faq] https://docs.aws.amazon.com/sagemaker/latest/dg/hosting-faqs.html
- [feature-matrix] https://docs.aws.amazon.com/sagemaker/latest/dg/model-deploy-feature-matrix.html
- [s2z-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html
- [scalein-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariantManagedInstanceScalingScaleInPolicy.html
- [ic-spec-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentSpecification.html
- [ic-cache-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_InferenceComponentDataCacheConfig.html
- [hetero-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-heterogeneous.html
- [pools-blog] https://aws.amazon.com/blogs/machine-learning/capacity-aware-inference-automatic-instance-fallback-for-sagemaker-ai-endpoints/
- [openai-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html
- [cache-whatsnew] https://aws.amazon.com/about-aws/whats-new/2026/06/sagemakerai-inf-scale-out-time/
- [ytd-blog] https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-inference-2026-year-to-date-launches-in-review/
- [serverless-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html
- [containerdef-api] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ContainerDefinition.html
- [mme-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/multi-model-support.html
- [vpce-doc] https://docs.aws.amazon.com/sagemaker/latest/dg/interface-vpc-endpoint.html
- [quotas] https://docs.aws.amazon.com/general/latest/gr/sagemaker.html
- [hp-setup] https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html
- [model-optimize] https://docs.aws.amazon.com/sagemaker/latest/dg/model-optimize.html
- [bidi-blog] https://aws.amazon.com/blogs/machine-learning/introducing-bidirectional-streaming-for-real-time-inference-on-amazon-sagemaker-ai/

**Local evidence**
- [m0] docs/spikes/2026-10-11-m0-results.md
- [m0-b] docs/spikes/m0/b.json and tests/spike/test_b_scale_to_zero.py

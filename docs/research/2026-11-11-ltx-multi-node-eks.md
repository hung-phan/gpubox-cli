# LTX-2.5 and SGLang diffusion on EKS, one node or two (research, 2026-11-11)

Human, 2026-11-11: "can you now create example with Lightricks/LTX-2.5? i want to host model on multiple nodes with eks
to speed up generation". Then: "i try minimax and it works on sagemaker before. you should support vllm or sglang on eks".

Read-only spike. No AWS calls. Hub reads only. I read code at pinned commits and never ran it. The commits were
SGLang `baa9befa` (the build in gpubox's pinned DLC), Lightricks/LTX-2 `4f52161`, xDiT `cd6d811` and diffusers main
`f598e6e`. I also read the diffusers 0.42.1 wheel's file list. Numbers marked "est." are my arithmetic, not
measurements.

## Answer first

**Measured since (2026-11-11, section Measured):** one MiniMax-H3 job (10 steps) takes 199 s on one p4d. It takes
110 s on two p4d over EFA (1.81x, 1.11x the node-seconds). Over TCP it takes 261 s. At 4 nodes the job loses to
SGLang's VAE decode (479 s). An LTX-2.5 job is 14-16 s and gains nothing from a second node. gpubox ships
`[eks] nodes = 2` as an opt-in. I wrote the estimates below before the runs.

- **Build SGLang diffusion on EKS for one node first** (one p4d, all 8 GPUs). Use the SGLang DLC and the adapter
  that gpubox already pins for SageMaker. Run them as a plain Kubernetes Deployment and Service next to the
  RayService path, not inside Ray. MiniMax-H3 and LTX-2.5 both fit this path at SGLang 0.5.22.
- **Make multi-node step 2, and only for long jobs.** For LTX-2.5 distilled (8 steps, no CFG) at 960x544, a second
  p4d saves about 1 s of a 10-20 s job (est.). Without EFA it saves nothing. Two cases justify a second node:
  - MiniMax-H3: 13-29 s a step on p4d, so 12-24 min a clip. This is the one model SGLang has run across nodes. It
    measured 36-47 % less denoise time on 2 x 8 H200.
  - LTX-2.5 `dev` with CFG: one CFG branch per node, which needs almost no network.
- For many requests at once, more single-node replicas scale throughput in a straight line. That is the cheap win.
  Splitting one request across nodes is the expensive one.

## 1. The model

- **`Lightricks/LTX-2.5`** ([card](https://huggingface.co/Lightricks/LTX-2.5)) is gated (`auto`), licence `other`,
  library `diffusion-single-file`. It ships a split ComfyUI-style pack, one safetensors per component:
  - DiT: distilled and dev at 42.0 GB each (bf16), ComfyUI-only int8 copies at 21.5 GB, and a distilled NVFP4 copy
    at 18.7 GB (Blackwell only).
  - Text encoder: Gemma-4 12B with projections, 26.3 GB bf16 (15.4 GB ComfyUI int8).
  - Two video VAEs (1.47 GB DiffVAE, 1.45 GB conv), an audio VAE (0.36 GB) and a distilled LoRA (8.9 GB). Also a
    duration head, and x2 spatial and temporal latent upscalers.
  - It has no `model_index.json`, so gpubox can't serve this repo as it is.
- **`Lightricks/LTX-2.5-Diffusers`** is the diffusers-format repo with the same model. It is gated separately: my
  token can list it but can't read `model_index.json`. It has `transformer/` (distilled), `transformer_full/` (dev),
  `text_encoder/`, `connectors/`, `vae/`, `diffusion_decoder/`, the upsamplers, `audio_vae/`, `vocoder/`,
  `duration_head/`, `prompt_enhancer/` and a root LoRA.
  - The listing totals 174 GB. One distilled serve needs about 75 GB: DiT 38.0 + text encoder 23.9 + connectors 6.3
    + VAEs and decoder about 3.9. The prompt enhancer adds 10.2 GB.
  - **Trap:** `transformer/` holds two full shard sets (4 x ~10 GB and 8 x ~5 GB, 38 GB each). `connectors/` holds
    both a single file and shards. Staging must follow each `*.index.json`, or it copies about 45 GB more.
- **SGLang's model path for LTX-2.5 is the Diffusers repo.** Its cookbook says "Use `Lightricks/LTX-2.5-Diffusers`
  as `--model-path`" (SGLang `docs/cookbook/diffusion/LTX/LTX2.5.mdx` §2). gpubox's vendored table
  (`src/gpubox/engines/sglang.json`) already has it in `hub_ids`, along with `LTX2Pipeline` and
  `LTX2TwoStagePipeline`. So gpubox's SGLang selection accepts it today, and it isn't an overlay repo.
- **Memory on p4d (A100 40 GB):**
  - The bf16 DiT (38 GB) doesn't fit replicated on one 40 GB GPU. On one node it needs FSDP over 8 GPUs (about
    4.75 GB each). gpubox's sizer already turns FSDP on when the DiT is over half a GPU.
  - Gemma-4 12B (24 GB) fits on one GPU. SGLang's `auto` mode keeps the LTX DiT resident only with 70 GiB free
    (`configs/pipeline_configs/ltx_2.py:210`), so on A100 FSDP is what keeps it off host memory.
  - SGLang's own peak numbers are for H200: 78-103 GB per process at 960x544 / 121 frames on 2 GPUs (cookbook
    §4.6.1). Activations grow with frames x resolution, and gpubox's card already says it sizes weights, not a
    job's activations.
  - Constraints: frames % 8 == 1. Width and height divisible by 32.
- **Licence** ([LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/4f521619ae0029e8fbb64d555030c2b121a33b4f/LICENSE-2_x)):
  - §2.1: free, commercial use included, for entities under $10M annual revenue. Above that, a paid Commercial Use
    Agreement is needed for any use except non-commercial testing (§2.2). Use that reaches end users is not
    "non-commercial".
  - §3: SaaS hosting is allowed if the use restrictions (§4, Attachment A) go into your terms with users. The
    users must also get a copy of the licence.
  - The AUP bans removing watermarks or content provenance (item 19). For commercial users it also bans training
    other models on the outputs (item 18).
  - gpubox runs in the user's own account, so the user is the licensee. gpubox should state the $10M line on the
    card, as the SGLang cookbook does.
- **Gated access:** the user accepts the gate on `Lightricks/LTX-2.5-Diffusers` (a separate gate from `LTX-2.5`)
  with their own HF account. gpubox's M2b path (the user's own login, the token staged by gpubox) covers it.
  Nothing new is needed.

## 2. Engines

| Engine (version) | LTX-2.5 | MiniMax-H3 | One job over GPUs | Over nodes | Server | Verdict for gpubox |
|---|---|---|---|---|---|---|
| SGLang diffusion 0.5.22 (pinned DLC, 0.5.23 on PyPI) | native `LTX2Pipeline` / `LTX2TwoStagePipeline` from the Diffusers repo | native, in `hub_ids` | Ulysses, ring, K/V gather, CFG parallel, TP, FSDP/HSDP, parallel VAE / diffusion-decoder tiles | `--nnodes/--node-rank/--dist-init-addr`. Run end-to-end for H3 only | HTTP (`/v1/videos`, `/v1/images/generations`) | **Use it.** Already gpubox's engine and adapter. AWS DLC with EFA and aws-ofi-nccl. Generic over models. |
| diffusers 0.42.1 (PyPI, 2026-10-27) | yes: the 0.42.1 wheel has `modular_blocks_ltx25.py` and `pipelines/ltx2/*`. The card (2026-10-11) still says main only. | not checked | context parallel (Ulysses/ring) via `_cp_plan` in `transformer_ltx2.py` | torch.distributed, by hand | none | gpubox would need a Ray app with call code for each pipeline. That is model-specific. No. |
| xDiT / xfuser 0.7.0 | README: LTX-2.5 SP only (no CFG, PipeFusion or TP) | not listed | SP | torchrun `--nnodes` (`docs/runner/runner.md`) | examples only | Research tool. No. |
| Lightricks `ltx-pipelines` | reference code | n/a | SP, tiled DP, distributed VAE and Gemma | **"Single machine only... No multi-node"** (`docs/multigpu/README.md`). It replicates the full DiT on every GPU, so 42 GB doesn't fit an A100 40 GB without fp8. | MGPU controller, no HTTP API | Model-specific. No. |
| ComfyUI | official workflows | n/a | one GPU per process | no | workflow JSON | No. |
| vLLM-Omni | LTX-2 / 2.3 documented ([docs](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/offline_inference/image_to_video/)), LTX-2.5 not checked | not checked | SP | not checked | OpenAI-style | No AWS DLC. gpubox already ruled it "not pinnable today" (product-decisions, SGLang section). Revisit if AWS ships one. |

## 3. Multi-node speedup for one video

**What SGLang supports, and where each axis can run** (SGLang `docs/docs/sglang-diffusion/parallelism.mdx`
§"Which axes tolerate crossing nodes"):

- Data parallel: best, but SGLang's `--dp-size` can't span hosts yet ("ingress binds on the local host").
- CFG parallel: "good candidate": one latent-sized exchange per step, "unmeasured across nodes so far". The rank
  layout puts CFG groups across nodes and SP groups inside a node (`runtime/distributed/parallel_state.py:408-432`),
  so `cfg 2 x ulysses 8` on 16 GPUs puts one branch on each node.
- Ring SP: "designed for it": node-local Ulysses x cross-node ring. Run end-to-end only for MiniMax-H3. Other
  models are "same-node-validated", so crossing nodes is "untested, not disallowed". LTX uses `USPAttention`,
  which has the ring path.
- Ulysses: keep inside one node (all-to-all on every layer).
- TP: worst.
- Cross-node launch needs `--encoder-parallel replicate` (`ring_sp_performance.mdx` §"Cross-Node Sequence
  Parallelism").
- FSDP must stay inside a node (HSDP: `--hsdp-shard-dim 8 --hsdp-replicate-dim 2`, `server_args.py:377`).
  Otherwise each GPU all-gathers about 33 GB of DiT a step over the network. That combination is not validated.

**LTX-2.5 heads:** 32 heads x 128 (`configs/models/dits/ltx_2.py:128`), so Ulysses 8 divides. The distilled DiT runs
unguided: "CFG parallelism does not apply on the default (distilled) path" (cookbook §3.3). CFG parallel pays
only with `--model-variant dev`: measured 1.77x on denoise on 2 H200 (15.1 s to 8.5 s, 960x544 / 57 frames / 30
steps).

**The one cross-node measurement** (`ring_sp_performance.mdx` §"Cross-Node Reference Benchmark"):

- Setup: MiniMax-H3 on 2 nodes x 8 H200, InfiniBand, u8 x r2 against u8 on one node.
- T2VA denoise: 0.749 to 0.477 s/step (-36 %).
- Ref2VA/V2V: 2.572 to 1.494 s/step (-42 %). The whole V2V denoise: 128.6 s to 68.2 s (-47 %).
- "The gain grows with sequence length."

**p4d's network:** 400 Gbps EFA a node, against the multi-Tbps InfiniBand of that run. gpubox's own NCCL numbers on 2
p4d are in `docs/research/2026-10-30-multi-node-llm-layouts.md`. A 32 MB send takes 2.8 ms on EFA (about 11 GB/s)
and 14.1 ms on TCP (about 2.3 GB/s). EFA wins 3-8x from about 4 MB up. Ring's K/V messages for video are in that range.

**LTX-2.5 estimates** (est., ring u8 x r2, 48 layers, latent 32x32 spatial and 8x temporal):

| Job | Tokens | One p4d, denoise/step | Ring K/V per node per layer | 2 p4d + EFA | 2 p4d, TCP |
|---|---|---|---|---|---|
| distilled 960x544, 121 fr, 8 steps | 8,160 | ~0.4 s (GEMM-bound, attention ~12 % of FLOPs) | ~67 MB (~1.7 ms, little attention to hide it) | ~0.28 s, **~1.4x on denoise, ~1 s of a 10-20 s job** | ~0.4 s, **no gain** |
| distilled 1920x1088 one-stage, 121 fr, 8 steps | 32,640 | ~2.3 s | ~267 MB (~7 ms, mostly hidden under attention) | ~1.2 s, **~1.9x** | ~1.6 s, ~1.45x |
| dev, CFG on, cfg2 x u8 across nodes | any | 2 branches on 8 GPUs | one latent a step (~1-8 MB) | **~1.7-1.8x** (from SGLang's same-node 1.77x, unmeasured across nodes) | about the same: little traffic, so EFA isn't needed |

How I got them. FLOPs a step = 2 x 22e9 x tokens + 4 x tokens^2 x 4096 x 48, at about 40 % of A100 peak x 8. Ring
traffic = K/V of S/2 rows x 4 heads x 128 x 2 x 2 bytes for each rank, at 8 ranks a node. The network rates are
about 40 GB/s on EFA and 15 GB/s on TCP. A real job adds fixed costs that a second node doesn't shrink much. These
are Gemma encoding once, the VAE or diffusion-decoder pass (3.4-5.7 s at 121 frames on H200, cookbook §4.6.1), and
the two-stage refine. Two-stage is
the cookbook's way to 1080p: it makes the base pass at half resolution, so its long sequence is only in the short
refine.

**Is one node of 8 A100 enough?** For LTX-2.5 distilled at its normal 540p-1080p sizes, yes. A second node buys
little and needs EFA to buy anything. gpubox measured MiniMax-H3 at 13-14.5 s/step T2VA and 28.6 s/step Ref2VA, at
50 steps on one p4d (`docs/progress.md` 2026-10-24 and 2026-11-06). For MiniMax-H3, a second node should give real
gains. They
would be smaller than the H200 numbers, because p4d has less network per FLOP. Expect 1.3-1.6x on denoise with EFA
(est.), and HSDP inside each node is required.

**Throughput against latency:** N single-node replicas give N times the jobs an hour. They need no network between
nodes, and they use code gpubox already has for vLLM. Splitting one job over 2 nodes gives at best 1.4-1.9x for 2x the
price, and gang-fails: if one node dies, the job dies.

## 4. What gpubox would need

### Why not inside Ray

- gpubox's EKS objects are RayService and RayJob only (`render.KINDS`). Ruling 34: every node runs the head's Ray
  version.
- The SGLang DLC carries EFA and aws-ofi-nccl (image history at the pinned digest). It most likely has no Ray:
  SGLang's `all` extra doesn't include its `ray` extra (`python/pyproject.toml:144,197`, not checked inside the
  image).
- Putting SGLang into `ray-llm` (vLLM 0.26, torch 2.11) means installing sglang, sglang-kernel and flashinfer with
  pip at start, or building an image. gpubox builds no images, and a pip install at start is not production grade.
- Ray Serve LLM serves vLLM only. A Serve proxy in front of an SGLang pod only adds a hop.

### Step 1: SGLang diffusion on EKS, one node (recommended first build)

- **Objects:** a `Deployment` (1 replica) and a `ClusterIP Service`, in the deployment's namespace, next to what
  gpubox renders today. Add both kinds to the lint with hardened shapes, as RayService has.
- **Pod:**
  - The pinned SGLang DLC by digest (the same `engines.lock.json` entry and the region map).
  - The adapter code from a ConfigMap (`code_configmap` exists). `PYTHONPATH` and `SGLANG_PLUGINS=gpubox` start the
    adapter as on SageMaker, on 8080 with `/ping` and `/invocations`, unchanged.
  - Weights from the existing fetcher or S3 init containers into the weights volume.
  - `nvidia.com/gpu: 8` and the instance-type `node_selector` (pool unchanged), a memory-backed `/dev/shm`, and a
    readiness probe on `/ping`.
- **Invoke:** `gpubox invoke --job` port-forwards to the Service (`portforward.py` already does this for Serve), and
  the same job ops run. A port-forward sticks to one pod, which keeps a job on its copy.
- **Layout:** reuse `sglang_layout` and the sizer from `targets/sagemaker/target.py`. Move them to a shared module,
  not a copy. `[engine_args]` `ulysses_degree`, `ring_degree`, `use_fsdp_inference` and `performance_mode`, and the
  speed args, pass as they do on SageMaker. Add `enable_cfg_parallel` to the allowlist for LTX `dev` (the card
  should say it does nothing on distilled models). The layouts:
  - LTX-2.5 on p4d: FSDP over 8 GPUs, Ulysses 8.
  - LTX-2.5 dev: CFG 2 x Ulysses 4.
  - MiniMax-H3: as on SageMaker today.
- **Rules from SageMaker that stay:** k = 1, one replica, `jobs-one-instance`. Replicas past one need jobs routed to
  their pod (for example, the job ID names the pod), which is a later slice. stop and start set `replicas` to 0
  and 1.
- **No EFA** for one node: NVLink inside the node.
- **Init:** remove `engine-not-on-eks` for `text-to-video`, `image-to-video` and `text-to-image` once this lands.
- **Example:** `examples/eks-image-to-video/` with `Lightricks/LTX-2.5-Diffusers` (task text-to-video or
  image-to-video, distilled, `LTX2Pipeline`). `model_files` must pick only the indexed shards and leave out
  `transformer_full/`, `prompt_enhancer/` and the root LoRA.
- **Cheap real test:** 1 x p4d.24xlarge from the test account's capacity reservation, on a gpubox-made private
  cluster.
  - LTX-2.5 distilled at 960x544 / 121 frames: record load time, each stage's time and peak memory a GPU.
  - Then one MiniMax-H3 T2VA job, to compare with the SageMaker 13-14.5 s/step.
  - About 1-1.5 h of p4d. Tear down and verify.

### Step 2: two nodes (only after step 1's numbers)

- **Shape:** a 2-pod `StatefulSet`, or a LeaderWorkerSet if gpubox adds that controller, because it restarts the
  group together. Use `podManagementPolicy: Parallel`, one pod a node, both pods in the reservation's AZ, and a
  headless Service.
  - `--dist-init-addr <sts>-0.<svc>:<port>`, and `--node-rank` from the pod-index label (downward API), as SGLang's
    own `docker/k8s-sglang-distributed-sts.yaml`.
  - Only pod 0 serves HTTP, so the client Service selects pod 0 only.
- **Flags:** `--num-gpus 16 --nnodes 2`, plus:
  - H3: `--ulysses-degree 8 --ring-degree 2 --encoder-parallel replicate` and HSDP 8 x 2.
  - LTX dev: `--enable-cfg-parallel --ulysses-degree 8`.
- **EFA:** `vpc.amazonaws.com/efa: 4` on each worker, as on gpubox's `efa` branch. The DLC already has libfabric and
  aws-ofi-nccl. Needed for ring (H3). Optional for CFG-across-nodes.
- **Not Ray placement groups:** SGLang does its own torch.distributed rendezvous. A Ray placement group would only
  hold the pods and adds nothing here.
- **Failure:** when either pod dies, the other hangs in NCCL. A plain StatefulSet doesn't restart the pair. LWS's
  `RecreateGroupOnPodRestart` does, or the adapter on pod 0 can exit when pod 1's worker disappears.
- **Gate to build it:** on 2 reserved p4d with EFA, H3 T2VA denoise must improve by 1.3x or more. The output must
  also be byte-identical across two runs. SGLang says cross-node ring output won't bit-match a single node, but repeats
  must match.

## Measured (2026-11-11, step 1 built; evidence `docs/spikes/bench/eks-sglang.json`)

On a gpubox-made private Auto Mode cluster in the test account, p4d.24xlarge nodes from the targeted capacity
reservation. Session 1 couldn't read the gated LTX-2.5-Diffusers (403). Session 2 could (below). MiniMax-H3 ran as `model_variant = "FL2VA"` (144 GB): the repo root is a diffusers modular pipeline that SGLang 0.5.22
crash-loops on (`model_index.json._minimax_h3 must be an object`), though plan accepted it.

**One node, gpubox's Deployment** (FSDP over 8, Ulysses 8, auto mode). A 15 s 1344x768 T2VA job at 20 steps:

| What | EKS (this run) | SageMaker (2026-10-24) |
|---|---|---|
| Denoise, s/step | 13.2 mean, 12.9 steady | 13-14.5 |
| Denoise / decode / whole job | 264 s / 66 s / 343 s | - |
| Deploy: staging 144 GB from this machine | 21 min (~115 MB/s) | as SageMaker's |
| Deploy: node + S3 copy + image + SGLang load | 1 + 1 + 1 + 5 min | about 15 min |
| Second copy, weights staged | 9.8 min | - |
| stop / start / down | 21 s / 6.2 min / 30 s | - |

**More copies, one per node** (two gpubox deployments, one port-forward each, 2 jobs at once on each, 10 steps).
One copy runs its two jobs one after the other (205 s, 398 s: 18 jobs/h). Two copies finish four in 407 s (35
jobs/h). Throughput is linear in copies. A job's latency is one job's while a copy is free. gpubox has no router
that sends a job to a free copy yet, so `[scale] max` stays 1 (`jobs-one-instance`).

**One job over 1, 2 and 4 nodes, EFA and TCP, Ulysses and TP** (spike, session 2). The spike ran a StatefulSet of N
pods and a headless Service from a gpubox deployment's pod template. It ran `sglang serve` on each pod, with the
rank from the ordinal, `--dist-init-addr` pod 0, manual mode and warmup off. MiniMax-H3 FL2VA, the same 15 s
1344x768 T2VA job, 10 steps. Warmup is off, so a server's first request is cold (kernel JIT, caches). The table
gives the second request (warm), and the first where only one ran. Evidence: `nodes_layouts_efa` in the bench JSON.

| Nodes | Net | Layout | Denoise s (warm) | Decode s | Job s (warm) | Job vs 1 node | Node-s a job |
|---|---|---|---|---|---|---|---|
| 1 | - | Ulysses 8, FSDP | 128.5 | 66.4 | **199.3** | 1x | 1x |
| 1 | - | TP 8, FSDP | 117.6 | 66.5 | 203.7 | 0.98x | 1.02x |
| 1 | - | TP 2 x Ulysses 4 (cold) | 186.1 | 84.5 | 277.0 | (cold 282.1: 1.02x) | - |
| 2 | EFA | Ulysses 8 x ring 2, HSDP 8x2 | 65.2 | 33.8 | **110.3** | **1.81x** | 1.11x |
| 2 | EFA | TP 8 x ring 2, HSDP 8x2 | 68.2 | 37.2 | 109.9 | 1.81x | 1.10x |
| 2 | TCP | Ulysses 8 x ring 2 | 212.5 | 39.1 | 261.0 | 0.76x | 2.62x |
| 2 | TCP | TP 8 x ring 2 (cold) | 231.2 | 60.5 | 303.1 | (cold 282.1: 0.93x) | - |
| 4 | EFA | Ulysses 8 x ring 4, HSDP 8x4 (cold) | 77.7 | 478.7 | 569.5 | (cold 282.1: 0.50x) | 8.1x |
| 4 | TCP | Ulysses 8 x ring 4 (cold) | 303.2 | 478.4 | 793.3 | (cold: 0.36x) | 11x |

LTX-2.5-Diffusers (distilled, 8 steps), 960x544 x 121 frames. Through gpubox itself on one node, image to video,
a job takes 14.2-14.6 s. The denoise is 4.5-4.9 s, or 0.56-0.61 s a step. The decode is 2.6 s, and the peak is
27.9 GB a GPU. The deploy takes
21.4 min (staging the 48 indexed files, 81.2 GB: 12.7 min). In the spike, warm: 16.1 s a job on 1 node with
Ulysses 8 or TP 8. On 2 nodes over EFA it was also 16.1 s (denoise 5.9 s against 4.4-5.0). A short job gains
nothing from a second node.

What the runs show:
- **EFA is what makes 2 nodes pay.** Over TCP the ring's exchanges cost more than the second node saves (0.76x).
  Over EFA the denoise halves (1.97x), and the decode too (VAE parallel decode over 16 GPUs). That is 1.81x a job
  for 1.11x the node-seconds. Outputs are byte-identical over EFA and TCP for one layout.
- **EFA on Auto Mode works without a device plugin.** A pod that asks `vpc.amazonaws.com/efa` gets a node with
  its EFA interfaces (4 on p4d) and the resource advertised. AWS's eks-charts DaemonSet excludes Auto Mode nodes
  and isn't needed. Three traps: a `hugepages-2Mi` request stops Karpenter launching a node (no instance type lists
  hugepages). NCCL in the SGLang DLC falls back to TCP unless `NCCL_NET_PLUGIN` names
  `/opt/amazon/ofi-nccl/lib/libnccl-net-ofi.so` (run `h3-n2-efa-unused`: EFA attached, Socket used, 0.8x). A pod
  also has an 8 MiB memlock limit without IPC_LOCK. NCCL then logs `NET/OFI Selected provider is efa ... (found 4 nics)`
  and uses SENDRECV.
- **TP vs Ulysses:** on one node TP 8 denoises 9% faster than Ulysses 8, but the job is no faster (203.7 against
  199.3 s). So the one-node default stays (Ulysses over the node, gpubox's split). TP 2 x Ulysses 4 equals
  Ulysses 8. Across 2 nodes TP 8 x ring 2 and Ulysses 8 x ring 2 tie (109.9, 110.3 s). gpubox ships Ulysses 8 x
  ring 2, which follows the head count the one-node split already checks. TP across nodes was not tried (it would
  put TP's all-reduces on the network).
- **4 nodes lose.** The denoise still scales (77.7 s cold against 99 s cold on 2). But SGLang's VAE decode takes 479
  s at 32 ranks, over EFA and TCP alike, and `--vae-config.use-parallel-decode false` doesn't change it. Warm 4-node
  runs couldn't be scheduled: the shared reservation had 0 free p4d.
- **Cold first jobs:** warmup is off, because it hangs across nodes for this pipeline. A deploy's first job then
  runs cold: 162 s on 2 nodes, then 110 s.
- Upstream bugs worked around. Auto performance mode probes `num_gpus` local GPUs (`Invalid device id` past 8:
  manual mode, `--layerwise-offload-components default`). FL2VA's server warmup on node 1 reads node 0's file and
  hangs node 0 (`--warmup-mode off`). CFG parallel is refused for this pipeline (`MiniMaxH3PipelineConfig does not
  support CFG parallelism`).

**Shipped (human 2026-11-11: "ship it as option and suggest to user"):** `[eks] nodes = 2` (1-4), opt-in. The SGLang
deployment is now a StatefulSet (one pod a node, Parallel, OnDelete) with a headless Service above one node. Pod 0
alone serves HTTP through the port-forward. Each pod asks its node's EFA, with the measured NCCL env and IPC_LOCK.
The layout is Ulysses (the node's split) x ring (times the nodes), HSDP, manual mode, warmup off. Plan refuses it
for an image task, a type without EFA, or a model that streams its DiT or runs replicas. It also refuses layout
keys in `[engine_args]`, and a non-SGLang app. The deploy's smoke phase reads pod 0's NCCL INIT lines and fails
`efa-not-used` on TCP. The card suggests it on one node of a video model on an EFA type, with both numbers (1.8x
faster, 1.1x the cost a job). It also warns `eks-sglang-slow-decode` at 4. For throughput, more one-node copies
stay the way (18 to 35 jobs/h). gpubox still has no router between copies. Through gpubox itself (tier test, 2 p4d): deploy
26.5 min, NCCL on EFA, jobs 167.9 s cold then 116.6 s (the spike's 162.7 and 110.3).

## Risks

- LTX-2.5 on SGLang 0.5.22 is unmeasured on A100. The cookbook numbers are H200 and RTX 5090.
- SGLang's `fa` backend on sm80, and its `--quantization fp8` (Marlin weight-only on Ampere), are not checked.
- The Diffusers repo's duplicate shards (174 GB listed, about 75 GB needed).
- A second gate to accept on the Diffusers repo.
- The licence's revenue threshold.
- Cross-node for LTX is untested upstream. Without EFA, ring gives nothing at 960x544.
- New Kubernetes kinds in gpubox's lint.
- Multi-node gang failure.

## Sources

- Hub: [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (card, file list),
  [Lightricks/LTX-2.5-Diffusers](https://huggingface.co/Lightricks/LTX-2.5-Diffusers) (file list),
  paper [arXiv 2601.03233](https://arxiv.org/abs/2601.03233).
- SGLang at [`baa9befa`](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d):
  `docs/cookbook/diffusion/LTX/LTX2.5.mdx`, `docs/docs/sglang-diffusion/parallelism.mdx`,
  `docs/docs/sglang-diffusion/ring_sp_performance.mdx`, `python/sglang/multimodal_gen/runtime/launch_server.py:150-226`,
  `runtime/server_args/server_args.py:347-351,4014-4027`, `runtime/distributed/parallel_state.py:408-432`,
  `configs/pipeline_configs/ltx_2.py:210-212`, `configs/models/dits/ltx_2.py:128-132`,
  `docker/k8s-sglang-distributed-sts.yaml`, `python/pyproject.toml`.
- The DLC image config at `sha256:a06e65ca...` (public ECR, read only): SGLang commit label, the EFA install step.
- Lightricks LTX-2 at [`4f52161`](https://github.com/Lightricks/LTX-2/tree/4f521619ae0029e8fbb64d555030c2b121a33b4f):
  `LICENSE-2_x` §2-3 and Attachment A, `packages/ltx-pipelines/docs/multigpu/README.md`.
- xDiT at [`cd6d811`](https://github.com/xdit-project/xDiT/tree/cd6d8118f98c5810e497d2d50406ad4480cb1693):
  README support table, `docs/runner/runner.md`. diffusers main `f598e6e` `models/transformers/transformer_ltx2.py`
  (`_cp_plan`), and the 0.42.1 wheel's file list.
- gpubox: `docs/research/2026-10-23-sglang-diffusion.md`, `docs/research/2026-10-30-multi-node-llm-layouts.md`,
  `docs/product-decisions.md` (SGLang section), `docs/progress.md` (2026-10-24, 2026-11-06, 2026-11-10),
  `src/gpubox/engines/sglang.json`, `src/gpubox/engines.lock.json`, `src/gpubox/sglang_adapter/adapter.py`,
  `src/gpubox/targets/eks/render.py`.
- Wiki: ml-architectures/diffusion §"Classifier-Free Guidance (CFG)" (two passes a step), ml-training/data-parallel
  §"3 · FSDP" (an all-gather of the parameters before each layer).

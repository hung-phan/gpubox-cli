# Examples

Each folder is one common setup, made with gpubox's own `gpubox init` (or `gpubox train init`): its `gpubox.toml`,
the files init wrote (app code, training code, example requests), and a README.

## How to use an example

A copied `gpubox.toml` does not plan: its deployment ID belongs to the folder where `gpubox init` made it (`has no
app directory in the index`). The IDs here end in `-000000` for that reason. So copy the folder, remove its
`gpubox.toml`, and run the README's init command on the copy. Init writes a `gpubox.toml` with your own ID and keeps
the files that are there (`app/deployment.py`, `train/train.py`, `data/`, `examples/`). For a Ray app, it also adds
`app/gpubox_serve/`, the runtime the app runs on (the folders here do not ship it, so it always matches your gpubox).

```bash
cp -r examples/sagemaker-llm-vllm my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --dir my-app
cd my-app
gpubox plan                 # the instance type, the rate per hour, the warnings; it changes nothing
gpubox deploy               # exits 3: it waits for your approval
gpubox approve              # shows the plan again: type yes
gpubox invoke --file examples/chat.json
gpubox down                 # then gpubox approve
```

Where an example sets keys that init does not write (`partition`, `model_files`, `[engine_args]`, a longer
`warm_window`, a CPU node type), its README names them. Copy them from the example's `gpubox.toml`.

The rates are gpubox's own us-east-1 rates (as of 2026-10-31), for the whole instance. `gpubox plan` shows the rate
for your region. With the defaults (`idle = "on"`, `warm_window = "4h"`), an endpoint scales to zero when no calls
come, and bills nothing at zero.

## Setups

| Folder | What it deploys | About |
|---|---|---|
| [sagemaker-llm-vllm](sagemaker-llm-vllm/) | A small chat LLM on vLLM | $1.13/h (ml.g6.xlarge) |
| [sagemaker-embeddings-tei](sagemaker-embeddings-tei/) | An embedding model on TEI, on CPU | $0.20/h (ml.c6i.xlarge) |
| [sagemaker-local-model](sagemaker-local-model/) | Your own model files (a folder or S3), on TEI | $0.20/h (ml.c6i.xlarge) |
| [sagemaker-several-models](sagemaker-several-models/) | A chat LLM and an embedder on one endpoint | $5.75/h (ml.g6.12xlarge) |
| [sagemaker-mig](sagemaker-mig/) | The same two models on MIG slices of a p4d | $25.25/h (ml.p4d.24xlarge) |
| [sagemaker-text-to-image](sagemaker-text-to-image/) | Text to image on SGLang | $25.25/h (ml.p4d.24xlarge) |
| [sagemaker-image-to-video](sagemaker-image-to-video/) | Image (and audio) to video on SGLang | $25.25/h (ml.p4d.24xlarge) |
| [sagemaker-own-ray-code](sagemaker-own-ray-code/) | Your own Ray Serve code, no model | $0.20/h (ml.c6i.xlarge) |
| [sagemaker-animate-character](sagemaker-animate-character/) | Your character in a person's place in a video, in your own container image (Wan-Animate-2) | $25.25/h (ml.p4d.24xlarge) |
| [bedrock-chat](bedrock-chat/) | A chat model that Amazon Bedrock serves | per token |
| [eks-llm](eks-llm/) | A chat LLM on your EKS cluster | your nodes |
| [eks-two-models](eks-two-models/) | Two deployments in one EKS namespace | your nodes |
| [eks-image-to-video](eks-image-to-video/) | LTX-2.5 image to video on SGLang beside Ray Serve, a p4d node a replica (gated; licence $10M revenue line) | your nodes (p4d) |
| [eks-text-to-video](eks-text-to-video/) | MiniMax-H3 text (or image) to video with audio on SGLang beside Ray Serve, a p4d node a replica, or one job over two over EFA (`[eks] nodes = 2`) | your nodes (p4d) |
| [ai-video-pipeline](ai-video-pipeline/) | A whole setup: MiniMax-H3's Ref2VA over two p4d nodes for clips, Qwen-Image-Edit on 4 GPUs for storyboard panels, and the skill that made films with them | your nodes (p4d) |
| [sagemaker-nemotron-retrieval](sagemaker-nemotron-retrieval/) | A retrieval stack: a multimodal embedder, a reranker and a document parser, one endpoint each (a [models] slot is never a Ray app, and all three are) | three endpoints |
| [eks-nemotron-retrieval](eks-nemotron-retrieval/) | The same three retrieval models on your EKS cluster, one deployment each | your nodes (p4d) |
| [eks-image-edit](eks-image-edit/) | Qwen-Image-Edit-2511 editing an image by an instruction, with up to 3 reference images, as your own Ray code (`task = "custom"`) over 4 GPUs of a p4d node | your nodes (p4d) |
| [eks-capacity-reservation](eks-capacity-reservation/) | A private EKS cluster whose GPU pools use your EC2 capacity reservation, and a chat LLM on it | your reservation, plus the cluster's ~$0.40/h |

## Video generation on EKS: measured

On p4d.24xlarge nodes (8 x A100 40 GB) of an EKS Auto Mode cluster, 2026-11-11. One [MiniMax-H3](eks-text-to-video/)
job: 15 s of 1344x768 video with audio, 10 steps; the second job after a deploy (the first is slower). Cost a job is
node-seconds against one node. All numbers: [`docs/spikes/bench/eks-sglang.json`](../docs/spikes/bench/eks-sglang.json)
(`nodes_layouts_efa`) and [the research doc](../docs/research/2026-11-11-ltx-multi-node-eks.md).

| Setup | Job | Speed | Cost a job |
|---|---|---|---|
| 1 node (Ulysses 8) | 199 s | 1x | 1x |
| 1 node, TP 8 | 204 s | 0.98x | 1.02x |
| 2 nodes, EFA (`[eks] nodes = 2`) | 110 s | 1.8x | 1.1x |
| 2 nodes, TCP | 261 s | 0.76x | 2.6x |
| 4 nodes, EFA (first job) | 570 s against 282 s | 0.5x | 8x |

- Many jobs: one replica (one node) ran 18 jobs an hour, two 35 (34.5 through Ray Serve, 2026-11-13, research
  `2026-11-13-ray-serve-video.md`). More replicas (`[scale] max`) is the way to more jobs an hour, and the cheaper one;
  `nodes = 2` is for one long job that must be faster.
- 4 nodes: the denoise still gets faster, but SGLang's VAE decode takes 479 s there.
- [LTX-2.5](eks-image-to-video/) (distilled, 8 steps) at 960x544 x 121 frames: 14.2-14.6 s a job through gpubox on
  one node (4.5 s of denoise), and 16 s on 1 or 2 nodes in the spike: a second node gains nothing.

## Projects: train, then serve

| Folder | What it does | About |
|---|---|---|
| [sagemaker-fine-tune](sagemaker-fine-tune/) | Fine-tune a classifier on committed data, gate it, serve it with `deploy --from-run` | $0.20/h run (ml.c5.xlarge), $0.20/h endpoint |
| [sagemaker-train-from-scratch](sagemaker-train-from-scratch/) | Train your own small network from scratch on SageMaker, gate it, serve it with `deploy --from-run` | $0.20/h run (ml.c5.xlarge), $0.20/h endpoint |
| [eks-train-from-scratch](eks-train-from-scratch/) | Train a small network from scratch with Ray Train on EKS, serve it on EKS | $0.38/h run node (m5.2xlarge), your nodes |

## Every setting

| Folder | Target |
|---|---|
| [sagemaker-all-settings](sagemaker-all-settings/) | `sagemaker`: every key and table, with its default, what it does and what it bills |
| [eks-all-settings](eks-all-settings/) | `eks`: the same, with `[eks]` in full |
| [training-all-settings](training-all-settings/) | `sagemaker-training` and `eks-training`: `[code]` and `[train]` |

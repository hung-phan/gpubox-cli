# Image to video with LTX-2.5 on EKS, on one p4d node

Deploys Lightricks' LTX-2.5 (its Diffusers repo, the distilled model) on SGLang in a namespace of your EKS cluster.
Each Ray Serve replica runs SGLang on all 8 GPUs of one p4d.24xlarge node: the same SGLang image and gpubox adapter
as on SageMaker; a job's result goes to your gpubox bucket. gpubox reaches the pod only through a port-forward on 127.0.0.1. On a `gpubox cluster create`
cluster, first hold its tunnel: `gpubox cluster tunnel -d <cluster ID> &`; `gpubox status -d <cluster ID>` prints
the context.

**Licence (LTX-2.x Community License):** free, commercial use included, only for an entity with less than $10M of
annual revenue. Above that, you need a paid Commercial Use Agreement from Lightricks for any use but non-commercial
testing. A service that lets others use the model must put the licence's use restrictions in its terms and give
users a copy of the licence. You, not gpubox, are the licensee: read
[LICENSE-2_x](https://github.com/Lightricks/LTX-2/blob/4f521619ae0029e8fbb64d555030c2b121a33b4f/LICENSE-2_x).

**Gated:** accept the terms on <https://huggingface.co/Lightricks/LTX-2.5-Diffusers> with your own Hugging Face
account (a separate gate from `Lightricks/LTX-2.5`), then `hf auth login` on this machine. gpubox stages the weights
from your login into your S3 bucket (S3 mode); the pod never gets your token.

```bash
cp -r examples/eks-image-to-video my-app && rm my-app/gpubox.toml
gpubox init Lightricks/LTX-2.5-Diffusers --on eks --context <ctx> -n <namespace> --instance-type p4d.24xlarge --dir my-app
cd my-app
```

Then copy `model_files` from `examples/eks-image-to-video/gpubox.toml` into `my-app/gpubox.toml`. It stages the
distilled pipeline only, the parts its `model_index.json` names (about 81 GB), and leaves out `transformer_full/`
(the dev model), the two latent upsamplers and the root LoRA. `transformer/` holds two shard sets of the same model
(4 and 8 shards) and `connectors/` a single file beside its shards: gpubox stages only the set each
`*.safetensors.index.json` names. `init` writes `task = "text-to-video"`; the job's `--image` makes it image to
video (the first frame).

```bash
gpubox bootstrap print --eks        # your admin applies it once: this deployment's Pod Identity role
gpubox plan                         # it reads the cluster; the eks-sglang-layout line says how SGLang splits the node
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --job --output clip.mp4 --image first-frame.png \
  --data '{"prompt": "The camera pushes in as the woman turns and smiles", "width": 960, "height": 544, "num_frames": 121}'
gpubox stop                         # the pod stops (replicas 0); the node goes when Karpenter frees it
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

Frames must be 8 x k + 1 (121 is 5 s at 24 fps); width and height divisible by 32. The job runs on every GPU
(FSDP over the 8 A100s holds the 38 GB DiT).

Cost: the plan shows none. The p4d.24xlarge node bills whole from the deploy until `gpubox stop` or `down` (about
$32.77/h on EC2 in us-east-1, plus the Auto Mode fee; on a capacity reservation you pay for the reservation
anyway), while its replica runs: `[scale]` sets the replicas, as an LLM's. Plus S3 storage for the staged weights.

Measured on one p4d: 14.2-14.6 s a job at 960x544 x 121 frames (8 steps, 4.5 s of denoise); the deploy took 21 min,
13 of them to stage 81 GB. A second node (`[eks] nodes = 2`) gains nothing for this short job (16 s on 1 or 2,
[measured](../README.md#video-generation-on-eks-measured)). For more jobs an hour, raise `[scale] max`.

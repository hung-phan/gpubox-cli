# Text to video with MiniMax-H3 on EKS, on one p4d node

Deploys MiniMax-H3's FL2VA pipeline (video with audio, from a prompt or a first frame) on SGLang in a namespace of
your EKS cluster, beside Ray Serve: each replica is one p4d.24xlarge node, SGLang on its 8 GPUs, with the same SGLang
image and gpubox adapter as on SageMaker. A job is one call that waits until its video is in your gpubox bucket
(`jobs/<id>/<job id>`); Serve queues jobs past one a replica. gpubox reaches it only through a port-forward on
127.0.0.1; a pod in the cluster POSTs to `gpubox-<id>-serve-svc.<namespace>.svc:8000`. On a `gpubox cluster create`
cluster, first hold its tunnel: `gpubox cluster tunnel -d <cluster ID> &`.

```bash
cp -r examples/eks-text-to-video my-app && rm my-app/gpubox.toml
gpubox init MiniMaxAI/MiniMax-H3 --on eks --context <ctx> -n <namespace> --instance-type p4d.24xlarge --dir my-app
cd my-app
```

Then copy `model_files` and `[engine_args] model_variant = "FL2VA"` from `examples/eks-text-to-video/gpubox.toml`
into `my-app/gpubox.toml`: they stage and run only the FL2VA pipeline (about 144 GB; text to video, or from a first
frame). The repo's root `model_index.json` is a diffusers modular pipeline that SGLang 0.5.22 can't load (it stops
`model_index.json._minimax_h3 must be an object`). `revision` is the commit this setup ran on; `init` pins the newest.

```bash
gpubox bootstrap print --eks        # your admin applies it once: this deployment's Pod Identity role
gpubox plan
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --job --output clip.mp4 \
  --data '{"prompt": "A red fox runs through fresh snow at dawn, cinematic.", "seed": 0,
  "extra": {"task": "t2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 15}}}'
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

A job takes minutes (about 13 s a denoise step on this node, as on SageMaker; `num_inference_steps` sets the steps): keep
`gpubox invoke --job` running until it ends, or add `"id": "<name>"` to the body and fetch it later with
`--data '{"id": "<name>"}'` (a job still queued when the call drops can be cancelled: if that says `failed` or
`job-gone`, submit it again). Measured at 10 steps: 199 s a job.

**More jobs an hour** (`[scale]`, as an LLM's): `preset = "auto"`, `min = 1`, `max = 2` runs a second replica on a
second node while jobs queue (34.5 jobs an hour on 2, measured); `min = 0` with `wake = "traffic"` scales to zero
after `idle_after`, and the first job then waits 7 to 14 min for a node.

**Two nodes** (`nodes = 2` in `[eks]`, opt-in): one job runs over two p4d nodes on EFA, 110 s against 199 s (1.8x
faster, 1.1x the node cost a job). Both nodes bill. A pod runs on each node; pod 0 serves the calls. The deploy fails
`efa-not-used` if NCCL fell back to TCP (slower than one node). The first job after the deploy is slower (162 s).
Two nodes run outside Ray as a StatefulSet; moving between one and two nodes needs `gpubox down` first.
For more jobs an hour, raise `[scale] max` instead ([measured](../README.md#video-generation-on-eks-measured)).

Cost: the plan shows none. Each replica's node bills whole while it runs (about $32.77/h on EC2 in us-east-1, plus
the Auto Mode fee), and the Ray head's small CPU node while deployed, plus S3 storage for the staged weights and the
jobs you keep.

# Put your own character into a video

[Wan-Animate-2](https://huggingface.co/Wan-AI/Wan2.2-Animate-2-14B) takes one picture of a character and one video of a
person, and gives back the video with the character in the person's place. It keeps the movement and the expression and
replaces who performs them. This example runs it on one `ml.p4d.24xlarge` in your account, behind your own container
image, and animates the gpubox mascot.

It is the example to read when gpubox's engines cannot run a model and you need your own image. Here the reason is
exact: this model's attention layer calls `flash_attn` and has no fallback, and `flash_attn` publishes no wheel for the
Python and torch that gpubox's Ray image carries. An own image picks its own Python, its own torch and a wheel that
matches, so nothing builds from source.

## What it costs, measured

`ml.p4d.24xlarge` bills about $25.25 an hour while a copy runs. The copy holds all 8 GPUs. Measured on
2026-12-02, with the 11 second driving video that `fetch.sh` downloads:

| | |
|---|---|
| the copy loads 50 GB of weights into 8 processes | 277 to 289 s |
| one 11 s result at 640x800, 10 steps | 139 s, 1.6 MB |
| the same at 480x640 | 132 s, 1.3 MB |
| the whole deploy, with the weights already staged | about 15 min |

Take the larger frame. It costs 5% more time and holds the character together, where 480x640 let the mascot's
colours wander in the last third. `demo/mascot.mp4` is the 640x800 result, and the frame of it in `demo/poster.jpg`
is what one looks like.

`idle = "on"` lets it scale to zero, and `warm_window = "6h"` is longer than any job, because a job dies with the
copy that runs it. A warm copy answers the next generation straight away, so make every video you want before you
let it go.

## Build and push the image

gpubox never builds or pushes an image. You run these, with the profile `gpubox config show` prints. `<account>` is the
account `gpubox bootstrap status --json` prints, and `<region>` is the deployment's region.

```sh
cd image/assets && ./fetch.sh && cd ..          # the driving video and the authors' own reference image
docker build --platform linux/amd64 -t animate-character:v1 .
aws ecr create-repository --repository-name gpubox/animate-character --region <region>
aws ecr get-login-password --region <region> \
  | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
docker tag animate-character:v1 <account>.dkr.ecr.<region>.amazonaws.com/gpubox/animate-character:v1
docker push <account>.dkr.ecr.<region>.amazonaws.com/gpubox/animate-character:v1
```

The image is about 10 GB. Then put that URI in `image` in `gpubox.toml`.

## Deploy it

```sh
gpubox plan --dir .
gpubox request deploy --dir .
```

The plan warns `image-shared-role` and `image-keep-digest`. Read both: your image runs as the one runtime role, and the
digest must stay in ECR while the deployment lives. Approve the deploy in your own terminal, then watch it:

```sh
gpubox events --dir . --follow
```

The first copy takes most of an hour: it pulls a 10 GB image and reads 50 GB of weights into 8 processes.
`startup_timeout = "60m"` allows for that.

## Make a video

One generation outlasts a reply, so the image uses the long-job protocol: `submit` answers at once with an id, `status`
reports on it, and `fetch` returns the mp4 in parts of 3 MiB.

```sh
gpubox invoke --dir . --data '{"op": "submit", "reference": "mascot"}'
gpubox invoke --dir . --data '{"op": "status", "id": "<id>", "wait": 50}'
gpubox invoke --dir . --data '{"op": "fetch", "id": "<id>", "part": 0}'
gpubox invoke --dir . --data '{"op": "delete", "id": "<id>"}'
```

`fetch` gives `base64`; join the parts in order and write the bytes to an mp4.

### What submit takes

| key | default | what it does |
|---|---|---|
| `reference` | `mascot` | which reference image in the image to animate: `mascot` or `kitten` |
| `reference_base64` | none | your own reference PNG instead, inline. SageMaker caps a request at 6 MB |
| `template` | `template` | which driving video in the image to copy the movement from |
| `width`, `height` | 640, 800 | the frame, at the size the authors tune for |
| `clip_len` | 37 | how many frames. At `fps` 16, 37 frames is about 2 seconds |
| `steps` | 10 | denoising steps. 10 is what the distilled checkpoint needs |
| `guide_scale` | 1.0 | 1.0 for the distilled checkpoint: it needs no guidance |
| `fps` | 16 | the frame rate of the written mp4 |
| `seed` | random | a number repeats a result |
| `prompt`, `prompt_ref` | the model's defaults | a list of strings, as the model's own demo passes |

A reference image works best when the character stands upright, faces the camera, and has its whole body in frame on a
plain background. `image/assets/mascot.png` is that shape.

`clip_len` is the window the model works in, not the length of the result: it animates the whole driving video, one
window at a time, and carries the end of each window into the next. That carry drifts, and the smaller the frame the
sooner. At 480x640 the mascot's colours started to wander after about 9 of the 11 seconds; at 640x800 they held, with
only faint speckle in the background. A long result needs the larger frame, more steps, or a driving video cut into
shorter pieces.

Your own driving video and reference image have to travel in the image: the container runs without egress, so it can
fetch nothing at call time, and a 6 MB request cannot carry a video. Put the files in `image/assets/` and build again.

## Tear it down

```sh
gpubox down --dir . --plan
gpubox request down --dir .
```

`down` deletes the staged weights and lists your image and its ECR repository without deleting either.

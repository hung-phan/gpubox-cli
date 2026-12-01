# Image editing with your own Ray code (EKS)

Edits an image by an instruction, with up to three reference images, on one p4d node of your EKS cluster. The model
is a 20B image-edit diffusion transformer; `task = "custom"`, so the app code is yours and this folder has it written.

```bash
cp -r examples/eks-image-edit my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen-Image-Edit-2511 --on eks --dir my-app
cd my-app
```

Then copy these from this folder's `gpubox.toml`, because `init` does not write them: `task = "custom"`, `gpus = 4`,
`[eks] context` and `namespace` (yours), `[eks.node_selector]`, `[invoke] accept = "image/png"`, and `[scale]`.

```bash
gpubox plan                                    # also writes gpubox.lock
gpubox deploy                                  # exits 3: it waits for your approval
gpubox approve                                 # shows the plan again: type yes
gpubox invoke --file examples/request.json --output out.png
gpubox down                                    # then gpubox approve
```

`examples/request.json` is the deploy's own smoke body: a 64x64 grey square at 4 steps, which answers in about 11 s.

## What `init` refuses, and why each fix is what it is

All four are plan-time. Reaching a plan that passes takes four edits; the deploy itself then succeeded first try.

1. `init ... --on eks` writes `task = "image-to-image"`, and plan stops with
   `preflight/task-refused: image-to-image has no catalog app yet`. That is deliberate: gpubox ships catalog apps
   only for tasks it has templates for. Setting `task = "custom"` is the supported path, not a workaround.
2. With one GPU, plan stops with `preflight/gpu-too-small: the model needs 86.58 GB and 1 A100 hold 42.95 GB`.
3. **`gpus` is a top-level key, not an `[eks]` one.** That refusal's fix text names it beside `[eks] node_selector`,
   and putting it in `[eks]` stops plan with `preflight/bad-config: unknown keys ['gpus'] in [eks]`.
4. `max = 1` on its own stops with `scale.min and scale.max go with preset = "auto" or "fixed", not "demo"`, so
   `[scale]` needs `preset = "auto"` as well.

## Why four GPUs, and why the load is ordered

The weights are 86.6 GB in bf16: the transformer alone is 40.9 GB and the text encoder 16.6 GB. Two A100s hold them
with nothing left for activations, so `gpus = 4`.

`app/deployment.py` shards one model across devices with accelerate's `device_map="auto"`, rather than placing whole
components with a pipeline-level `device_map="balanced"` — balanced puts the 40.9 GB transformer on one 42.95 GB card
and leaves about 2 GB. Two details in `load()` are load-bearing:

- **the transformer loads before the text encoder**, because `"auto"` maps against each GPU's *free* memory, so the
  text encoder then lands past the transformer instead of on top of it;
- **`pipe.vae.to("cuda:0")`, not `pipe.to(...)`**, because a pipeline holding a device-mapped component refuses to move.

`load()` itself takes about 15 s once the weights are on the node, so `idle = "on"` costs little here. The first
deploy is the slow part: staging 1324 files (57.7 GB) took 10 min, and the whole deploy 27 min after approval.

`requirements.txt` vendors only `diffusers` and `accelerate`; the image already has transformers and pillow. The
model card says to install diffusers from git, and that is not needed — `diffusers==0.43.0` from PyPI has the
pipeline this app imports.

`load()` imports `transformers` directly, and it is deliberately not listed, because the image provides it and
`requirements.txt` is for what the image lacks. One consequence is worth knowing: diffusers declares transformers
only as an optional extra, so nothing puts it in `gpubox.lock` at all — not as provided, not as vendored. If a future
image ever ships without it, or with a version that moved the class this app imports, that shows up as a 500
`load-failed` in `gpubox logs` when a copy starts, not as a `deps-conflict` at plan. Pinning it at the version the
image carries is what makes the lock record it, and costs nothing else.

## Steps are the only knob that buys time

A custom Ray app has no jobs path (`gpubox invoke --job` answers `invoke/no-jobs`), so **every call must finish
inside the invoke timeout, about 70 s.** Each reference image is folded into the denoising sequence, so one more
image raises the cost of every step. Budget roughly `5 s + steps x 2.6 s` per reference image beyond the first.

Measured at 832x480 output on 4 x A100 (one run, 2026-11-21):

| Request | Steps | Time |
|---|---|---|
| 1 image, 64x64 (the smoke) | 4 | 10.8 s |
| plate + 1 reference | 16 | 46.2 s |
| plate + 1 reference | 20 | 56.7 s |
| plate + 2 references | 10 | 47.7 s |
| plate + 2 references | 16 | 71.2 s — **cancelled at the timeout** |
| plate + 2 references, inputs pre-shrunk to 512 px | 16 | 71.2 s — no change: the pipeline resizes internally |
| plate + 2 references, output 704x400 | 16 | 68.2 s — resolution buys almost nothing |

So `app/deployment.py` defaults to 10 steps, which is the safe default for three images. Send
`num_inference_steps` per call to raise it when you send fewer.

## What it does well, and one thing it cannot do

Replacing a location while keeping the composition works first try, and matching source images by *geometry* rather
than by subject is what makes that work. Compositing a person into a scene from a photograph keeps the likeness at
10 steps.

**It cannot change a person's clothing without re-synthesising their face.** At 10 and 14 steps a tight portrait
collapses into flat illustration (fewer steps is not "closer to the input", it is unconverged); at 18 and 24 the
result is photographic but a different person. Changing a portrait's *background* is safe and leaves the face exact.

Cost: your own nodes. One p4d.24xlarge carries this deployment, and `[scale] max = 1` keeps it at one copy — a
second copy would load the same 58 GB onto the same node for no gain when panels are edited one at a time.

Every number here was measured on one real deployment and has not been re-checked since it was torn down.

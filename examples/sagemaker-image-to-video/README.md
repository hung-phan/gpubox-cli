# Image to video on SGLang (SageMaker)

Deploys an image-and-audio-to-video model on SGLang, on an ml.p4d.24xlarge. A video job runs on all 8 GPUs. This
setup made the clips of a short film (one 15 s clip a job).

```bash
cp -r examples/sagemaker-image-to-video my-app && rm my-app/gpubox.toml
gpubox init MiniMaxAI/MiniMax-H3 --instance-type ml.p4d.24xlarge --dir my-app
cd my-app
```

Then copy these keys from `examples/sagemaker-image-to-video/gpubox.toml` into `my-app/gpubox.toml`:
- `model_files` and `[engine_args] model_variant = "Ref2VA"`: stage and run only the Ref2VA pipeline of the repo.
- `warm_window = "10h"`: a film takes hours of jobs. A job is lost when the warm window ends.
- `revision`: the commit this setup ran on. `init` pins the newest one.

```bash
gpubox plan
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --job --output clip.mp4 --image hero.jpg --data '{"prompt": "The person in <Picture 1> walks into the snow", "seed": 0,
  "extra": {"task": "ref2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 15},
  "conditions": [{"type": "image", "uri": "gpubox:image:0", "role": "reference"}]}}'
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

Add `--audio sound.mp3` and `{"type": "audio", "uri": "gpubox:audio:0", "role": "reference"}` to give it sound.
`examples/jobs-ping.json` is the deploy's smoke request.

Cost: ml.p4d.24xlarge, $25.25/h, for the whole instance, up to the 10h warm window (about $253).

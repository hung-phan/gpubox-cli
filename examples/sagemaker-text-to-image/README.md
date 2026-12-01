# Text to image on SGLang (SageMaker)

Deploys a text-to-image model on SGLang, on an ml.p4d.24xlarge. You write no code. A call is a job: gpubox sends it,
waits, and writes the PNG. SGLang runs the model as replicas, one on each GPU, so 8 jobs can run at a time.

```bash
cp -r examples/sagemaker-text-to-image my-app && rm my-app/gpubox.toml
gpubox init Tongyi-MAI/Z-Image-Turbo --instance-type ml.p4d.24xlarge --dir my-app
cd my-app
gpubox plan                         # the layout line: how SGLang uses the GPUs
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --job --output hero.png \
  --data '{"prompt": "a lighthouse at dawn", "size": "1280x720", "num_inference_steps": 9, "guidance_scale": 0.0}'
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

`examples/jobs-ping.json` is the deploy's smoke request. This setup made the still images for a short film.

Cost: ml.p4d.24xlarge, $25.25/h, for the whole instance. It bills while a copy runs, up to the 4h warm window.

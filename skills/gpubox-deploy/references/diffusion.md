# Video and image generation

gpubox serves a Hub repo that makes videos or images from a prompt (or a video from an image) with SGLang on a GPU.
You write no code. A call is a job: gpubox sends it, waits while it runs, then reads the result.

## Which models
- A repo whose `model_index.json` names a pipeline SGLang runs itself. `init` writes `task = "text-to-video"`,
  `"image-to-video"` or `"text-to-image"`.
- Plan refuses the others, each with a fix to relay:
  - `engine-not-for-model`: SGLang has no pipeline for it, or cannot load its files.
  - `sglang-quantized`: a quantized checkpoint. Use the unquantized repo.
  - `sglang-needs-overlay`: SGLang would download a second repo at start.
  - `sglang-component-not-staged`: a part the model index names has no files.
- `sglang-settings-by-family`: SGLang picks the model's settings by its family. If outputs look wrong, set
  `[engine_args] model_id` to the base model's name.

## A model SGLang refuses
Plan's `engine-not-for-model` fix says to serve it as your own code. A repo with a `model_index.json` (a diffusers
one) then runs like this:
1. Run `gpubox init <org/name> --custom --dir <new dir> --json`. The refused `init` left a folder: use another
   `--dir`, or delete that one. Above the first `[table]` in `gpubox.toml`, set `instance_type = "ml.g6.xlarge"`
   (a small model), or a GPU type with more memory.
2. In `app/deployment.py`, `load(weights)` builds the pipeline from the `weights` folder (`GPUBOX_WEIGHTS`), in half
   precision, on the GPU: `AutoPipelineForText2Image.from_pretrained(weights, torch_dtype=torch.float16,
   variant="fp16").to("cuda")`. `predict` runs it on the prompt in `call.doc`, at one fixed size, and returns
   `Reply(png_bytes, "image/png")`.
3. Under `[invoke]`, set `accept = "image/png"`. Rewrite `examples/request.json` as a body `predict` answers.
4. Stage one precision with `model_files` ([Write the app](write-the-app.md)). The default stages every precision
   and checkpoint the repo holds, which can need a type that costs ten times more.
5. In `requirements.txt`, pin only what the image lacks: the diffusers package and `accelerate`.
6. Then follow Deploy in SKILL.md. Call it as any Ray app ([Calling](calling.md)).

## Deploy
1. Run `gpubox init <org/name> --json`, then follow Deploy in SKILL.md.
2. One copy holds the whole instance (on EKS, one pod a node: [EKS](eks.md)). The `layout:` line says how SGLang
   uses the GPUs. A video job runs on every GPU. Image replicas on the fewest GPUs holding the model fill the
   instance. `gpus = N` sets one replica's GPUs (one job). Over nodes: [Video nodes](benchmark.md#video-nodes).
3. For faster jobs, name a type with more GPUs in `instance_type`.
4. SageMaker: one instance (`jobs-one-instance`). EKS, one node: Ray Serve runs one job a replica, `[scale]` min to
   max replicas, a node each. At min 0 the first job waits 7-14 min. Pods in the cluster: relay `eks-sglang-serve`.
5. Plan's memory messages:
   - `sglang-offload`: the model does not fit on the GPUs and runs slower from the instance's memory. Name a type
     with more GPU memory.
   - `model-too-large`: no type holds it, or `[engine_args] performance_mode` is `"speed"` or `"manual"`, which
     keep it all on the GPUs. Relay its fix.
   - `headroom-too-small`: `"speed"` or `"manual"` leaves too little GPU memory beside the weights for the job.
     Set `[engine_args] performance_mode = "auto"` (or `"memory"`), or name a type with more GPU memory.

## Call it
1. Make a video: `gpubox invoke --dir <dir> --job --output video.mp4 --data '{"prompt": "...", "num_frames": 25}' --json`.
   It submits the job, waits, writes the result (MP4 or PNG) to a new `--output` file (`--force` replaces one), then
   removes the job. The person can also run it on the deployment's `gpubox ui` page ([Calling](calling.md)).
2. To give the model input files, add `--image photo.png` (JPEG or PNG), `--video input.mp4` (MP4 or WebM) or
   `--audio song.wav` (WAV, MP3, FLAC, OGG or M4A). Repeat each flag for more files. Send at most 16 files and
   4.4 MiB together. The deployment fetches no URL: send every file this way.
3. The fields: `prompt`, `negative_prompt`, `size` (`"1280x704"`) or `width` and `height`, `seconds`, `num_frames`,
   `fps`, `seed`, `num_inference_steps`, `guidance_scale` and `task_type`. An image deployment refuses `seconds`,
   `num_frames`, `fps` and images.
4. A field only this model takes goes in `extra`: `{"prompt": "...", "extra": {"<field>": <value>}}`. Read the
   model card for its request shape. Where it wants a file, write `"gpubox:image:0"`, `"gpubox:video:0"` or
   `"gpubox:audio:0"` (the first file of that flag, and `:1` is the second). gpubox puts the file's path there. Name
   every video and audio in `extra`. The first image is SGLang's input image unless `extra` names it. gpubox
   refuses a path or a URL anywhere in `extra`. It also refuses SGLang's own fields for files, outputs and extra
   arguments.
5. Some models take a request shape the fields in 3 do not fit: a nested object, or its own name for the kind of
   job. The engine then refuses a field in 3 and says so. Do not translate it: put that model's whole shape in
   `extra` and send the engine's own names, nested as the model card nests them. One measured example follows. The
   model refused `num_frames` and `seconds` and ignored `task_type`. It took its duration, its edge and its kind of
   job in one object instead:
   `{"prompt": "...", "num_inference_steps": 10, "extra": {"task": "<its own>", "target": {"duration_seconds": 4, "short_edge": 480, "aspect_ratio": "16:9", "fps": 12}}}`.
   Relay each refusal to the person as it comes. Each one names the field and its allowed values. A few calls of a
   few seconds find the shape, and none of them starts the job.
6. Keep `gpubox invoke --job` running until it ends: in the background, or with your longest tool timeout. A job
   is lost when its copy stops, restarts or scales in, or the warm window ends. Set `warm_window` longer than the
   job, and any hold at least as long as the job.
   `gpubox invoke --job --json` reports it as `job_s` (plan has no estimate).
7. It prints `job <id> submitted` and the line that fetches it. If the command stops before the job ends (Ctrl-C, a
   timeout, 4 hours), do not submit again: run that line, the same command with `--data '{"id": "<job id>"}'`. The
   deployment keeps a result for an hour, unless its copy is replaced. EKS, one node: one call holds the job
   (`"id"` names it). A queued one can die with it. On `failed` or `job-gone`, submit again.
8. Its errors:
   - `busy`: as many jobs as the `jobs:` line allows are waiting or running. Send again when one ends.
   - `job-gone`: the copy restarted, or the job ended over an hour ago or was removed. Submit it again.
   - `job-failed`: relay its message. If it ran out of GPU memory, send fewer frames or a smaller size, or name a
     type with more GPU memory.
   - `bad-request`: fix the body as the message says.
   - `job-incomplete`: the parts did not add up. Fetch it again (step 6).
   - `no-jobs`: the deployment is not a video or image one. Call it without `--job`.
   - Warning `job-not-deleted`: the result is written. The copy removes the job within an hour.
   - `zero-copies`, `waking`, `model-loading`: as for any call ([Calling](calling.md)).
9. Model loaded? `gpubox invoke --dir <dir> --data '{"op": "ping"}' --json` (EKS, one node: `gpubox status`).

## Settings
`[engine_args]` takes `model_variant`, `model_id`, `performance_mode` (`"auto"`, `"speed"`, `"memory"` or
`"manual"`), `use_fsdp_inference`, `ulysses_degree`, `ring_degree` and `enable_cfg_parallel` (`true`: the two
guidance passes run at once, each on half the GPUs, with no effect on a distilled model). Leave them unset unless a
plan message or the model card asks. The `placement:` line says which parts sit on the GPUs.

Ring attention (`ring_degree` above 1) runs only with FlashAttention. It runs on A100, H100 and other sm80 to sm90
GPUs, and for a head dim of 32 to 256 in steps of 32. Otherwise plan splits the replica Ulysses only (fewer GPUs
each, the rest as replicas, and the card's reason says "no ring kernel"). A `ring_degree` you set yourself is refused (`ring-unsupported`,
before any GPU bills) with the fix: remove it, or set `gpus` so the heads split without a ring.

## Speed settings
Each can change the outputs. Plan refuses each (`eval-gate-required`) until the person accepts that: plan and
deploy with `--accept-quality-risk`, and the card shows it. Compare a job's outputs before and after, or run their eval.
- `enable_torch_compile` (`true`): compiles the model. It can make every job slower (on p4d with `cache_dit`, an
  8-step image took 86 s, not 5 s). Time two jobs before and after. Keep it only if the second job is faster.
- `attention_backend`: an SGLang attention backend by name (`"fa3"`, say). SGLang picks one if unset.
- `cache_dit` (`true`): Cache-DiT reuses work between steps. It can help a job with many steps. One job asks for it
  with `"enable_cache_dit": true` in its `extra`. Plan refuses `cache_dit_config` (`sglang-cache-dit-config`).

```toml
[engine_args]
enable_torch_compile = true
cache_dit = true
```

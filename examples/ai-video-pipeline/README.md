# An AI video pipeline: two deployments that make a short film

This is a whole working setup, not one model: a **video** deployment and an **images** deployment on the same EKS
cluster, plus the skill (`.claude/skills/make-movie/`) that drove them for weeks of real films.

[`demo/gpubox-promo.mp4`](demo/gpubox-promo.mp4) is 30 s made with this example and nothing else: the story in
`stories/gpubox-promo.json`, the gpubox logo as the one reference image, one p4d.24xlarge node.

| | Folder | Model | Shape |
|---|---|---|---|
| video | [`video/`](video/) | `MiniMaxAI/MiniMax-H3`, Ref2VA pipeline | one clip at a time over **two** p4d.24xlarge nodes (16 A100s, EFA) |
| images | [`images/`](images/) | `Qwen/Qwen-Image-Edit-2511` | one copy on **4 of 8** A100s of a p4d node, scales to zero |

The video model turns reference photographs into a clip with sound. The images model edits a photograph, which is
what puts a real person's face into a storyboard panel. A text-to-image model cannot do that, and that is why the
pipeline has two halves.

Both need a cluster with p4d.24xlarge capacity. `gpubox cluster create` makes one; `gpubox status -d <cluster ID>`
prints the context to put in each `gpubox.toml`, and `gpubox cluster tunnel -d <cluster ID> &` holds the tunnel
gpubox reaches the pods through.

## Bring it up

Each folder is its own deployment, so copy and init each one. Keep them in sibling directories.

```bash
cp -r examples/ai-video-pipeline/video my-video && rm my-video/gpubox.toml
gpubox init MiniMaxAI/MiniMax-H3 --on eks --context <ctx> -n <namespace> --instance-type p4d.24xlarge --dir my-video

cp -r examples/ai-video-pipeline/images my-images && rm my-images/gpubox.toml
gpubox init Qwen/Qwen-Image-Edit-2511 --on eks --custom --context <ctx> -n <namespace> \
  --instance-type p4d.24xlarge --dir my-images
```

`init` writes neither setup's whole config. Copy these across from the examples:

**video** — `model_files`, `[engine_args] model_variant = "Ref2VA"`, `[eks] nodes = 2`. The repo is 498 GB and does
not fit; the filter stages the Ref2VA pipeline only, about 144 GB. Without `model_variant` the root pipeline loads
and fails with `model_index.json._minimax_h3 must be an object`.

**images** — `gpus = 4` (top level, **not** in `[eks]`), `[scale] preset = "auto"` with `max = 1`, and
`app/deployment.py` with `requirements.txt`. The transformer's weights are 40.9 GB, which does not fit one 40 GB
A100, so the app shards it with accelerate `device_map="auto"`, loads it **before** the 16.6 GB text encoder so
"auto" sees the filled GPUs, and pins the VAE to `cuda:0`. Two copies would each load 58 GB onto the same node for
no gain on one-at-a-time panels.

```bash
gpubox bootstrap print --eks     # your admin applies it once per deployment: its Pod Identity role
gpubox plan --dir my-video       # reads the cluster; eks-sglang-layout says how SGLang splits the nodes
gpubox deploy --dir my-video     # exits 3, waits for approval; gpubox approve, then type yes
gpubox invoke --dir my-video --data '{"op": "ping"}' --json      # loaded?
```

## Making a film

The order that worked, and why each step exists:

1. **Write the story as JSON**: scenes, each with its dialogue, its shot and its characters.
2. **Make a portrait per character** with the images deployment. One photograph of a face, reused in every clip,
   is what keeps a character the same person from shot to shot.
3. **Make a hero frame per scene** with the images deployment: the storyboard panel, with the character's face
   edited into it.
4. **Make one clip per scene** with the video deployment: `gpubox invoke --job`, passing the portraits, the scene's
   hero frame and the previous clip's last frame as references.
5. **Edit with ffmpeg**: normalise each clip, crossfade, one colour grade over the whole film, an optional music
   bed ducked under the dialogue.

`.claude/skills/make-movie/SKILL.md` holds what this cost in GPU hours to learn, and is worth reading before the first job: a
reference photograph beats any amount of prompt wording; a face turned away and unlit does not come back; the model
pillarboxes about one clip in ten and animates the bars open over the first seconds, which fools a single-frame
check; and what each failure in the logs actually means.

## The scripts

`scripts/` is the pipeline that drove the two deployments. Each reads the story JSON, which names its own
deployment directories (`app_dir` for video, `image_app_dir` for images), so nothing in them is wired to one
machine:

| Script | What it does |
|---|---|
| `movie.py` | the whole film: one `gpubox invoke --job` a scene, keeping clips already on disk, then the ffmpeg edit |
| `plates.py` | a new story's location plates, by editing old ones (the image model conditions on an image, so it cannot invent a location from text) |
| `film.sh` | runs `movie.py` and retries while the endpoint is busy, which resumes rather than redoing work |
| `promo_overlay.py` | burns command captions over a finished cut and adds a title card from the logo (the model renders text in a frame as gibberish, so text goes on afterwards) |

`movie.py --storyboard` makes the panels on the images deployment. The project's two older board scripts are not
here: they drove a text-to-image endpoint, which this setup replaced, and they POST a prompt with no input image,
which the image-edit app refuses. Replacing that endpoint is the reason the pipeline has an images half at all: only
an edit model puts a real person's face into a panel.

```bash
uv run --no-project --with imageio-ffmpeg python scripts/movie.py stories/<name>.json
```

One story is here, `stories/gpubox-promo.json`, the one that made [`demo/gpubox-promo.mp4`](demo/gpubox-promo.mp4):
five 6 s shots of the gpubox mascot, one reference image and no location plates, so it is the smallest complete
example of the format. The other films' stories are not here, because a story is the author's own work. The format is
in `.claude/skills/make-movie/SKILL.md` under "Writing the story". A story needs `scenes`, `out_dir`, `app_dir` and,
for plates, `image_app_dir`; `plates.py` also reads `plate_from` and `storyboard`.

The promo was made on one node (`[eks] nodes = 1`), which is the cheaper shape for a handful of short clips: a 6 s
clip costs about 226 s of GPU on two nodes against 500-766 s for a 10-15 s clip, and one node is about 1.73x two.

## What it costs and how long it takes

Measured on this setup, on p4d.24xlarge nodes of an EKS Auto Mode cluster, with one reference image, default steps,
a 15 s clip at short edge 768, output 1344x768 at 24 fps:

| Where | Time a clip |
|---|---|
| SageMaker, one node | 24.9 min |
| EKS, one node | 15.05 min |
| EKS, two nodes over EFA | **8.69 min** |

Two nodes are 1.73x one node, and 2.86x the SageMaker path. Quote those for that shape only: a 4 s 480p 10-step
text-to-video clip is 145 s and is not comparable. With `nodes = 2` it is one clip at a time, and `[scale] max`
does not apply to the multi-node path.

So a 14-clip film is about two hours of video GPU time. The nodes bill whole while their replicas run (about
$32.77/h each on EC2 in us-east-1, plus the Auto Mode fee), so `gpubox stop` between sessions, and `gpubox down`
when the film is finished. The images deployment scales to zero on its own. Add S3 storage for 144 GB of video
weights and 58 GB of image weights.

Staging the weights is the slow part of a first deploy, and a second deploy of the same revision reuses them.

**Licence:** both model cards say `license: other`. You, not gpubox, are the licensee: read the terms on
<https://huggingface.co/MiniMaxAI/MiniMax-H3> and <https://huggingface.co/Qwen/Qwen-Image-Edit-2511> before you
serve either model to anyone.

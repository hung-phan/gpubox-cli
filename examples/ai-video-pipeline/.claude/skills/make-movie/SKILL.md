---
name: make-movie
description: Make a short film or music video (1-5 min, live-action or animated, with dialogue, sound and music) in a project that drives gpubox, with MiniMax-H3 on gpubox and EKS. Use when the user asks for a video, film, short, music video or scene from a story or idea, or to resume, re-edit or extend one. Covers writing the story JSON, character portraits, the driver script, the H3 deployment and its gotchas. Not for deploying a different model (use gpubox-deploy).
---

# make-movie

> **Where this came from.** This skill is a record of one project that drives gpubox: it made short films with
> MiniMax-H3's Ref2VA pipeline on an EKS cluster, over several weeks. It sits in the example it came from, at `.claude/skills/make-movie/`, so a copy of this folder is a
> project Claude Code loads it in because what it learned about the model costs real GPU hours to learn again.
>
> It is **not** a gpubox skill, and gpubox does not install it. `scripts/movie.py`, `stories/` and the storyboard
> flow belong to that project, not to gpubox. Read it for the model's behaviour, the prompt format
> (`references/prompt-format.md`) and the cluster gotchas. For deploying anything with gpubox, the skill is
> `skills/gpubox-deploy/`.

One command makes a film from a story file:

```bash
uv run --no-project --with imageio-ffmpeg python scripts/movie.py stories/<name>.json
```

It checks the deployment is serving, makes one 15 s clip per scene (`gpubox invoke --job`, Ref2VA, with the
portraits, the scene's storyboard hero frame and the previous frame as references), keeps clips already on
disk (rerun to resume), then edits with ffmpeg: per-clip loudness -16 LUFS, crossfades, one color grade, an
optional single music bed ducked under dialogue, final -14 LUFS.

Run it in the background (`run_in_background`) and watch its output: **a clip takes about 8.7 min** on the
two-node deployment. Measured over the 14 clips of *The Last Train Home* (8-15 s each, one shot per clip):
**270-518 s per clip, 6 min 32 s average, 1 h 40 m wall clock** from first clip to final cut.

There are no example story files in `stories/` — write the JSON from the rules below. `scripts/movie.py`
reads these keys: `app_dir`, `image_app_dir`, `out_dir`, `title`, `style`, `characters` (each with `name`,
`desc`, `portrait`, optional `keep`), `scenes`, `storyboard`, `transitions`, optional `music_bed`.

## The flow
1. **Story.** Turn the person's idea into `stories/<name>.json` (rules below).
2. **Cast.** One portrait per character (see Portraits).
3. **Storyboard.** Write one prompt per scene in the story's `"storyboard"` list: an **empty location
   plate, no people** (setting, layout, props, lighting). Plates with people pull in strangers' faces, and a
   text-to-image model ignores face descriptions anyway. Then run `movie.py stories/<name>.json --storyboard`:
   it makes every missing `<out_dir>/heroNN.jpg` on the image endpoint and writes `<out_dir>/storyboard.html`
   (cast, plates, scene text). Give the person that page.
   **There is no text-to-image endpoint any more** (see The cluster): Qwen-Image-Edit conditions on an input
   image, so it edits a plate but cannot invent one from nothing. 35 plates already exist under `out/` for the
   four written stories. A brand-new location needs either a deliberate text-to-image deploy again, or a plate
   edited out of an existing one.
4. **Approval of the board.** Change the story or frames until the person is happy. Only then spend GPU
   time: a fix is cheap now and expensive later.
5. **Film.** Run `movie.py stories/<name>.json` (no flag). Each scene's references, in `<Picture N>`
   order: the portraits, its hero frame (setting, composition, lighting), then the previous clip's last
   frame if a slot is left (4 images max, so with 3 characters the hero frame wins).

## Before you run
1. **Deployment.** `gpubox status --dir video --json`. `state` must be `serving`. If it
   is not, run `gpubox start --dir video --json` and give the person the approve
   line (gpubox-deploy skill rules: only the person approves; plans expire after 30 min). A `start` ends on a
   `smoke` succeeded event, not `ready`.
   Measured on the 2-node EFA node group: **`stop` 40 s**, **`start` 11 min 36 s** (node group scale-up,
   weights copy, model load, smoke). A fresh `deploy` is longer — the weights stage from scratch.
   **Do not stop and start in quick succession.** The scale-in is still in flight, and EC2 will not reuse a
   terminating instance, so a start brings up two *new* p4d alongside the two still draining — four p4d
   billing at once, briefly. If you expect to need it again within ~15 min, leave it serving.
2. **Time and money.** ~8.7 min per clip. **`[eks] nodes = 2` does not scale to zero**: the pair bills while
   it is up (~$49/h; read the current rate from `gpubox plan`), whether or not a job is running, so wall-clock
   serving time is the cost, not the clip count. A 20-scene film is ~2.9 h ≈ $140. Tell the person before a
   full run, and file the `stop` as soon as the film is done.
   **An idle cluster is not free.** `scaled-to-zero` only zeroes the GPU replicas; the image app's Ray head keeps
   a CPU node alive indefinitely. Components, at us-east-1 on-demand **list prices — re-check before quoting
   these to anyone, they are not read from the account**:
   | | rate | why it is up |
   |---|---|---|
   (Rates are written without a dollar sign on purpose: a `$0` in this file gets eaten by the skill loader's
   argument substitution.)
   | `c6a.xlarge` | ~USD 0.153/h | the image app's Ray head |
   | `c6a.large` | ~USD 0.077/h | second CPU-pool node |
   | `c6g.large` | ~USD 0.068/h | Auto Mode system node (CoreDNS lives here) |
   | EKS control plane | ~USD 0.10/h | the cluster itself |
   So ~**USD 0.40/h (~290/mo)** while the image app merely exists. `gpubox down` on the image app lets the CPU
   pool consolidate (`WhenEmptyOrUnderutilized`, 5 min) and drops it to ~**USD 0.17/h (~123/mo)** — the system
   node plus control plane, which only deleting the cluster clears. Downing the image app also puts both
   CoreDNS replicas back on the single system node (see Cluster DNS).
3. **Portraits.** One image per character (at most 3; 4 images in all with the plate/previous frames), on a
   **plain grey background** (Ref2VA copies a portrait's background into scenes). For the person's own photo,
   crop tightly to head and shoulders. For others, edit one out of a photo on our image endpoint:
   `gpubox invoke --dir images --output <png> --data '{"prompt": "Replace the background with a
   plain neutral grey seamless studio backdrop and frame the subject chest-up.", "images": ["<base64>"],
   "num_inference_steps": 30, "seed": N}'`. If outfits change during the story (years pass, a wedding), set
   the character's `"keep": "face and hair"` and write clothes in each scene.

## The reference photograph beats the prompt
This cost two full takes of a 31-shot film. **H3 copies a character's clothing out of their portrait**, not out
of the scene text. Judy's references show a blue sleeveless dress; every one of 31 shots said "sharply cut
black trouser suit" and `keep` was "face, glasses and hair"; she rendered in the dress through most of the
film and in dark clothing only where the framing happened to resemble her photos. A film whose reference and
prompt disagree about costume changes costume mid-story.
- **And you cannot fix the reference.** Qwen-Image-Edit re-synthesises the face whenever it is asked to change
  clothing on a tight portrait. Tried at 10, 14, 18 and 24 steps: 10 and 14 collapse into flat vector
  illustration (too few steps does not mean "closer to the input", it means unconverged), 18 and 24 are
  photographic but a different woman. The person who owns the face said "that doesn't look like my wife".
- **So write what the photograph shows.** Describe the character in the clothes they are actually wearing, set
  `keep` to include the garment, and let reference and prompt agree. For this film that also improved the
  story: she is not a tuxedoed professional, she is his wife who came straight from her life to get him back.
- Changing a portrait's **background** is safe — that does not trigger a face rebuild. `ref_hung.jpg` (food
  court replaced with plain grey) kept his face, glasses, moustache and striped shirt exactly.

## "Face turned away and unlit" does not work
The defence against H3 inventing bad stranger faces was to write every guard as "his face turned away from
camera and unlit". It rendered fully lit uniformed officers in peaked caps with clear faces. This model
follows a **described photographic condition**, not a prohibition - the same reason `negative_prompt` is inert
on Z-Image/Qwen (`guidance_scale: 0.0`, no CFG). Say instead: "lit hard from directly behind by a work light
so that he reads only as a solid black silhouette with no face and no visible features." Untested as of
2026-11-21: the take that would have proven it was stopped.

## Space and pause (said twice by the person, so it matters)
"The clip is a bit rush... even though it is an action scene, you need to give space and pause at the right
moment." The fix is **not** a longer clip - it is **fewer physical beats per take, with the stillness written
in as its own sentence**. H3 fills whatever time it is given, so a pause must be stated or it invents business.
A 13 s clip with six beats (lunge, strip the rifle, two elbows, ride down, recover the weapon) reads rushed at
any length; the same 15 s with one exchange and then "it is over, and she stands there a moment with the rifle
in her hands and her lip opening, breathing" reads calm and brutal. Put the pauses before violence (the wide
that establishes the room), after it (the held aftermath), at the reload, and before a door.
Count beats, not words: `len(scene.split('. '))` after the hold boilerplate is a decent proxy.

## Plates when there is no text-to-image endpoint
Z-Image-Turbo is gone and Qwen-Image-Edit cannot invent a location from text, but it **can replace one
wholesale**. `scripts/plates.py` reads `story["plate_from"]` (one source image per plate) and tells Qwen to
"Completely replace the location in this image... Keep only the camera's composition and sense of depth."
15 of 15 plates landed first time with no strangers and nothing of the source surviving - better than any
text-to-image run (3 of 35 plates needed re-cutting on the Ghibli shorts).
- **Match the source by geometry, not subject.** Train interior -> casino salon (long symmetrical interior),
  station platform -> basement corridor (one-point perspective), lantern macro -> casings in a puddle (macro),
  cafe terrace -> casino steps at dawn. The model holds composition far more readily than content.
- A plate can be made from **a person's own photo**: Hung's portrait became "one colour photograph of a man
  lying face up on a dark bar counter", so the photo Judy holds in the film is really him. Best shot in it.
- ~45 s per plate at 20 steps, 1280x720.

## The cluster
**Live: `<cluster>`** (deployment `<cluster id>`), created 2026-11-19 after the first cluster was
torn down. On it:
| | dir | deployment | state |
|---|---|---|---|
| video | `video/` | `minimax-h3-d5b66f` | serving, `[eks] nodes = 2` |
| images | `images/` | `qwen-image-edit-2511-8e887c` | see below |

**Z-Image-Turbo is gone.** Downed cleanly on 2026-11-20 (`deleted 8, leftovers 0, billable 0`) and replaced by
Qwen-Image-Edit-2511, because the point of the image endpoint became putting the person's *own* face into
storyboard panels, which a text-to-image model cannot do. The cost of that swap is the plates (see Storyboard).

**`gpubox forget -d <id>` ignores `-d` and forgets every record that is not deployed.** Asked to forget just
`z-image-turbo-4e67d8`, it answered `forgotten: [qwen-image-edit-2511-8e7111, z-image-turbo-4e67d8]`, taking
an app that was `initialized` with a deploy awaiting approval. Nothing leaks in AWS (forget refuses anything
still up) but the record and its pending approval die, and then `plan` on that folder fails
`preflight/bad-config: <id> has no app directory in the index`. **So: never run `forget` while another app is
initialized-but-not-deployed.** Recovering means `gpubox init` into a *fresh* dir (the old folder stays
unusable — gpubox keys off the index, not the file) and copying `app/deployment.py`, `requirements.txt`,
`examples/request.json` and the `gpubox.toml` settings across. `forget` also leaves the folders on disk,
despite the gpubox-deploy skill describing it as taking "the folders no record names".

To rebuild from nothing: `gpubox cluster create` (~19 min, needs approval — **never** run it unless
the person asks, it bills until deleted), then `gpubox init` + `gpubox deploy` each app. H3 restages
144 GB (~30 min) and Qwen 58 GB. What each app carries:
| | MiniMax-H3 | Qwen-Image-Edit-2511 |
|---|---|---|
| `revision` | `0919fb684102ef115126612f3fbb84d1027e7317` | `6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9` |
| `task` | `image-to-video` | `custom` (no catalog app for `image-to-image` yet) |
| `model_files` | `["*.json", "*.txt", "Ref2VA/*", "LICENSE"]` | (all, 58 GB) |
| `[engine_args]` | `model_variant = "Ref2VA"` | — |
| `[eks] nodes` / `gpus` | `nodes = 2` | `gpus = 4` (top-level, **not** in `[eks]`) |
| `[scale]` | — | `preset = "auto"`, `max = 1` |
| `[eks.node_selector]` | `"node.kubernetes.io/instance-type" = "p4d.24xlarge"` | same |
Plus `idle = "on"`, `warm_window = "4h"`, `target = "eks"`, and the cluster's ARN as `[eks] context`.

It runs in us-east-1, account <account-id>, on p4d.24xlarge out of capacity reservation
`<capacity-reservation>` (still live, 29 slots). A cluster reports its own idle rate:
`gpubox status -d <cluster> --json` → `usd_per_hour` (0.3975 with three small nodes up).

**Creating a cluster is Elastic-IP-limited.** A gpubox cluster needs one EIP per AZ, and this account sits at
the us-east-1 default of 5, with 3 held by an unrelated stack and 2 by this cluster's own NAT
gateways. So a *second* cluster cannot be created while this one exists, and deleting this one frees exactly
the 2 needed for a fresh 2-AZ cluster (gpubox degrades to two AZs when IPs are short rather than failing).
If a film is wanted after the cluster is gone, budget ~19 min to create it plus the full weights restage.

- **Video**: `video/`, deployment `minimax-h3-d5b66f`, `[eks] nodes = 2` — one job
  spans both nodes over EFA, 16 A100s. Measured on the same clip and seed: SageMaker 24.9 min → EKS 1 node
  15.05 min → **EKS 2 nodes 8.69 min** (1.73x over one node, 2.86x end to end) — ref2va, 15 s, short_edge
  768, 1 reference image, default steps, output 1344x768 24fps. **Verified a four-card number**: the run's
  logs show 16 channels on each of `NET/Libfabric/0..3/GDRDMA` with zero `prov_errno 4126`, so all four EFA
  cards carried traffic and there is nothing to re-measure. Quote these numbers for this shape only; a 4 s
  480p 10-step t2va clip is 145.2 s and is not comparable. To check any future run cheaply:
  `grep -oE 'via NET/Libfabric/[0-9]+/[A-Za-z]+' <log> | sort | uniq -c` — four groups is healthy, one group
  (index 0 only) means EFA is degraded to a single card. Do not set
  `ulysses_degree`/`ring_degree`; gpubox picks the split and refuses hand-set values. With `nodes = 2` it is
  one clip at a time — `[scale] max` does not apply to the multi-node path.
- **Images**: `images/`, deployment `qwen-image-edit-2511-8e887c`, one replica on 4 of a p4d's 8
  A100s. It **does** scale to zero. Its own code is in `app/deployment.py`: `load()` shards the 20B transformer
  with accelerate `device_map="auto"` (40.9 GB of weights does not fit one 40 GB A100, so a whole-component
  `device_map="balanced"` OOMs), loads it *before* the 16.6 GB text encoder so "auto" sees the filled GPUs, and
  pins the VAE to `cuda:0`. Request: `{"prompt", "images": [base64, ...] (max 3), "seed",
  "num_inference_steps" (default 30, max 60), "true_cfg_scale", "size": "WxH"}` → a PNG. Deps: `diffusers`
  and `accelerate` vendored, `transformers==5.19.0` and `pillow==13.0.0` already in the Ray CUDA image.
  No per-image timing measured yet.
  Its predecessor Z-Image-Turbo did 17.1 s per 1280x720 image on 8 one-GPU replicas, for scale.
- **H3 pillarboxes clips at random, and the bars are animated.** Content ends up centred in the 1344x768
  frame behind flat grey (125,125,125) bars. It hit 3 of 35 clips across four films with identical 1280x720
  plates and identical `target`, so it is model-side randomness, not config. Two shapes:
  - **Whole clip** (*Last Train* clip 11: ~896x768 of content, bars for its full 10 s).
  - **Only the opening** (*Last Train* clip 1, *Market* clip 1): the model animates the frame *open*, bars
    shrinking 384 -> 262 -> 100 -> 0 px over the first 2-3 s. **This is the one that fools you**: sample a clip
    4 s in and it reads perfectly clean.
  **How to detect it.** The bars are grey, not black, so `cropdetect` never finds them (it reports
  `crop=1344:768:0:0`). Sample edge columns for near-uniform mid-grey (`max-min < 12` and mean in 90..170 down
  the column), and sample **the first 2.5 s densely** (0.1, 0.3, 0.6, 1, 1.6, 2.4 s) as well as every 2 s after.
  Never judge it from one pixel: a single sample inside a crossfade reads a *blend* of the previous clip and the
  bar, which looks like content and gives a false pass.
  **How to repair it, free and with no GPU.** A barred opening: re-encode from past the bars
  (`-ss 3.2`, losing 2-3 s of a 10 s shot). A fully barred clip: crop to the content, crop that to 16:9 and
  scale back (`crop=896:512:192:128,scale=1344:768:flags=lanczos`) — on clip 11 this read *better* than the
  original, turning a wide into a medium that matched the film's other shots. Keep the original as
  `clipNN_pillarboxed.mp4`.
  **Then clear the stale intermediate.** `edit()` caches a normalised copy per clip and skips it
  `if not n.exists()`, so a re-cut silently reuses the *old* `norm_clipNN.mp4` and the defect survives with no
  error. Delete `<out_dir>/norm_clipNN.mp4` for every clip you replaced. Re-cut by calling `movie.edit()`
  directly — **do not** re-run `movie.py`, whose `generate()` preflight wants the deployment serving and would
  start a stopped endpoint.
- **EFA is working** only when the pod log says `NET/OFI Selected provider is efa`. `Using network Libfabric`
  is **not** proof — libfabric also runs over the tcp provider, so that line appears either way. The
  proof that it is working *across* nodes is a cross-node channel line in rank 0's log, e.g.
  `Channel 00/0 : 0[0] -> 8[0] [send] via NET/Libfabric/0/GDRDMA` (rank 0 to rank 8, GPUDirect RDMA),
  alongside `Assigned NET plugin Libfabric to comm`. Fully healthy on p4d is **all four cards**: 12 channels
  each via `NET/Libfabric/0..3/GDRDMA`. Only card 0 working means the security group gotcha below.
- **EFA needs a self-referencing security group rule in BOTH directions.** EFA's RDMA traffic carries **no IP
  header**, so a `0.0.0.0/0` egress rule does not permit it — the rule must reference the security group
  itself. The symptom is libfabric `prov_errno 4126`, "Unresponsive receiver (reachable by EFA device but
  handshake failed)", with card 0 fine and cards 1-3 dead (card 0 sits in the EKS cluster SG, which adds both
  self rules itself; the others are in the gpubox FrameSg alone). Fixed on this cluster by adding the missing
  self-referencing **egress** rule to FrameSg, and gpubox's CDK now declares it, so a fresh cluster is fine.
- **`failed to initialize DCGM: error connecting to nv-hostengine` is a real gpubox bug, not noise.** The
  `eks-node-monitoring-agent` chart (v1.7.7) gives its `dcgm-server` pod exactly one toleration,
  `nvidia.com/gpu`, so it **cannot schedule** onto a gpubox GPU node, which is also tainted
  `gpubox/pool=gpu:NoSchedule`. No `dcgm-server` → no `nv-hostengine` → `AcceleratedHardwareReady=False`
  with reason `DCGMError`, and no GPU fault is ever detected. Fixed in gpubox `42ecbb5c`
  (`dcgmAgent.tolerations: [{operator: Exists}]`), so new clusters are fine.
  **An existing cluster does not get the fix from a redeploy** — a deploy only creates add-ons that are
  *missing*. It needs one write, which is the person's to run (agent must not call AWS):
  ```
  aws eks update-addon --cluster-name <cluster> --addon-name eks-node-monitoring-agent \
    --configuration-values '{"dcgmAgent":{"tolerations":[{"operator":"Exists"}]}}'
  ```
  Then `AcceleratedHardwareReady` goes True within a minute or two; verify with
  `kubectl get pods -n kube-system -l k8s-app=dcgm-server -o wide` (one pod per GPU node).
  **Do this before a long film run**: with it, a GPU that dies mid-run sets the condition and you can see it;
  without it the run keeps the bad GPU silently. A separate, earlier cause of `DCGMError` on AL2023 was a
  full 20 GiB root disk (`DiskPressure`), already fixed by the 254 GiB + RAID0 launch template.
- **The two pools fail opposite ways, which matters for long runs.** `[eks] nodes > 1` puts video on the EFA
  **managed node group**, where `DCGMError` and some real GPU faults have **no repair action** — a bad GPU is
  kept, and a 2.9 h film could render 20 clips off it. One-node apps (the image app) land on the **Auto Mode**
  `gpubox-gpu` pool, whose repair is reason-blind: any `AcceleratedHardwareReady=False` replaces the node
  after 10 min, un-overridable. For 17 s image jobs that is what you want; for video it means **check GPU
  health before a long run**, because nothing else will.
- **Ignore `NCCL WARN NET/OFI GIN only supports RDMA write`** (from `nccl_ofi_gin_init`, once per rank). A
  newer NCCL-OFI feature probes for a capability p4d's EFA generation lacks and falls back to the standard
  Libfabric path, which is the GDRDMA line above. Not a failure; do not chase it.
- **Node image matters.** A multi-node deployment now gets its own **AL2023 managed node group**, not the
  Auto Mode Karpenter pool: Auto Mode's Bottlerocket image is what leaves the EFA interface unconfigured.
  Verified on real p4d hardware: AL2023 nodes come up **`NetworkingReady True` / `NetworkingIsReady`**, with
  card 0 efa + 3 efa-only, `nvidia.com/gpu 8` and `vpc.amazonaws.com/efa 4`. The node group takes ~2 min 41 s
  to come up. If you see a GPU node with `NetworkingReady=False` / `InterfaceNotUp`, it is a
  Bottlerocket node from an older gpubox build — **redeploy** (a plain `start` of an old deployment is not
  enough) to move onto AL2023.
  That condition is **cosmetic for the EFA data path**: a Bottlerocket run was later shown to have carried
  channels on all four cards with no handshake errors. The reason to be on AL2023 is that the condition
  triggers node auto-repair (see below), not that it costs EFA bandwidth. So do not expect a redeploy to make
  clips faster.
- **Cluster DNS.** This cluster originally had **no CoreDNS at all** — Auto Mode serves DNS to its own nodes
  internally, outside the Kubernetes API, so nothing noticed until an AL2023 managed-node-group node joined
  and its pods could resolve nothing. The `coredns` and `eks-pod-identity-agent` add-ons are now installed
  (kube-dns Service at 172.20.0.10, which is what the kubelet already writes into every pod's resolv.conf),
  and a multi-node deploy installs them itself. If pods on a managed node group fail with DNS errors, check
  `kubectl -n kube-system get deploy coredns` before blaming the model. Without `eks-pod-identity-agent` the
  **weights copy cannot authenticate** — it shows up as a container-role connect timeout, not as a
  credentials error.
  CoreDNS can only land where its tolerations allow: the add-on tolerates `CriticalAddonsOnly` and the
  control-plane taint, but every gpubox node is tainted `gpubox/pool`, so without an added toleration both
  replicas pile onto the one Auto Mode system node. gpubox now tolerates `gpubox/pool=cpu` and spreads on
  hostname — deliberately **not** the GPU pool, since a `stop` scales that to 0 and would evict DNS.
  That spread only applies at scheduling time and gpubox will not restart a shared `kube-system` Deployment
  as a deploy side effect (correctly). So after a quiet period both replicas sit on the one system node, and
  re-spreading them is **ours** to do: once the CPU node exists, `kubectl -n kube-system rollout restart
  deploy/coredns` rolls one at a time under the add-on's `maxUnavailable=1` PDB. Only worth it before a long
  multi-node run, and ask first — it briefly halves cluster DNS capacity, and the cluster may be shared.
- **Multi-node inputs need gpubox >= 0.c8b588e** (`Jobs.fanout` copies conditioning files to peer pods).
  Older builds handed SGLang a path only rank 0 could see, and the job deadlocked silently with all 16 GPUs
  at 0%. `--output-path` is still pod-local, which has not bitten Ref2VA video but would if a non-rank-0 pod
  ever wrote the output.
- **The 30-minute repair window is gone** on AL2023, because the node no longer reports anything unhealthy.
  Historical note, in case you meet an old Bottlerocket node: Auto Mode auto-repair replaces a node whose
  `NetworkingReady` has been `False` for 30 min, deleting pods with minimal grace and ignoring
  PodDisruptionBudgets, and it cannot be switched off on Auto Mode (`nodeRepairConfigOverrides` is managed
  node groups only, `karpenter.sh/do-not-repair` is self-managed Karpenter v1.15+ only). On such a node only
  the ">20% of the nodepool unhealthy" brake held it back — check with
  `kubectl get events -A --field-selector reason=NodeRepairBlocked`. On AL2023 none of this applies, so
  jobs longer than 30 min (4-node, higher resolution) are safe.
- **Capacity.** GPU nodes come from reservation `<capacity-reservation>`: p4d.24xlarge in us-east-1b, 29 slots
  total, `InstanceMatchCriteria=targeted`. About 20 are held by other teams' long-running instances
  (`genex-p4d-*`, `fzzh-qu-*`), so roughly 9 are free — enough for a 2-node film run, but check before
  assuming. An insufficient-capacity error on the second node usually means the reservation, not a bug.
- To read the cluster: `gpubox cluster tunnel -d cluster-3cc88a` in the background, then
  `kubectl --kubeconfig ~/.gpubox/kubeconfig --context <cluster arn> ...`. `KUBECONFIG` alone leaves kubectl
  pointed at localhost:8080, and a shell variable holding the whole command does not work — inline it.

## The H3 model
- The full repo (498 GB) does not fit. Stage one pipeline: `model_files = ["*.json", "*.txt", "Ref2VA/*",
  "LICENSE"]` and `[engine_args] model_variant = "Ref2VA"` (144 GB). The root pipeline fails
  (`model_index.json._minimax_h3 must be an object`). `FL2VA` is the other variant: exact first/last
  keyframes, no character references.
- Request body (`extra` is passed to SGLang): `{"prompt", "seed", "num_inference_steps": N, "extra": {"task":
  "ref2va", "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 15, "fps": 24},
  "conditions": [{"type": "image", "uri": "gpubox:image:0", "role": "reference"}, ...]}}`.
  The contract, mapped by exhausting the refusals — everything H3 reads lives in `extra`:
  - `task` is `ref2va` (needs >= 1 condition), `fl2va` (`"role": "keyframe", "frame_index": 0`, exact
    first/last frames) or `t2va` (text only, no conditions).
  - **`task_type` is a dead end for this model, whatever you set.** gpubox validates it against the model
    card's vocabulary (`TI2V`) and then sends it nowhere the engine reads, so `task_type: TI2V` passes gpubox
    and still fails with "task is required". Put the task in `extra`.
  - `target` is required and must be an object. Use `short_edge` (integer) + `aspect_ratio`, **not**
    `width`/`height`. `duration_seconds` must be **4 to 15 inclusive**. `fps` goes here too.
  - `num_frames` and `seconds` are not supported — H3 derives the temporal shape from `duration_seconds`.
  - `num_inference_steps` works as a **top-level** field, not inside `extra`.
- **Two confirmed speed levers** if 8.7 min/clip is too slow: fewer `num_inference_steps`, and a smaller
  `short_edge`. Both are accepted by the engine; neither has been quality-checked for films, so try one clip
  before committing a whole run.
- `--video` (MP4/WebM) and `--audio` (WAV/MP3) arrive as `gpubox:video:N` / `gpubox:audio:N`; every file must
  be named in `extra`. Limits: 16 files, 4.4 MiB raw together.
- **Prompt format: read [references/prompt-format.md](references/prompt-format.md) before writing prompts.**
  It is distilled from the model's own guides. The headline: Ref2VA is *full-reference mode*, whose main field
  is **`detailed_description`** with **six sections** (`subject_definitions`, `summary`, `retention_analysis`,
  `detailed_description`, `overall_soundscape`, `non_diegetic_music`).
  `integrated_multimodal_description` is the T2VA field name and is **wrong** for our deployment —
  everything written before 2026-11-20 used it with only three sections.
  Three high-value specifics from that file:
  - **Declare the location as a `<Subject>` with named features** (table, shutters, fan, lamp) and mark it
    `fully_preserved` in `retention_analysis`. A plate called only "the location plate" gives the model
    nothing to hold, which is likely a cause of the room drifting.
  - **`non_diegetic_music: N/A`** is the documented way to ask for diegetic sound only.
  - `detailed_description` wants **350-500 words**; the guide says a single shot does *not* justify a short
    one. That is descriptive detail about one continuous action — not more plot events per clip.
- SGLang prints no progress or denoise output on the EKS path, so a running clip looks identical to a hung
  one. Judge it by elapsed time against the 8.7 min baseline.
- A copy that failed to start blocks redeploys (health check fails in 1 s): file `gpubox down`, then deploy
  fresh. `plan-changed` means it scaled to zero since the plan — plan again.

## Writing the story (what made the films good)
- **Plot, not mood.** Write a beat map first: hook, escalation, turn, climax, payoff. Join beats with "but"
  or "therefore", never "and then". Start in the middle of the action; no scenery-only scenes.
- **ONE SHOT PER CLIP. Never put a cut inside a clip.** This is the single biggest quality lever found so
  far. H3 *does* obey an internal `[Shot 2]` cut — and **re-invents the room when it does**. A 12 s two-shot
  clip passed through four different kitchens; another rendered **two of the same grandmother** side by side.
  Nothing feels coherent when no scene holds its space. So: one continuous action, one camera position, and
  put this in every prompt verbatim —
  "ONE SINGLE CONTINUOUS SHOT with no cuts and no change of location. The camera stays in one position. The
  room, the furniture and the light stay exactly as in the location plate for every second of the shot and
  never change."
  Cuts belong **between** clips, in the edit, where the plate controls each new space.
- **Keep clips short: 5-8 s.** Long clips give the model room to drift; short ones hold. It is also far
  cheaper — **a 6 s clip costs 226 s of GPU against 500-766 s for 10-15 s clips.** Tell the story in more,
  shorter clips (16 x 6-8 s beat 8 x 10-15 s decisively).
- **One character per clip wherever possible.** Two or three portraits invite duplication, and they push the
  location plate down to `<Picture 3>`/`<Picture 4>` where it loses authority. With one character the plate
  is `<Picture 2>` and the room holds. Give a two-character beat its own clip only when the joke needs both.
- **Share plates with `"plates"`** (1-based, one entry per scene): several clips in the same location point at
  the *same* `heroNN.jpg`, so the room matches across the cut instead of being re-imagined each time.
- **~80-105 words per clip**, naming framing, the one continuous action, and a sound cue. Write stillness
  explicitly ("static", "held", "does not move again"). Name visible causes, not moods ("tears, slumped
  shoulders", not "sad"). Plant details that pay off later.
- **Dialogue**: quoted, about 6 words or fewer per line, one speaker per shot. H3 lip-syncs it and may
  burn in a subtitle.
- **Characters**: write `<Name>` in scenes (the script maps it to `<Subject N>` / `<Picture N>`). A scene's
  references are only the characters it tags, so tag at most 3 per scene (describe a 4th in words). Keep
  each `desc` to 3-6 fixed attributes (hair, outfit, prop); never "the same character".
- **Comedy** worked best: a clear goal, a running gag, set-up then payoff, a gong/sting on each gag.
- **Transitions**: set `"transitions"` (one per cut, into scene 2..N): `match` (same moment: 0.3 s dissolve,
  and the previous frame outranks the plate as a reference), `dissolve` (same day/place, 0.8 s), `black` (time
  or place jump, 1.2 s fade through black). Plan them with the story; a uniform crossfade looks like a glitch.
- **Style** is global: keep look changes (before/after an event) in words like "the look follows each scene",
  not a fixed palette, or scene 1 gets the wrong weather.
- **Music: do not let H3 generate it. Omit `score` entirely.** Then the prompt asks for diegetic sound only
  — the characters' voices and the sounds of the location — and music is laid over the finished cut
  afterwards, where it is one continuous track under your control. Per-clip generated music varies between
  clips and seams at every join; `score` text is kept only for the rare case you want in-clip music.
  Write the scenes' `Sound:` cues diegetic too: a pot, chopsticks, a purr, a laptop chime — **no comic
  gongs, stings or pizzicato**, which are score, not room sound.
  `soundscape` stays (fan hum, scooters, boiling pot) — that is environment and exactly what you want.
  To add music at the end, set `music_bed` to an audio file; the edit loops it under the whole film, ducked
  under dialogue via `sidechaincompress`, and masters to -14 LUFS.
- **Do not chain clip audio (`audio_chain: false`, the right default for dialogue).** The script can pass the
  previous clip's last 10 s as `<Audio 1>` to continue a score, but that file is the *whole mix* — dialogue
  and effects included — so H3 bleeds the last scene's speech into the next one. It also roughly **doubles
  job time: 12.9 min per clip measured against 8.7 min without it.** Only consider it if a film has no
  dialogue and you want in-clip music to run continuously.

## When done
Show the person a few frames (tile with ffmpeg `select=...,tile=4x1`), give the output path, and **file the
stop at once** — `gpubox down --dir video` (or `stop`), then give them the
approve line. The two-node pair bills until they approve it.

# Own images

Set `image = "<account>.dkr.ecr.<region>.amazonaws.com/gpubox/<name>:<tag>"` in `gpubox.toml` to run the person's own
container image instead of gpubox's engines. gpubox never builds, pushes or deletes an image.
`gpubox init --image <uri> [--model <hub-id>] --dir <dir>` writes that file (no `app/`). `gpubox deploy --image <uri>`
runs it first and then plans. gpubox accepts an AWS Deep Learning Container image outside its lock by digest only
(`image-needs-digest` for a tag). It is unsupported: gpubox reads nothing of it, so relay `image-unsupported` verbatim.
Plan refuses gpubox's own engine images as `image` (`image-is-an-engine`): use `engine` instead.

- Your own image must be in the account's `gpubox/*` ECR repositories, in the deployment's region
  (`image-foreign-repo`, `image-wrong-region`). The account's gpubox stack must be bootstrap 0.10.0-draft or newer
  (`image-needs-bootstrap`: an admin updates it with the command `gpubox bootstrap print` gives). An AWS DLC needs only a
  digest, in the deployment's region, and no new bootstrap. The image must be linux/amd64 (`image-not-amd64`).
- gpubox does not create the ECR repository. A missing one fails plan with `image-not-found`
  (`RepositoryNotFoundException`). A missing tag or digest gives the same code (`ImageNotFoundException`): push the
  image again. The person runs these 4 steps (you never call AWS: ask them, and give them the lines). `<account>` is
  the account that `gpubox bootstrap status --json` prints. `<region>` is the deployment's region. `<name>` and `<tag>` are in `image`:
  1. `aws ecr create-repository --repository-name gpubox/<name> --region <region>`
  2. `aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin
     <account>.dkr.ecr.<region>.amazonaws.com`
  3. `docker tag <local-image> <account>.dkr.ecr.<region>.amazonaws.com/gpubox/<name>:<tag>`
  4. `docker push <account>.dkr.ecr.<region>.amazonaws.com/gpubox/<name>:<tag>`

  They use the profile that `gpubox config show` lists (`--profile <profile>` on the `aws` lines). Step 1 is done once
  per name. Then run plan again.
- The person's image may use other routes (for example `/predict` and `/health`). SageMaker calls only `/ping` and
  `/invocations` on port 8080, and `gpubox invoke` reaches only `/invocations` on SageMaker. Ask the person before you
  change their image. Then do one of these:
  - Add `/ping` and `/invocations` as aliases of the existing handlers, and make `serve` start the server.
  - Or put a thin wrapper image on top of theirs that listens on 8080 and forwards the two routes.

  Test the new image with `docker run` and `curl` on both routes before the person pushes it.
- Plan pins the digest the tag points to, and the Model runs that digest. A new push to the same tag changes the
  plan: approval of the earlier plan fails `plan-changed`. Plan and deploy again (a new approval).
- Relay every `image-*` warning verbatim. SageMaker expects this container contract:
  1. It listens on port 8080 and answers `/ping` and `/invocations`.
  2. `docker run <image> serve` starts it (an ENTRYPOINT, or a `serve` on its PATH).
  3. It runs as root, and tini is not supported.

  Plan reads the image config best effort and warns on each miss (`image-no-entrypoint`, `image-port`,
  `image-non-root`, `image-tini`). A GPU image needs a CUDA hint gpubox can read. If not, set `gpu_ami`
  (`image-needs-gpu-ami`) to one AWS lists for the instance's family (plan's fix names it). Name a GPU type in
  `instance_type`: plan picks only CPU types. Do not bundle NVIDIA drivers in the image: the instance's AMI brings them.
- Readiness: `/ping` answers 200 only once `/invocations` can answer, and each call answers within 60 s. While the
  image still loads behind an early `/ping`, `/invocations` must answer `{"error": "loading"}`, and the smoke waits
  (up to its deadline). On deploy, the smoke posts `[invoke]`'s example, else `{}`, which must get a 2xx.
  `init --image` writes a generic `examples/request.json` (`{"inputs": "Hello, world"}`). Before the deploy, make it a
  request the image answers, from its README or the person. If nobody knows it, keep it: the smoke's error says what
  the image wants. For a slow image pull or load, raise `startup_timeout` (60 s to 1 h).
- The network is isolated by default (a v 3 file). The container gets `GPUBOX_MODEL_ID` and `GPUBOX_REVISION`. When
  `model` is set, the weights are at `GPUBOX_WEIGHTS`. It is `/opt/ml/model` normally, but another path when `[code]`
  names a dir (then the bundle is at `/opt/ml/model`). `[env]` is plain text, so put no secrets in it. It can set
  `SAGEMAKER_*` names for an image (never gpubox's own names or the security settings). Never bake secrets into the image.
- Residual risk, said whole (`image-shared-role`): the image runs as the stack's runtime role (`gpubox-runtime`, ending
  in `-<region>` outside us-east-1). Its code can:
  - read every gpubox app's weights, bundles and deps in this account's bucket
  - pull every `gpubox/*` image (other apps' code)
  - with network open, write to any SageMaker log group in the account. So it could forge lines in another
    deployment's logs, which `gpubox logs` relays.

  Isolated, it has no egress, but it could return what it reads in a reply. Deploy only images the person trusts.
- `gpus` in `gpubox.toml` (v 3, an own image, a Ray app or vLLM) is how many of the instance's GPUs one copy
  reserves: a whole number, or `"all"`. An own image needs a GPU type named in `instance_type`. Unset, gpubox runs one
  copy per GPU. The instance bills whole either way: on ml.p4d.24xlarge `gpus = "all"` is one copy on all 8 GPUs. Plan refuses `gpus` on TEI
  (`gpus-not-for-engine`: it runs on one GPU), on a CPU type (`gpus-on-cpu`), and above the type's GPU count
  (`too-many-gpus`). The model must fit the reserved GPUs together, or plan says `model-too-large`.
  Your code must spread the model over the reserved GPUs (for example `device_map="auto"`). gpubox's task templates
  load the model on one GPU.
- Long jobs (work that takes longer than one reply, 60 s): copy the protocol of gpubox's own video and image
  deployments. `/invocations` takes a JSON object with `op`:
  1. `submit` answers at once with the job's `id` (429 when too many jobs wait).
  2. The image runs the job in the background.
  3. `status` (`id`, and `wait`: up to 50 s to hold the reply until the job ends) answers `running`, `done` or
     `failed`. Once done, it gives the result's `parts` and `bytes`.
  4. `fetch` (`id`, `part`) answers one part of the result as base64, 4 MiB at most, so each reply stays under 6 MB.
  5. `delete` (`id`) removes the job and its result.

  An unknown `id` answers 404. `gpubox invoke --job` drives only gpubox's SGLang deployments. With this protocol, the
  person's own client drives the image (or send each `op` with `gpubox invoke --data`). With more than one copy, a
  status call may reach another copy. Set `gpus = "all"` (one copy holds the node) and keep `max` at 1, or keep job
  state in S3. The job dies if the deployment stops, or when `warm_window` ends: set `warm_window` longer than the
  job.
- Keep the pinned digest in ECR while the deployment exists (`image-keep-digest`): every copy start pulls it again,
  a wake from 0 copies too. An ECR lifecycle rule that expires untagged images must not take it once the tag moves.
- `gpubox down` lists the image and its repository in its receipt and deletes neither. ECR storage is $0.10 per
  GB-month.

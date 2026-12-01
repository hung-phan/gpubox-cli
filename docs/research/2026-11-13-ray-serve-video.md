# Ray Serve for SGLang video jobs on EKS (spike, 2026-11-13)

The human, after the `[scale]` copies work: "for video to autoscale, is there sth we can do", then "in production,
having a pod scale like that and do routing would be inefficient too. how do we normally scale, can we use ray for
it". Today the copies of an SGLang diffusion app are a StatefulSet. They never autoscale. A caller reaches each copy
by its own `kubectl port-forward`, and a caller inside the cluster has to try each copy itself
(`docs/product-decisions.md`, 2026-11-11).

This spike tests Ray Serve on EKS for that. It uses the stack gpubox already runs for LLMs: RayService, Serve
autoscaling, the KubeRay autoscaler and Karpenter. It sets `max_ongoing_requests = 1` a replica, puts the result in
S3 under the job ID, and maps `[scale]` onto Serve's autoscaling. Evidence: `docs/spikes/bench/eks-sglang.json`, section
`ray_serve_video`.

## Answer first

**Yes — Ray Serve gives the copies what they lack, and the one change it demands is that a job stays inside its HTTP
request.** Measured on a gpubox-made private EKS cluster with MiniMax-H3 on p4d.24xlarge:

- **No new image.** The pinned SGLang DLC has no Ray, and Ray refuses a Python-version mismatch. So one image with
  both would have to serve the head too (a 38.8 GB build). The recipe is two lines and resolves cleanly. It wasn't
  needed: the Ray container and the `sglang` container share one worker pod, both already pinned in the lock.
- **One Serve replica owns a node's 8 GPUs** (`"num_gpus": 8` from SGLang, one replica a pod through a custom Ray
  resource). It holds the `sglang` container that the StatefulSet already renders, unchanged but for its port.
- **`max_ongoing_requests = 1` queues and routes**: 4 jobs at once on 2 replicas took exactly 2 each, 417 s wall,
  **34.5 jobs/h against today's 34.7**. That is the same throughput with no client-side router. A replica that never
  ran the job answered `status`/`fetch`/`delete` out of S3.
- **It autoscales**: a queued job made the KubeRay autoscaler add a worker pod in ~55 s. That pod served 6.6 min
  later on a warm node (the weights plus SGLang's 300 s). With a cold node and its images it took 10-14 min. With no traffic
  Serve dropped the replica after 120 s and KubeRay removed the idle pod exactly 300 s after that. `[scale]`'s
  existing mapping did all of it, with no new knob.
- **One address**: a pod in the cluster POSTs to the Serve Service and is done.
- **Not for `[eks] nodes > 1`**: a replica across two nodes is unproven and messy. Keep the StatefulSet there.

## 1. The image: Ray and SGLang in one place

**The pinned SGLang DLC has no Ray.** Read inside the image gpubox pins
(`sglang@sha256:a06e65cab2acbc14fbede521a8b2939a3504849ae7fe2c6e6526810d6967daad`, lock entry `sglang`, SGLang
0.5.22): `python3 -c "import ray"` is `ModuleNotFoundError`, Python is 3.12.15, torch 2.14.1+cu130, and `sglang`
0.5.22 lives at `/sgl-workspace/sglang/python`. `boto3` 1.43.114 *is* there.

**gpubox's RayService needs Ray 2.59.0 on Python 3.13** (`ray-cpu` and `ray-cuda`,
`src/gpubox/engines.lock.json`, and `render.RAY_VERSION`), or 2.58.0 for the LLM image `ray-llm`. Ruling 34: every node
runs the head's Ray. Ray enforces more than that: `ray/_private/utils.py:check_version_info` raises when the Ray
version differs **or** the Python version differs, down to the patch level by default
(`python_version_match_level` default `patch`). So a py3.12 worker cannot join a py3.13 `ray-cpu` head: one image has
to serve head and workers.

**The smallest way to one image with both** is two lines on top of the pinned digest:

```Dockerfile
FROM public.ecr.aws/deep-learning-containers/sglang@sha256:a06e65cab2acbc14fbede521a8b2939a3504849ae7fe2c6e6526810d6967daad
RUN pip install --no-cache-dir "ray[serve]==2.59.0"
```

`pip install --dry-run --report` in that image resolves with **10 new packages and no change to anything installed**.
The new packages are ray 2.59.0, ray-haproxy 2.8.25, aiohttp-cors, colorful, httptools, mmh3, opencensus,
opencensus-context, opentelemetry-exporter-prometheus and smart_open. Ray's ranges already accept torch, pydantic
2.14.1, protobuf 7.36.2, grpcio 1.84.0, fastapi 0.143.2 and numpy 2.3.5. The built image is 38.8 GB against the base's 38.6 GB (the
Ray layer is about 200 MB). Ray runs in it: Ray 2.59.0 on Python 3.12.15 started a local Serve app and served
requests (section 3). gpubox would have to mirror it to the user's ECR, as it already mirrors Ray aarch64.

**But the spike did not need it.** A Ray worker *pod* can hold two containers. The first is the Ray container on a
pinned Ray image (Ray 2.59.0, py3.13). The second is the `sglang` container on the pinned SGLang DLC, exactly as the
StatefulSet renders it. The two containers share the pod's network namespace and the weights volume. Nothing is built or mirrored, both images are
already in the lock, and the two Pythons never meet. That is the shape measured below. (The run used the image
gpubox renders for a GPU app, `ray-cuda`. Since that container owns no GPU, `ray-cpu` would do and would pull less.)

## 2. The shape: one replica, one node's 8 GPUs

Three shapes were on the table. The GPUs can only belong to a container that asks for `nvidia.com/gpu: 8`, so what
differs is where `sglang serve` runs:

| Shape | What it needs | New code |
|---|---|---|
| **a. In-process** (the replica imports SGLang) | the combined image | SGLang's diffusion server is a server, not a library gpubox calls. The gpubox adapter already drives it over HTTP, so this throws the adapter away and gains nothing |
| **b. A child process the replica starts** | the combined image (head too: Ray refuses a Python mismatch), so a build and an ECR mirror | the adapter's `main()` minus its HTTP server, inside a Serve deployment |
| **c. A second container in the same pod** (measured) | nothing new: both images are in the lock | a Serve deployment that calls 127.0.0.1 and one render change |

**c is the one best setup.** The Ray worker pod holds the `ray-worker` container (the pinned Ray image, 2 CPU, no
GPU, `NVIDIA_VISIBLE_DEVICES=void`). It also holds the `sglang` container that gpubox's StatefulSet already renders.
That container has `nvidia.com/gpu: 8`, 72 CPU, 864Gi, the adapter as PID 1, the same `[engine_args]` env, the same
weights init container and `/dev/shm`. It moves over as it is, with one change. The adapter listens on **8080**,
because Serve owns 8000 in that pod. One replica per pod comes from a custom Ray resource (`rayStartParams.resources` plus
`ray_actor_options={"resources": {"sglang_node": 1}}`), which matches the `max_replicas_per_node: 1` gpubox already
renders.

**One trap, found the hard way.** The custom resource in `rayStartParams` must carry its own pair of quotes —
`resources: '"{\"sglang_node\": 1}"'`. Ray's KubeRay autoscaler drops the first and last character and the
backslashes before it parses the JSON (`ray/autoscaler/_private/kuberay/autoscaling_config.py:545`). With the plain
`'{"sglang_node": 1}'` the autoscaler container crash-loops on `JSONDecodeError: Extra data` and the head pod never
becomes ready. The error only shows in the head's `autoscaler` container log.

The replica's own `__init__` polls the adapter's `/ping` until SGLang has loaded. Serve routes nothing to a replica
before its constructor returns, so this *is* the replica's readiness. `check_health` fails the replica when the
engine stops answering. The spike's whole app is 120 lines
(the spike's `deployment.py`, in the session's scratch). KubeRay 1.7.0 accepted the two-container worker group
(`kubectl apply --dry-run=server`, then the real run below).

The manifest is gpubox's own. The spike rendered a RayService with `gpubox plan` for a Ray app on the same cluster.
It also rendered a StatefulSet with `gpubox plan` for the SGLang app. It then took the StatefulSet's `sglang`
container, its weights init container, its `model`/`tmp`/`dshm` volumes, its node selector, tolerations and
ServiceAccount. Those all went into the RayService's worker group (the spike's `patch.py`). Everything else — the head, the autoscaler options
(`version: v2`, `idleTimeoutSeconds: 300`), `enableInTreeAutoscaling`, the Serve config with `[scale]`'s
`autoscaling_config` — is exactly what gpubox renders today.

## 3. Queueing and routing: `max_ongoing_requests = 1`

**The crux, measured on real Ray 2.59.0 (no Kubernetes, loopback only, `WORK_S=5`,
the spike's `serve_semantics.py`):** `max_ongoing_requests = 1` queues and routes **only while the job
is inside the request**.

| Handler | 4 calls on 2 replicas | Wall | Per replica |
|---|---|---|---|
| the work inside the request (blocking) | started at 0.01, 0.02, **5.33, 5.33** s | 10.33 s | 2 and 2 |
| the work detached (a thread, and the call returns at once) | all 4 answered by 0.02 s | 0.02 s | 2 and 2 |

Blocking is what the human asked for: Serve's router holds call 3 and 4 until a replica frees, then sends each to the
free one. Detached is today's job API (`submit` answers a job ID at once). The request ends, and Serve counts the
replica as free. The next job then lands on a replica that is still denoising. **So Serve's queue can only replace
the copies' routing if one job is one request held open for its whole run.** Ray Serve has no request timeout by
default (`RAY_SERVE_REQUEST_PROCESSING_TIMEOUT_S = 0.0`), so a 200-400 s request is fine. The router keeps the
waiting calls with no queue cap.

That is why the spike's app POSTs one job and blocks, and puts the result in S3 under the job's ID. `status`, `fetch`
and `delete` then read S3, which any replica can do. The caller may name the job (`id` in the body), so it knows the
S3 key before the call returns. A dropped connection then still leaves it a handle on the result. (A cancelled
request does not stop the job. That follows from the code, because the work runs in a thread the cancellation cannot
reach. Nobody tested it.)

### On the cluster (MiniMax-H3 FL2VA, p4d.24xlarge, 10 steps, 15 s of 1344x768)

The run is on a gpubox-made private Auto Mode cluster in the test account, the same model, revision, variant and job
as `tests/integration/hyperpod/test_eks_sglang.py`. The baseline on the same cluster, the same day: the StatefulSet
copy answered one job in **223.4 s**. (2026-11-11 measured 212.7 s, and 34.7 jobs/h for 4 jobs on 2 copies.)

**One replica owns the node's 8 GPUs.** `{"op": "ping"}` through the Serve Service answered
`{"replica": "ud6jxn25", "ready_s": 300.4, "pipeline": "MiniMaxH3Pipeline", "task_types": ["TI2V"],
"num_gpus": 8, "replicas": 1, "output": "video"}`. That is one Serve replica, SGLang on all 8 GPUs beside it, and
300 s of constructor time waiting for the engine to load.

**Serve queues a second job behind the first, on one replica.** Two jobs went out at once with one replica up. The
`sglang` container logged `POST /v1/videos` at 23:15:00 and 23:18:25. Those are 3 min 25 s apart, the length of one
job. The caller submitted the second about 5 s after the first ended. The router held job 2 the whole time. Nothing
reached the busy replica.

**A replica restart costs seconds, not the model's load.** Changing the Serve config (the app's `runtime_env`) made
Serve restart the replica in place. The new replica's `/ping` answered `"ready_s": 0.0`, because `sglang serve` was
still running in the sidecar with the weights on the GPUs. The engine's 5 minutes are paid once a pod, not once a
code change. The other side of that coin: one `sglang_node` resource a node. A rolling update then has nowhere to
put the new replica until a second pod exists. So Serve waited for the scale-up before it swapped the old replica.

**4 jobs at once on 2 replicas: 2 each, and today's throughput.** Each job one blocking POST through the Serve
Service (`--id-prefix q4`, so the caller named them):

| Job | Replica | Answered after | The job itself | Result |
|---|---|---|---|---|
| q4-1 | s85lb39c | 212.5 s | 212.2 s | `s3://<bucket>/jobs/rv/q4-1`, 3,957,998 B |
| q4-2 | r7am0ywa | 198.5 s | 198.3 s | `.../q4-2`, 3,957,998 B |
| q4-0 | r7am0ywa | 396.8 s | 198.2 s | `.../q4-0`, 3,957,998 B |
| q4-3 | s85lb39c | 417.1 s | 204.2 s | `.../q4-3`, 3,957,998 B |

**Exactly 2 jobs a replica**, and the two queued ones started as their replica freed. Wall was 417.1 s, and **34.5
jobs/h** against the StatefulSet's **34.7** (4 jobs on 2 copies, 415.4 s, 2026-11-11). Throughput is the same, as it must be —
the same two p4d do the same work. What changed is that no client picked the copy: Serve's router did, with no
`"queue": false` probe, no per-copy port-forward and no copy list.

**status, fetch and delete work from a replica that never ran the job.** Six `status` calls for `q4-0` at once (so
the router had to spread them): three answered by `r7am0ywa`, which ran it, and three by `s85lb39c`, which did not —
all `{"status": "done", "bytes": 3957998}`. Four concurrent `fetch`es, two from each replica, returned the same
3,957,998 bytes with the same sha256 and a real MP4 header. `delete` removed the object, and the next `status`
answered `{"status": "unknown"}`. The job's state is the S3 object. No replica holds anything.

**One consequence of `max_ongoing_requests = 1`:** every call queues behind a job, `ping` and `status` included (the
six status calls above only spread because both replicas were idle). A shipped version needs two Serve deployments.
The first is a small CPU one, `min_replicas 1`, for `ping`/`status`/`fetch`/`delete` out of S3. The second is the GPU
one with `max_ongoing_requests = 1` for the runs. Without them, those calls wait behind a 200-second video.

**A caller inside the cluster needs one address.** From a pod on the cluster (the Ray head), one POST to
`http://gpubox-<id>-serve-svc.<namespace>.svc.cluster.local:8000/` answered
`{"ok": true, "replica": "...", "num_gpus": 8, ...}`. No copy list, no trying each pod in turn, no `"queue": false`
dance — the Service that KubeRay makes for the RayService is the whole interface. (It appears only once the
RayService is `Ready`. Before that there is no address, which is the same state as today's "the pods are not up
yet".)

## 4. Autoscaling

Serve's own autoscaler is quick. The local run used `min_replicas 1`, `max_replicas 2`, `target_ongoing_requests 1`,
`upscale_delay_s 5`, `downscale_delay_s 20` and `metrics_interval_s 2`. A backlog of 4 took it from 1 to 2 replicas
in **7.1 s**. It went back to 1 **22.2 s** after the last job. On EKS the replica is not the slow part: the node is.

**On the cluster**, with what gpubox renders from `[scale]` (`min_replicas 1`, `max_replicas 2`,
`target_ongoing_requests 1.0`, `upscale_delay_s 30`, `downscale_delay_s 120`, and KubeRay's
`autoscalerOptions.idleTimeoutSeconds: 300`):

| Step | Measured |
|---|---|
| 2 jobs arrive on 1 replica -> the KubeRay autoscaler creates a second worker pod | **~55 s** (`upscale_delay_s` 30 plus the autoscaler's cycle). The Serve deployment went `UPSCALING` |
| the pod's node | a p4d from the capacity reservation in ~60-90 s, or **0 s** when a node is still warm. Both of the run's scale-ups landed on a node that was already there |
| the pod's images | ~3.5 min cold (SGLang DLC 38.6 GB plus the Ray image), 0 on a node that has them |
| the weights | 144 GB from S3 into the pod's `emptyDir`, under 2 min (the S3 gateway endpoint, and no NAT charge) |
| SGLang's load, which is the replica's constructor | **300 s** |
| **a worker pod -> a serving replica** | **6.6 min** on a warm node (pod created 23:27:22, the engine answered 23:33:55). 9 min for the run's first replica. About 10-14 min with a cold node and its images |
| no traffic -> Serve drops the extra replica | **~120 s** (`downscale_delay_s`) |
| the replica gone -> KubeRay deletes the idle worker pod | **exactly 300 s** (`idleTimeoutSeconds`), then Karpenter removes the node |

So the shape the human asked for works, and `[scale]` already drives it. Serve's autoscaling, the KubeRay autoscaler
and Karpenter add a p4d for a queued video job exactly as they do for an LLM copy. **What `min = 0` costs the first
job is that same 7-14 min**, held inside its own HTTP request. The router queues a request with no replica to send
it to. Job 2 measured that here, because it waited 3.5 min for a busy replica, and the scale-up timings above
measured it too. I did not run a separate `min = 0` cold start. `idle_after` cannot go below 15 min (gpubox refuses
less). So waiting for the scale-to-zero alone would have cost the session's remaining cluster time.

## 5. A replica over two nodes

**Not proven, and messy. Keep the StatefulSet for `[eks] nodes > 1`.** I did not run it. This is what the Ray 2.59.0
source says.

Ray Serve has two mechanisms, and neither fits without new plumbing:

- **`placement_group_bundles` + `placement_group_strategy`** (`ray/serve/api.py:528,582-598`): a set of bundles per
  replica, STRICT_SPREAD for one bundle a node. But "the replica actor will be scheduled in the first bundle". The
  second bundle is only a reservation, and the replica process stays on its node. In shape (c) the engine is a
  sibling *container*, which Ray cannot place at all, so the second bundle would reserve an empty node. It also
  "cannot be set together with `max_replicas_per_node`", which gpubox renders today.
- **`gang_scheduling_config`** (`ray/serve/config.py:1242`, new in this Ray) schedules `gang_size` replicas
  atomically, with `gang_placement_strategy` SPREAD, `runtime_failure_policy: RESTART_GANG` ("kill and restart entire
  gang"), and `ReplicaContext.rank` / `world_size`. That is exactly the rendezvous and the gang-failure handling that
  `[eks] nodes` needs. It is better than today's `rank-restarted` (stop, then start by hand). Autoscaling rounds to
  gang multiples (`gang_scheduling_autoscaling_policy.py`). **But the router still routes to every replica.** The
  router would hand rank 1 of each gang jobs its SGLang cannot serve, because only rank 0 serves HTTP. So the app
  would need a leader hop of its own. And torch.distributed's rendezvous needs rank 0's stable address, which the StatefulSet's
  headless Service gives and Ray worker pods do not.

So the recommendation stands: Serve for one-node copies, the StatefulSet (unchanged) for `nodes > 1`. Revisit gang
scheduling once Serve can route a gang through its leader.

## 6. Verdict

**Ray Serve replaces the StatefulSet copies for `[eks] nodes = 1`, and it is worth doing** — but only with the job
inside the request and the result in S3. The cluster run measured everything the human asked for. It measured one
job a replica with no client-side router, and the same throughput as today (34.5 against 34.7 jobs/h). It measured
one address for callers in the cluster, and `[scale]` driving Serve's autoscaling. It measured the KubeRay autoscaler
plus Karpenter adding the p4d. It also measured scale to zero, which is finally possible for video (`idle_after`,
which plan refuses today for an SGLang app). The code is a
small net change, and some of it is deletion (`sglang.tries` and the per-copy forwards go).

**Keep the StatefulSet for `nodes > 1`.** A replica over two nodes needs Serve's new gang scheduling plus a leader
hop the router does not do (section 5). The StatefulSet already does it with EFA and a measured 1.8x.

What I would not hide from the user:

- **The head joins the serving path** (a CPU node, always up, holding the controller and a proxy). gpubox already
  carries it for every LLM.
- **A job is one long HTTP request.** `gpubox invoke --job` holds it for the whole run instead of polling. So the
  caller must name its job (the S3 key) or lose the handle if the connection drops. The job itself keeps running.
- **A cold replica costs 6-14 min** (node, 38.6 GB image, 144 GB of weights, 300 s of SGLang). `min = 0` makes the
  first job wait that time, held in the router's queue.
- **The ops calls need their own deployment** or they queue behind a 200-second job.
- Two mistakes in the manifest are easy and silent: the autoscaler's `resources` quoting, and the adapter's port
  (Ray owns 8000 and 8080 in the pod). Both belong in the render and in the lint, with a unit test each.

### What the migration would cost

What it reuses, unchanged: the SGLang adapter and its whole job protocol inside the pod, `engine_env.sglang_env`,
and the weights init container and S3 mode. It also reuses `diffusion_layout.sglang_layout`, the RayService render
(head, autoscaler options, `enableInTreeAutoscaling`, the Serve config), and `[scale]` -> `autoscaling_config`
(`cfg_scaling`, including `max_replicas_per_node: 1`). It also reuses the RayService deploy flow and its waits,
teardown, the reaper, `gpubox status`, `gpubox logs`, and the port-forward.

What it adds or changes:

| Piece | Work |
|---|---|
| A new `Workload` for SGLang on Ray (`targets/eks/`) | the RayService render with the `sglang` container in the worker group's pod (the StatefulSet's own container, moved to port 8099), `rayStartParams.resources`, and the plan's refusals. The StatefulSet stays for `[eks] nodes > 1` |
| The Serve app, shipped in gpubox (`serve_runtime/`) | about 120 lines: wait for `/ping` in `__init__`, `check_health`, one blocking job, the result to S3. Plus a second, CPU-only deployment for `ping`/`status`/`fetch`/`delete` so they never queue behind a job |
| `manifest_lint.py` | the worker pod's second container and its init containers in the hardened shape |
| `bootstrap.py` | `s3:PutObject` (and Get/Delete) under the deployment's own `jobs/` prefix, next to the weights read |
| `invoke/eks.py` | **less** code: `sglang.tries`, the per-copy forwards and the copy-picking go. One forward to the Serve Service stays |
| `gpubox invoke --job` | one blocking call instead of submit-then-poll, with the caller's own job ID. `status`/`fetch`/`delete` keep working, against S3 |
| Docs | `product-decisions.md`, the card's copies lines, `skills/gpubox-deploy/` |

### Failure modes

- **The head is in the serving path.** The Serve Service a caller uses selects the proxies, and KubeRay puts one on
  the head. The controller, which the autoscaler and the replica health checks need, runs there alone. gpubox
  already carries this for every LLM deployment, and it already sets `RAY_SERVE_ENABLE_HA_PROXY` for them. The
  head is a cheap CPU node, but it is one more thing that can fail in front of a p4d. Today's StatefulSet has
  nothing in front of it.
- **A replica dying mid-job, measured.** I deleted the worker pod 50 s into a job (the replica was at denoise step
  3 of 10). 2 s later the caller got its own request answered with
  `{"error": {"error": "sglang-error", "message": "SGLang didn't answer: URLError"}, "replica": "..."}`. The Ray
  container outlived the `sglang` container, so the replica noticed its engine go and reported it rather than
  hanging. 18 s after the delete KubeRay had created a replacement pod, and Serve put the deployment in
  `UNHEALTHY` with "A replica's health check failed. This deployment will be UNHEALTHY until the replica recovers"
  — my `check_health` taking the replica out of rotation. The job itself is lost, as it is today. (A shipped version
  should answer 5xx, not a 200 with an error body, which is what the spike's app did.) **Not measured:** a replica
  whose Ray actor dies first. The router's `_handle_actor_died_error` would then retry the request on another
  replica (`ray/serve/_private/router.py`). For a video job that means paying for it twice.
- **A dropped caller does not stop the job** (reasoned, not tested). The request is cancelled, the thread keeps
  denoising, and the result still lands in S3. That is why the caller names the job.
- **`max_replicas_per_node: 1` plus one custom resource a node** is what keeps two replicas off one p4d. A render
  that forgot either would put two SGLang servers on one node's GPUs.

Behaviour changes a user would notice: a job's result lives in their S3 bucket under a job ID they can choose. The
result outlives the pod, and they pay for the storage until gpubox or they delete it. `[scale] min`/`max` and
`idle_after` now work for video, including scale to zero. A caller in the cluster uses one address instead of trying
each copy. `gpubox invoke --job` also holds one connection for the job rather than polling. `[eks] nodes > 1` is
unchanged.

## SageMaker: would Asynchronous Inference be the matching path?

Partly, and it is not a drop-in. Async inference is the right *shape* for a 200-second job. SageMaker keeps the
queue, and `InvokeEndpointAsync` answers with an `InferenceId` and an `OutputLocation`. The result lands in
`S3OutputPath`, and the payload cap is 1 GB (or an inline `Body` to 128,000 bytes).
`ClientConfig.MaxConcurrentInvocationsPerInstance = 1` does exactly what `jobs-one-instance` and the adapter's queue
cap do today ([async-inference](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html),
[invoke](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-invoke-endpoint.html)). Autoscaling target-
tracks the custom metric `ApproximateBacklogSizePerInstance` with `MinCapacity 0`, plus the documented
`HasBacklogWithoutCapacity` step policy and alarm to wake it from zero
([async-inference-autoscale](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-autoscale.html)).
Notifications are optional (polling the output object is the documented alternative), so gpubox's no-SNS rule holds.
p4d is in async's default instance families, and p5/p6 need the `InferenceAmiVersion` pin gpubox already sets.

What gpubox would have to change, and why it is not worth it now:

- **The blocker is inference components.** gpubox's SageMaker path is IC-based: an `InferenceComponent` plus
  `sagemaker:inference-component:DesiredCopyCount` target tracking and a `ManagedInstanceScaling` variant with
  `MinInstanceCount 0` / `IDLE_RELEASE`. `InvokeEndpointAsync` carries no inference-component header, so async means
  a second, variant-only deployment shape with its own scaling, wake, idle, status and teardown. (Taken from
  `InvokeEndpointAsync`'s request syntax and an AWS blog, not from the dev guide — worth one real
  `create_endpoint_config` check before anyone builds on it.)
- **The invoke path and the job model:** `invoke_endpoint_async`, with inputs uploaded to S3 and outputs read from
  S3. So the 6 MB body and 4 MB `fetch` parts go. `InferenceId` plus the output object then replace the adapter's
  own job table, `status` long-poll and `delete`.
- **The container contract survives:** async still POSTs `/invocations` with the S3 object as the body, so the
  adapter stays. But it must run the job inline and return the file, and its `BODY_MAX` 413 must be raised. Each
  request must set `InvocationTimeoutSeconds` (max 3600, and **the default is 15 min**, which a 20-minute H3 job
  would hit).
- **The cost is the same.** gpubox's SageMaker path already scales to zero (`MinInstanceCount 0` + `IDLE_RELEASE`).
  So async buys the managed queue and the 1 GB input, not a cheaper p4d. It also adds the same cold start.

So: not now. The cheap half of the win is an S3 input path on the existing adapter.
`docs/product-decisions.md` already notes it as unbuilt. It does not need a second endpoint shape.

## Sources

- Ray 2.59.0, read inside the image: `ray/serve/api.py` (`placement_group_bundles`, `placement_group_strategy`),
  `ray/serve/_private/constants.py` (`RAY_SERVE_REQUEST_PROCESSING_TIMEOUT_S = 0.0`,
  `DEFAULT_MAX_ONGOING_REQUESTS = 5`, `MAX_PER_REPLICA_RETRY_COUNT = 3`), `ray/serve/_private/router.py`
  (`_handle_actor_died_error`: a request whose replica died is retried on another replica),
  `ray/serve/config.py` / `AutoscalingConfig` defaults, `ray/_private/utils.py:check_version_info`.
- gpubox: `src/gpubox/engines.lock.json`, `src/gpubox/targets/eks/render.py` (`scaling`, `cfg_scaling`,
  `scaled_deployments`, `sglang_statefulset`), `src/gpubox/targets/eks/sglang.py`,
  `src/gpubox/sglang_adapter/adapter.py`, `src/gpubox/invoke/eks.py`,
  `docs/research/2026-11-11-ltx-multi-node-eks.md`, `docs/spikes/bench/eks-sglang.json`.
- The run itself: `gpubox init`/`plan`/`deploy`/`invoke --job`/`stop`/`down` for the SGLang app, `gpubox init
  --blank --on eks` plus `plan` for the Ray app, both rendered through `targets.make_plan`. The merged RayService,
  the Serve app, the client and the watcher were written in the session's scratch and deleted with it. Their
  numbers are in the bench JSON, and the shapes that matter are quoted above. `kubectl` on the held cluster from `tests/integration/hyperpod/test_hold.py`.
- AWS: the async-inference pages linked above, plus
  [inference-gpu-drivers](https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html) and
  [model-deploy-feature-matrix](https://docs.aws.amazon.com/sagemaker/latest/dg/model-deploy-feature-matrix.html).

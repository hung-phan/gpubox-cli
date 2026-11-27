# Issue draft for aws/deep-learning-containers

**Title:** Ray Serve SageMaker adapter: `/ping` should report application readiness, not `/-/healthz`

## Summary

On SageMaker, the Ray Serve image's `/ping` is healthy while the Serve application's replica is still in its
constructor. SageMaker then routes requests to a copy that can't answer yet. When the constructor runs longer than
about 60 s, which a model that loads its weights in `__init__` often does, the first callers get `424 ModelError` at
start and scale-out.

## Environment

- Image: the SageMaker Ray Serve CPU DLC `serve-ml-sagemaker-cpu-v1.5.0` (Ray 2.59.0), us-east-1.
- An inference component on an `ml.c6i.xlarge` endpoint (2 cores and 4096 MB per copy, `MaxInstanceCount` 2), the app
  given as `/opt/ml/model/config.yaml`.
- The app: one Serve deployment whose constructor sleeps 90 s (standing in for a model load), then answers at once.

## What the code does

- `scripts/docker/ray/sagemaker_entrypoint.sh` runs `ray start --head`, `serve start`, then `serve run
  /opt/ml/model/config.yaml &`, waits up to 60 s for `curl http://localhost:8000/-/healthz`, and starts the adapter.
- `scripts/docker/ray/sagemaker_serve.py`: `GET /ping` calls Serve's `/-/healthz` and answers 200 when it does.
- Ray's `python/ray/serve/_private/proxy_router.py`, `ProxyRouter.ready_for_traffic`: once the route table is
  populated, the proxy on the head node reports ready **whether or not any replica is running**. A comment explains
  this is deliberate, so a deployment scaled to zero can still take the request that scales it up. A SageMaker
  container is a single head node, so `/-/healthz`, and with it `/ping`, turns 200 as soon as the application's route
  is registered: before its replica's constructor returns.

## What we measured

Two copy starts and one scale-out. Times are from the container log and the app's own clock.

- **`/ping` was healthy about 85 s before the app.**
  - The entrypoint printed `Ray Serve is ready!` 2.0 s (and 1.9 s) after the constructor started.
  - The adapter passed its first health check 5.3 s (and 3.5 s) after that start: **84.7 s (and 86.5 s) before the
    constructor returned**.
- **At IC start, the first request failed.**
  - The inference component went InService 73.4 s (and 59.0 s) before its constructor returned.
  - A request sent right then waited in Serve's queue. SageMaker answered it after 60.4 s with `424 ModelError`,
    `OriginalStatusCode` 0: "Your invocation timed out while waiting for a response from container …".
  - With `RAYSERVE_BACKEND_TIMEOUT=58`, it was the adapter's own `504 {"error": "Request timeout"}` at 58.3 s instead.
  - The next request waited 11.2 s and succeeded.
- **At scale-out**, from 1 to 2 copies:
  - `CurrentCopyCount` read 2 83.7 s before the new copy's constructor returned.
  - The first request SageMaker routed to the new copy waited 49.1 s before it was answered.
  - It stayed inside 60 s only because routing to the new copy began about 41 s after its constructor started. With a
    load about 11 s longer, that request would have waited past 60 s and got a 424 (inferred from those two times).

## Why it matters

- An app can't fix this on its own.
  - If it loads in the constructor, Serve holds early requests, but they fail once the load runs past SageMaker's 60 s.
  - If it loads in a background thread and answers 503 until ready, every request in the window fails at once,
    because `/ping` still says healthy.
- Both cases add a copy that isn't ready to a live endpoint: a scale-out, or a scale-from-zero wake.

## Proposal

Make `/ping` answer 200 only when the Serve application can serve. For example:
- when `serve.status()` reports every application `RUNNING`;
- or, more narrowly, when the ingress deployment has a replica in state `RUNNING`.

Ray's monitoring guide defines these states:
- an application is `DEPLOYING` while it carries out a deploy request;
- a replica is `STARTING` while it is "not yet ready to serve requests", and `RUNNING` once it is "able to serve
  requests".

Keep today's check behind a setting if scale-to-zero inside the container needs it.

This is a proposal; we haven't built or tested the change. That the replica stays `STARTING` until its constructor
returns is our reading of those definitions, not a measurement.

## Evidence

- The run: `docs/spikes/te/r.json`, fields `r2.start_errors`, `r2.scale_out_errors`, `r2.backend_58.start_errors` and
  `ic.*.log`.
- The write-up: `docs/spikes/2026-10-13-te-spikes-results.md`, Spike R, R2 (iv).
- The source, read 2026-10-14:
  - [sagemaker_serve.py](https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_serve.py)
  - [sagemaker_entrypoint.sh](https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_entrypoint.sh)
  - [proxy_router.py](https://github.com/ray-project/ray/blob/ray-2.59.0/python/ray/serve/_private/proxy_router.py)
  - [Ray Serve monitoring guide](https://github.com/ray-project/ray/blob/master/doc/source/serve/monitoring.md): the
    application, deployment and replica states
  - The run's log lines match the messages in these files: "Ray Serve is ready!" and "proxy timeout: 300s".

Not filed: the human files it after the employer check (product-decisions, 2026-10-12).

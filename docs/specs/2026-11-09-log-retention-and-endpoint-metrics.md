# Log retention and SageMaker endpoint metrics

Human, 2026-11-09: "for the logging in sagemaker and the eks, do you only keep it for a month. Can we expose sth to
config it, the default is 1 month. Also, i think sagemaker doesn't enable the observability for sagemaker endpoint,
but we should enable it or have the option to enable it".

## Today

- SageMaker makes `/aws/sagemaker/Endpoints/<endpoint>` and `/aws/sagemaker/InferenceComponents/<ic>` when the
  container first logs. They never expire. `down` deletes them.
- Training jobs log to the account's shared `/aws/sagemaker/TrainingJobs`. `down` deletes the run's streams.
- A gpubox-made EKS cluster (`infra/lib/observability.ts`) keeps `application` 1 month and `dataplane`,
  `performance`, `host` 1 week. A cluster gpubox didn't make keeps its own settings.
- Endpoint configs send no `MetricsConfig`: no per-instance or per-GPU metrics, and no container (Prometheus) metrics.

## Change

1. **`[logs] retention_days`** in `gpubox.toml`. Default 30. Allowed values: CloudWatch's (1, 3, 5, 7, 14, 30, 60,
   90, 120, 150, 180, 365, 400, 545, 731, 1096, 1827, 2192, 2557, 2922, 3288, 3653). Any other value is `bad-config`.
   - SageMaker serving: gpubox creates its log group with the deployment's tags and puts the retention. It does this
     before it creates the endpoint and each IC. On an existing group it puts the retention again. The card names it.
   - Training: the shared group is the account's, not gpubox's: gpubox never sets its retention. `down` still
     deletes the run's streams. The skill says so. On `sagemaker-training`, `[logs]` is `bad-config`.
   - EKS apps: their logs go to the cluster's groups, set at cluster create (below). On `eks`/`eks-training`,
     `[logs]` is `bad-config` with a fix naming `gpubox cluster create --log-retention-days`.
   - Bedrock has no log groups of gpubox's: `[logs]` is `bad-config`.
2. **`gpubox cluster create --log-retention-days N`** (default 30, the same allowed values) sets all four Container
   Insights groups. The value goes into the cluster stack's synth (a prop). It also sets the HyperPod cluster group
   if gpubox makes it.
3. **Endpoint metrics on by default.** Every endpoint config sends
   `MetricsConfig = {EnableEnhancedMetrics: true, EnableDetailedObservability: true, MetricPublishFrequencyInSeconds: 60}`.
   - Enhanced: per-instance, per-container and per-GPU dimensions on the standard metrics.
   - Detailed observability: the container's Prometheus metrics (vLLM's TTFT, ITL, queue depth), per-GPU and host
     metrics, IC placement. It feeds CloudWatch's SageMaker AI Insights dashboard.
   - `[metrics] detailed = false` sends both as false. One key, no frequency knob (one best setup).
   - Cost: CloudWatch bills each metric and dimension set. The card says "endpoint metrics: detailed (CloudWatch
     bills each metric)". No price estimate (it varies by GPUs and engine).
   - A change of `[metrics] detailed` makes a new endpoint config. gpubox updates it in place (rolling), as it does
     for any config change.
4. **Bootstrap stack 0.16.0-draft**: the operator role gets `logs:CreateLogGroup`, `logs:PutRetentionPolicy` and
   `logs:TagResource` on its own log-group names (`/aws/sagemaker/Endpoints/gpubox-*`,
   `/aws/sagemaker/InferenceComponents/gpubox-*`). `LOGS_MIN_VERSION = (0, 16, 0)`. With an older stack the plan
   warns `logs-retention-needs-stack`, and the groups then never expire, as today. `bootstrap print` gives the update.
   Metrics need no new right (CreateEndpointConfig already allowed).

## Tests

- Unit: the config keys and their refusals on each target. The render (MetricsConfig both ways, the log-group
  requests). The cluster synth prop. The warning on an old stack. The stack template (jest).
- Real (one SageMaker T2 on CPU, ml.c6i.xlarge, cents): deploy. Check that both log groups carry the retention and
  that the endpoint config carries MetricsConfig. See one detailed metric in CloudWatch. Then `down`, and reap. The
  EKS part stays synth-level only, because a real cluster run is not needed for a retention number.

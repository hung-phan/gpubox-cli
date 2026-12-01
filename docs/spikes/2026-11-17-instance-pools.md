# Spike: SageMaker instance pools (2026-11-17)

Why: `test_t2_ui_jobs` failed on ml.g6.xlarge in us-east-1 on 7 tries over two days with
InsufficientInstanceCapacity, and SageMaker's error now says "Consider configuring InstancePools in your
EndpointConfig with multiple instance types for priority-based fallback". A ProductionVariant's `InstancePools` (up to
5 `{InstanceType, Priority 1-5}`, 1 first) replaces `InstanceType`; `VariantInstanceProvisionTimeoutInSeconds`
(300-3600) is optional. botocore 1.43.126 has the fields.

Code: `tests/spike/test_ip_instance_pools.py`. Evidence: `docs/spikes/ip/instance-pools.json` (CPU) and
`docs/spikes/ip/instance-pools-gpu-config.json` (the GPU endpoint config). The test account, us-east-1, `AWS_PROFILE` unset, every resource tagged
`gpubox:app=test-<run>`, network isolated, under the spike locks (the session stack's `stack-users.lock`, the module
lock, instance slots, `gpu.lock` for the GPU leg).

## Which types

- The test stack's AllowedInstanceTypes is ml.c6i.xlarge and ml.p4d.24xlarge; the account has no ml.g6.xlarge for
  tests (human, 2026-11-17: tests stay on c6i and p4d). So the mechanics ran on CPU: pools ml.c6i.xlarge (1) and
  ml.c6i.2xlarge (2), created by the admin (the stack leaves c6i.2xlarge out). The GPU shape ran as an endpoint config
  only (nothing launches): a single-entry pool on ml.p4d.24xlarge, then ml.p4d.24xlarge and ml.p4de.24xlarge, with the
  vLLM engine's InferenceAmiVersion. A first GPU try, a one-pool p4d endpoint, was refused at CreateEndpointConfig
  after it waited 14 min for `gpu.lock` (another session's p4d test held it); nothing launched.
- A first run on ml.g6.xlarge (1) and ml.g6.2xlarge (2) was stopped at the human's word: its endpoint was still
  `Creating` after about 25 min (no instance in either pool) and was reaped (`left: []`). Its IAM probe matched the CPU
  run's below.
- A probe with ml.c7i.xlarge at priority 1 and ml.c6i.xlarge at 2, meant as a type with no quota, launched c7i.xlarge
  (its quota is 50 now, not 0 as in M0 step 0): it shows priority 1 is used when it can launch, nothing more. Removed
  from the spike.

## Findings

(a) **Accepted.** CreateEndpointConfig with `InstancePools`, `ManagedInstanceScaling` (Min 0, Max 2, IDLE_RELEASE),
`RoutingConfig`, `EnableNetworkIsolation` and no `InstanceType` is accepted, and DescribeEndpointConfig reads it back
as sent (no `InstanceType`, no provision timeout when none is sent). The endpoint was InService in 152 s on
ml.c6i.xlarge. IAM, as the operator role (the stack's role) with a session policy:
- every pool's type the stack allows (c6i.xlarge + p4d.24xlarge): accepted;
- a pool the stack leaves out (c6i.2xlarge): AccessDenied. So `sagemaker:InstanceTypes` carries every pool's type,
  and the stack's `ForAllValues:StringLike` cap holds for each;
- the session policy's pin of one type (gpubox's pin today) with a second pool: AccessDenied;
- the pin with the list of pool types: accepted. gpubox's pin must list the pools.

(b) **One Specification places on the type that came up.** An IC with one `Specification` (2 cores, 2 GB) was
InService in 46 s and answered 200. DescribeInferenceComponent: `Specification` has no `InstanceType`,
`Specifications` is absent, and `RuntimeConfig.PlacementStatus` lists copies per type
(`[{"InstanceType": "ml.c6i.xlarge", "CurrentCopyCount": 1}]`).

(c) **Scale to zero and wake work.** With gpubox's scaling (scalable target min 0, target tracking, the wake step
policy and its `NoCapacityInvocationFailures` alarm), copies set to 0 reached 0 in 31 s and the instances 0 in 736 s
(IDLE_RELEASE). A call at zero got 400 "Inference Component has no capacity"; the alarm woke it, and the first 200
came 394 s later, on ml.c6i.xlarge (priority 1 again).

(d) **An update in place works.** UpdateInferenceComponent with a new ModelName at 1 copy (no rolling policy, as
gpubox sends it) launched the surge instance (Desired 2) in the priority-1 pool, the new copy served (200) and the IC
was InService on the new model after 455 s. No failure reason.

(e) **What Describe reports.** DescribeEndpoint's variant has `InstancePools: [{InstanceType, CurrentInstanceCount}]`,
listing only the pools that have instances (absent at 0 instances), beside the variant's `CurrentInstanceCount` and
`DesiredInstanceCount`. DescribeInferenceComponent's `RuntimeConfig.PlacementStatus` gives copies per type.

**GPU config.** One pool is refused: "InstancePools must contain at least 2 entries ... Use InstanceType for single
instance type endpoints". So a type with no fallback keeps `InstanceType`. ml.p4d.24xlarge then ml.p4de.24xlarge with
`InferenceAmiVersion` al2023-ami-sagemaker-inference-gpu-4-1 is accepted and read back as sent: one AMI for every
pool, so the fallbacks must share the type's AMI.

## Not proven

- A real fallback to priority 2 on InsufficientInstanceCapacity: no type in the test account was short while the
  spike ran (and the g6 run was stopped). The behaviour rests on AWS's documentation and API docs ("If instances for
  a higher-priority pool are unavailable, SageMaker attempts to provision from the next pool").
- What `VariantInstanceProvisionTimeoutInSeconds` defaults to; gpubox sends none.
- Scale-in from the lowest priority with mixed pools.

## Cost

CPU: at most 2 x ml.c6i.xlarge for about 33 min (about $0.15) and one ml.c7i.xlarge for about 4 min (about $0.02).
The g6 run and the GPU legs launched no instance. Under $0.25 in all. Every run's teardown left nothing
(`leftovers: []`), `reap --run <run>` finds nothing for any of the 3 run IDs, and no endpoint, config, model or IC
named for the spike is left. The full `reap --verify` did not run: another session held `stack-users.lock`.

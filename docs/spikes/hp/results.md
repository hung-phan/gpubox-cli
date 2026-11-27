# M4c HyperPod frame: the spike's answers

Task 7 of `docs/plans/2026-10-25-m4c-hyperpod.md`. Steps 1 and 2 ($0) are recorded here; the billed sessions (Steps 5-8)
add the bootstrap order's times (`frame.json`) and research section 6's answers.

## InstantStart study (read-only, never run)

`haozhx23/HyperPod-InstantStart` at `8f6d6a2` (2026-09-20), cloned into `research/oss-study/repos/`:
- Its frame is AWS's own nested templates (`cli-min/1-eks-full-stack.yaml`, `2-hypd-full.yaml`) with a NAT gateway, so it shows no endpoint list for a private frame; ours keeps ruling 46's 11 endpoints and the S3 gateway.
- It installs the HyperPod chart from the HyperPod CLI repo at a pinned tag (`helm dependency build`, then `helm upgrade --install hyperpod-dependencies ... -n kube-system`; `ui-panel/server/utils/clusterDependencyManager.js:106-204`), its values naming each subchart by its `Chart.yaml` condition key. The driver does the same at v3.12.0 (`c550d82`), in the session's directory, never in a shared clone.
- Order change: KubeRay (`--wait`) and task governance go after `CreateCluster`, once a node is Ready: the operator's pod needs a node, and AWS's task governance setup says "a HyperPod node must already exist in the EKS cluster before installing the HyperPod task governance add-on". The HyperPod chart still goes before `CreateCluster`, not waited on.
- Its teardown is `delete-stack` alone; ours is the reaper's order (ruling 47), plus the cluster's task governance compute allocations before `DeleteCluster` (AWS's "Delete policies" page), which the reaper now does.

## The SSM forward's bind (review M2)

The Session Manager plugin's local listener binds `localhost:<port>` only: `net.Listen("tcp", "localhost:"+portNumber)`
in `src/sessionmanagerplugin/session/portsession/basicportforwarding.go:153` and `muxportforwarding.go:245`
(`aws/session-manager-plugin` at `6430675`, 2026-10-09, read-only clone, not built). Go resolves `localhost` to a
loopback address (here `127.0.0.1`, `getent ahosts localhost`), so the forward is loopback only. The driver still checks
`ss -ltn` after it starts and stops the session if the port shows anything but `127.0.0.1` or `::1`.

## The read-only inventory (Step 2, 2026-10-25, us-east-1)

`python -m tests.hyperpod_frame --inventory --gpu`, STS-pinned to the test account: 0 HyperPod clusters, 0 EKS clusters,
2 VPCs of 5, 0 interface endpoints (quota 50 per VPC), 22 network interfaces, no `gpubox-test-hp-*` stack or cluster.
Quotas: EKS clusters 100; `ml.m5.xlarge` for cluster usage 20; `ml.g5.xlarge` for cluster usage 1; HyperPod instances
in all 30. Tools: helm v3.22.0, docker 25.0.18, aws-cli 2.38.0, kubectl v1.37.0; **`session-manager-plugin` is not
installed on the devbox**, so the inventory stops (exit 1) until it is.

## Run 1 try 2 (2026-10-26): the lifecycle bucket's name

`CreateCluster` failed with a ValidationException: the bucket in `LifeCycleConfig.SourceS3Uri` "is not owned by your
account. Cross-account S3 buckets are not allowed for lifecycle scripts". The bucket was the gpubox harness bucket and
is ours (`HeadBucket` with `ExpectedBucketOwner` set to the caller's account succeeds). The API reference for
`ClusterLifeCycleConfig.SourceS3Uri` says the path must start with `s3://sagemaker-`: the message names ownership, but
the cause is the prefix. The frame stack now makes its own bucket, `sagemaker-gpubox-test-hp-<run>` (private, SSE-S3,
TLS only, no versioning, tagged with the run), the script goes to `s3://sagemaker-gpubox-test-hp-<run>/hp/`, the node
role reads only that bucket, `Frame.down` empties it before the stack's delete, and the reaper takes it by exact name
and tag.

## The real runs (2026-10-26): what failed, and what fixed it

One private cluster per test run (human, 2026-10-26). Run 1 (`make test-hyperpod`) had two tries; then the combined
session (`make test-hyperpod-gpu`: the CPU rung, then the g5 added to the same cluster) had three. Try 3 of the combined
session passed 15 of 15 tests in 78 min. Cleanup was verified after every try (`reap --verify`).

| Try | What failed | Cause | Fix |
|---|---|---|---|
| run 1, try 1 | the HyperPod chart's install | its agents run in `aws-hyperpod`, and only the deep-health-check subchart (off here) creates that Namespace | the driver creates `aws-hyperpod` before the chart |
| run 1, try 2 | `CreateCluster` (ValidationException, "not owned by your account") | `SourceS3Uri` must start `s3://sagemaker-`; the harness bucket doesn't | the frame stack's own bucket, `sagemaker-gpubox-test-hp-<run>` (above) |
| combined, try 1 | doctor's `hyperpod` warned `hyperpod-unread` | doctor gave the lookup only `--profile`, not `[aws] profile` as plan does | `doctor.aws_profile` |
| combined, try 1 | tests 9-11 errored at setup | the per-test runner token refresh ran after test 8 had deleted `gpubox-test` | the refresh skips a gone namespace |
| combined, try 1 | `add_gpu`: "gpus: 0 left, 1 needed" | the g5 was Ready before the NVIDIA device plugin registered its GPU | wait up to 10 min for allocatable `nvidia.com/gpu`; on a timeout, record the plugin's state (try 3: 49 s after Ready) |
| combined, try 2 | doctor's `kubernetes-version` skipped | EKS refuses `includeAll` together with `clusterVersions` (InvalidParameterException) | read without `includeAll` |
| combined, try 2 | test 11's role tags (NoSuchEntity) | the S3 app's role was already deleted when test 11 read it | read and record the tags while the role exists |
| combined, try 2 | the Ray CUDA app's head: StartError, exit code 128 | the head runs the worker's `ray-cuda` image (`NVIDIA_VISIBLE_DEVICES=all`); on HyperPod's CPU nodes containerd runs the NVIDIA runtime, which can't start a GPU container without a GPU | every container of a pod with no GPU gets `NVIDIA_VISIBLE_DEVICES=void` (render.NO_GPU_ENV), the autoscaler and init containers included; a crash loop's error now quotes the runtime's message |
| combined, try 2 | the LLM test's `init` (FileNotFoundError) | the test edited `app/deployment.py`, which an LLM's init doesn't write | edit only an app with code |

**Measured** (combined try 3, us-east-1; seconds): the stack 759 (the image mirror, 30, ran beside it); SSM online 0.3;
the forward 5; add-ons 1.9; the HyperPod chart 8.5; `CreateCluster` to a Ready `ml.m5.xlarge` 342; KubeRay 35; task
governance (the add-on ACTIVE and the allocation) 78; the room check 194, because the fallback ran: one
`ml.m5.xlarge` had 2.77 CPU and 10.9 GiB left after the system and HyperPod pods, short of the head plus the worker's
3.5 CPU, so a second node joined; `add_gpu` 213 (the g5 Ready, then its GPU allocatable 49 s later); the GPU probe 165;
the teardown's reap 842. The namespace's delete took 12.8. The Ray CUDA app's receipt: `gpu_hours` 0.07.

**Answers:**
- **Kueue** (research 6 item 2): with task governance installed (add-on v1.6.1-eksbuild.1) and a compute allocation for
  `gpubox-test`, Kueue **ignored** gpubox's unlabelled RayServices: no Workload, the RayCluster never suspended, for
  the echo app, the S3-mode model, the Ray CUDA app and the LLM. Every plan warned `kueue-not-used` with
  `hyperpod-quota` right after it. Ruling 43 stands.
- **The reaper's unknowns:** the tagging API lists the HyperPod cluster (`sagemaker:cluster`); the log group is
  `/aws/sagemaker/Clusters/<cluster name>/<cluster id>`, as the reaper expects; the S3 app's role carried the run's tag.
- **Nodes** (research 6 items 3 and 7): no node had a taint, the g5 included (`DescribeCluster`'s `CurrentTaints`
  empty too); HyperPod's labels are `sagemaker.amazonaws.com/cluster-name`, `compute-type`, `instance-group-name`,
  `node-health-status`, `num-block-device-mappings` and `num-eni-attachments` (no `deep-health-check-status`: deep
  health checks were off). Root disk about 100 GiB (104,779,756 Ki), 14 pods allocatable per node.
- **Access entries** (item 9): 4 after `CreateCluster`, the node role's among them: HyperPod makes its own.
- **The GPU:** NVIDIA A10G, driver 595.91.07 (above CUDA 13.0's 580); the LLM (Qwen3-0.6B, S3 mode) planned
  `max_model_len` 8192 on `ml.g5.xlarge` and answered.
- **Private:** in both rungs, 0 internet gateways, load balancers, target groups, public IPs or ELB-tagged subnets; the SSM
  forward and every kubectl forward listened on 127.0.0.1 only. The head's tokens: the API token was allowed `patch
  pods`, the Pod Identity token got 401.
- **Images:** only `nvcr.io/nvidia/k8s-device-plugin:v0.16.1` and `quay.io/kuberay/operator:v1.7.0` needed mirroring;
  everything else came from AWS's ECR through the endpoints. No node needed a path beyond the 11 endpoints and the S3
  gateway.

## M4d product runs (2026-10-27): the cluster made and deleted by gpubox itself

The tier's cluster is now `gpubox hyperpod create`'s (plan `docs/plans/2026-10-27-m4d-hyperpod-create.md`, Task 11):
`--cpu ml.m5.xlarge:2 --gpu ml.g5.xlarge:1 --task-governance`, approved on a pty from a test HOME, reached through
`gpubox hyperpod tunnel` on 127.0.0.1, deleted by `gpubox hyperpod delete`, then the reaper (by name
`gpubox-test-<run>-<hex6>` plus both tags) and `--verify`. Three tries of `make test-hyperpod-gpu`; cleanup verified
clean after each.
- **Try 1 (41 min):** create worked end to end, ready after about 20 min. Failed: the harness's `~/.kube` assert
  (kubectl's own `~/.kube/cache/`; now only `~/.kube/config` is checked), and delete's own check, which the tagging
  API's lag failed (it listed 13 VPC endpoints, the HyperPod cluster, the SSM instance and the VPC just after their
  deletes; each hit is now confirmed by its Describe).
- **Try 2 (77 min, 13 of 16):** the tunnel, the GPU probe, Ray CUDA, the S3-cached LLM and delete passed. Failed:
  doctor's EKS form had no `hyperpod-tools` line (added); `inference-addon` failed under the confined runner, which
  can't read CRDs cluster-wide (now a warning with its cause); the recorded shapes' scrub left the run's cluster suffix
  (the deployment ID now scrubs to one fixed `test-real-0a1b2c`).
- **Try 3 (75 min, 16 of 16):** create 1,174 s, tunnel 5 s, delete 916 s, the reaper after it 17 s with nothing left.
  Room on the nodes after HyperPod's pods: `ml.m5.xlarge` 3.37 and 2.97 CPU, 12.0 and 11.5 GiB; `ml.g5.xlarge` 3.07
  CPU, 12.1 GiB, 1 GPU.
- **Cost:** about $1.40, $2.70 and $2.60 (the card's $2.08/h for the time each cluster stood), under the $7.00 cap.


## M4e spike: HyperPod on a private EKS Auto Mode cluster

Task 2 of `docs/plans/2026-10-27-m4e-cluster-create.md`, two tries on `e309916` (Task 1's template, before FrameSg
admitted the cluster security group), each made by `gpubox hyperpod create` with one or two `ml.m5.xlarge` nodes and
probed by `tests/spike/m4e_probe.py`. Evidence: `docs/spikes/hp/m4e.json` (try 2, scrubbed). Cleanup verified clean
both times.
- **S1:** `CreateCluster` accepts the Auto Mode orchestrator. The HyperPod cluster went InService and both HyperPod
  nodes were Ready. So `--hyperpod` stays (rulings 59, 66).
- **S2/S3:** two Auto Mode `c6a.large` nodes joined with no NAT, each in one of the stack's private subnets with no
  public IP. With the four add-ons installed, `aws-node` and `kube-proxy` ran on the HyperPod nodes only and CoreDNS on
  the Auto Mode nodes; vpc-cni was `v1.22.4-eksbuild.8` (HyperPod's floor is 1.18.3). The KubeRay operator ran on a
  HyperPod node both times; the create now pins it to Auto Mode (`steps.AUTO_SELECTOR`).
- **GuardDuty:** the account's GuardDuty added the `aws-guardduty-agent` add-on, whose DaemonSet tolerates every taint
  (`operator: Exists`) and ran on the Auto Mode nodes. It isn't gpubox's: delete leaves it and its endpoint alone.
- **S4 (image pull, DNS and TCP across the node kinds):** a pod pinned to an Auto Mode node never pulled the pinned
  ray-cpu image: `dial tcp <private-ip>:443: i/o timeout` to the ECR endpoint, then ImagePullBackOff; the same image
  pulled on a HyperPod node in about 2 minutes. Cause: the endpoints admitted only FrameSg, and Auto Mode's nodes sit
  in EKS's cluster security group. Fixed by `FrameSgFromCluster` (Task 7); `make test-cluster` asserts an Auto Mode
  pull first. Cross-node DNS and TCP weren't measured (the Auto Mode pod never ran): `make test-cluster-hyperpod`'s
  add-on ladder measures them.
- **S5:** no HyperPod chart DaemonSet ran on an Auto Mode node; no NodeClaim was made for the HyperPod-pinned pod.
- **S6:** the Auto Mode instances' tag keys include `eks:eks-cluster-name` and `aws:eks:cluster-name`; gpubox's
  verify and the reaper use `eks:eks-cluster-name`. After the delete the tagging API still listed fleets, instances,
  network interfaces and volumes under it, but Describe showed none alive: the tagging API's lag (as M4d try 1).
- **S7:** every NodeClaim became Ready: the 11 interface endpoints and the S3 gateway are enough for a node to join.

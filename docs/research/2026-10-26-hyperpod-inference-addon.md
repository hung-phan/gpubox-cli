# The HyperPod Inference Add-on, compared with gpubox on HyperPod (2026-10-26)

The human asked (2026-10-26): "Amazon SageMaker HyperPod Inference Addon is interesting too, remember to research about that. i think it may improve what we have."

This page extends `docs/research/2026-10-22-hyperpod-eks.md` (sections 2.2, 2.3, 2.5 and option 2), which already covered the operator once. Three things are new here. The add-on now also ships an Inference Gateway. There is better evidence on the load balancer question. This page also compares gpubox's RayService with the add-on, feature by feature.

Sources: AWS docs read through the aws-knowledge tools on 2026-10-26, plus read-only clones that were never run:
- `oss-study/sagemaker-hyperpod-cli` at c550d82 (2026-10-19).
- `oss-study/sagemaker-hyperpod-cluster-setup`.

No AWS API was called.

## Summary

- **What it is.** The add-on is the EKS add-on `amazon-sagemaker-hyperpod-inference`. Its newest version is v2.1.0-eksbuild.1, which is operator v3.7 (2026-09-21). It installs a closed-source operator and AWS's Inference Gateway (Envoy plus the llm-d endpoint picker). It also installs its own copies of KEDA and the AWS Load Balancer Controller. It needs four other add-ons: cert-manager, the S3 and FSx CSI drivers, and metrics-server.
- **What a deploy creates.** For each model you create an `InferenceEndpointConfig`. The operator turns it into a Deployment, a Service and an ALB with TLS. The operator makes a self-signed certificate and imports it to ACM, unless you give your own. It also adds optional KEDA autoscaling and, optionally, a registered SageMaker endpoint.
- **The ALB can't be turned off.** The CRD has no switch for it and no field for its scheme.
- **The ALB is probably internal, but this is still unproven.** The new evidence is that AWS's own one-click stack tags only private subnets, with `kubernetes.io/role/internal-elb`. Until one real run shows `Scheme: internal` and the ALB's security-group rules, the 2026-10-22 open question stays open.
- **What it adds over gpubox.** All of it is multi-replica or big-GPU work:
  - KV-aware and prefix-aware routing between replicas.
  - a tiered KV cache in CPU memory, Redis or tiered storage.
  - disaggregated prefill and decode on p5 or p6 with EFA.
  - a gateway that serves many models behind one endpoint.
  - request limits per pod.
  - a weights cache on node NVMe.
  - an ordered fallback list of instance types.
- **Why little of it helps gpubox today.** gpubox runs one replica per model, for one user, and scales to zero after 15 quiet minutes. Routing between replicas does nothing for one replica.
- **Recommendation: borrow ideas and detect the add-on. Don't adopt it as a second path yet.** The smallest first step is read-only, costs $0, and needs no AWS write: `doctor` and `status` report whether the cluster runs the add-on, and which version. The deploy path stays "later". It is gated on a spike: a real run in the private frame. That run must confirm that the ALB is internal, and that nothing outside the VPC can reach it.
- **The Never list stays as it is.** None of its four items is part of the add-on's deploy path. Section 5 explains why.

## 1. What the add-on installs and runs

| Piece | What it does | Source |
| --- | --- | --- |
| Inference Operator (closed source, `hyperpod-inference-system` namespace) | Reconciles `InferenceEndpointConfig` and `JumpStartModel` (`inference.sagemaker.aws.amazon.com/v1`). Creates the Deployment, the Service, the ALB Ingress (`alb-<name>`), KEDA objects, the cert-manager certificate, and the SageMaker endpoint registration. | [Inference Gateway page, "Integration"](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-inference-gateway.html). [custom certs page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-custom-certs.html) (ingress name). chart `values.yaml:28` (image tag v3.7) |
| Inference Gateway (since v2.0.0-eksbuild.2, on by default) | `InferenceGatewayConfig` (v1alpha1). A body-based router reads `model` from the request body. It sends the request through a Gateway API HTTPRoute to an `InferencePool`. In that pool, the llm-d or EPP endpoint picker scores pods on queue depth, KV-cache use, prefix and LoRA affinity. Its controller may `create` any CRD. | [Inference Gateway page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-inference-gateway.html). [release notes, v2.0.0](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-inference-release-notes.html) |
| KEDA and the AWS Load Balancer Controller, the add-on's own copies | Each needs its own IRSA role. KEDA's reads CloudWatch and AMP. The ALB controller's uses the standard LBC policy, scoped only by its `elbv2.k8s.aws/cluster` tag. | [setup page](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html). `sagemaker-hyperpod-cluster-setup/eks/cloudformation/inference-addon-iam-roles-template.yaml:368-517` |
| Required add-ons | cert-manager (v1.18.2+), the S3 Mountpoint CSI driver, the FSx CSI driver, and metrics-server. "The inference operator will fail to install if any of these dependencies are missing." | [setup page, "Install the dependency EKS Add-Ons"](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html) |
| AWS-side resources | An S3 bucket for TLS certificates (`hyperpod-tls-*`). The operator's execution role uses the managed policy `AmazonSageMakerHyperPodInferenceAccess`. An optional gated-model role. With the gateway, a certificate-issuer role (`AmazonSageMakerHyperPodInferenceGatewayAccess`: ACM import, tag, describe and delete). | same pages |

### Does it need an ALB, a public endpoint, cert-manager, or the internet?

- **The ALB is always created.** The CRD's `loadBalancer` block holds only `healthCheckPath`, `idleTimeoutSeconds` and `routingAlgorithm`. It has no `enabled` field and no `scheme` field (`sagemaker-hyperpod-cli/helm_chart/HyperPodHelmChart/charts/inference-operator/config/crd/inference.sagemaker.aws.amazon.com_inferenceendpointconfigs.yaml:4539-4563`). The operator's role has full rights on `networking.k8s.io` ingresses (`.../config/rbac/role.yaml:59`).
- **Its scheme is probably internal.** Three things point that way:
  - AWS's own one-click EKS stack tags only the private subnets, with `kubernetes.io/role/internal-elb` (`sagemaker-hyperpod-cluster-setup/eks/cloudformation/private-subnet-tagging-template.yaml:62`, called from `main-stack-eks-based-template.yaml:2185-2193`). No template in that repo sets `kubernetes.io/role/elb`.
  - The AWS Load Balancer Controller makes an ALB internal unless the Ingress asks for `internet-facing` (2026-10-22 research, section 2.3).
  - An internet-facing ALB would find no tagged public subnet in that stack.
- **But AWS's manual (CLI) setup still tags the public subnets** with `kubernetes.io/role/elb` ([setup page, "Create the ALB Controller role", step 2](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-setup.html)). AWS's prescriptive guidance says the ALBs are "for external traffic ingestion" ([prescriptive guidance](https://docs.aws.amazon.com/prescriptive-guidance/latest/gen-ai-inference-architecture-and-best-practices-on-aws/amazon-sage-maker-hyper-pod.html)). Not proven either way.
- **Even if internal, the ALB has no request auth.** The docs call it with plain curl. The controller's default security group allows `0.0.0.0/0` on the listener (2026-10-22 research, lines 86-87). So anyone who can route into the VPC can call the model.
- **The gateway also has no request auth by default.** "Endpoints created by the Inference Gateway have no request-level authentication or authorization by default ... access is restricted only by your VPC and network controls" (gateway page, "Important"). JWT auth needs an OIDC issuer and a remote JWKS URL that the gateway can reach.
- **cert-manager is required.** It is a hard dependency, and also issues the gateway's automatic TLS certificates.
- **Internet access.** None is needed for the S3, FSx or local-volume model sources: the S3 gateway endpoint is enough. The `huggingface` source downloads from the Hub, so it needs egress. The operator, KEDA and LBC images come from AWS ECR. In a VPC without NAT, a reconcile would need interface endpoints. The list is at least ECR (api, dkr), STS, ELB (`elasticloadbalancing`), ACM, CloudWatch (`monitoring`), SageMaker API (for endpoint registration), Logs, and S3 (gateway). This list is inferred from the roles' actions and was not tested. ACM and ELB endpoints are not in gpubox's frame today.
- **Can it run fully private?** Probably, if the ALB is internal and its security group is narrowed. `endpointName` must also stay empty, so that the operator registers no SageMaker endpoint, and the deploy must use only the S3 source. That is still a load balancer listening inside the VPC with no auth. It is weaker than gpubox's rule of `kubectl port-forward` on 127.0.0.1. The rule's "private only" clause would allow it. The spirit of "nothing reachable" is looser.

## 2. How a model is deployed, compared with gpubox

gpubox on HyperPod today, from M4a to M4c:
- a KubeRay RayService in the user's namespace, rendered by `src/gpubox/targets/eks/render.py`, running Ray Serve LLM with vLLM.
- weights copied from gpubox's own S3 prefix by init containers (`render.py:94-112`).
- Ray Serve autoscaling with `min_replicas` 0 when idle is on, and `max_replicas` 1 (`render.py:348-352`), plus the KubeRay in-tree autoscaler that removes the worker (`render.py:127-130`).
- access by port-forward on 127.0.0.1, port 8000 only.

| | gpubox RayService | Add-on `InferenceEndpointConfig` |
| --- | --- | --- |
| Model source | gpubox's S3 prefix (S3 mode), or the image | `modelSourceType`: `fsx`, `s3`, `huggingface`, `kubernetesVolume` (CRD:4910-4915). HF supports gated models through `tokenSecretRef` and pinning through `commitSHA`. `JumpStartModel` is a second CRD for the JumpStart catalog. |
| Engine and container | Ray Serve LLM (vLLM) for LLMs. Ray Serve DLC or the user's own Ray code otherwise | Any image in `worker`: vLLM, SGLang, TGI or a DLC. The operator adds sidecars: a reverse proxy, a metrics collector and a data-capture uploader ([release notes, v3.4](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-inference-release-notes.html)). Required fields are only `modelName`, `modelSourceConfig` and `worker`. Instance types must match `^ml\.` (CRD:642-647). |
| Non-LLM models | Yes: embeddings, rerankers, speech, vision, custom Ray code | Yes, as any HTTP container with `/ping` (the default ALB health path, CRD:4542). There is no Ray composition. |
| Multi-node, one replica across nodes | Ray can place vLLM workers on several nodes | No field for it: one pod per replica (no leader/worker or node-count field in the CRD). DPD splits prefill and decode into separate pods, but each pod is still one node. |
| Autoscaling | Ray Serve on ongoing requests. One replica max. To zero after 15 quiet minutes, then the node goes | KEDA on CloudWatch or Prometheus (`autoScalingSpec`, CRD:61-346). `minReplicaCount` 0 is allowed, with an activation threshold to wake from zero (CRD:228-235, and the activation fields at 69 and 141). Waking from zero relies on a metric (ALB request count or SageMaker invocations), so the request that wakes it fails or waits. Nodes scale only through HyperPod's own autoscaling (Karpenter). |
| Routing | Ray Serve's own router. Moot at one replica | ALB `least_outstanding_requests` or `round_robin` (CRD:4555-4562). `intelligentRoutingSpec.routingStrategy`: `prefixaware` (the default), `kvaware`, `session`, `roundrobin` (CRD:960-967). Or the gateway's endpoint picker. The two are mutually exclusive. Intelligent routing can't be added to an existing deployment (CRD:655-660). |
| KV cache | vLLM's own prefix cache in GPU memory | `kvCacheSpec` (CRD:4499): LMCache L1 in CPU memory, L2 in Redis or managed tiered storage. MP mode since v3.7 |
| Prefill and decode | Together, on one replica | `pdSpec` (CRD:5142) on EFA, same AZ, p5 or p6 class only ([release notes, v3.2](https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-inference-release-notes.html)) |
| Health | RayService and Serve health. gpubox's node-health affinity (M4c) | ALB target-group health on `/ping`. The operator's status, with `DeploymentFailed` or `CreationCompleted` in `status.endpoints.sagemaker.state` (2026-10-22 research, line 211) |
| Rollout | KubeRay: in-place `serveConfigV2` updates, a new cluster for other changes. gpubox's consent and plan hash | A Deployment rolling update, owned by the operator (not checked in detail) |
| Invoke | `kubectl port-forward` on 127.0.0.1 | The ALB hostname over HTTPS (a self-signed certificate by default), or SageMaker `InvokeEndpoint` when `endpointName` is set. That is what the `hyp` CLI does: `sagemaker-hyperpod-cli/src/sagemaker/hyperpod/inference/hp_endpoint.py:172-178`. Port-forward to the Service should also work, but is undocumented. |
| Cold start | The image pull and an S3 copy each time a worker comes back | `modelCacheConfig`: a weights cache on node NVMe and image pre-pull (v3.3, plus node affinity in v3.5) |
| Overload | Ray Serve's queue | `worker` `RequestLimits` (v3.1): max concurrent requests, queue size, overflow status code (429) |
| Placement | gpubox picks the group, adds node affinity (M4c), and Kueue labels where the namespace has a queue | `instanceTypes` as an ordered fallback list, `nodeAffinity`, `tolerations`, `priorityClassName` (v3.7), Kueue labels on the object ([Share GPU clusters blog](https://aws.amazon.com/blogs/machine-learning/share-gpu-clusters-across-teams-with-isolation-and-fairness-using-amazon-sagemaker-hyperpod/)) |
| Observability | `gpubox logs` and `status` | Prometheus metrics (TTFT, ITL, `model_requests_received_total` and `_shed_total`), one-click ADOT, AMP and Grafana, CloudWatch logs (opt-in), data capture ([prescriptive guidance](https://docs.aws.amazon.com/prescriptive-guidance/latest/gen-ai-inference-architecture-and-best-practices-on-aws/amazon-sage-maker-hyper-pod.html)) |
| Price | HyperPod node hours only | The same node hours, plus the ALB's hours and LCUs per model. Also KEDA's CloudWatch calls, any interface endpoints, and Redis or tiered storage if L2 is used. No separate add-on fee was found. Whether a registered SageMaker endpoint bills extra wasn't verified. |

### What matters for gpubox's workload (ml-review)

gpubox serves one replica per model, for one user and an agent, and scales to zero.

- **Prefix caching matters most, and gpubox already has it.** Agent and multi-turn traffic repeats long prefixes. When the hit rate is high, prefix caching is "typically the single biggest cost reduction available" (wiki: ml-training/inference-optimization §"6.4 KV-Cache Sharing"). On one replica, vLLM's own prefix cache in GPU memory already gives this. I think it is on by default in vLLM's V1 engine, but didn't verify it for gpubox's pinned vLLM. Prefix-aware or KV-aware routing only helps when there are two or more replicas to pick from (consensus).
- **A CPU-memory KV tier (LMCache L1) is the one cache feature that could help one replica.** Long agent sessions push old prefixes out of GPU memory, and a CPU tier keeps them. It is an engine flag (vLLM with LMCache), not something only the operator can do. So it can be borrowed without the operator (heuristic). It must pass an eval gate before it becomes a default.
- **Disaggregated prefill and decode is out of scope for gpubox.** For "small clusters (1-4 GPUs), don't bother". The reason: "the disaggregation overhead exceeds the gain" (wiki: ml-training/inference-optimization §"7.2 Prefill-Decode Disaggregation"). AWS also limits it to p5 or p6 with EFA.
- **A gateway that serves many models behind one endpoint pays off only with many models and many callers.** gpubox has one app per deployment.
- **Scale to zero: gpubox's behaviour is better for an agent.** Ray Serve holds the first request while a replica starts. KEDA's wake-up waits for a metric, so the first call fails or times out (heuristic, from how KEDA activation works). This was not measured on the operator.
- **Cold start is the gap that matters for gpubox.** It scales to zero, so every wake-up pays the image pull and the weights copy. The operator's NVMe weights cache and image pre-pull are the most useful idea to borrow.

## 3. Pieces that could improve gpubox on HyperPod

| Option | What it gives | Cost to the user | What it breaks |
| --- | --- | --- | --- |
| **A. Detect the add-on (read-only)** in `doctor` and `status`: is the `inferenceendpointconfigs` CRD there, and what is the operator's image tag? | Tells the user their cluster already runs the add-on, and that gpubox's RayService runs beside it without touching it. Warns that the add-on's KEDA and LBC are running. | $0. One extra `kubectl get` with `--context` and `-n`. Cluster reads only. | Nothing. It is a read, like M4c's HyperPod layer. |
| **B. Borrow: a weights cache on node NVMe and image pre-pull** for RayService wake-ups | A faster scale-from-zero on instance types with NVMe | Nothing extra billed (NVMe comes with the instance). It needs a hostPath or local-PV design. | No rule broken, but a hostPath mount is a security review item. Generic. Needs its own plan. |
| **C. Borrow: request limits returning 429** (Ray Serve `max_ongoing_requests` and `max_queued_requests`) | Overload protection, cheaply | $0 | Nothing. It is a Serve config already in the allowlist family. |
| **D. Borrow: an ordered fallback list of instance types** (`instanceTypes`) for the group pick | Deploys still work when the first group is full | $0 | Nothing. It fits M4c's group picker. |
| **E. Borrow: LMCache CPU offload** as an engine option, behind an eval and benchmark gate | Longer agent sessions keep their KV cache | Host RAM only | Must pass the benchmark gate (`recommend --benchmark`). Generic. |
| **F. A second engine path: render an `InferenceEndpointConfig`** where the add-on is already installed | Multi-replica routing, a tiered KV cache, DPD on p5 or p6, the operator's metrics | One ALB per model (hours plus LCUs). If gpubox installed the add-on: four add-ons, three or four IAM roles, a TLS bucket, a bigger CPU node (2026-10-22 research, line 309). | **Nothing public:** the ALB scheme is unproven, the default security group allows `0.0.0.0/0`, and there is no auth on the ALB or the gateway. **Port-forward only:** the ALB listens VPC-wide. **gpubox deletes only what it made:** the operator's role and the LBC's role make the ALB, the ACM certificate and the S3 certificate object. Their own tags scope them, not gpubox's (2026-10-22 research, line 218). **Ruling 19 (no HyperPod write, the `hyp` CLI is never used):** this would be the first write gpubox makes through a HyperPod-owned controller. **Generic:** fine with `InferenceEndpointConfig`. Never use `JumpStartModel`: it is catalog-bound. **Private frame:** needs ACM and ELB endpoints that gpubox's frame doesn't have. The HF source is unusable. S3 mode is fine. |
| **G. gpubox installs the add-on** (in M4d's `hyperpod create`) | Feature parity with the console's quick setup | All of F, plus the add-on's IAM roles and buckets as gpubox resources | Breaks "no HyperPod write" and the frame's narrow IAM. AWS's main stack already turns this off with `EnableHPInferenceFeature=false` (`docs/research/2026-10-26-hyperpod-cluster-setup-templates.md:54`). Keep it off. |

## 4. Recommendation

**Borrow ideas and detect the add-on. Don't adopt it as a second path now.** Revisit option F when both of these are true:
1. a user needs two or more replicas of one model, or a p5 or p6 class model where DPD or a tiered KV cache pays.
2. the spike below shows the ALB is internal and nothing outside the VPC can reach it.

This matches the 2026-10-22 decision (`docs/product-decisions.md:417`). The add-on grew (the gateway, the tiered KV cache, DPD), but every new feature is worth its cost only with many replicas or large GPUs. The ALB is still mandatory and has no auth.

**The smallest first step (option A), $0 and with no AWS write:**
- `hyperpod.py` or `doctor` gains a check that runs `kubectl get crd inferenceendpointconfigs.inference.sagemaker.aws.amazon.com`, and reads the operator Deployment's image tag in `hyperpod-inference-system` (read-only).
- It reports "inference add-on vX present. gpubox doesn't use it", or nothing at all.
- **Test:** unit tests on recorded API-shaped dicts. Then a k3d test that applies the CRD file from the read-only clone (a file, never the chart or the operator). Then the existing real HyperPod rung, which shows "absent" in the frame.

**Next cheap wins, each its own task:**
- request limits returning 429 (C).
- the fallback list of instance types (D).
- then design the NVMe weights cache (B).

**If option F is ever wanted, the spike first.** It needs the human's approval, because it is new spend and installs an add-on.
1. In the per-session private frame, the harness installs the four required add-ons and `amazon-sagemaker-hyperpod-inference` on the frame cluster it owns. That is allowed by M4c's constraint for the frame cluster (`docs/plans/2026-10-25-m4c-hyperpod.md:237`). Set `inferenceGateway.enabled=false` and leave `endpointName` empty.
2. Add the ACM and ELB interface endpoints to the frame. Still no NAT. If the install stalls on a missing private path, stop and ask (Q4).
3. Apply one `InferenceEndpointConfig` with `modelSourceType: s3`, pointing at a small, test-only model already staged in the test bucket, on the frame's CPU or `ml.g5.xlarge` group.
4. Assert with read-only calls:
   - `describe-load-balancers` gives `Scheme == internal`.
   - the ALB's security-group ingress rules (record whether `0.0.0.0/0` appears).
   - no public IP.
   - `kubectl port-forward --address 127.0.0.1` to the Service works.
5. Delete the object. Verify that the ALB, the target group, the `k8s-*` security groups, the imported ACM certificate and the certificate in the TLS bucket are gone. Then remove the add-ons and run the reaper (`--apply`, then `--verify`). The reaper would need the ALB, ACM and add-on kinds.
6. Evidence goes through `record`'s refusal (no account, ARN or names).

The extra cost is about 1 hour of ALB time, a larger CPU node and two or three interface endpoints. That is in addition to run 1's frame cost. That is under a dollar (heuristic, from list prices). Recheck it before approval. Anything other than `Scheme == internal` closes option F for good.

## 5. Why M4c's Never list exists, and whether the add-on changes it

The Never list:
- the plan's constraint (`docs/plans/2026-10-25-m4c-hyperpod.md:236`), from research 2.2 and 2.5.
- the SKILL.md line (`docs/plans/2026-10-25-m4c-hyperpod.md:1229`): "each makes the Ray dashboard or jobs reachable, or grants far more than gpubox needs".

| Item | Why it is there | Does the add-on change it? |
| --- | --- | --- |
| `RayDashboardConnection` | It reaches the Ray dashboard (port 8265), which can submit jobs. It comes from the HyperPod Ray tooling and the access policy. | No. It isn't part of the add-on's deploy path. Keep it. |
| `HyperpodRayEndpointAccessStrategy` and the Ray Endpoint Operator | The operator "generates authenticated public endpoints for dashboard access and remote job submission". See 2026-10-22 research, line 75, and the [Ray capabilities blog](https://aws.amazon.com/blogs/machine-learning/introducing-new-ray-capabilities-on-sagemaker-hyperpod/). | No. It is a separate component from the Inference add-on. Keep it. |
| `AmazonSagemakerHyperpodInferencePolicy`, an EKS access policy | Full access to RayCluster, RayService, `InferenceEndpointConfig` and pods in a namespace, and it "can create a `RayDashboardConnection`". Too broad for the agent (2026-10-22 research, line 105). | No. It is the data scientists' policy, not the add-on's. Even option F would need only rights on `inferenceendpointconfigs` in one namespace, granted by a narrow RBAC Role. Keep it. |
| `InferenceEndpointConfig` (in the linter and the plan's constraint, line 236) | The cut of 2026-10-22: the ALB scheme is unknown, there is no auth, and its resources are made outside gpubox's tags. | The new evidence makes "internal" likely, but nothing is proven. For M4c, keep it in the linter. Its status in product decisions stays "later, gated on the spike", not "never": it is the one item the add-on could unlock. |

## 6. Open questions and what was not verified

1. The ALB's scheme and security-group rules, as the operator really creates them. Only a real run settles this. The operator is closed source.
2. Which VPC interface endpoints a reconcile needs in a VPC without NAT. The list in section 1 is inferred.
3. How a request behaves when it hits a model scaled to zero by KEDA: does it fail, or wait?
4. Whether a registered SageMaker endpoint (`endpointName`) bills anything beyond the nodes.
5. Whether vLLM's prefix cache is on by default in gpubox's pinned vLLM.
6. Rollout details of the operator's Deployment (the surge and readiness gates).

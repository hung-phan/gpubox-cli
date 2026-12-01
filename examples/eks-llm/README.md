# A chat LLM on your EKS cluster

Deploys the chat model as a RayService (vLLM on Ray Serve LLM) in a namespace of your EKS cluster. The cluster needs
KubeRay. `gpubox cluster create` makes a private EKS Auto Mode cluster that has it (it bills until
`gpubox cluster delete`). On such a cluster, first hold its tunnel: `gpubox cluster tunnel -d <cluster ID> &` (127.0.0.1
only); `gpubox status -d <cluster ID>` prints the context.

```bash
gpubox doctor --context <ctx> -n <namespace>
```

```bash
cp -r examples/eks-llm my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --on eks --context <ctx> -n <namespace> --instance-type g6.xlarge --dir my-app
cd my-app
gpubox bootstrap print --eks        # your admin applies it once: this deployment's Pod Identity role
gpubox plan                         # it reads the cluster; no price line
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json   # through a port-forward on 127.0.0.1
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

This example's `[eks]` has `context = "my-cluster"` and `namespace = "gpubox"`. `init` writes yours.

Optional: `ingress_per_copy` in `[eks]` sets the OpenAI ingress replicas for each model copy (0.125, 0.25, 0.5,
1, 2 or 4; default 1). Each takes 1 CPU on the GPU nodes. Raise it only when a benchmark shows that the ingress
limits the calls. A change restarts every model copy.

Cost: the plan shows none. Your cluster's node pool picks the node, and the node bills (a g6.xlarge node is
$0.80/h on EC2 in us-east-1, plus the Auto Mode fee).

`--instance-type g6.xlarge` writes the GPU node type into `[eks.node_selector]`; without it plan stops `gpu-unknown`. Any GPU type your account has capacity for works the same way: with `--instance-type p4d.24xlarge` (8 A100s), gpubox starts two copies of the model (4 GPUs each) on the one node, since the node bills whole; `[scale] max` changes that (see [eks-all-settings](../eks-all-settings/)). On a capacity reservation, see [eks-capacity-reservation](../eks-capacity-reservation/). `gpubox down` keeps the admin-made `gpubox-eks-<ID>` role and its Pod Identity association; your admin removes them.

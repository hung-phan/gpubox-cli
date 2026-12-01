# Two models on one EKS cluster

On EKS, each model is its own deployment: `[models]` is for SageMaker only. Two deployments can share one cluster
and one namespace. Each has its own RayService, its own copies and its own `gpubox down`.

```bash
cp -r examples/eks-two-models two && rm two/chat/gpubox.toml two/embed/gpubox.toml && cd two
gpubox init Qwen/Qwen3-0.6B --on eks --context <ctx> -n <namespace> --instance-type g6.xlarge --dir chat
gpubox init BAAI/bge-small-en-v1.5 --on eks --context <ctx> -n <namespace> --dir embed
```

`chat/` is vLLM on Ray Serve LLM, so it needs a GPU node: `--instance-type g6.xlarge` writes it as
`"node.kubernetes.io/instance-type"` in `[eks.node_selector]` (without one, plan stops with `gpu-unknown`). Any GPU type works: `--instance-type p4d.24xlarge` runs two copies of the model on the one node.

`embed/` is a Ray app on CPU: `init` writes its `app/` (the task's default app, which serves as written, with the
deployment ID in it, so this folder does not ship one) and `engine = "ray"` (EKS runs no TEI).

Each deployment has its own Pod Identity role: your admin applies `gpubox bootstrap print --eks -d <deployment ID>`
once for each of the two IDs (without it, plan stops with `pod-identity-missing`).
Plan, deploy and approve each folder:

```bash
gpubox plan --dir chat
gpubox deploy --dir chat            # exits 3: it waits for your approval
gpubox approve -d <chat deployment ID>
gpubox plan --dir embed
gpubox deploy --dir embed
gpubox approve -d <embed deployment ID>
gpubox invoke --dir chat --file chat/examples/chat.json
gpubox invoke --dir embed --file embed/examples/embed.json
gpubox down --dir chat              # then approve; the same for embed
```

`down` leaves the Pod Identity roles (`gpubox-eks-<ID>`) and their associations, which the admin made.

`gpubox ls` shows both deployments and their IDs. Cost: the plan shows none. The cluster's nodes bill.

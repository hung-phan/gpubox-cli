# A retrieval stack on EKS: embed, rerank, parse

The same three NVIDIA Nemotron 3.5 retrieval models as
[sagemaker-nemotron-retrieval](../sagemaker-nemotron-retrieval/), on your own EKS cluster. On EKS each model is its
own deployment and its own RayService: `[models]` is for SageMaker only, so there is no one-endpoint shape to choose
here — the three simply share a cluster and a namespace.

| Folder | Model | How gpubox serves it | Your code |
|---|---|---|---|
| [embed](embed/) | Nemotron-3.5-Embed-1B-BF16 | your own Ray app (`task = "custom"`) | `app/deployment.py`, written here |
| [rerank](rerank/) | Nemotron-3.5-Rerank-8B-BF16 | gpubox's Ray text-ranking app | none |
| [parse](parse/) | Nemotron-3.5-Parse | your own Ray app (`task = "custom"`, `trust_remote_code`) | `app/deployment.py`, written here |

```bash
cp -r examples/eks-nemotron-retrieval retrieval && cd retrieval
rm embed/gpubox.toml rerank/gpubox.toml parse/gpubox.toml
gpubox init nvidia/Nemotron-3.5-Embed-1B-BF16  --on eks --custom --context <ctx> -n <ns> --instance-type p4d.24xlarge --dir embed
gpubox init nvidia/Nemotron-3.5-Rerank-8B-BF16 --on eks --trust-remote-code --context <ctx> -n <ns> --instance-type p4d.24xlarge --dir rerank
gpubox init nvidia/Nemotron-3.5-Parse --on eks --custom --trust-remote-code --context <ctx> -n <ns> --instance-type p4d.24xlarge --dir parse
```

`--instance-type` writes `"node.kubernetes.io/instance-type"` into `[eks.node_selector]`; without a GPU type plan
stops with `gpu-unknown`. Any GPU type with the memory works — the reranker is the large one at 8.38B parameters in
bf16, the embedder is about 2B and the parser 0.631B. Copy back the one key `init` does not write: `rerank_template`
(rerank). `embed/app/deployment.py` and `parse/app/deployment.py` are this example's own code, with their
`requirements.txt`, and are kept.

Each deployment needs its own Pod Identity role: your admin applies `gpubox bootstrap print --eks -d <deployment ID>`
once per ID, or plan stops with `pod-identity-missing`.

```bash
for d in embed rerank parse; do gpubox plan --dir $d; done
gpubox deploy --dir rerank       # exits 3: it waits for your approval
gpubox approve -d <rerank ID>
gpubox invoke --dir rerank --file rerank/examples/rerank.json
gpubox down --dir rerank         # then gpubox approve
```

Everything else — the refusals each model hits first, why the embedder and the parser each need an app of their own
(the parser's repo brings its own config class, and no engine deployment stages a `.py`), and why `rerank_template`
is what makes the reranker's scores correct rather than merely plausible — is the same on both targets and is written
up in [the SageMaker example's README](../sagemaker-nemotron-retrieval/README.md).

One difference that matters on EKS: `down` leaves the Pod Identity roles (`gpubox-eks-<ID>`) and their associations,
because the admin made them. `gpubox ls` lists all three deployments and their IDs.

## Measured

On a gpubox-made private Auto Mode cluster in a test account, 2026-11-22, one deployment at a time on one
`p4d.24xlarge` (`tests/integration/hyperpod/test_eks_nemotron.py`; the numbers are in
`docs/spikes/bench/eks-nemotron.json`):

| | Deploy | What came back |
|---|---|---|
| rerank | 13 min 32 s | scores 0.1081 and 0.0493, the answering document first |
| parse | 9 min 49 s | 374 characters of Markdown, holding the page's own heading |
| embed | 3 min 36 s | the query 0.458 against the passage that answers it, 0.113 against the unrelated one; a page image embeds too |

The spread is the node and the image, not the model: the reranker went first onto a cold `p4d` that Karpenter had to
launch and an image it had to pull, and the embedder went last onto that warm node. `gpubox cluster create` itself
took 21 minutes. Each deploy renders exactly three objects — a ServiceAccount, a ConfigMap and a RayService — and
after each `gpubox down` the namespace held nothing.

Every plan warns, which is the point of the warnings rather than a problem: `eks-idle`, `eks-replicas`,
`eks-in-cluster-callers`, `eks-gpu`, `eks-fill` and `eks-tracing` on all three, `runs-repo-code` on the two that run
the repo's own code, and on the parser one more worth reading:

```
repo-requirements: the repo lists its own requirements (reference/parsebench/pipeline/requirements.txt, ...);
gpubox installs only what requirements.txt beside gpubox.toml lists (vendored, no network at runtime)
```

That is why `parse/requirements.txt` names `timm`: the model's own modeling code imports
`timm.models.vision_transformer`, the Ray image ships torchvision but not timm, and nothing in the repo's own
requirements files is ever installed.

Cost: your own nodes. Three deployments on one GPU node is possible when the node has the memory for all three, by
giving each the same `[eks.node_selector]` — they are separate RayServices either way, each with its own
`[scale]` and its own `gpubox down`.

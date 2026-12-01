# Every setting: training run

`gpubox.toml` lists every setting a training run (target `sagemaker-training`, `gpubox train init`) takes, with
`[code]` and `[train]`: its default or an example value, what it does and what it bills. A run on EKS
(`eks-training`) takes the same keys and `[eks]` (see [eks-all-settings](../eks-all-settings/)). Bedrock takes
`model`, `task = "chat"`, `region` and `[invoke]`, and refuses the rest: [bedrock-chat](../bedrock-chat/) shows them.

For a complete run, see [sagemaker-fine-tune](../sagemaker-fine-tune/) and [eks-train-from-scratch](../eks-train-from-scratch/).

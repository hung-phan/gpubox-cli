# Two models on one endpoint (SageMaker)

Deploys a chat LLM (vLLM) and an embedder (TEI) on one GPU instance. Each model is its own inference component,
with its own copies and smoke request. One instance bills for both.

```bash
cp -r examples/sagemaker-several-models my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --instance-type ml.g6.12xlarge --add-model embed=BAAI/bge-small-en-v1.5 --dir my-app
cd my-app
gpubox plan                         # one line per model: its engine and its GPUs of the instance's 4
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json                              # the main model
gpubox invoke --model embed --data '{"inputs": ["gpubox deploys models"]}'
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

`--add-model` needs `--instance-type`. Without a partition, each model uses whole GPUs, so the instance must have
one GPU for each (ml.g6.12xlarge has 4). To use slices of one GPU, see [sagemaker-mig](../sagemaker-mig/).

Cost: ml.g6.12xlarge, $5.75/h, for the whole instance. The card splits it by GPUs.

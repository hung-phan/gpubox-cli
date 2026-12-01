# Embeddings on TEI (SageMaker)

Deploys a small embedding model on Text Embeddings Inference, on a CPU instance. You write no code.

```bash
cp -r examples/sagemaker-embeddings-tei my-app && rm my-app/gpubox.toml
gpubox init BAAI/bge-small-en-v1.5 --dir my-app
cd my-app
gpubox plan
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/embed.json
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

Cost: plan picks a CPU type, such as ml.c6i.xlarge at $0.20/h. It bills only while a copy runs.

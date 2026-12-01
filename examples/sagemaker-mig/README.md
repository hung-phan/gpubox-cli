# Two models on MIG slices of one p4d (SageMaker)

Deploys the chat LLM on a `mig-3g.20gb` slice and the embedder on a `mig-1g.5gb` slice. Plan cuts every GPU of the
ml.p4d.24xlarge the same way: `[mig-3g.20gb, mig-1g.5gb]`. gpubox's own test ran this setup on a real p4d.

```bash
cp -r examples/sagemaker-mig my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --instance-type ml.p4d.24xlarge --add-model embed=BAAI/bge-small-en-v1.5 --dir my-app
cd my-app
```

Then add the two `partition` lines of `examples/sagemaker-mig/gpubox.toml` to `my-app/gpubox.toml`: one beside `instance_type`, one in
`[models.embed]`. Set it on every model or on none.

```bash
gpubox plan                         # each slice and the layout
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json
gpubox invoke --model embed --data '{"inputs": ["hi"]}'
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

MIG works in us-east-1, us-east-2, us-west-2, ap-southeast-1, ap-northeast-1, eu-central-1 and eu-west-1.

Cost: ml.p4d.24xlarge, $25.25/h, for the whole instance. The card's share per model is an estimate.

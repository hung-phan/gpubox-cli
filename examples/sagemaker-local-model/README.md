# Your own model files (SageMaker)

Deploys a model that is not on the Hugging Face Hub: a folder on this machine, or an S3 prefix in your account. The
files use the Hub layout (`config.json`, `*.safetensors` or `*.bin`, the tokenizer files), as `save_pretrained`
writes them. Here a small public embedder stands in for a model you trained: save it to a folder, then init the
folder. gpubox never reads the Hub for it again.

```bash
uvx --from huggingface_hub hf download BAAI/bge-small-en-v1.5 --local-dir my-encoder \
  --include "*.json" "*.txt" "*.md" "model.safetensors"
gpubox init ./my-encoder --dir my-app   # model = "local/my-encoder", source = "../my-encoder"
cd my-app
gpubox plan                             # weights: local .../my-encoder, 133.5 MB, digest <12 hex>: ...
gpubox deploy                           # exits 3: it waits for your approval
gpubox approve                          # shows the plan again: type yes
gpubox invoke --file examples/embed.json
gpubox down                             # exits 3: it waits for your approval
gpubox approve
```

From S3 instead: copy the folder to `s3://<bucket>/<prefix>/` and run `gpubox init s3://<bucket>/<prefix> --dir
my-app`. gpubox's operator role reads the prefix and copies it inside S3, so the bucket policy must let that role
read it; the `source-unreadable` error prints the statement to add.

Each plan hashes the files: a changed file gives a new digest, a new plan and a new staging; the same files plan
nothing new. Cost: plan picks a CPU type, such as ml.c6i.xlarge at $0.20/h, billed only while a copy runs, plus the S3
storage of the staged copy until `gpubox down`.

# Train a model from scratch on EKS, then serve it on EKS

A complete project: train a small network (4 inputs, 16 hidden, 3 outputs) from scratch to tell three iris species
apart from four flower measurements. The run is a RayJob on your EKS cluster (Ray Train runs `train.py`, target
`eks-training`). Then `gpubox deploy --from-run` serves it as a RayService in the same namespace.

- `run/`: the training run. `gpubox train init --on eks` wrote `gpubox.toml`, `requirements.txt` (pyarrow, which Ray
  Train needs) and `train/train.py`. `load_base`, `fit` and `score` are written: there is no base model, so the
  "base" is the untrained network.
- `run/data/`: 90 training rows and 60 test rows (`{"id", "features", "label"}`) of the Iris data.
- `serve/`: the serving app. `gpubox init --blank --on eks` wrote it. Its `load` reads `model.pt` and `model.json`
  from `GPUBOX_RUN`, and its `predict` returns each species with its probability.

## Train

```bash
cp -r examples/eks-train-from-scratch iris && cd iris
rm run/gpubox.toml serve/gpubox.toml
gpubox train init --on eks --context <ctx> -n <namespace> --dir run   # your own run ID; keeps train/ and data/
```

`init` sets a node type only for a GPU (`--instance-type`). This run is CPU: add the node type and the limits of
`examples/eks-train-from-scratch/run/gpubox.toml` to `run/gpubox.toml`:

```toml
[eks.node_selector]
"node.kubernetes.io/instance-type" = "m5.2xlarge"

[train]
max_runtime = "30m"
max_cost_usd = 2.0
```

Your admin applies `gpubox bootstrap print --eks -d <run ID>` once: the run writes its output to S3.

```bash
gpubox train plan --dir run         # the node's EC2 rate (an estimate) and the most the run can bill
gpubox train run --dir run          # exits 3: it waits for your approval
gpubox approve -d <run ID> --command train
gpubox status -d <run ID>           # training, then trained, and the gate's verdict
```

On this machine (CPU, 2 s), the same `train.py` gave: `passed: accuracy base 0.01667 -> tuned 0.9333 (n=60 units,
gain +0.9167; the 95% lower bound +0.8333 > +0.00)`.

## Serve

```bash
gpubox init --blank --on eks --context <ctx> -n <namespace> --dir serve   # keeps app/deployment.py and examples/
```

The serving app has its own Pod Identity role: your admin applies `gpubox bootstrap print --eks -d <serve deployment
ID>` too (without it, deploy stops with `pod-identity-missing`).

```bash
gpubox deploy --dir serve --from-run <run ID>   # exits 3; S3 mode (the default) is needed for a run
gpubox approve -d <serve deployment ID>
gpubox invoke --dir serve --file serve/examples/request.json
```

The reply: `[{"label": "Iris-virginica", ...}, ...]`.

## Remove

```bash
gpubox down --dir serve             # then gpubox approve
gpubox down -d <run ID>             # then gpubox approve -d <run ID> --command down; --purge deletes the output
```

`down` leaves the two Pod Identity roles (`gpubox-eks-<ID>`) and their associations, which the admin made. The admin
deletes them when the deployments are gone.

## Cost

The plan has no price for the serving app: your cluster's nodes bill. The run: one m5.2xlarge node, $0.38/h on EC2
in us-east-1 (plus the Auto Mode fee), for a few minutes, and a CPU node for the Ray head.

## Data

`run/data/` holds the [Iris data](https://huggingface.co/datasets/scikit-learn/iris) (revision
`0bda0ce801be0fa2f464ff845a9d5ceae99aad7d`, CC0 1.0): 20 rows of each species for the test file (a fixed shuffle),
the rest for training.

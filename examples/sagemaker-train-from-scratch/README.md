# Train your own model from scratch on SageMaker, then serve it on SageMaker

A complete project: you write the model and the training code, with no Hugging Face model. Here, a small network (4
inputs, 16 hidden, 3 outputs) learns to tell three iris species apart from four flower measurements. The run is one
SageMaker training job (target `sagemaker-training`). Then `gpubox deploy --from-run` serves it on a SageMaker
endpoint. It is the SageMaker form of [eks-train-from-scratch](../eks-train-from-scratch/), with the same code.

- `run/`: the training run. `gpubox train init` (no model ID) wrote `gpubox.toml`, `requirements.txt` and
  `train/train.py`. `load_base`, `fit` and `score` are written: there is no base model, so the "base" is the
  untrained network. The image already has torch, so `requirements.txt` lists nothing.
- `run/data/`: 90 training rows and 60 test rows (`{"id", "features", "label"}`) of the Iris data.
- `serve/`: the serving app. `gpubox init --blank` wrote it. Its `load` reads `model.pt` and `model.json` from
  `GPUBOX_RUN`, and its `predict` returns each species with its probability.

## Train

```bash
cp -r examples/sagemaker-train-from-scratch iris && cd iris
rm run/gpubox.toml serve/gpubox.toml
gpubox train init --dir run         # no model ID: --dir names the run; keeps train/ and data/
```

`init` writes `spot = true`, `max_runtime = "120m"` and `max_cost_usd = 25.0`. Set them as
`examples/sagemaker-train-from-scratch/run/gpubox.toml` has them (`false`, `"30m"` and `2.0`), or keep them.

```bash
gpubox train plan --dir run         # the rate, the most the run can bill, the quota checks
gpubox train run --dir run          # exits 3: it waits for your approval
gpubox approve -d <run ID> --command train
gpubox status -d <run ID>           # training, then trained, and the gate's verdict
gpubox logs -d <run ID> --since 2h  # the step=<n> loss=<x> lines
```

## Serve

```bash
gpubox init --blank --dir serve     # keeps app/deployment.py and examples/
gpubox deploy --dir serve --from-run <run ID>   # exits 3
gpubox approve -d <serve deployment ID>
gpubox invoke --dir serve --file serve/examples/request.json
```

The reply: `[{"label": "Iris-virginica", ...}, ...]`. The run and the app both have no model, so `--from-run`
accepts the run (a run serves only on the base it trained on).

## Remove

Remove the serving app first, then the run. `gpubox down -d <run ID>` keeps the run's outputs (`--purge` deletes them).

```bash
gpubox down --dir serve             # then gpubox approve
gpubox down -d <run ID>             # then gpubox approve -d <run ID> --command down
```

## Cost

The run: ml.c5.xlarge, $0.20/h on demand, for a few minutes. The endpoint: plan picks a CPU type, such as
ml.c6i.xlarge at $0.20/h, while a copy runs.

## Data

`run/data/` holds the [Iris data](https://huggingface.co/datasets/scikit-learn/iris) (revision
`0bda0ce801be0fa2f464ff845a9d5ceae99aad7d`, CC0 1.0): 20 rows of each species for the test file (a fixed shuffle),
the rest for training.

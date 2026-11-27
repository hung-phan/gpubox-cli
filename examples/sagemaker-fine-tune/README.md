# Fine-tune a classifier on SageMaker, then serve it on SageMaker

A complete project: fine-tune a small encoder (`distilbert/distilbert-base-uncased`) to sort bank customer messages
into 10 intents, on one CPU training job. gpubox's eval gate compares the base and the tuned model on a held-out test
file. Then `gpubox deploy --from-run` serves the tuned model on a SageMaker endpoint.

- `run/`: the training run. `gpubox train init` wrote `gpubox.toml`, `requirements.txt` and `train/train.py`. In
  `train.py`, `load_base`, `fit` and `score` are written: 4 epochs of full fine-tuning, accuracy per test row.
- `run/data/`: 400 training rows and 100 test rows (`{"id", "text", "label"}`), 10 intents of BANKING77.
- `serve/`: the serving app. `gpubox init --custom` wrote it. Its `load` reads the tuned model from `GPUBOX_RUN`, and
  its `predict` returns the top 3 intents.

## Train

```bash
cp -r examples/sagemaker-fine-tune intent && cd intent
rm run/gpubox.toml serve/gpubox.toml
gpubox train init distilbert/distilbert-base-uncased --dir run   # your own run ID; keeps train/ and data/
```

`init` writes `max_runtime = "120m"` and `max_cost_usd = 25.0`. Set them as `examples/sagemaker-fine-tune/run/gpubox.toml`
has them (`"60m"` and `5.0`), or keep them.

```bash
gpubox train plan --dir run         # the rate, the most the run can bill, the quota checks
gpubox train run --dir run          # exits 3: it waits for your approval
gpubox approve -d <run ID> --command train
gpubox status -d <run ID>           # training, then trained, and the gate's verdict
gpubox logs -d <run ID> --since 2h  # the step=<n> loss=<x> lines
```

On this machine (CPU, 73 s), the same `train.py` on the same data gave: `passed: accuracy base 0.09 -> tuned 0.98
(n=100 units, gain +0.89; the 95% lower bound +0.8300 > +0.00)`. The base has a new, untrained head, so it is at
chance.

## Serve

```bash
gpubox init distilbert/distilbert-base-uncased --custom --dir serve   # keeps app/deployment.py and examples/
gpubox deploy --dir serve --from-run <run ID>   # exits 3
gpubox approve -d <serve deployment ID>
gpubox invoke --dir serve --file serve/examples/request.json
```

The reply: `[{"label": "cancel_transfer", "score": 0.86}, ...]` (on this machine, from the model trained above).

## Remove

Remove the serving app first, then the run. `gpubox down -d <run ID>` keeps the run's outputs (`--purge` deletes them).

```bash
gpubox down --dir serve             # then gpubox approve
gpubox down -d <run ID>             # then gpubox approve -d <run ID> --command down
```

## Cost

The run: ml.c5.xlarge, $0.20/h on demand, less on spot (`spot = true`). The card shows the most it can bill. The
endpoint: plan picks a CPU type, such as ml.c6i.xlarge at $0.20/h, while a copy runs.

## Data

`run/data/` holds rows of [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (revision
`1846984189f2bc0ac51c6fc3a600fa9e1714e0c6`), by PolyAI, under CC BY 4.0: the first 40 training rows and the first 10
test rows of intents 0 to 9, with the label name in place of its number. No test text is in the training rows.

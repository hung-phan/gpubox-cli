# Your own Ray Serve code (SageMaker)

Deploys your own Ray Serve code with no model, on a CPU instance.

```bash
cp -r examples/sagemaker-own-ray-code my-app && rm my-app/gpubox.toml
gpubox init --blank --dir my-app
cd my-app
```

`app/deployment.py` is init's file with `load` and `predict` written: it counts the words of `{"inputs": "<text>"}`
and returns the three most common. `gpubox init` keeps it and adds `app/gpubox_serve/`, the runtime it runs on. Change
the two functions for your own code, and keep the rest of the file.

List in `requirements.txt` only the packages your code imports that the Ray image does not have.

```bash
gpubox plan                         # it also writes gpubox.lock
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/request.json       # {"words": 2, "top": [["hello", 1], ["world", 1]]}
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

For a GPU, add `--instance-type ml.g6.xlarge` to `init`. To load Hub repos, add `--weights NAME=org/repo`.

Cost: plan picks a CPU type, such as ml.c6i.xlarge at $0.20/h. It bills only while a copy runs.

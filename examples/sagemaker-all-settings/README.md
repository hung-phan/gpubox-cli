# Every setting: SageMaker endpoint

`gpubox.toml` lists every setting a SageMaker deployment takes: its default or an example value, what it does and
what it bills. The settings that are off for this app (they need a Ray app, an image or a MIG type) are comment lines
that say why. The file loads as it is, and deploys a chat model and an embedder on one ml.g6.12xlarge ($5.75/h).

Use it as a reference: copy a line into the `gpubox.toml` that `gpubox init` wrote for you.

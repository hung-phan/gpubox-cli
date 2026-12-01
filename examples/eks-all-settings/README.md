# Every setting: EKS deployment

`gpubox.toml` lists every setting an EKS deployment (target `eks`) takes, with `[eks]` in full: its default or an
example value, what it does and what it bills. The SageMaker-only settings are comment lines that say so. The file
loads as it is (a vLLM chat model). Your cluster's nodes bill; the plan has no price line.

Use it as a reference: copy a line into the `gpubox.toml` that `gpubox init --on eks` wrote for you.

# A chat LLM on vLLM (SageMaker)

Deploys a 0.6B chat model on vLLM, behind a private SageMaker endpoint. You write no code.

```bash
cp -r examples/sagemaker-llm-vllm my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --dir my-app
cd my-app
gpubox plan                         # the type, $/h, the cold start, the warnings
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

Cost: plan picks the cheapest type that holds the model and that your quotas allow. For this model that is a one-GPU
type, such as ml.g6.xlarge at $1.13/h. It bills only while a copy runs: it scales to zero after the calls stop.
If that type has no capacity in your region (deploy fails with `capacity/endpoint-failed`), `--instance-type` on
`init` picks another one, for example `gpubox init Qwen/Qwen3-0.6B --instance-type ml.p4d.24xlarge --dir my-app`
($25.25/h; the type this example was tested on).

The model can think before it answers. To turn that off for one call, add
`"chat_template_kwargs": {"enable_thinking": false}` to the request body.

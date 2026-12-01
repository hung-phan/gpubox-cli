# A chat model on Amazon Bedrock

Bedrock serves the model. gpubox makes one application inference profile for it. There is no instance, no cold
start and no hourly bill. Each call bills its tokens, and nothing caps the spend.

```bash
cp -r examples/bedrock-chat my-app && rm my-app/gpubox.toml
gpubox init openai.gpt-oss-20b-1:0 --on bedrock --dir my-app
cd my-app
gpubox plan                         # token_price: USD per 1K input and output tokens
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json
gpubox down                         # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
```

Find the model ID in the Bedrock console. If plan stops with `bedrock-model-not-allowed`, your admin adds the
model to the stack: `gpubox bootstrap print --bedrock-model <id>` prints the command. Set `max_tokens` on each call.

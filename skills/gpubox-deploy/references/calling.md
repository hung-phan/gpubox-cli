# Calls, logs and status

- `gpubox invoke --dir <dir> --data '<body>' --json` makes a private, signed call with the app's `[invoke]` defaults:
  content type, accept and CustomAttributes.
  - Send a body shaped like init's example file (`[invoke] example`), never one you invented.
  - `--file <path>` sends a file's bytes instead. `--route <path>` sends `route=<path>` instead of `[invoke]`'s
    route (its other CustomAttributes stay).
  - On a `wake = "traffic"` deployment at 0 copies, a call wakes one billed instance and its copies, and answers
    `waking`. Do not use it as a free check (read `gpubox status` instead).
  - `--output <file>` writes the reply to a new file (`--force` replaces one). With `--json`, the document has
    `bytes` and `output` (the path), not the reply. Read the file.
  - A JSON reply has `summary` beside `body`: for a list of vectors (a TEI embeddings answer, one per input) `count`
    and `length`, else the top-level `type`, its `keys` or `count`, and `bytes`. Do not call again for the shape.
  - If `gpubox.toml` does not load (mid-edit), `invoke` still calls the live deployment and warns
    `invoke-defaults`.
## Another service calls it
`gpubox invoke` is this machine's CLI. `gpubox ui`'s `/r/<deployment>/<route>` binds to 127.0.0.1 for the
person at this machine. Neither is how a deployed service calls the model. A service calls SageMaker directly:

- **What it needs:** the region, `EndpointName` = `gpubox-<deployment>`, `InferenceComponentName` = the same
  `gpubox-<deployment>` (a single-model deployment). A `[models]` one is `gpubox-<deployment>-m<slot>`, and `m0`
  holds the endpoint's name. `gpubox status --dir <dir> --json` names the deployment.
- **The route** goes in `CustomAttributes`, exactly as `gpubox invoke --route` sends it. An own-code app with one
  route needs `route=/predict` (whatever `[invoke] routes` names). An engine's OpenAI routes take the path there
  too.

```python
import boto3

rt = boto3.client("sagemaker-runtime", region_name="<region>")
reply = rt.invoke_endpoint(
    EndpointName="gpubox-<deployment>",
    InferenceComponentName="gpubox-<deployment>",
    ContentType="application/json",
    CustomAttributes="route=/predict",
    Body=b'{"...": "a body shaped like the app\'s example"}',
)
print(reply["Body"].read())
```

- **The caller's IAM role** needs `sagemaker:InvokeEndpoint` (and `sagemaker:InvokeEndpointWithResponseStream` to
  stream) on `arn:aws:sagemaker:<region>:<account-id>:endpoint/gpubox-<deployment>`. That role is the caller's own.
  The person grants it, not you.
- **At zero copies** a `wake = "traffic"` deployment answers the first call `waking` while it starts. The calling
  service needs a retry, or the deployment must stay warm ([Keep warm](keep-warm.md)).

- `invoke` errors:
  - `zero-copies` (exit 15): a `wake = "start"` deployment is at 0 copies, and the call woke nothing. Run `gpubox start
    --dir <dir> --json` (it files a plan and exits 3). Ask the person to approve it as Deploy step 5 says. Then
    send it again.
  - `waking` or `model-loading`: wait a few minutes (`gpubox status --dir <dir> --json`), then try once more.
  - `load-failed` (class `model-load`): the model failed to load and never will as it is. Report the cause and
    `gpubox logs`. Do not retry.
  - `bad-body`: `[invoke]` says JSON and the body is not. gpubox never evaluates an app's own `input_schema`.
    The app checks its own input.
  - `unknown-route`: the `route=` is not a deployed route (TEI takes none). The error lists the routes.
- `gpubox invoke --job --dir <dir> --output <file> --data '<body>'` runs a video or image generation job. It submits
  the body, waits for the job, writes the result to the file and removes the job
  ([video and image generation](diffusion.md)). `--image`, `--video` and `--audio <path>` add input files.
- `gpubox invoke --stream --dir <dir> --data '<body>'` prints a vLLM route's or a Bedrock model's reply as
  server-sent events while the model generates it (the body needs `"stream": true`, and no `--json`).
  - Without `--stream`, a reply must come within 60 s. For a long generation, stream it (up to 8 min).
  - At the end, stderr gives the time from the call to the first event and to the end, and gpubox's own setup time
    before it.
- A chat model whose template has a thinking switch (plan's `reasoning-max-len` warning): add
  `"chat_template_kwargs": {"enable_thinking": false}` to the request body to stop thinking for one call. vLLM hands
  it to the chat template.
- Payloads: AWS's limit is 25 MB, but its FAQ still says 6 MB. Keep a request or reply under 6 MB, or put the data
  in S3 and pass its key. A job longer than 60 s needs the long jobs procedure in own-images.md.
- Scripts and SDKs call a deployment through `gpubox ui`'s local `/r/<deployment>/<route>` surface on 127.0.0.1,
  with `Authorization: Bearer <key>`.
  - The key is in `~/.gpubox/proxy-key`. The human rotates it with `gpubox ui --rotate-key`.
  - An OpenAI SDK takes `base_url="http://127.0.0.1:8000/r/<deployment>/v1"`. `model` is the deployment ID or the
    Hub ID. `GET /r/<deployment>/` lists the routes, their limits and whether they stream.
  - It answers in the route's own error shape. On a `wake = "start"` deployment at 0 copies, it wakes nothing (409
    `zero-copies`). On a `wake = "traffic"` one, it wakes one billed instance and its copies and
    answers 503 `waking` with `Retry-After`.
  - It refuses browser pages and media URLs (images and audio: below).
  - Give the human this, not credentials. Never read the key file (see Never). For a local URL, they run `gpubox ui`
    in their own terminal (it can approve plans, so it is theirs). Then give them the URL. Give them a curl that
    reads the key itself, for them to run, e.g. embeddings: `curl -s http://127.0.0.1:8000/r/<deployment>/v1/embeddings -H "Authorization:
    Bearer $(cat ~/.gpubox/proxy-key)" -H 'Content-Type: application/json' -d '{"model": "<deployment>", "input": "hi"}'`
    (OpenAI's shape, not the TEI example's. `usage` counts may read 0).
  - Each `/r/` reply has an `x-request-id` (`gbx-...`). `gpubox logs --request-id <id> --json` reads the
    deployment's lines around that call.
- Send images and audio on a Ray app's routes as plain base64 in `inputs` (no `data:` prefix). Or send the
  raw body with its content type (`--file <path>`, with `[invoke] content_type` set to the file's type).
  - Any URL, `data:` URLs included, gets a 400 `remote-url`. The app never fetches one, isolated or not.
  - A vLLM vision chat route keeps OpenAI-style `data:` URLs in its messages.
- The text-to-speech routes answer WAV (`audio/wav`), their one reply type. An OpenAI client that
  omits `response_format` gets WAV, not OpenAI's mp3, and any other format gets a 400. Save the reply with `--output`.
- On a Ray task's default app, a text longer than the model reads is cut to that length by default. Send
  `"truncation": "do_not_truncate"` in `parameters` to get a 400 `input-too-long` instead (the app's README says
  each task's rule).
- Generation stops at its 55 s deadline, counted from the call's arrival. A call that reaches it answers what it
  made, marked `gpubox-cut=max_time` in the reply's CustomAttributes (a long transcript then misses its tail). The
  mark is in `custom_attributes` in `gpubox invoke --json` (stderr without `--json`), the page's status line,
  `/r/`'s `X-Amzn-SageMaker-Custom-Attributes` header, and a `{"gpubox": "cut"}` line in `gpubox logs`.
  SageMaker's relay of the mark is not verified on AWS. To avoid it, ask for fewer beams, fewer new
  tokens or shorter audio.
- `gpubox ui` gives the human one page per deployment. It has a route picker (each route with its example), a
  request editor filled from `[invoke]`, and a file input for image and audio routes. It shows the reply by its
  type: JSON, raster images and audio inline, a token stream as it comes. Any other type, SVG included, downloads. An `image/png` (any raster) reply shows inline whatever the route.
  On a video or image app (SGLang jobs), Send submits a job. The result plays or shows when the job ends. A reload
  resumes it (up to 8 jobs at once, 4 per deployment). Its script panel has boto3, AWS CLI and SageMaker SDK code,
  and OpenAI SDK, HTTP (through `/r/`) and streaming code where the route has them. A direct call at 0 copies acts
  as [Deploy details](deploy-details.md#will-others-call-this) says.
- `ui_routes` in init's JSON lists only the routes that `gpubox ui`'s `/r/` serves and a direct call does not. `[]` is
  normal.
- Every healthy start of TEI on CPU logs `ERROR Could not start ORT backend: ... onnx/model.onnx does not exist`
  (gpubox stages no ONNX file, so TEI's own backend serves). It is expected. Do not report it.
- A TEI reranker's `/rerank` scores are sigmoid(logit), between 0 and 1 (TEI's default). `"raw_scores": true`
  returns the logit. The model's own library returns the logit by default, so a model card's numbers can differ.
- `gpubox status --dir <dir> --serving --json` also reads a vLLM deployment's serving metrics with one request to a
  copy (`serving`: `ttft_s` and `itl_s` means since the copy started, `waiting` and `kv_cache_used` now). That
  request is traffic and keeps the copy up. Use it only when the human asks how the model is serving, never in a
  loop. The read is skipped unless a copy is serving (`serving_skipped` says why, and sends nothing). A failed
  read is `serving_error` (its code). Status still succeeds. Under `wake = "traffic"` (or an older deployment
  with a wake alarm), a release that races the read can still wake one. `serving_error` is then `zero-copies` or
  `waking`. `serving_fix` says how to release it. Relay it.

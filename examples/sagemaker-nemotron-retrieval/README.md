# A retrieval stack on SageMaker: embed, rerank, parse

The three NVIDIA Nemotron 3.5 retrieval models, each on its own endpoint: an embedder for search, a reranker that
reorders the candidates, and a document parser that turns page images into Markdown. Every one of them is multimodal,
so this stack searches page images — charts, tables, infographics — and not only text.

| Folder | Model | How gpubox serves it | Your code |
|---|---|---|---|
| [embed](embed/) | Nemotron-3.5-Embed-1B-BF16 | your own Ray app (`task = "custom"`) | `app/deployment.py`, written here |
| [rerank](rerank/) | Nemotron-3.5-Rerank-8B-BF16 | gpubox's Ray text-ranking app | none |
| [parse](parse/) | Nemotron-3.5-Parse | your own Ray app (`task = "custom"`, `trust_remote_code`) | `app/deployment.py`, written here |

## Why three endpoints and not one

One SageMaker endpoint can serve several models — that is what `[models.<name>]` is for, and
[sagemaker-several-models](../sagemaker-several-models/) shows it. It does not work for these three, and the refusal
says why:

```
preflight/models-ami-mismatch: [models.parse]'s vllm image needs another AMI than the main model's,
and one endpoint runs one AMI
```

A `[models]` slot takes a vLLM, TEI or SGLang model, never a Ray app. All three of these are Ray apps, so none of
them can be a slot at all — the refusal above is what you get while the parser still looks like a vLLM model. A Ray
container and a vLLM container also need different SageMaker inference AMIs, and one endpoint runs one AMI.
`[models]` pairs engine models that share one, such as a vLLM chat model with a TEI embedder.

## Deploy them

Each folder is its own deployment, with its own ID, its own `gpubox approve` and its own `gpubox down`.

```bash
cp -r examples/sagemaker-nemotron-retrieval retrieval && cd retrieval
rm embed/gpubox.toml rerank/gpubox.toml parse/gpubox.toml
gpubox init nvidia/Nemotron-3.5-Embed-1B-BF16  --custom --dir embed
gpubox init nvidia/Nemotron-3.5-Rerank-8B-BF16 --trust-remote-code --dir rerank
gpubox init nvidia/Nemotron-3.5-Parse --custom --trust-remote-code --dir parse
```

Then copy back from this folder's `gpubox.toml` files the keys `init` does not write: `rerank_template` (rerank) and the
`[invoke]` blocks. `init` writes `rerank/app/`, so that folder ships none; `embed/app/deployment.py` and
`parse/app/deployment.py` are this example's own code and are kept, with their `requirements.txt`.

```bash
for d in embed rerank parse; do gpubox plan --dir $d; done
gpubox deploy --dir rerank        # exits 3: it waits for your approval
gpubox approve -d <rerank ID>     # shows the plan again: type yes
gpubox invoke --dir rerank --file rerank/examples/rerank.json
gpubox down --dir rerank          # then gpubox approve
```

## What each model refuses first, and why the fix is right

- **rerank** without `--trust-remote-code`: `preflight/remote-code: the repo brings its own model code (auto_map) for
  model type mistral3, which TEI 1.9.4 doesn't implement`. The reranker is a `Mistral3ForSequenceClassification` whose
  code ships in the repo. TEI implements the model types it lists and no others, so running this one means running the
  repo's code — the human's decision, which is what the flag records.
- **embed**: `preflight/app-not-written`. gpubox has no catalog app for a multimodal embedder: TEI implements no
  `mistral3`, and vLLM's pooling table has no `Mistral3Model`. vLLM can be coerced into pooling an unlisted
  architecture, but its own documentation says pooling support "is not guaranteed to provide any performance
  improvements over using Hugging Face Transformers or Sentence Transformers", so a Ray app that calls the model the
  way its card does is the honest path, not a worse one.
- **parse**: this one looks like a plain vision-chat model and is not. `RadioMBartPrefixForCausalLM` is in vLLM's
  multimodal table, so `gpubox init nvidia/Nemotron-3.5-Parse` plans on vLLM with no edit — and the endpoint never
  becomes healthy. The repo's `config.json` points `auto_map` at its own config class
  (`hf_nemotron_parse_config.NemotronParseConfig`), and a vLLM or TEI deployment stages no `.py` at all, so vLLM
  can't read the config however well it serves the architecture. gpubox now refuses that combination up front
  (`preflight/remote-code`) instead of billing 19 minutes of GPU for a failed ping check, which is what it cost to
  find. The fix the refusal names is this folder: `--custom --trust-remote-code`, a Ray app that calls
  `AutoModel`/`AutoProcessor` the way the card does. The one package the Ray image lacks is `timm`, which the model's
  own modeling code imports; `parse/requirements.txt` lists it and gpubox vendors the wheel.

## The one setting that decides whether reranking is correct

`rerank_template` in `rerank/gpubox.toml`:

```toml
rerank_template = "query: {query}\n\npassage: {text}"
```

That is exactly what the model's own `chat_template.jinja` renders for a query/document pair. Without it the Ray
rerank app encodes the tokenizer's default pair instead, which does not fail — it returns plausible scores in the
wrong format, and the ranking is quietly worse. If you serve a reranker whose card joins query and document in a
format of its own, read that template and put it here.

Two differences from the model card worth knowing: the app returns `sigmoid(logit)` rather than the card's raw
logits, which is the same ordering; and the card's template escapes `[` and `<` in document text, which this app does
not, so a document containing those characters is scored slightly differently from the card's example.

## What the reranker here cannot do

gpubox's Ray text-ranking app tokenises text pairs, so it reranks **text** documents. The model also reranks page
images, which needs its processor rather than its tokenizer — that is a `gpubox init --custom` app, like `embed/`.
The same applies to the embedder's image path, which `embed/app/deployment.py` does implement: send
`{"kind": "passage", "items": [{"image": "<base64>"}]}`.

## Requests

```bash
gpubox invoke --dir embed  --file embed/examples/embed.json    # {"embeddings": [[...2048 floats]], "dim": 2048}
gpubox invoke --dir rerank --file rerank/examples/rerank.json   # [{"index": 0, "score": ...}, ...]
gpubox invoke --dir parse  --file parse/examples/parse.json     # {"markdown": "...boxes and classes..."}
```

The reranker answers on two routes with **different bodies**, and sending one to the other is a 400 (measured, by
getting it wrong here first): `/rerank` is the TEI shape, `{"query": ..., "texts": [...]}`, and it is the route
`[invoke]` sets; `/v1/rerank` is the Cohere shape, `{"query": ..., "documents": [...], "top_n": n}`, which for a Ray
app is `proxy_only` — it reaches the app through `gpubox ui`'s proxy, not through a direct endpoint invoke.

`parse/examples/parse.json` is one page image, base64, as `{"image": "..."}`. The app sends the control-token task
prompt the model expects (`</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`) and keeps
the tokens in the answer, because the repo's own `postprocessing.py` reads them to get the boxes back. Override it
per request with `{"prompt": "<other control tokens>"}` and the length with `{"max_new_tokens": n}`; the model card
lists the other prompts and the single/double/triple-pass modes.

## Measured

All three on one `ml.p4d.24xlarge` in a test account, 2026-11-22, one endpoint at a time
(`tests/integration/aws/test_t2_nemotron.py`):

| | What it took | What came back |
|---|---|---|
| rerank | 21 min 54 s to deploy the first time, 14 min once the weights were in the account's cache | two scores on `/rerank`, the answering document first |
| parse | 12 min to deploy; **4.4 s** for one page, end to end through `gpubox invoke` | 374 characters of Markdown with bounding boxes, holding the page's own heading |
| embed | deployed and called inside the pair's 32 min | the query closer to the passage that answers it than to the unrelated one, and a base64 page image embeds on the same route |

A deploy is dominated by staging and loading the weights, not by gpubox: about 2 minutes of that is the container
starting. Every run ended with nothing left billing (the test tears each endpoint down and then verifies).

Two limits worth knowing before you send real pages to the parser, now with the measurement behind them. One page
answered in 4.4 seconds against SageMaker's 60-second invoke limit, so the common case is not close to the edge —
but that page produced 374 characters. What scales is the answer's length, not the image: the app asks for at most
4096 new tokens (the model's own ceiling is 8744), and a dense page whose Markdown runs to thousands of tokens can
pass 60 seconds. Lower `max_new_tokens` per request, or split the page. The 4.4 s was on `ml.p4d.24xlarge`, which is
the best case; left to choose, `plan` picks the cheapest GPU that fits and that is slower. And a custom Ray app has
no jobs path, so there is no async route to fall back on.

Cost: each endpoint bills for its own instance while a copy runs, and nothing at zero with the defaults
(`idle = "on"`, `warm_window = "4h"`). `gpubox plan` shows the type it picked and the rate for your region.

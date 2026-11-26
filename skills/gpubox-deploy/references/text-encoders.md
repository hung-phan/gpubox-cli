# Text encoders and classifiers: write and speed up the app

For the encoder tasks a Ray app serves: text classification that TEI does not take, zero-shot
classification, and an encoder of your own (`task = "custom"`). Encoder embeddings, rerankers and the classifiers TEI
runs need no app. Embedders and rerankers that TEI and vLLM cannot run get a Ray app on TEI's routes
([engines](engines.md)). The rest of the rail is in [Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- The Hub library's pipeline on every call: its pre- and post-processing in Python around one forward pass.
- One forward per request unless Serve batches it. Serve's batches reach `predict_batch` only for text
  classification. Zero-shot does not get them, and `custom` does not (its skeleton passes no batch).
- Weights in float32 on a CPU copy (gpubox's default there). On the GPU, the checkpoint's own dtype, which
  can be float32 too (its `config.json` and the safetensors header say).
- Zero-shot classification runs the model once per candidate label: the cost grows with the labels a request sends.
- The first request after a start pays for what the framework prepares lazily.

## Try, in order
### Same outputs
1. Call the model directly: the tokenizer, one forward under `torch.inference_mode()`, and the head's own score
   function. Load it with `checked_load`.
2. Batch within a request: put its list of `inputs` in one forward. Pad to the longest of them, never to a fixed
   maximum. For zero-shot, put one text's label pairs in one batch. For text classification, also
   send Serve's batches through `predict_batch`, to write-the-app.md's contract. Keep the fast tokenizer.
3. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
4. Warm up in `load()`: one short input and one at the maximum length.
5. `torch.compile` with input lengths padded to a few buckets, each warmed in `load()`. A new shape recompiles
   during a request. On a CPU copy, read
   write-the-app.md's compile note first.

### Changes outputs: the human decides
6. Half precision on the GPU, by write-the-app.md's rule.
7. Truncate inputs shorter than the default does: a shorter limit.

## Keep
- `checked_load` for the head, and the head's score function as the config says it. It is a regression head's raw
  value, sigmoid for a multi-label or one-logit head, and softmax otherwise (`gpubox_serve/stub_pipeline.py`, `squash`).
- Honour the parameters the task takes as the default honours them. Text classification: `top_k` and
  `function_to_apply`. Zero-shot: `candidate_labels`, `hypothesis_template` and `multi_label`, with the entailment
  label from the config. Parameters outside the task's list stay refused (`params`), never ignored.
- The text tasks' one rule for a long input. Cut the input to the model's length by default (`model_length`). With
  `"truncation": "do_not_truncate"`, give a 400 `input-too-long`, never a 500. Zero-shot cuts the text, never a
  label's hypothesis. `checked_template` holds the template to one bare `{}`.
- The route's limits (input length, candidate labels), which the runtime checks before `predict`.
- One model thread, and `predict_batch`'s contract. A batch shares one call's 60 s, so the slowest batch must fit.

## Check quality
- Before the change, save the reply to each example and to the human's own inputs. After a same-outputs step, the
  labels must be the same for every one, and the scores equal to float rounding. For a step that goes to the human,
  show them each reply before and after with the largest score difference. With labelled data, compare the two
  versions on the same inputs.
- One input alone and inside a batch: the same labels, and scores equal to float rounding.

## Sources
- ml-review wiki: ml-libraries/huggingface, ml-libraries/pytorch, ml-libraries/ray/serve,
  ml-libraries/triton-inference-server, ml-architectures/attention, ml-training/evaluation.
- gpubox: `app/gpubox_serve/stub_pipeline.py` and `stubs.py`.

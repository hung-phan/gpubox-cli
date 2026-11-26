# Token tasks: write and speed up the app

For the tasks that answer per token or per span: token classification (entities), fill-mask and extractive question
answering. The rest of the rail is in [Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- Token classification and fill-mask run the Hub library's pipeline on every call, with its Python pre- and
  post-processing. It groups tokens into entities (`aggregation_strategy`) or finds the top tokens over the whole
  vocabulary.
- Question answering already calls the model directly (`gpubox_serve/stub_qa.py`). Its cost is the forward passes: it
  splits a long context into overlapping windows (`max_seq_len`, `doc_stride`), a few windows per pass. The exact
  span scoring of each window's start and end pairs is cheap next to them: do not change it.
- Serve's batches reach `predict_batch` only for token classification and fill-mask. Question answering is not batched
  across calls.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.

## Try, in order
Question answering starts at step 2: the default already does step 1.

### Same outputs
1. Token classification and fill-mask: call the model directly under `torch.inference_mode()`. Use the fast
   tokenizer, its offsets (`return_offsets_mapping`) and one forward. Group in array code, not a Python loop
   per token, for each `aggregation_strategy` the caller may send.
2. Batch: put a request's list of `inputs` in one forward, padded to the longest of them. For token classification and fill-mask, send Serve's batches through
   `predict_batch`, to write-the-app.md's contract. For
   question answering, put more of one context's windows in each forward, within the GPU's memory.
3. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
4. Warm up in `load()` with one short and one long input.
5. `torch.compile` with lengths padded to a few buckets, warmed in `load()`. On a CPU copy, read write-the-app.md's compile note first.

### Changes outputs: the human decides
6. Half precision on the GPU, by write-the-app.md's rule.
7. Smaller windows, a shorter `max_seq_len` default, or less overlap for question answering: shorter limits.

## Keep
- `checked_load` for the head: a token classifier, masked LM or span head the weights lack fails the load.
- Entity spans as character offsets into the text as sent, the labels from the config's `id2label`, and the
  caller's `aggregation_strategy`, `ignore_labels` and `stride`. Also fill-mask's `top_k` and `targets`, and one
  mask token per input.
- The text tasks' one rule for a long input: cut to the model's length by default, a 400 `input-too-long` with
  `"truncation": "do_not_truncate"`, never a 500. Token classification with `stride` and an aggregation reads the
  whole text in windows, so nothing is cut. Fill-mask answers 400 when its mask falls past the cut.
- Question answering's exact span scoring (every start and end pair of a window, at most `max_answer_len` tokens).
  Its no-answer reply, its `max_windows`, and the context and question limits the route sets. Each window is a
  forward pass inside the 60 s reply cap.
- One model thread, `predict_batch`'s contract, and parameters outside the task's list refused (`params`).

## Check quality
- After a same-outputs step: the same (label, start, end) set on every example and on the human's own texts, with
  scores equal to float rounding. Fill-mask's same top tokens, in order. Question answering's same answer text and span.
- For a step that goes to the human, show them each reply before and after. With labelled data, give entity-level
  F1 for both versions on the same inputs.
- One input alone and inside a batch: the same spans and tokens, and scores equal to float rounding.

## Sources
- ml-review wiki: ml-libraries/huggingface, ml-libraries/pytorch, ml-libraries/ray/serve,
  ml-libraries/triton-inference-server, ml-architectures/attention, ml-training/evaluation.
- gpubox: `app/gpubox_serve/stub_pipeline.py`, `stub_qa.py` and `stubs.py`.

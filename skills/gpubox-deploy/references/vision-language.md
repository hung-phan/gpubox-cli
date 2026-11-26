# Vision-language: write and speed up the app

For image captioning (image to text), zero-shot image classification and zero-shot object detection on a Ray app.
Vision chat runs on vLLM, with no app. The rest of the rail is in [Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding. Boxes and captions too.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- Captioning already calls the model directly (`gpubox_serve/stub_caption.py`). It runs the image encoder once, then one
  decoder pass per new token, up to the caller's `max_new_tokens`, else the checkpoint's own length. Start captioning at step 3.
- Zero-shot classification and detection run the Hub library's pipeline on every call. The text side reads every candidate label and the
  image on every call. Classification puts each label in the `hypothesis_template`. Detection takes no
  template. The cost grows with the labels a request sends.
- Serve does not batch these tasks: each call runs alone.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.

## Try, in order
### Same outputs
1. Zero-shot: call the model directly under `torch.inference_mode()`.
   Use `call.image()`, the model's own processor and tensors on the model's device in its dtype (`tensors_for`).
   Put all of a request's labels in one text forward and the image in one image forward.
2. Zero-shot: when label sets repeat, keep their text embeddings in a small cache on the model thread.
   Key it by the exact label text and template, and bound it in memory.
3. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
4. Warm up in `load()` with one image (and one label set).
5. `torch.compile` only for the image side, whose size the processor fixes. On a CPU copy, read write-the-app.md's compile note first.

### Changes outputs: the human decides
6. Half precision on the GPU, by write-the-app.md's rule.
7. Captioning: greedy decoding or fewer beams where the model card allows it, or a lower cap on new tokens than the checkpoint's own.

## Keep
- The per-call deadline on `generate()`: `max_time_of` over the route's `max_time_s` (55 s, inside SageMaker's 60 s
  reply cap), from the call's arrival (`started_at`, `time_bound`). Mark a cut answer
  (`marked`). Keep the cap on new tokens.
- The route's `max_candidate_labels`, `candidate_labels` required, the caller's `hypothesis_template` (zero-shot
  classification) and `threshold` (zero-shot detection).
- `checked_load` or `checked_pipeline` for the head (an image-to-text decoder, a text tower).
- Images only as the runtime decoded them (`call.image()`), and one model thread.

## Check quality
- After a same-outputs step: zero-shot's same label ranking and boxes, scores equal to float rounding. The same
  captions, word for word, with the checkpoint's own decoding. With a cache: the same answer with the cache cold and
  warm. A step whose replies differ goes to the human.
- For a step that goes to the human, show them, per example, the rankings before and after with the largest score
  difference. Show each box's overlap with its old one. Show the captions side by side with a reference-based
  metric against the old ones.

## Sources
- ml-review wiki: ml-architectures/sampling-strategies, ml-libraries/huggingface, ml-architectures/embeddings,
  ml-libraries/pytorch, ml-architectures/attention, ml-libraries/triton-inference-server, ml-training/llm-evaluation.
- gpubox: `app/gpubox_serve/stub_caption.py`, `stub_pipeline.py` and `stubs.py`.

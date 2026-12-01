# Speech in: write and speed up the app

For speech to text and audio classification on a Ray app. Speech to text that needs a GPU runs on vLLM, with no app.
The rest of the rail is in [Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- The Hub library's pipeline on every call. It resamples the audio to the model's rate, computes the features, runs
  the model and decodes the text. The runtime decodes it at its own rate, so the pipeline resamples it as its
  reference does.
- A speech decoder writes its text token by token, in 30 s windows (`gpubox_serve/stub_speech.py`). Past 30 s, the
  windows of a model with its own sequential long-form decoding run one after another. Each of a CTC model's
  overlapping chunks takes a forward pass.
- Serve's batches reach `predict_batch` only for audio classification. Speech to text is not batched across calls.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.

## Try, in order
### Same outputs
1. Call the model directly under `torch.inference_mode()`. Give it the features the pipeline's own preprocessing
   makes from the audio at its own rate (`audio_input()`, as the default passes it). The resampling stays
   the pipeline's. Run one forward, or `generate()` for a decoder.
2. Batch what is independent: a CTC model's chunks of one long input in one forward. Batch audio
   classification's calls through `predict_batch`, to write-the-app.md's contract. A sequential long-form decoder's windows depend on the text before them, so they do not batch.
3. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
4. Warm up in `load()` with a short buffer of silence.

### Changes outputs: the human decides
5. Resample another way than the pipeline (`call.audio(target_sr=...)` uses the runtime's resampler): outputs move
   slightly.
6. Half precision on the GPU, by write-the-app.md's rule.
7. Greedy decoding, or fewer beams, where the model card allows it.
8. Shorter chunks, less overlap, or a lower audio limit than the route's: shorter limits.

## Keep
- One deadline per call for a decoder, across all its windows: the speech stub's `deadline()`. It is the route's
  `max_time_s`, 55 s, or the checkpoint's own shorter `max_time`, inside SageMaker's 60 s reply cap, from the
  call's arrival (`started_at`). A transcript the deadline cut misses its tail and is marked (`marked`:
  `gpubox-cut=max_time` in CustomAttributes). [Calling](calling.md) says where the mark shows.
- The route's `max_audio_seconds`, and the long-form rule. A speech-to-text model that reads one 30 s window refuses
  longer audio, never cuts it silently. Audio classification is the exception. A classifier may read its own
  window (its feature extractor's span, often about 10 or 30 s). It may cut longer audio there, as the app's README says.
  One that reads all of the audio does not cut it.
- `checked_pipeline` or `checked_load` for the head (a decoder's or CTC's).
- Audio only as the runtime decoded it (`call.audio()`), never a path or a URL.
- The OpenAI multipart route's refusals (another format, a field it does not take).
- Audio classification's `top_k` and `function_to_apply`. It defaults to the head's own score function (`squash`):
  a regression head's raw value, sigmoid for a multi-label or one-logit head, softmax otherwise.
- One model thread, and `predict_batch`'s contract.

## Check quality
- Transcripts: the word error rate of the new transcript against the old one. Use the examples and the human's own
  recordings. A same-outputs
  step leaves it at zero. For a step that goes to the human, show them the rate and the transcripts that changed.
- Audio classification: the same top label, scores equal to float rounding. One input alone and inside a batch
  give the same.

## Sources
- ml-review wiki: ml-libraries/huggingface, ml-libraries/pytorch, ml-libraries/ray/serve,
  ml-architectures/attention, ml-architectures/sampling-strategies, ml-libraries/triton-inference-server,
  ml-architectures/audio.
- gpubox: `app/gpubox_serve/stub_speech.py`, `stub_pipeline.py` and `stubs.py`.

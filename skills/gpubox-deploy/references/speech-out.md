# Speech out: write and speed up the app

For text to speech on a Ray app (`/v1/audio/speech` and `/pipeline/text-to-speech`). The rest of the rail is in
[Write and speed up the app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding. Here the waveform's samples
match to float rounding too, with the seed fixed for a model that samples.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- The Hub library's pipeline on every call.
  What it runs depends on the model's family. An autoregressive model generates audio tokens one step at a time, and
  is the slowest kind. A non-autoregressive one predicts all frames at once. Most then run a vocoder to turn features
  into a waveform.
- Time grows with the text's length, up to the route's `max_input_length`.
- Serve does not batch this task: each call runs alone.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.

## Try, in order
### Same outputs
1. Call the model (and its vocoder) directly under `torch.inference_mode()` with the model's own processor. Write
   the WAV yourself at the model's sampling rate.
2. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
3. Warm up in `load()` with one short sentence.
4. `torch.compile` only for a part with fixed shapes, warmed in `load()`. On a CPU copy, read write-the-app.md's compile note first.

### Changes outputs: the human decides
5. Half precision on the GPU, by write-the-app.md's rule. Try the model and the vocoder apart, and listen to each.
6. For long text, split it at sentence ends. Synthesize the sentences as one padded batch, if the model
   takes one. Then join the audio and listen at the joins.

## Keep
- WAV (`audio/wav`), the routes' one reply type ([Calling](calling.md)): `Reply(bytes, "audio/wav")`, with the rate
  the model generates at in the header.
- The time bound on a model that generates: `generation_bound` (`max_time_of` over the route's `max_time_s`, 55 s,
  inside SageMaker's 60 s reply cap, from the call's arrival: `started_at`). Mark
  audio the deadline cut (`marked`: `gpubox-cut=max_time` in CustomAttributes). [Calling](calling.md) says where the
  mark shows.
- The 6 MB reply cap holds too: a long text at a high rate can pass it.
- The route's `max_input_length`, and the refusals of what the code does not do (another voice, speed, instructions,
  a stream): a 400 `unsupported-parameter`, never ignored.
- `checked_pipeline` or `checked_load` for the head (a waveform or spectrogram head, its vocoder), and one model thread.

## Check quality
- After a same-outputs step, a deterministic model's waveform matches to float rounding. A model that samples sounds
  different on every run: fix the seed before you compare.
- For a step that goes to the human, give them both versions of each example to listen to. For each, give a
  speech recognizer's word error rate, the duration and sampling rate, and a naturalness score if one is
  on hand.

## Sources
- ml-review wiki: ml-libraries/huggingface, ml-architectures/audio, ml-libraries/pytorch,
  ml-libraries/triton-inference-server.
- gpubox: `app/gpubox_serve/stub_speech.py` and `stubs.py`.

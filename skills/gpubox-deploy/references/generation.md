# Generation and seq2seq: write and speed up the app

For summarization and text2text generation, which a Ray app serves with the model's `generate()`. A decoder-only
model that chats or completes text belongs on vLLM (`task = "chat"` or `"completion"`), which has continuous
batching and token streaming. Use vLLM for it, not a faster Ray app. The rest of the rail is in [Write and speed up the
app](write-the-app.md).

One test sorts every step. It is same outputs only if, on every example,
the labels, spans and text are identical and the scores match to float rounding. Here that is the generated text.

Sources marked ml-review or wiki are gpubox's maintainers' notes, not installed with this skill: you don't need
them.

## What usually costs time in the default path
- The default already calls `generate()` directly, under `torch.inference_mode()`, with the model's own settings (its
  `task_specific_params` for the task, then `generation_config.json`, beams included, `gpubox_serve/stub_seq2seq.py`).
  There is no pipeline to remove.
- Decoding is one decoder pass per new token, so time grows with the output's length. Beam search does that work once
  per beam.
- Serve does not batch these tasks: each call runs alone. A batch would make every call as slow as the batch's
  longest output.
- The encoder reads the whole input, cut to the model's length by default.
- float32 weights on a CPU copy, the checkpoint's own dtype on the GPU.
- Big models and MoE models on vLLM: plan picks the split. `gpus = N` sets the GPUs per copy.
  `[engine_args] enable_expert_parallel` forces expert parallel on or off.

## Try, in order
### Same outputs
1. Attention: write-the-app.md's attention note: `sdpa` only if the model reports `eager`.
2. Warm up in `load()` with one short generation.
3. `torch.compile` on the decoder, only with fixed shapes (a static cache): every new shape recompiles.
   Measure the compile time against the start. On a CPU copy, read write-the-app.md's compile note first.

### Changes outputs: the human decides
4. Half precision on the GPU, by write-the-app.md's rule.
5. Fewer beams, or greedy decoding, where the model card allows it.
6. A lower cap on new tokens than the checkpoint's own length: a shorter limit.

## Keep
- The per-call deadline: `max_time_of(own, settings["max_time_s"])` (55 s, inside SageMaker's 60 s reply cap, or
  the checkpoint's own shorter `max_time`). It counts from the call's arrival (`started_at(call, seconds)`, then
  `time_bound(started, seconds)` on every `generate()`).
- The answer marked when it was cut (`marked`: a 200 with `gpubox-cut=max_time` in CustomAttributes, and one stderr
  line). [Calling](calling.md) says where the mark shows.
- The cap on new tokens (`gpubox_serve/stub_seq2seq.py`).
- The truncation choice: cut to the model's length by default, or a 400 `input-too-long` with
  `"truncation": "do_not_truncate"`.
- `checked_load` with the sequence-to-sequence head, the caller's checked `generate_parameters`, and one model thread.

## Check quality
- After a same-outputs step, the text must be identical on every example and on the human's own inputs. Greedy
  decoding and the default's beams count alike. A kernel switch or a compiled decoder can move a near tie and so a
  token. If any text differs, the step goes to the human like a changes-outputs step.
- For a step that goes to the human: show each output before and after, side by side, with ROUGE-L against the old
  outputs. Use the human's own inputs and `examples/`: a few cherry-picked inputs tell little.

## Sources
- ml-review wiki: ml-architectures/sampling-strategies, ml-training/inference-optimization, ml-libraries/pytorch,
  ml-architectures/attention, ml-libraries/triton-inference-server, ml-training/llm-evaluation.
- gpubox: `app/gpubox_serve/stub_seq2seq.py` and `stubs.py`.

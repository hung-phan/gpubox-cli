# Write and speed up the app

## Write the app
Only when init lists files to `edit`: `task = "custom"` or `--blank`, or a Ray task whose default does not fit
the model (`default-load-unfit`, why it does not). `plan` refuses `app-not-written` until you write them
(reformatting or comments do not count). Write the app for this model. Read the model card first. A complete Ray task app
needs nothing here (to make it faster, see Speed it up).
- **A GPU is not the default here.** An app with no model has nothing to size, so plan picks the cheapest type,
  which has no GPU, and `init` warns `blank-cpu`. Code that needs a GPU needs the type named:
  `gpubox init --blank --dir <dir> --instance-type <a GPU type>` (or `instance_type` in `gpubox.toml`). Inside the
  copy, `GPUBOX_GPUS` says how many GPUs it reserved, and `load()` places the model itself.
- Your own code and a model file you made (a pickle, a `.pt`): `gpubox init --blank --dir <dir>`. Put the files in
  `app/`, next to `deployment.py`. They ship, and `deployment.py` imports them. Load them by their path from `__file__`
  (`Path(__file__).parent / "model.pkl"`), not from `weights`. A pickle needs the image's library version. See `requirements.txt` below. A whole-model pickle
  (`torch.save(model)`) also needs its class's module shipped in `app/`. Torch loads with `weights_only=True`
  by default. A state dict plus your own model class avoids both.
- In `app/deployment.py`, write the two functions marked EDIT:
  - `load(weights)` loads the model from `weights` (also `GPUBOX_WEIGHTS`), the directory of files gpubox staged at
    the pinned revision (init's `files`). Load from it, never from the Hub: a deployment with no egress cannot
    download. `load` can take
    minutes: the deploy's smoke request waits for it, up to 30 min.
  - `predict(model, call)` answers one request: `call.doc` is the parsed JSON body, `call.body` the raw bytes,
    `call.route.path` the route. Return anything JSON can encode, or `Reply(bytes, content_type)`. For an error status, return
    `Reply({"error": "..."}, status=400)` (its arguments are `body`, `content_type`, `status` and `headers`). Put more routes
    in `[invoke] routes` in `gpubox.toml`, each with a function in `HANDLERS` if it needs its own.
  - Keep the rest. The runtime loads once when the copy starts. Requests wait, and past 58 s the smoke reads the
    answer as still loading. The runtime answers 500 `load-failed` with the cause if `load` raises, and 501
    `not-implemented` while a function is unwritten. But only a `NotImplementedError` raised in `app/deployment.py`, or in a runtime stub's unwritten part, answers 501
    (oip-v2's inference, until you write `predict`). If a library raises one (an operator its backend
    lacks), that is the model's failure: a 500 with its traceback in `gpubox logs` (`predict-failed`, or
    `load-failed` from `load`). A request picks a route with `route=<path>` in CustomAttributes.
- In `requirements.txt` (beside `gpubox.toml`), list only the packages the code imports that the image lacks, pinned
  (`name==version`). The image already has Ray 2.59, Python 3.13, torch 2.10.0, numpy 2.5.3, transformers 5.19.0
  and more (gpubox prints no full list). Do not list what it has. A pin of an image package at another version stops
  plan with `deps-conflict`, naming the image's version. Drop the pin. Plan vendors the rest (wheels, hash-locked in
  `gpubox.lock`). Nothing installs at start. A package with no Linux wheel stops plan with `deps-no-wheel`. Plan's
  `deps:` line shows what ships and from which index. It prints no `deps:` line when the image has everything: the
  `provided` list in `gpubox.lock` names those packages. To learn the image's version of a library, list it in
  `requirements.txt` at another version: plan stops with `deps-conflict` and names the image's version. Train a pickle
  with that version, then drop the line.
- `model_files` in `gpubox.toml` (a top-level key, 1 to 64 globs) chooses the repo files gpubox stages. Without it,
  gpubox stages the configs, the tokenizer files and every `.safetensors` file of each folder. A repo with several
  precisions then stages all of them, and plan's size, fit and bill count all of them.
  - A glob matches the file's whole path from the repo root, as Python's `fnmatch` does, with case. `*` also matches
    `/`: `*.json` takes `unet/config.json`. `?` is one character and `[ab]` one of a set.
  - Plan refuses a glob that matches no file (`model-files-unmatched`), no weights (`no-weights`), and a selection
    that leaves out a config or tokenizer file (`model-files-left-out`: its fix lists them).
  - Plan's `weights:` line shows the count and size staged. One precision:
    `model_files = ["*.json", "*.txt", "*.fp16.safetensors"]`.
- Plan's `engine:` line says if the deployment has a network: `network isolated (no egress)` by default, and
  `network open (egress)` only when the human asks for `network = "open"` in `gpubox.toml`. An engine deployment
  (vLLM or TEI) refuses it: `network-open-engine`.
- On a v 3 `gpubox.toml`:
  - gpubox refuses a `requirements.txt` left in `app/code/` (`bundle-pip-at-start`). `gpubox init --upgrade` moves it.
  - The code and the deps ship in one S3 prefix, which keeps no file mode. Every file arrives without +x. Plan's
    `exec-bit-lost` warning names the files that had it, shared objects aside. Run a script from your code with an
    explicit interpreter (`python x.py`, `sh x.sh`), never as `./x.sh`.
- Rewrite `examples/request.json` as a request your `predict` answers. The deploy sends it as its smoke request
  and succeeds only on a 200. For a body that is not JSON (an image, audio), set `[invoke] content_type`. Then point
  `[invoke] example` at such a file in `<dir>`.

## Speed it up
Only when the person asks for speed, or the default fails.

- The Ray app `init` writes for a task works as written, but it is a starting point. It is generic code on the Hub
  library's default path, the same for every model of the task. For a model that matters, rewrite `load()` and
  `predict()` in `app/deployment.py` for that model: read its card and config, and call it directly.
- Change `app/deployment.py`, and keep `app/gpubox_serve/` as `init` copied it (plan warns `runtime-changed` and
  refuses `runtime-missing`). Its routes, limits, schema and media checks are the safety rail your code runs inside.
  Keep its helpers too:
  - `checked_load` (in `gpubox_serve.stubs`): it refuses weights that lack the task's head, so no random head answers.
  - The per-call deadline: generation's `max_time` (`max_time_of` over the route's `max_time_s`, inside SageMaker's
    60 s reply cap), and the speech stub's `deadline` for long audio.

  Model code runs on the runtime's one model thread (see Threads, below). Warm-up in `load()` counts against the
  copy's 30 min start, and every cold start pays for it.
- Use what the image has first: every copy start downloads and extracts what ships, and plan warns above 500 MB. On
  `deps-no-wheel`, pin a version with wheels, or bring an image. Commit `gpubox.lock`.
- Threads: the runtime gives torch exactly the copy's reserved cores (`GPUBOX_CPUS`). Never start threads or
  processes of your own above that: they only contend for the same cores.
- Batching: keep it off by default. One call at a time is fastest per call on 2 cores.
  - A catalog task app batches only text, token, image and audio classification and fill-mask. For these, plan sets
    `GPUBOX_BATCH` to 8: on a GPU unless the goal is `latency`, or with `goal = "throughput"`.
  - Your own code batches only if you write it. Write a `predict_batch(model, calls)` that returns
    one item per call, in order, with a call's own error as its item, never raised. Serve hands a raised exception to
    every call in the batch, so one caller's bad parameters would fail the others. It runs together only calls whose
    parameters match (as `predict_batch` in `gpubox_serve/stub_pipeline.py` does). Then add an
    `@serve.batch(max_batch_size=8)` method on your deployment,
    `async def batched(self, calls): return await self.runtime.run_batch(predict_batch, calls)`, and pass it as
    `Runtime.from_app(..., batch=self.batched)`.
  - Otherwise, batch only within one request's own list of inputs. Measure with your own load before and after.
- Two kinds of change: one that keeps the same outputs, and one that changes outputs, which the human
  decides. One test says which kind a step is. Compare each example's reply before and after. The step is
  **same outputs** only if, on every example, the labels, spans and text are identical and the scores match to
  float rounding. Then keep it. A direct call to the model, `torch.inference_mode()`, warm-up, batching, an
  attention-kernel switch (`eager` to `sdpa`), bucketed padding and `torch.compile` usually pass the test. A step
  that does not pass goes to the human like the rest. Attention note: the Hub library picks `sdpa` by default where
  the architecture has it. Check which attention implementation the loaded model reports, and set
  `attn_implementation="sdpa"` at load only if it reports `eager`. The Ray image has no flash-attention package.
  Compile note: on a CPU copy, `torch.compile` needs a C++
  compiler, and nobody has checked that the Ray CPU image has one. Try it first on a GPU copy, or in a local container
  of the image.
  **Changes outputs**: half precision, other decoding or fewer beams, other resampling, a split of a long input,
  quantization, a shorter limit. Never keep it on your own. Propose it with a measured before-and-after comparison
  on the examples (each reply before and after, the largest score difference, the times). The human decides, as
  they do for vLLM's and TEI's `eval-gate-required` with `--accept-quality-risk`. Half precision: on the GPU, bf16
  where the checkpoint is float32 (a GPU copy already loads the checkpoint's own dtype). Use fp16 only where bf16 is
  not usable, then check the replies for inf and NaN: fp16 can overflow on a checkpoint trained in bf16.
- To measure a changes-outputs step, deploy it: every caller then gets its outputs. When you ask for
  that deploy's approval, say it is a trial of a change that moves outputs. If the human declines the change,
  restore `app/deployment.py`, plan the old app again, and ask for that approval.
- Change one thing at a time, and measure before and after:
  1. Deploy (each is a new plan for the human, and an update's downtime).
  2. Send each request in `examples/` once to warm the copy, with
     `gpubox invoke --dir <dir> --file <dir>/examples/<name> --route <its route> --json`.
  3. Send it five more times, and keep the slowest `ms` (the InvokeEndpoint call and its read, without the CLI's
     start-up).

  `invoke` sends `[invoke] content_type`. A route can have a different media type (an audio body, a multipart form).
  Then set `[invoke] content_type` to it for that run, or ask the person to measure that route in their `gpubox ui`.
  Time one input at the route's limit too (its longest text, its most inputs: plan's contract lists the limits).
  The slowest input must answer inside the 60 s cap, and uncut. A generation reply stopped at the deadline if its
  `--json` document has `custom_attributes` `gpubox-cut=max_time` (or `gpubox logs` has a `{"gpubox": "cut"}` line).
  Then that input is past what the copy finishes.

  The deploy's `smoke` event shows the load: its `seconds` include the wait for `load()`, which a slower `load()`
  lengthens. Plan's cold-start figure is a fixed estimate and does not move. Calls are traffic: the copy bills
  while they come.
- A batching change needs calls at once: calls one after another never form a batch. Send 16 at once, all with the
  same example. With batching on, a copy takes 16 calls in flight and queues 16 more, so it refuses none. Write each
  reply to its own file in a scratch directory, and remove it after you read them. The timing step's
  content-type note applies here too:

  ```bash
  mkdir -p <scratch>
  for i in $(seq 16); do
    gpubox invoke --dir <dir> --file <dir>/examples/<name> --route <its route> --json > <scratch>/out-$i.json &
  done
  wait
  ```

  Separate CLI calls reach the copy spread out over their own start-up, so the batches that form are usually
  smaller than the count sent. `gpubox logs --dir <dir> --since 10m --json` shows `{"gpubox": "batch", "calls": <n>}`.
  Here n is the largest batch that formed (the runtime writes one line per new largest batch). If n is above 1,
  batching ran. Compare the slowest and the median `ms` of the 16, before and after the change, at the same
  concurrency. That is latency under load, not a throughput figure.

  Check outputs alone and inside a batch: compare every concurrent reply with the reply to the same example sent
  alone, by the test above. With n above 1, at least n of them came from inside a batch. If a reply is
  a `ModelError` whose cause names 503, batching is off here (plan's `GPUBOX_BATCH` is 1), or the calls exceed what
  the copy takes.
- A model the defaults refuse (`remote-code`, `architecture-unsupported`, `task-refused` with a `task = "custom"`
  fix), or a task outside the catalog, is yours to write: the same rail, your `load()` and `predict()`.
  `gpubox init <model> --custom --dir <new dir>` writes this app for any model, also one an engine would serve.
- A model whose own code must run (`auto_map`): only if the human agrees to `trust_remote_code = true`
  ([engines](engines.md)). Load with `from_pretrained(weights, trust_remote_code=TRUST_REMOTE_CODE)`. `load(weights)`
  gets a folder where the repo's code, and that of any `[code_repos]` repo, is local. `weights_of(name)` gives the
  same for a `[weights]` repo. Without the key, copy the code you need into `app/` instead.
- One playbook per task family:
  - [Text encoders and classifiers](text-encoders.md)
  - [Token tasks](token-tasks.md)
  - [Generation and seq2seq](generation.md)
  - [Speech in](speech-in.md)
  - [Speech out](speech-out.md)
  - [Vision](vision.md)
  - [Vision-language](vision-language.md)

## What the plan's secret scan catches
The plan's secret scan stops only on a few token shapes: Hugging Face `hf_...`, AWS `AKIA...`/`ASIA...` key IDs, PEM
private keys, `sk-...`, GitHub `ghp_...` and `github_pat_...`, and Slack `xoxb-`/`xoxp-`. It does not catch any other
secret. Never link anything into `app/`: a symlink (`bundle-symlink`) or a hard-linked file (`hardlinked-file`) stops
the plan. Copy the file instead.

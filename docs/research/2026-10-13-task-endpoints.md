# Task-typed endpoints: which API a deployment exposes (2026-10-13)

Built by `docs/plans/2026-10-13-task-endpoints-production.md` (production ruling of 2026-10-13: vLLM and TEI for their tasks, no Ray chat, completion or embedding stubs).

Status: a proposal. Nothing here is built. It needs one human decision (section 7.3). It builds on the model-agnostic work in progress on the `generic` worktree: the `task` key in `gpubox.toml` (`src/gpubox/config.py`), `src/gpubox/detect/rules.py`, and the GLiNER2 preset moved to `tests/fixtures/apps/gliner2/`. Revised on 2026-10-13 after an adversarial review (25 findings). Every critical, high and medium finding is applied, and section 11 records where this doc deviates from the review.

**Inputs:**
- Three research lenses, run on 2026-10-13. They covered the API standard for each task, how engines serve each task on SageMaker, and how other platforms choose an API. The platforms were HF Inference Endpoints, SageMaker, Vertex, Azure, KServe, Replicate, Baseten and Modal. They read specs, engine source and vendor docs directly. This doc keeps their (unverified) marks.
- Checks made for this doc: the pinned Ray image's `pip freeze` from spike A [spike-a]. Live Hub metadata and files for every fixture model [hub-live]. The code on the `generic` worktree.
- Checks made for the revision, against primary sources. These were TEI's route table, AWS's Ray, vLLM and vLLM-Omni SageMaker scripts, and vLLM's SageMaker router and dev-route gate. They also included Ray Serve's proxy health logic, openai-python and the OpenAI spec 2.3.0. The rest were the SageMaker API references and FAQ, two GitHub advisories, and the Hub files cited below.

**Binding human direction (2026-10-13):**
- "It is just a model ... gpubox should be generic enough and allow us to deploy any model in production grade"
- "ideally, depending on the model type, we can expose the corresponding endpoint"
- The standing rule: "Don't reinvent the wheel" [rules].

**Conventions:**
- `[key]` points to section 12.
- (inferred) marks my reasoning from sources. (unverified) marks a claim nobody checked. (opinion) marks a design choice.
- Local evidence is cited by path, relative to the repo root.

## 1. Summary

- **The task decides the API.** A deployment's task kind is the Hub's `pipeline_tag`, corrected by generic metadata rules. The task picks a contract: a fixed set of routes, each with a published request and response schema. No model gets code or routes of its own.
- **Every route is an existing standard:**
  - OpenAI-compatible paths where a standard exists: chat, completions, embeddings, transcription, speech, image generation and image edits [oai-spec].
  - the Cohere/Jina shape for rerank [cohere-rerank][jina-api].
  - TEI's shapes for its native routes, including sparse embeddings, where no other standard exists [tei-api].
  - the Hugging Face task specs (`@huggingface/tasks`) for the classic tasks [hf-tasks].
  - the Open Inference Protocol V2 for tensor apps [kserve-v2].

  gpubox writes no schema of its own. The only schema bytes it writes are small, versioned JSON-Patch overlays on the vendored schemas (6.2).
- **The route value is the standard path itself,** for example `route=/v1/chat/completions` in `CustomAttributes`. AWS's own vLLM and vLLM-Omni SageMaker images already read this grammar [dlc-vllm-route][dlc-omni-route].
- **What stays the same when the engine changes.** The primary standard route of each task is the same on Ray and on vLLM, so clients that use it don't change. Aliases (`/embed`, `/rerank`, `/similarity`, `/pipeline/*`, `/predict`) exist on Ray only. TEI is different. SageMaker reaches only the one route TEI binds at startup, so a TEI deployment has a TEI-native contract. Plan shows a switch to or from TEI as a contract change (4.3).
- **The local proxy exposes the same paths.** `http://127.0.0.1:8000/r/<deployment>/v1` works as an OpenAI SDK `base_url` for LLM and embedding deployments. The proxy restores the container's real status codes from SageMaker's `ModelError`. Scripts that run elsewhere call `InvokeEndpoint` with the same body and `route=`.
- **Unknown task or library:** the generic skeleton with `route=/predict` and a raw contract. The agent fills it in.
- **Now and later.** Today's only engine, the Ray Serve DLC, can serve every contract with generic code written per task. It can't make LLM endpoints production grade. Its SageMaker adapter buffers responses, so there is no token streaming. The image has no vLLM, so there is no continuous batching [dlc-ray-serve][spike-a]. Its `/ping` also turns healthy before the model has loaded (6.2). vLLM presets fix the LLM rows, and they're gated [pd].
- **First slice:** embeddings, rerank, text classification and image classification on Ray, production grade for small models on CPU. Chat ships as a contract that T1 tests. SageMaker deploys it only with `allow_non_production = true`. **The decision:** lift the 8-interview gate on the vLLM preset (recommended), on TEI as well, or on neither?

## 2. The rule

### 2.1 Statement

**The task type decides the endpoint. One model never does.**
- Each task kind has one contract: its routes, their schemas, their content types, their request limits and whether they stream.
- The code behind a route is a stub with a default written per task (section 6). The default may depend on the library family (transformers, sentence-transformers, diffusers), because that's how weights load generically. It never depends on a model ID.
- The library family changes the *task* only where the family decides it (2.2).
- **Engine settings are data, not code.** Some engines need settings per model family, such as vLLM's tool-call parser or its `hf_overrides`. These go in `[engine_args]` (6.4). The user or the agent writes them, and plan and consent show them. Detection may propose a value from generic metadata. No gpubox code branches on a model ID.
- Models are named in one place only: the test fixtures (6.5).

This matches every generic platform the third lens read. HF Inference Endpoints, Vertex auto-config, KServe and Azure all choose the API from generic signals. These are the pipeline tag, the library tag, the file format and the chat template, with a user override [hf-ie-cfg][kserve-gen]. Per-model logic exists only in curated catalogs (JumpStart, Together, Fireworks), as an optional tuning or gatekeeping layer.

### 2.2 How gpubox picks the task

| Step | Rule | Example (Hub, read 2026-10-13 [hub-live]) |
|---|---|---|
| 1 | `task` in `gpubox.toml` wins. `init` writes the detected task there, and the user or agent may change it | `task = "text-ranking"` |
| 2 | A sparse encoder is `sparse-feature-extraction`, whatever its tag. The signals are a `modules.json` with `sentence_transformers.sparse_encoder` modules, `model_type: "SparseEncoder"` in `config_sentence_transformers.json`, or the `sparse-encoder` tag | prithivida/Splade_PP_en_v1 is tagged `feature-extraction`, but its `modules.json` lists `MLMTransformer` and `SpladePooling` |
| 3 | The Hub `pipeline_tag` [hf-models-tasks]. One promotion: `text-classification` becomes `text-ranking` only with a cross-encoder signal, such as `sbert_ce_default_activation_function` in `config.json` or a sentence-transformers CrossEncoder config | cross-encoder/ms-marco-MiniLM-L6-v2 is `text-ranking` and carries `sbert_ce_default_activation_function` |
| 4 | No `pipeline_tag`: an `architectures` entry ending in `ForSequenceClassification`, with exactly one label and a `problem_type` other than `regression`, is `text-ranking`. This is TEI's rule [tei-lib], applied only where the Hub says nothing | |
| 5 | No `pipeline_tag`: the library family, where the family is the task. Only `sentence-transformers` qualifies (`feature-extraction`, already `LIBRARY_TASKS` in `detect/rules.py`). `diffusers` maps to two tasks, so it doesn't [hf-lib-tasks] | |
| 6 | Nothing found: `custom` (section 5) | fastino/gliner2-base-v1 has no tag and library `gliner2` |

**Why the tag beats the 1-label rule.** A 1-label `*ForSequenceClassification` is also how regression scorers and reward models look. HuggingFaceFW/fineweb-edu-classifier is tagged `text-classification`, has 1 label and `problem_type: "regression"`. Skywork/Skywork-Reward-V2-Llama-3.1-8B is a 1-label `LlamaForSequenceClassification` [hub-live]. A query-and-documents contract makes no sense for either. BAAI/bge-reranker-base is a real reranker tagged `text-classification` with 1 label and no cross-encoder metadata. It keeps `text-classification`, gains the `/v1/rerank` route below, and init prints "1-label classifier: set `task = "text-ranking"` if this is a cross-encoder".

**Routes added from generic metadata.** These change which routes a task gets, not the task:
- **A chat template** gives `text-generation` the chat route. gpubox looks for `chat_template` in `tokenizer_config.json`, a `chat_template.jinja` file, or a processor's `chat_template.json`. HuggingFaceTB/SmolVLM-256M-Instruct ships the last of these [hub-live]. Without a template, the model gets completions only. A template doesn't mean the model is instruct-tuned: Qwen/Qwen2.5-0.5B is a base model and ships one [hub-live]. HF's own snippets also send every such model to chat [hf-snippets], so gpubox does the same. Plan says "base model with a chat template" when the repo has no instruct tag (opinion).
- **`sentence-transformers` on `sentence-similarity`** adds the embedding routes. sentence-transformers/all-MiniLM-L6-v2 and BAAI/bge-m3 are tagged `sentence-similarity` but are used as embedders [hub-live]. HF Inference serves both tasks from one model [hf-inference].
- **`image-to-text` with a chat template** is served as `image-text-to-text`. transformers 5 makes the same mapping [tf-pipelines].
- **A 1-label `text-classification` model** whose `problem_type` isn't `regression` also gets `/v1/rerank` as an extra route. Its primary route stays `/pipeline/text-classification`.

**Checks before a contract is chosen.** Plan refuses, with the reason, any model the task's stub can't run correctly:
- **Weight format.** The stubs load HF-format weights (`*.safetensors` or `pytorch_model*.bin`). Repos with only GGUF, MLX or ONNX files are refused. An example is Qwen/Qwen2.5-0.5B-Instruct-GGUF [hub-live].
- **Quantisation.** A `quantization_config` (`quant_method` of AWQ, GPTQ, FP8, bitsandbytes and similar) is refused on Ray CPU. Once the vLLM preset is lifted, it goes there on GPU. An example is Qwen/Qwen2.5-0.5B-Instruct-AWQ [hub-live].
- **Architecture.** `config.architectures` must match the class the stub loads. Qwen/Qwen3-Reranker-0.6B is tagged `text-ranking`, but its architecture is `Qwen3ForCausalLM` [hub-live]. The rerank stub's `AutoModelForSequenceClassification` would attach a randomly initialised score head with only a warning, and return scores that look plausible but are noise. Plan refuses it on Ray and points to vLLM with `[engine_args] hf_overrides`, which vLLM documents for this model [vllm-score].
- **Tokenizer files.** sentencepiece isn't in the pinned image [spike-a]. A model whose tokenizer is only a `.spm` or `.model` file, with no `tokenizer.json`, waits for M1b's vendored deps. Helsinki-NLP/opus-mt-en-de is one [hub-live].
- **Embedding modules.** These are listed in 6.3.

`init` and `plan` print the task and the reason, for example `task text-ranking (config.json: cross-encoder metadata; the Hub tag says text-classification)`.

**A change to the work in progress.** On the `generic` worktree, `task` is "a hint, never a code path" (`config.py`, `detect/rules.py`). Under this proposal it selects the contract (routes, schemas and limits), and it still never selects model code. The comments should say so when this is built.

### 2.3 Route families and the route grammar

| Family | Routes | Standard | Already served by |
|---|---|---|---|
| OpenAI-compatible | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/images/generations`, `/v1/images/edits`, `GET /v1/models` | OpenAI `openapi.json` v2.3.0 (OpenAPI 3.1) [oai-spec] | vLLM, SGLang, llama.cpp, Ray Serve LLM, KServe [vllm-serve][llamacpp][ray-llm-ingress][kserve-gen]. vLLM-Omni for images and speech [vllm-omni] |
| Rerank | `/v1/rerank`, `/v2/rerank` | Cohere v2 and Jina: `query`, `documents`, `top_n` to `results[{index, relevance_score}]`. Cohere's SDK calls `/v2/rerank` [cohere-rerank][jina-api] | vLLM (`/rerank`, `/v1/rerank`, `/v2/rerank`), llama.cpp, KServe [vllm-score][llamacpp][kserve-gen] |
| TEI-native | `/embed`, `/embed_sparse`, `/rerank`, `/similarity` | TEI `openapi.json` 1.9.4 [tei-api]. TEI's `/rerank` takes top-level `query`, `texts`, `raw_scores`, `return_text` and `truncate`. HF's feature-extraction spec is generated from TEI [hf-tasks] | TEI. LiteLLM's SageMaker embeddings client sends the `/embed` shape by default [litellm-sm] |
| HF task spec | `/pipeline/<task>` | `@huggingface/tasks` `spec/input.json` and `spec/output.json`, JSON Schema draft-06 [hf-tasks]. HF's text-ranking spec is a different shape from TEI's: `{"inputs":{"query","texts"}}` | HF Inference's `pipeline/{task}` path [hf-inference]. The HF toolkit's `ENABLE_TASK_ROUTE` [hf-ie-toolkit]. The SageMaker HF toolkit's body shape [sm-hf-toolkit] |
| Open Inference V2 | `POST /v2/models/<deployment>/infer`, `GET /v2/models/<deployment>` | KServe/Triton V2 REST protocol [kserve-v2] | KServe, Triton, MLServer |
| Raw | `/predict` | none: the app's own | gpubox today (`[invoke]` default, `gpubox invoke --route`). TEI's classifier route has the same name |

**Every Ray deployment has `/predict`.** For a catalog task it is an alias of the primary route. For `custom` it is the only route. So today's default `route=/predict` keeps working everywhere on the Ray skeleton. vLLM and TEI don't serve it (4.3).

**No route** means the primary route. The HF toolkit and TEI also serve one task per deployment [sm-hf-toolkit][tei-server]. For an LLM deployment with both chat and completions, a body with `messages` goes to chat and a body with `prompt` goes to completions. vLLM, TGI and LMI use the same rule [vllm-sm][lmi-chat].

**Grammar.**
- **Writers** put `route=<path>` first and separate other attributes with `,`. The path starts with `/` and holds no space, comma or semicolon. AWS's images read `route=(/[^\s,]+)` with `re.search` [dlc-vllm-route], so they would read `route=/a;x=1` as the path `/a;x=1`.
- **One runtime parser** in gpubox, used by the skeleton, the proxy and the fixtures: `(?:^|[,;\s])route=(/[^\s,;]+)`. It anchors on a separator, so `xroute=/a` doesn't match. It stops at `;`, so files written with today's `;` separator still work.
- **The fixture's `_route` changes to this parser.** Today it splits only on `;` (`tests/fixtures/apps/gliner2/deployment.py`), so `route=/predict,trace=x` would give the route `/predict,trace=x` and a 404.
- **The allowlist** (4.1) is checked on the decoded exact path. The runtime percent-decodes the path once and refuses `..`, `//`, `?` and `#`. The match is exact and case-sensitive.

## 3. The task table

Snippet shapes (column 9):
- **O:** the OpenAI SDK against the local proxy: `OpenAI(base_url="http://127.0.0.1:8000/r/<deployment>/v1", api_key=<gpubox key>)`, then the matching call (`chat.completions.create`, `embeddings.create`, `audio.speech.create`, `images.generate`, `images.edit`).
- **B:** boto3 `sagemaker-runtime.invoke_endpoint(EndpointName=..., InferenceComponentName=..., ContentType="application/json", Accept=..., CustomAttributes="route=<path>", Body=...)`. It needs no proxy. The snippet generator already makes this one (`src/gpubox/snippets.py`).
- **R:** B with raw file bytes and the file's media type as `ContentType`.
- **H:** HTTP JSON to the proxy (`curl` or `httpx` to `/r/<deployment>/<route>`). huggingface_hub's `InferenceClient` pointed at that URL may also work for HF task routes (unverified).
- **M:** multipart form data (OpenAI transcription and image edits). SageMaker passes `ContentType` and the body through verbatim, per AWS's own vLLM middleware, and the Ray adapter forwards both unchanged [dlc-vllm-route][dlc-ray-serve]. Spike R1 confirms this.
- **S:** B with `invoke_endpoint_with_response_stream`, reassembling SSE lines across `PayloadPart`s. This needs an engine that streams (vLLM, later).

"Ray" means the generic skeleton on the pinned Ray Serve DLC v1.5.0. That image has Ray 2.59, torch 2.10.0, transformers 5.19.0 and soundfile 0.14.0. It has no vLLM, sentence-transformers, sentencepiece or diffusers [spike-a]. "Gated" means the TEI/vLLM presets that wait for 8 interviews [pd]. "Pending" means engines still awaiting a human decision (vLLM-Omni, WhisperX) [pd]. CPU means `ml.c6i.xlarge` or `ml.c7i.xlarge` on today's allowlist.

| Task kind | `pipeline_tag` (+ library where it decides) | Routes gpubox exposes (primary first) | Schema source | Streaming | Engine now → later | CPU viable? | UI request example | Snippet |
|---|---|---|---|---|---|---|---|---|
| Chat | `text-generation` with a chat template | `/v1/chat/completions`, `/v1/completions` | OpenAI CreateChatCompletion [oai-spec]. HF chat-completion is the same schema [hf-chat] | SSE (`stream: true`), buffered on Ray (4.2) | Ray: transformers `generate`, **not production grade**, deploys only with `allow_non_production` → vLLM (gated) | small models only (about 1B or less, opinion) | `{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":32}` | O, B. S later |
| Completion | `text-generation` with no chat template | `/v1/completions` | OpenAI CreateCompletion [oai-spec] | SSE, buffered on Ray | Ray (not production grade) → vLLM (gated) | small only | `{"prompt":"Once upon a time","max_tokens":32}` | O, B |
| Vision and audio chat | `image-text-to-text` and `audio-text-to-text`. Also `image-to-text` with a chat template | `/v1/chat/completions` with `image_url` or `input_audio` parts | OpenAI content parts [oai-spec]. HF points to chat [hf-itt] | SSE, buffered on Ray | Ray: transformers `image-text-to-text` (not production grade) → vLLM (gated) | tiny only | `{"messages":[{"role":"user","content":[{"type":"text","text":"Describe it"},{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}` | O, B |
| Embeddings | `feature-extraction`. `sentence-similarity` with library `sentence-transformers`. `sentence-transformers` with no tag | `/v1/embeddings`, `/embed` | OpenAI CreateEmbedding [oai-spec]. HF feature-extraction (from TEI) [hf-tasks][tei-api] | none | Ray: the sentence-transformers metadata reader (6.3) → vLLM (gated) for LLM embedders, and for encoders on GPU. TEI only with its own contract (4.3) | yes | `{"input":["gpubox deploys models"]}` | O, B |
| Sparse embeddings | `sparse-feature-extraction` (2.2 step 2) | `/embed_sparse` | TEI `embed_sparse` [tei-api]. OpenAI and HF have no sparse standard | none | Ray: `AutoModelForMaskedLM` plus SPLADE pooling read from `1_SpladePooling/config.json` → TEI (its startup route when pooling is SPLADE [tei-server]). vLLM lists SPLADE models, but its route is unverified [vllm-score] | yes | `{"inputs":"gpubox deploys models"}` | H, B |
| Sentence similarity | `sentence-similarity` | `/similarity` (plus the embedding routes with `sentence-transformers`) | HF sentence-similarity. TEI `/similarity` [hf-tasks][tei-api] | none | Ray → TEI with `TASK=sentence-similarity` (own contract) | yes | `{"inputs":{"source_sentence":"a cat","sentences":["a kitten","a car"]}}` | H, B |
| Rerank | `text-ranking`, plus the promotions in 2.2 steps 3 and 4 | `/v1/rerank`, `/v2/rerank`, `/rerank` (TEI shape), `/pipeline/text-ranking` (HF shape) | Cohere v2 / Jina [cohere-rerank][jina-api]. TEI `/rerank` [tei-api]. HF text-ranking [hf-tasks] | none | Ray: a 1-label `*ForSequenceClassification` on (query, document) pairs, architecture checked (2.2) → vLLM (gated) for `*ForCausalLM` rerankers with `[engine_args]`, and for encoders on GPU. TEI only with its own contract | yes, small cross-encoders | `{"query":"what is gpubox","documents":["a CLI that deploys models","a fruit"],"top_n":2}` | H, B |
| Text classification | `text-classification` | `/pipeline/text-classification` (plus `/v1/rerank` for a 1-label model that isn't a regression, 2.2) | HF text-classification. TEI `/predict` is the same shape [hf-tasks][tei-api] | none | Ray: transformers pipeline → TEI (own contract) | yes | `{"inputs":"I love this"}` | H, B |
| Token classification | `token-classification` | `/pipeline/token-classification` | HF token-classification | none | Ray: transformers pipeline | yes | `{"inputs":"Ada Lovelace joined Acme","parameters":{"aggregation_strategy":"simple"}}` | H, B |
| Zero-shot classification | `zero-shot-classification` | `/pipeline/zero-shot-classification` | HF spec, with the pipeline's own output reshaped to the spec's `[{label, score}]` | none | Ray: transformers pipeline | yes | `{"inputs":"The team won 3-1","parameters":{"candidate_labels":["sports","politics"]}}` | H, B |
| Fill-mask | `fill-mask` | `/pipeline/fill-mask` | HF fill-mask | none | Ray: transformers pipeline | yes | `{"inputs":"Paris is the [MASK] of France"}`, with the mask token read from the tokenizer | H, B |
| Extractive QA | `question-answering` | `/pipeline/question-answering` | HF question-answering | none | Ray: `AutoModelForQuestionAnswering` (transformers 5 removed the pipeline [tf-pipelines]) | yes | `{"inputs":{"question":"Who joined?","context":"Ada joined Acme."}}` | H, B |
| Summarization and text2text | `summarization`, `text2text-generation` | `/pipeline/<task>` | HF summarization, text2text-generation | none (the HF spec has none) | Ray: `AutoModelForSeq2SeqLM.generate` with the model's own `task_specific_params` and `generation_config.json` (6.3) | yes, small | `{"inputs":"gpubox deploys any Hub model into your AWS account and ..."}` | H, B |
| Translation | `translation` | `/pipeline/translation` | HF translation | none | Ray, **after M1b** (sentencepiece): `AutoModelForSeq2SeqLM.generate`. `src_lang` and `tgt_lang` only through the tokenizer's own translation helper (6.3) | yes, small | `{"inputs":"Hello"}`. For NLLB-style tokenizers: `"parameters":{"src_lang":"eng_Latn","tgt_lang":"deu_Latn"}` | H, B |
| Image classification | `image-classification`, `zero-shot-image-classification` | `/pipeline/<task>` | HF, with a raw image body when there are no parameters [hf-tasks][sm-hf-toolkit] | none | Ray: transformers pipeline | yes | a file, `Content-Type: image/png`. Zero-shot: `{"inputs":"<base64>","parameters":{"candidate_labels":["cat","dog"]}}` | R, H |
| Image embeddings | `image-feature-extraction` | `/pipeline/image-feature-extraction` | none published: HF has no spec for this task (its `spec/input.json` returns 404). gpubox takes a raw image body and answers in HF feature-extraction's output shape, `[[float]]` (opinion) | none | Ray: transformers `image-feature-extraction` pipeline, pooled → vLLM for CLIP/SigLIP-type embedders (gated, unverified route) | yes | a file, `image/png` | R |
| Detection and segmentation | `object-detection`, `image-segmentation` | `/pipeline/<task>` | HF object-detection, image-segmentation | none | Ray: transformers pipeline | yes, small | a file, `image/jpeg` | R |
| Zero-shot object detection | `zero-shot-object-detection` | `/pipeline/zero-shot-object-detection` | HF zero-shot-object-detection | none | Ray: transformers pipeline | yes, small | `{"inputs":"<base64>","parameters":{"candidate_labels":["cat","remote"]}}` | H, B |
| Captioning | `image-to-text` with no chat template | `/pipeline/image-to-text` | HF image-to-text | none | Ray: transformers (`image-text-to-text` in 5.x [tf-pipelines]) | yes, small | a file, `image/png` | R |
| Speech to text | `automatic-speech-recognition` | `/v1/audio/transcriptions` (multipart), `/pipeline/automatic-speech-recognition` (raw audio) | OpenAI CreateTranscription [oai-spec]. HF ASR | OpenAI SSE later, none on Ray | Ray: transformers pipeline → vLLM (gated). WhisperX pending | small Whisper (unverified speed) | a file, `audio/wav` | R, M |
| Audio classification | `audio-classification` | `/pipeline/audio-classification` | HF audio-classification | none | Ray: transformers pipeline | yes | a file, `audio/wav` | R |
| Text to speech | `text-to-speech`, `text-to-audio` | `/v1/audio/speech`, `/pipeline/text-to-speech` | OpenAI CreateSpeech [oai-spec]. HF text-to-speech | chunked audio later, none on Ray | Ray: transformers `text-to-audio` pipeline → vLLM-Omni (pending) | small (VITS-class) | `{"input":"Hello","voice":"default","response_format":"wav"}` | O, B |
| Text to image | `text-to-image` (library `diffusers`) | `/v1/images/generations`, `/pipeline/text-to-image` | OpenAI CreateImage, plus HF parameter names (`num_inference_steps`, `guidance_scale`, `negative_prompt`, `seed`) as extra fields, which vLLM-Omni also accepts [oai-spec][vllm-omni]. HF text-to-image | none on Ray. `partial_images` SSE later | Ray CUDA with vendored diffusers (spike E [spec]) → vLLM-Omni (pending) | tiny test pipelines only | `{"prompt":"a red bicycle","size":"512x512","response_format":"b64_json","num_inference_steps":4}` | O, B (`Accept: image/png` for raw bytes) |
| Image to image | `image-to-image` (library `diffusers`) | `/v1/images/edits` (multipart or JSON), `/pipeline/image-to-image` | OpenAI CreateImageEdit, which takes multipart or JSON in 2.3.0 [oai-spec]. HF image-to-image | none on Ray | Ray CUDA with vendored diffusers `AutoPipelineForImage2Image` → vLLM-Omni (pending) [vllm-omni] | tiny test pipelines only | an image file plus `prompt` (multipart) | O, M, H |
| Tensor (Open Inference V2) | none: chosen only by `task = "oip-v2"` | `/v2/models/<deployment>/infer`, `GET /v2/models/<deployment>` | KServe V2 REST [kserve-v2] | none | Ray skeleton. The agent fills `predict` and declares tensors | yes | `{"inputs":[{"name":"x","shape":[1,4],"datatype":"FP32","data":[1,2,3,4]}]}` | H, B |
| Custom | no tag, a tag not in the catalog, another library, own code | `/predict` (plus `[invoke] routes`, 6.4) | the app's own, plus an optional JSON Schema (`input_schema`) | none on Ray | Ray skeleton, raw | yes | `[invoke].example` | B, R |

**Notes:**
- **Missing `model`.** OpenAI 2.3.0 requires `model` on chat, completions, embeddings, speech (which also requires `voice`), image generation and image edits. Cohere v2 requires it too [oai-spec][cohere-rerank]. The schema overlay (6.2) makes `model` optional, as vLLM does [vllm-serve], so the examples above are valid. The OpenAI SDK always sends it. Responses echo the deployment ID as `model`.
- **Unsupported options.** The Ray stubs refuse options they don't implement (`tools`, `response_format` with a schema, `n` above 1, `logprobs`) with 400 `unsupported-parameter` and the field's name. Azure's model inference API answers 422 `parameter_not_supported` the same way [azure-mi]. Silently ignoring `tools` would break agents (opinion). On vLLM, `tools` needs `--enable-auto-tool-choice` and a `--tool-call-parser` chosen per model family. AWS's own SageMaker example sets `SM_VLLM_TOOL_CALL_PARSER=hermes` [vllm-tools][sm-openai]. The catalog marks `tools` as supported only when `[engine_args]` configures a parser. Detection proposes vLLM's generic `hf` parser when `tokenizer_config.json` has a `response_template` [vllm-tools]. Without a parser, the deployment answers 400.
- **Client defaults the Ray stubs must handle:**
  - openai-python sends `encoding_format: "base64"` when the caller doesn't set it [oai-python]. The embeddings stub implements base64 as little-endian float32.
  - LangChain's `OpenAIEmbeddings` defaults to `check_embedding_ctx_length=True` and then sends tiktoken token-ID arrays [langchain-emb]. These mean nothing to another tokenizer, so integer-array `input` gets 400 `unsupported-parameter`, with a message that says to set `check_embedding_ctx_length=False`.
  - CreateSpeech defaults `response_format` to `mp3` [oai-spec]. The stub writes MP3 with soundfile 0.14, which is in the image and whose libsndfile writes MP3 (inferred, T1 checks it). If that check fails, the stub answers 400 for `mp3` and the docs say so.
  - Newer clients send `max_completion_tokens` instead of `max_tokens`. The chat stub accepts both.
- **Query versus document.** Asymmetric embedders declare prompts in `config_sentence_transformers.json`. For example, Qwen/Qwen3-Embedding-0.6B has a `query` instruction and an empty `document` prompt [hub-live]. OpenAI's API has no field for this, so retrieval quality drops without any error. `/v1/embeddings` and `/embed` accept `prompt_name` as an extra field, which is TEI's name and is already in HF's feature-extraction spec [tei-api][hf-tasks]. Whether vLLM accepts it is unverified. Plan lists the prompt names a model has.
- **Rerank scores.** Cohere documents `relevance_score` as normalised to [0, 1] [cohere-rerank]. Some cross-encoders output raw logits: cross-encoder/ms-marco-MiniLM-L6-v2 ships an `Identity` activation [hub-live]. TEI applies a sigmoid unless `raw_scores` is set, and vLLM's `use_activation` defaults to on [tei-api][vllm-score]. So the Ray stub applies a sigmoid to 1-label models by default and accepts `raw_scores` as an extra. It also honours `max_tokens_per_doc` and `return_documents`.
- **Request limits** are part of each route's contract, stored in the catalog with TEI's knob names: `max_client_batch_size`, `max_input_length` and `truncate` [tei-api]. `GET /r/<deployment>/` lists them. For comparison, OpenAI caps embeddings at 2048 inputs, 8192 tokens per input and 300k tokens in total [oai-spec]. Cohere truncates documents at 4096 tokens [cohere-rerank]. A request over a limit gets an explicit 413 or 400. Rerank pairs truncate the document only (`only_second`) by default. The response-size caps are in 4.6.
- **Media in JSON** goes as base64 or `data:` URIs. Fetching URLs from a request is a known SSRF path: vLLM's `MediaConnector` had CVE-2025-6242 (fixed in 0.11.0) and CVE-2026-24779, an allowlist bypass fixed in 0.14.1 [ghsa-ssrf-1][ghsa-ssrf-2]. So:
  - plan requires `network = "isolated"` for every contract that accepts URLs (vision and audio chat, image edits).
  - the Ray stubs refuse any URL that isn't `data:`, with 400.
  - the vLLM preset pins vLLM at 0.14.1 or later.
  - the proxy may reject `http(s)` URLs as validation only, and it never rewrites bodies.
- **Not in the table yet:**
  - text-to-video and image-to-video, through vLLM-Omni `/v1/videos/sync` [dlc-omni], pending.
  - `any-to-any`, through vLLM-Omni chat, pending.
  - realtime speech, through bidirectional streaming [sm-bidi].
  - the OpenAI Responses and Anthropic Messages APIs, which vLLM serves as extras [vllm-serve].
  - multi-vector embeddings (ColBERT, bge-m3's ColBERT output), which vLLM serves as `token_embed` [vllm-score]. There is no standard API.
  - multimodal and document-image embeddings (`visual-document-retrieval`, ColPali-type).
  - mask generation, depth estimation, video classification and other HF tasks with a spec but no row. Each is a catalog entry, a stub and a fixture, with no model code.
  - time-series forecasting (Chronos, TimesFM). There is no standard API, so these go through `oip-v2` or `custom` with the agent's code.
  - tabular models. Pickled sklearn models stay refused by `check()`. Safe formats go through `oip-v2` or `custom`.

## 4. How routes map onto SageMaker, the local proxy and EKS

### 4.1 SageMaker today (the Ray engine)

1. **The call.** The caller sends `InvokeEndpoint(EndpointName, InferenceComponentName, Body, ContentType, Accept, CustomAttributes="route=/v1/embeddings")` [sm-inv].
2. **SageMaker** forwards it to the container's `/invocations`, with `CustomAttributes` as `X-Amzn-SageMaker-Custom-Attributes`. It strips other request headers [sm-byoc].
3. **The Ray DLC adapter** proxies to Serve's root `/`, forwarding `X-Amzn-SageMaker-*`, `Content-Type` and `Accept`. Its backend timeout is `RAYSERVE_BACKEND_TIMEOUT`, 300 s by default [dlc-ray-serve].
4. **The skeleton's ingress** (section 6) handles the rest:
   - It reads the route with the 2.3 parser.
   - It checks the route against the task's allowlist, answering 404 `unknown-route` with the list of routes if it isn't there.
   - It checks the route's request limits, then validates the body against the route's schema.
   - It calls the stub and shapes the response to the route's schema.
5. **Errors.** A load failure makes every route answer 500 `{"error":"load-failed","detail":...}` with `x-should-retry: false`. A 503 always carries `Retry-After`. Loading itself is in 6.2. Other errors use the route family's shape: the OpenAI error envelope `{"error":{"message","type","param","code"}}` on `/v1/*`, and `{"error": "..."}` on TEI and HF routes [oai-spec][tei-api]. SageMaker returns every container 4xx and 5xx to a direct caller as 424 `ModelError`, with `OriginalStatusCode` and `OriginalMessage` [sm-inv]. The proxy unwraps that (4.4).

**Allowlist, and where it is enforced.** Snippets B and S (Lambda, CI) call `InvokeEndpoint` directly and never pass the proxy. So the allowlist that counts is in the container:
- **On Ray**, the skeleton's ingress enforces it, so it covers direct callers.
- **On vLLM**, AWS's middleware rewrites `/invocations` to *any* path in `route=` [dlc-vllm-route]. The vLLM preset therefore limits what exists. Plan asserts that `VLLM_SERVER_DEV_MODE` is unset, because it alone switches on the rpc, sleep, cache and server_info routers [vllm-routers][vllm-serve-init]. It also asserts that `VLLM_ALLOW_RUNTIME_LORA_UPDATING` is unset, which exposes `/v1/load_lora_adapter`, and that no profiler is configured. `[env]` refuses those keys.
- **On vLLM-Omni (pending)**, `route=` also reaches `POST /v1/omni/sleep` and `/v1/omni/wakeup` [dlc-omni-route][vllm-omni]. The Omni decision must either accept that risk in writing or front Omni with gpubox's runtime.
- **The invoke grant** names single endpoint ARNs, never `*`.
- **The proxy** checks the allowlist as well, so the UI and SDKs get a clear 404 before any AWS call.

### 4.2 Streaming

| Engine | `stream: true` over `InvokeEndpoint` | Over `InvokeEndpointWithResponseStream` |
|---|---|---|
| Ray (now) | The skeleton returns a complete `text/event-stream` body: the standard chunks, then `data: [DONE]`. This is "buffered SSE" (opinion). SDKs parse it as usual, but the first token arrives with the last. It must finish within 60 s [sm-inv] | The adapter buffers the whole upstream response [dlc-ray-serve], so it gives no earlier bytes. Spike R2 measures whether SageMaker returns it as one `PayloadPart`. It also measures whether a buffered response that takes more than 60 s completes under the 8 min streaming limit [sm-faq]. If it does, the adapter's 300 s backend timeout becomes the next limit |
| vLLM (gated) | vLLM's `/invocations` calls the same chat handler. That handler returns SSE when `stream` is true. So the caller gets the whole SSE body, buffered by SageMaker (inferred from [vllm-sm], the vLLM T2 checks it) | true SSE in `PayloadPart`s, proven on an IC in M0 (j) [m0]. The proxy reassembles lines split across parts (unverified that they split, AWS samples use a line iterator). Mid-stream errors arrive as `ModelStreamError` [sm-invs] |

So Ray deployments speak the streaming *contract* now, and LLM deployments get real streaming when the engine changes to vLLM, with no change to clients.

### 4.3 Later engines on SageMaker

| Route | Ray skeleton | vLLM (AWS image with the `route=` middleware [dlc-vllm-route]) | TEI (SageMaker reaches only `/invocations`, bound at startup [tei-server]) |
|---|---|---|---|
| `/v1/chat/completions`, `/v1/completions` | yes | yes | no |
| `/v1/embeddings` | yes | yes. vLLM lists encoders such as `BertModel` (BAAI/bge-base-en-v1.5) as well as LLM embedders [vllm-score]. Encoders on SageMaker are unverified | no |
| `/v1/rerank`, `/v2/rerank` | yes | yes. vLLM lists `BertForSequenceClassification` and `XLMRobertaForSequenceClassification` cross-encoders [vllm-score] | no |
| `/rerank` | yes, TEI's shape | yes, but with Cohere/Jina's shape at the same path | the startup route for every 1-label classifier, TEI's shape |
| `/embed`, `/embed_sparse` | yes | no: the middleware rewrites to a path vLLM lacks, which returns 404 | the startup route for dense or SPLADE embedders |
| `/similarity` | yes | no (404) | the startup route with `TASK=sentence-similarity` |
| `/pipeline/*`, `/predict` | yes | no (404). vLLM's `/classify` is its own shape | `/predict`'s shape is the startup route for multi-label classifiers |
| `/v1/audio/transcriptions` | yes (R1 confirms multipart) | yes, with `route=`. It isn't in vLLM's `/invocations` dispatcher [vllm-sm] | no |
| no route | the primary route | vLLM's body-shape dispatch: chat, completion, embedding, classify, rerank, score [vllm-sm] | the startup route |

**What this means for the contract:**
- **Ray and vLLM share every primary route,** so moving a task between them changes no client. The aliases are Ray-only, and plan lists them as "Ray only".
- **TEI can't serve `/v1/embeddings` or `/v1/rerank` on SageMaker.** Its route table has them, but `/invocations` is bound to one handler chosen by the model type: embed, embed_sparse, similarity, rerank or predict [tei-server]. So TEI deployments get a **TEI-native contract**: one route, TEI's shape, no `route=`. TEI also treats every 1-label classifier as a reranker [tei-server], so a regression scorer on TEI binds `/rerank`.
- **Plan shows a switch to or from TEI as a breaking contract change,** listing the routes clients lose. Plan refuses any task and engine pair that can't serve the task's primary route.
- The catalog records which routes each engine serves, and in which shape. The proxy refuses routes the engine doesn't serve.

**SageMaker's native OpenAI path.** Since 2026-05-21, SageMaker also serves `/endpoints/<ep>/inference-components/<ic>/openai/v1/chat/completions`. It forwards to the container's `/v1/chat/completions` and streams SSE as is [sm-openai].
- **Limits.** Only chat is documented. Auth is a bearer token built from a SigV4 presigned request, and it needs `sagemaker:CallWithBearerToken` on `"*"`.
- **The Ray engine can't use it,** because its adapter has only `/invocations` [dlc-ray-serve].
- **Recommendation (opinion):** keep `InvokeEndpoint` with `route=` for every task, so there is one path and one IAM action. Revisit the native path when vLLM lands (question 4).

### 4.4 Through gpubox's local proxy

**Today.** `gpubox ui` listens on 127.0.0.1:8000. Its invoke page posts to `/api/d/<deployment>/invoke` with a body, a content type and `x-gpubox-custom-attributes`. Every request first passes the Guard: Host, Origin and Sec-Fetch-Site checks, the per-launch token cookie, and double-submit CSRF on POST (`src/gpubox/ui/server.py`).

**Proposed: a standard-path surface** (opinion):
- **The URL.** `POST http://127.0.0.1:8000/r/<deployment>/<route>`. The path after `/r/<deployment>` is the route. The proxy sends it as `CustomAttributes=route=<route>`, with the body, `Content-Type` and `Accept` unchanged. There is no body translation.
- **OpenAI SDK.** `OpenAI(base_url="http://127.0.0.1:8000/r/<deployment>/v1", api_key=<gpubox key>)` works for chat, completions, embeddings, transcription, speech and images. Rerank and HF task routes are plain HTTP JSON (snippet H).
- **Answered locally, with no AWS call and no wake:**
  - `GET /r/<deployment>/v1/models` returns the deployment as the one model, which many OpenAI clients call first. Ray Serve LLM registers the same route [ray-llm-ingress].
  - `GET /r/<deployment>/` returns the task, the engine, the routes (marked "Ray only" where 4.3 says so), their request limits and links to their schemas. This follows Azure's `/info` and Cog's discovery document [azure-mi][cog-http].
- **Size.** The proxy answers 413 to request bodies over 25 MB, the documented real-time limit [sm-faq] (4.6).
- **Errors are mapped back, never invented:**
  - A container error arrives as 424 `ModelError` [sm-inv]. The proxy restores `OriginalStatusCode` and returns `OriginalMessage` as the body, with the route family's content type.
  - The proxy rewraps SageMaker's own errors in the route family's error envelope, with their status code. Those errors include 400 for an IC with no capacity, 429 throttling and 503 unavailable.
  - So SDKs see the status and envelope they expect, not 424.
- **Retries.** The OpenAI SDK retries 408, 409, 429 and every status of 500 or more, `DEFAULT_MAX_RETRIES = 2` times, unless the response carries `x-should-retry: false` [oai-python]. The proxy passes `Retry-After` through. It sends `x-should-retry: false` on 409 `zero-copies` and on 500 `load-failed`, because retrying can't help either.
- **Auth.**
  - SDKs send no cookies or CSRF tokens, so this surface takes `Authorization: Bearer <gpubox key>` instead.
  - It refuses any request that carries an `Origin` header, or a `Sec-Fetch-Site` other than `none`, so a browser page can't call it.
  - It keeps the Host check against DNS rebinding.
  - The key must outlive one `gpubox ui` launch, or scripts break on every restart (question 5).
- **Credentials.** The proxy signs with the invoke credentials the UI uses today. Under P6 that is the invoke-only profile [pd].
- **The zero-copy rule stays.** At 0 copies the proxy answers 409 `zero-copies` and never wakes the deployment, as the invoke page does today.
- **Streaming.** With `stream: true` and an engine that streams, the proxy calls `InvokeEndpointWithResponseStream` and re-emits SSE. On Ray it passes the buffered SSE body through.

**Scripts that run elsewhere** (Lambda, a server, CI) don't use the proxy. They send the same body with snippet B or S, and they see `ModelError` with `OriginalStatusCode`. The snippets show how to read it. The script panel shows both forms.

### 4.5 Later: EKS (M4, gated)

- **Real paths.** On KubeRay, Serve's HTTP proxy serves real URL paths. The skeleton's ingress reads the route from the URL path first, and from `CustomAttributes` only when the path is `/` or `/invocations`. So one app serves both targets.
- **The proxy.** gpubox's local proxy maps `/r/<deployment>/<route>` to the port-forwarded Serve URL, with the gate key that never leaves gpubox (spec 7).
- **LLM routes** on EKS can reuse Ray Serve LLM's `build_openai_app` (vLLM inside), which serves the same `/v1` paths. AWS ships it as the Ray LLM DLC for EC2 and EKS only [ray-llm-ingress][dlc-ray-llm].

### 4.6 Limits that bind per task

| Limit | Value | Effect |
|---|---|---|
| Request body | The API reference says 6,291,456 B [sm-inv]. The hosting FAQ now says "payload limits are 25 MB for real-time endpoints" [sm-faq]. 6,291,457 B and 20,000,000 B returned 200 on an IC (spike C [ds-results]) | The proxy answers 413 above 25 MB and warns above 6 MiB. Base64 adds a third, so about 18 MB of media fits under 25 MB |
| Response body | 6,291,456 B per the API reference [sm-inv], not measured | Until spike R2 measures the real ceiling, each stub caps per-route `n`, input count and size so that its worst case stays under 6 MiB. Routes that would exceed it otherwise are listed below |
| Response time | 60 s per response, 8 min for streaming responses [sm-inv][sm-faq] | Chat generation stops at 55 s with `finish_reason: "length"`. Diffusion and long audio need few steps or short clips now. Long jobs go to a separate async shape (7.2) |
| `CustomAttributes` | at most 1024 printable ASCII characters [sm-inv] | Fine for `route=` |
| Multipart | SageMaker passes it through verbatim, per AWS's vLLM middleware [dlc-vllm-route] | Spike R1 confirms it before `/v1/audio/transcriptions` and `/v1/images/edits` ship |

**Routes that could exceed 6 MiB in a response,** and their caps (inferred sizes):
- **Embeddings.** Float JSON costs about 12–20 B per value. 2048 inputs × 384 dimensions is about 9–16 MB even for bge-small. Plan sets `max_client_batch_size` from the model's dimension so the float worst case fits. That is about 800 inputs for 384 dimensions. Base64, which the OpenAI SDK requests by default, costs about 5.3 B per value.
- **Images.** A 1024² PNG is about 2–3 MB after base64. `n` × size is capped so that the total fits.
- **Segmentation masks.** Base64 PNG masks are capped by a default `threshold` and a maximum number of labels.
- **Speech.** 16-bit WAV at 24 kHz is about 48 KB/s, so input text is capped at roughly 100 s of audio. MP3 is smaller.

## 5. Unknown task or library

When step 6 of 2.2 gives `custom`, or `task = "custom"` is set, `init` writes the generic skeleton with:
- `[invoke] custom_attributes = "route=/predict"`, `content_type = "application/json"` and an empty example.
- `app/deployment.py` with `load(weights)` and `predict(request)` stubs that raise `NotImplementedError`. The ingress turns that into 501 `{"error":"not-implemented","route":"/predict"}`, so a half-written app says what's missing.
- the same contract runtime as every task: route parsing, the allowlist, honest loading, limits and error bodies (section 6).

The contract is raw: bytes in and bytes out, with any content type, under the SageMaker limits. The agent fills in the stubs and may:
- **declare a schema** in `playground.json` `input_schema`, which the UI and `gpubox invoke` already check (`src/gpubox/templates/playground.py`).
- **add routes** with `[invoke] routes = ["/predict", "/score"]` (6.4).
- **switch to a catalog task** by setting `task`. For example, Kokoro is tagged `text-to-speech` but has no `library_name` and `.pth` weights [hub-live]. It keeps the `/v1/audio/speech` contract, and the agent replaces the default `load` that transformers can't do.
- **pick the tensor contract** with `task = "oip-v2"` for tensor or tabular apps (time series, safe tabular formats). This gives the Open Inference Protocol V2 routes and schema [kserve-v2]. The `predict` stub stays the agent's.

GLiNER2 is the worked case. It has no `pipeline_tag` and library `gliner2` [hub-live], so it's `custom`. Its fixture app is already exactly this shape, with `route=/predict` (`tests/fixtures/apps/gliner2/deployment.py`). HF's `token-classification` spec doesn't fit it, because the spec has no `labels` input [hf-tasks]. That is the reason the agent keeps `custom` instead of forcing a catalog task.

## 6. The generic Ray skeleton

### 6.1 Layout written by `init`

```
gpubox.toml          task = "<kind>", [invoke] from the catalog, [engine_args] if any
requirements.txt     extras for the task, if any (sentence-transformers, diffusers); vendored at plan
app/
  deployment.py      agent-owned: load(weights) and one predict function per route, with the task's default bodies
  gpubox_serve/      gpubox-owned contract runtime, copied by init with a version stamp; plan warns if its hash changed
  schemas/           the task's request and response schemas (vendored, with source URL and sha256) and gpubox's overlays
  examples/          one request per route (from the HF spec examples or the OpenAI docs)
```

A copied runtime keeps the bundle self-contained, so nothing is fetched at wake (opinion). The alternative, a `gpubox-serve` wheel in the vendored `deps` channel, needs a published package.

### 6.2 What the contract runtime does (gpubox-owned, the same for every task)

| Piece | Behaviour | Reuses |
|---|---|---|
| Ingress | one Serve deployment at `/`. It reads the route from the URL path, else from `X-Amzn-SageMaker-Custom-Attributes` (the 2.3 parser), else uses the primary route | Ray Serve, Starlette (in the image [spike-a]) |
| Allowlist | the catalog's routes for `task`, plus `[invoke] routes` for `custom`, matched on the decoded exact path (2.3) | |
| Limits | the route's catalog limits (`max_client_batch_size`, `max_input_length`, `truncate`, the response caps of 4.6), checked before the model runs, with 413 or 400 | TEI's knob names [tei-api] |
| Validation | request JSON is checked against the vendored schema with its overlay, then 400 with the JSON pointer of the first error. Unknown fields pass as extras. Responses are checked in tests, and at runtime only with `GPUBOX_VALIDATE_RESPONSES=1` (opinion) | `jsonschema` 4.26.0, already in the image [spike-a] |
| Raw media | `image/*` and `audio/*` bodies decoded, with the content types the SageMaker HF toolkit accepts. `data:` URLs only | Pillow, soundfile, torchcodec (in the image), [sm-hf-toolkit] |
| Honest loading | see below | |
| Errors | the OpenAI envelope on `/v1/*`, `{"error": ...}` elsewhere, 400 `unsupported-parameter`, 501 `not-implemented`, `Retry-After` on 503, `x-should-retry: false` on `load-failed` | [oai-spec][azure-mi][oai-python] |
| Streaming | buffered SSE encoder (4.2) | OpenAI chunk format [oai-spec] |
| Usage | `usage` token counts on chat, completions and embeddings, from the tokenizer | |
| Batching and concurrency | `@serve.batch` around encoder predicts. `max_ongoing_requests` is sized per task. It is low for generation on CPU, so requests queue in Serve rather than slow each other past 60 s (opinion). The perf spikes PS3 and PS4 tune it [pd] | Ray Serve |

**Vendored schemas need overlays.** The upstream schemas reject valid requests as they stand:
- OpenAI 2.3.0 requires `model` (3, Notes).
- vLLM's extension content parts (`video_url`, `audio_url`) fail the `oneOf` branches.
- The HF specs carry OpenAPI-isms under draft-06: `nullable` and string defaults such as `"default": "null"`. So `"prompt_name": null` is rejected [hf-tasks].
- The OpenAI spec is OpenAPI 3.1, with internal `$ref`s into `components` [oai-spec].

The fix has three parts:
- The bump script extracts each request and response schema, with its transitive `$ref`s, into one self-contained JSON Schema 2020-12 document.
- gpubox ships one small, versioned JSON-Patch (RFC 6902) overlay per vendored schema. It relaxes `model`, turns `nullable: true` into `"type": [..., "null"]`, and adds vLLM's extension parts. The overlays are the only schema bytes gpubox writes, and the catalog records each one's version and sha256.
- A unit test validates every example in `examples/` against the patched schemas.

**Honest loading.** The pattern has changed from the GLiNER2 fixture's `load()` on a thread.
- **What the evidence says.** The DLC adapter's `/ping` calls Serve's `/-/healthz`, not the app [dlc-ray-serve]. The entrypoint runs `serve start`, then `serve run` in the background [dlc-ray-entry]. The head node is the only node in a SageMaker container. There, Serve's healthz is 200 once the route table holds a route, whether or not a replica is running [ray-proxy-router]. M0 (i) saw a new copy answer predictions only 21 s after InService [m0]. With `load()` on a thread, every scale-out or wake therefore gives callers 503, which SageMaker returns as 424.
- **Load in the replica constructor.** Serve doesn't mark the replica running until the constructor returns, so early requests wait in Serve's queue instead of failing (inferred). This works when the load fits within SageMaker's 60 s for a waiting request.
- **Load failures stay readable.** The constructor catches the error and records it, so the replica comes up and every route answers 500 `load-failed` with the detail. Serve doesn't retry a load that will fail again.
- **`check_health`** reports runtime failures after load, such as a lost CUDA context.
- **Not enough on its own.** `/ping` still turns healthy before the replica is ready, so a load over about 60 s still surfaces errors during scale-out. Spike R2 measures the caller-visible errors during a scale-out with the constructor pattern. gpubox then sends a fix upstream to aws/deep-learning-containers: `/ping` should check the application's status, not the proxy's. It doesn't work around the adapter in gpubox. Until the fix lands, plan says "scale-out may return errors while a copy loads" for models whose measured load time exceeds 60 s.

### 6.3 Stubs per task: what runs now, and what waits for a preset

Each default stub is generic code keyed by the task, written once and used for every model of that task. The agent replaces a stub when the model needs more.

**Every stub that loads an Auto class** calls `from_pretrained(..., output_loading_info=True)` and fails with `load-failed` if `missing_keys` isn't empty. That catches a randomly initialised head for any task, not only rerank.

| Task kind | Default `load` and `predict` | Extra deps (vendored) | Production grade on Ray now? | Waits for |
|---|---|---|---|---|
| Chat, completion, vision chat | `AutoTokenizer`/`AutoProcessor` and `AutoModelForCausalLM`/`AutoModelForImageTextToText`. Then `apply_chat_template`. Then `generate(max_time=55)`, which ends with `finish_reason: "length"`. It accepts `max_tokens` or `max_completion_tokens` | none | **no**: no continuous batching and no token streaming. It is a contract for small models on CPU, deployed only with `allow_non_production = true` | vLLM preset (gated) |
| Embeddings, similarity | **The sentence-transformers metadata reader**, which reads the same files TEI reads [tei-lib]. Those files are `modules.json`, `1_Pooling/config.json` (cls, mean, max, mean_sqrt_len, weightedmean or lasttoken, and `include_prompt`), `config_sentence_transformers.json` (`prompts` and `default_prompt_name`) and `sentence_bert_config.json` (`max_seq_length`). It also reads whether `2_Normalize` is present. It runs `AutoModel` and applies exactly that pooling and normalisation. Plan refuses any module it can't run, for example `Dense`. It also refuses any model with no `modules.json` until `[engine_args] pooling` is set, as TEI requires `--pooling`. Output is float or base64 | none now. sentence-transformers after M1b, only for modules the reader can't run | yes for small encoders on CPU (opinion, the parity test in 6.5 must pass) | vLLM on GPU for throughput (gated), optional |
| Sparse embeddings | `AutoModelForMaskedLM`, with the SPLADE pooling (`pooling_strategy`, `activation_function`) read from `1_SpladePooling/config.json`. Output is TEI's `embed_sparse` shape | none | yes for small SPLADE encoders (opinion, parity test) | TEI (own contract), optional |
| Rerank | `AutoModelForSequenceClassification` on (query, document) pairs, only when `architectures` is a 1-label `*ForSequenceClassification` (2.2). Sigmoid by default, `raw_scores` to skip it. Document-only truncation with `max_tokens_per_doc`. It also takes `top_n` and sorts the scores | none | yes, small cross-encoders | vLLM on GPU (gated), optional. LLM rerankers need vLLM with `[engine_args] hf_overrides` |
| Text, token and zero-shot classification. Fill-mask. Image classification and image embeddings. Detection, zero-shot detection and segmentation. ASR. Audio classification. Text to speech | `transformers.pipeline(task, model=weights)`, output shaped to the HF spec | none in the image. Models whose tokenizer needs sentencepiece wait for M1b (2.2) | yes at moderate QPS (opinion) | none |
| Extractive QA | `AutoModelForQuestionAnswering`, span argmax | none | yes, small models | none |
| Summarization, text2text | `AutoModelForSeq2SeqLM.generate`, using only generic metadata: the `prefix` and generation settings in `task_specific_params` (for example `"summarize: "` in the Falconsai fixture [hub-live]) and `generation_config.json` | none | yes, small models | none |
| Translation | as summarization. Languages go through the tokenizer's own `_build_translation_inputs` when it has one, which NLLB, M2M100 and mBART tokenizers do on transformers main [tf-translation]. That method is private, so lock bumps rerun the T1 tests. Otherwise `src_lang` and `tgt_lang` get 400 | sentencepiece (M1b) | yes, small models, after M1b | M1b |
| Text to image, image to image | `diffusers.AutoPipelineForText2Image` and `AutoPipelineForImage2Image` | diffusers | on GPU via Ray CUDA (spike E [spec]) | vLLM-Omni (pending) for production throughput |
| Tensor (`oip-v2`), custom | none: 501 until filled | the user's | the user's | |

transformers 5.19 in the pinned image removed the summarization, translation, question-answering and text2text pipelines [tf-pipelines][spike-a]. Without them, the stubs must redo what those pipelines did, from generic metadata only. That's why those stubs use the Auto classes and the model's own `task_specific_params`. Every lock bump reruns the per-task tests (6.5), because a later transformers could remove more.

### 6.4 Changes to the spec, init, plan and the UI

- **`task`** (top-level, already on the `generic` worktree): a catalog task name, `oip-v2` or `custom`. It selects the contract. `init` writes the detected one (2.2).
- **`[engine_args]`** (new, opinion): data that sets an engine's documented flags. Examples are vLLM's `tool_call_parser`, `reasoning_parser`, `enable_auto_tool_choice` and `hf_overrides`, and the reader's `pooling`. For AWS's vLLM image these become `SM_VLLM_*` env vars, as in AWS's own example [sm-openai]. Only flags on the engine's allowlist are accepted. The security flags in 4.1 are never on it. Plan prints them, and consent covers them. Detection may propose a value from generic metadata, such as the `hf` parser when `tokenizer_config.json` has a `response_template` [vllm-tools]. This is how "no model-specific code" holds when an engine needs settings per model family.
- **`allow_non_production`** (new, top-level boolean, default false, opinion): plan refuses to deploy a row that 6.3 marks "not production grade" unless this is true. Consent repeats the label.
- **`[invoke]`** is unchanged. `init` fills it from the catalog: `custom_attributes = "route=<primary>"`, `content_type`, `accept` and `example = "examples/<route>.json"`.
- **`[invoke] routes`** (new, optional, `custom` only, opinion): the app's own routes. The UI's route picker and the proxy's allowlist read them without waking the endpoint.
- **The catalog:** `src/gpubox/contracts/catalog.json` maps each task to its routes, primary route, schemas and overlays, content types, request limits and examples. It also records the engines that serve each route, and in which shape (4.3). Schemas are vendored under `src/gpubox/contracts/schemas/`, each with its source URL and sha256. A bump script refreshes them, like `engines.lock.json`. Adding a task means adding data, a stub and a fixture.
- **Plan** shows:
  - the task with its reason, and the checks of 2.2.
  - the routes, marked "Ray only" where 4.3 says so.
  - a contract diff when the engine changes.
  - the prompt names of an embedder.
  - `[engine_args]`.
  - "not production grade on this engine" where 6.3 says so.

  The task's contract code is in the bundle, so the bundle hash and consent already cover it.
- **The UI page** (`src/gpubox/ui/server.py`):
  - a route picker, from the catalog or `[invoke] routes`, which sets `route=`.
  - a file input for raw-media routes, which sets the content type from the file.
  - responses rendered by `Content-Type`: JSON, `image/*`, `audio/*` or `text/event-stream`.

  There are no per-task views, so per-task views stay test fixtures [pd].
- **Snippets** (`src/gpubox/snippets.py`) add shapes O, H, M and S per route. B stays, and it shows how to read `OriginalStatusCode` from `ModelError`.

### 6.5 Test fixtures (the only place models are named)

**Tiers:**
- **Unit:** contract logic with no model. That covers the catalog and the route parser (including `;`, `,`, `xroute=` and encoded paths). It also covers schema validation of every example against the patched schemas, the limits, the SSE encoder, the error bodies and the proxy's `ModelError` unwrapping. The ingress runs in process as a Starlette app, which is a real ASGI app, not a mock.
- **Integration/hub (T1, `network`):** each fixture is downloaded at a pinned sha and served by the generic skeleton on local Ray Serve, bound to 127.0.0.1. Each route's example is sent and the response is checked against its output schema. Detection and plan's refusals run on live Hub metadata. Two extra checks:
  - **Embedding parity.** For every dense and sparse embedding fixture, the reader's vectors must match sentence-transformers' with cosine ≥ 0.999 per input. sentence-transformers is installed in the test environment only. The match must hold with and without `prompt_name`.
  - **Client defaults.** LangChain's `OpenAIEmbeddings` with its defaults gets the documented 400.
- **Integration/aws (T2):** the first slice on `ml.c6i.xlarge`, in parallel under the T2 locks. Each route runs both through `InvokeEndpoint` and through the proxy with the OpenAI SDK, then the verify sweep [testing]. The SDK test also covers base64 embeddings (the SDK default), `max_completion_tokens`, `mp3` speech or its 400, and the proxy's status restoration on a 400 from the container.

The task text's "T0" maps to unit plus integration/local. The fixtures need the Hub, so their serve tests are T1.

Every model below is public and ungated. Tags and files were checked 2026-10-13 [hub-live]. Sizes are parameter counts from the Hub where it reports them.

| Task kind | Fixture model | Size | T1 (local Ray, CPU) | T2 (SageMaker) |
|---|---|---|---|---|
| Chat | HuggingFaceTB/SmolLM2-135M-Instruct | 135M | yes | Ray CPU, slice 1, with `allow_non_production`. With vLLM: Qwen/Qwen3-0.6B on ml.g6.xlarge, the M0 (j) model [m0] |
| Completion | HuggingFaceTB/SmolLM2-135M (no chat template) | 135M | yes | slice 2 |
| Vision chat | HuggingFaceTB/SmolVLM-256M-Instruct (its template is in `chat_template.json`) | 256M | yes (slow, inferred) | with vLLM |
| Embeddings, CLS pooling | BAAI/bge-small-en-v1.5 (`feature-extraction`, CLS pooling plus `Normalize`) | 33M | yes, plus parity | slice 1 |
| Similarity and embeddings, mean pooling | sentence-transformers/all-MiniLM-L6-v2 (`sentence-similarity`, mean pooling plus `Normalize`) | 23M | yes, plus parity | slice 1 (same deployment shape) |
| Embeddings, last-token pooling and prompts | Qwen/Qwen3-Embedding-0.6B (`lasttoken`, `include_prompt`, a `query` prompt) | 596M | yes, plus parity (slow, inferred) | |
| Sparse embeddings | prithivida/Splade_PP_en_v1 (tagged `feature-extraction`, `SparseEncoder`). naver/splade-v3 is gated, so it can't be a fixture | 110M (inferred, BERT-base) | yes, plus parity | slice 2 |
| Rerank | cross-encoder/ms-marco-MiniLM-L6-v2 (`text-ranking`, `Identity` activation, so the sigmoid default is tested) | 23M | yes | slice 1 |
| 1-label classifier gets `/v1/rerank` | BAAI/bge-reranker-base (tagged `text-classification`, 1 label, no cross-encoder metadata) | 278M | detection, plus one `/v1/rerank` serve | |
| Rerank refused on Ray | Qwen/Qwen3-Reranker-0.6B (`text-ranking`, `Qwen3ForCausalLM`) | 596M | detection and plan refusal only | with vLLM and `hf_overrides` |
| Regression scorer keeps its task | HuggingFaceFW/fineweb-edu-classifier (1 label, `problem_type: "regression"`) | 110M | detection only | |
| Text classification | distilbert/distilbert-base-uncased-finetuned-sst-2-english | 67M | yes | slice 1 |
| Token classification | dslim/distilbert-NER | 65M | yes | slice 2 |
| Zero-shot | typeform/distilbert-base-uncased-mnli | 67M | yes | slice 2 |
| Fill-mask | distilbert/distilbert-base-uncased | 67M | yes | |
| Extractive QA | distilbert/distilbert-base-cased-distilled-squad | 65M | yes | |
| Summarization | Falconsai/text_summarization (T5, `prefix` "summarize: ", ships `tokenizer.json`) | 61M | yes | |
| Translation | Helsinki-NLP/opus-mt-en-de (Marian, only `.spm` tokenizer files) | not reported | after M1b, refused before | |
| Image classification | microsoft/resnet-18 | 12M | yes | slice 1 |
| Zero-shot image | openai/clip-vit-base-patch32 | not reported | yes | |
| Image embeddings | facebook/dinov2-small (`image-feature-extraction`) | 22M | yes | |
| Object detection | hustvl/yolos-tiny | 6.5M | yes | |
| Zero-shot object detection | google/owlvit-base-patch32 | 153M | yes | |
| Segmentation | nvidia/segformer-b0-finetuned-ade-512-512 | 3.8M | yes | |
| Captioning | nlpconnect/vit-gpt2-image-captioning | not reported | yes (unverified under transformers 5) | |
| Speech to text | openai/whisper-tiny | 38M | yes | slice 2 |
| Audio classification | superb/wav2vec2-base-superb-ks | not reported | yes | |
| Text to speech | facebook/mms-tts-eng (VITS) | 36M | yes, `wav` and `mp3` | slice 2 |
| Text to image, image to image | hf-internal-testing/tiny-stable-diffusion-torch (T1, CPU, image-to-image through the same components, inferred). stabilityai/sd-turbo for T2 GPU (1–4 steps fit 60 s, non-commercial licence, fine for tests, unverified) | tiny, 866M | yes (contract only) | Ray CUDA with spike E |
| Tensor (`oip-v2`) | a fixture app with a fixed linear function (no Hub model) | | yes | |
| Custom | the GLiNER2 fixture app (`tests/fixtures/apps/gliner2/`), with the new route parser | 208M | yes | already in T2 |
| Detection only | Qwen/Qwen2.5-0.5B (base with a chat template), hexgrad/Kokoro-82M (no library), fastino/gliner2-base-v1 (no tag), Qwen/Qwen2.5-0.5B-Instruct-AWQ (quantised: refused on Ray), Qwen/Qwen2.5-0.5B-Instruct-GGUF (GGUF only: refused) | | Hub metadata only | |

**Coverage.** The contract runtime runs inside Ray worker processes in T1, so coverage needs `COVERAGE_PROCESS_START` passed into the Serve runtime env. The in-process unit tests should reach 95% on their own, so the gate never depends on Ray workers (opinion) [rules].

## 7. Phasing

### 7.1 First slice: four task kinds on Ray, plus the chat contract

**Embeddings (with similarity), rerank, text classification and image classification, production grade for small models on Ray CPU. Chat as a contract, tested in T1, and deployed only with `allow_non_production = true`.** Why these:
- **They cover every route family but V2:** OpenAI (embeddings, chat), rerank, the TEI-native aliases (`/embed`, `/rerank`, `/similarity`), the HF task spec (text classification) and raw bytes (image classification). Each later task reuses one of these paths.
- **They all run today** on the pinned Ray CPU image on `ml.c6i.xlarge`, with no gated engine and no new deps in the image. T2 costs about $0.05 per deployment at $0.204/h (inferred from about 15 min per test).
- **They prove the proxy and SDK path:** `embeddings.create` (with the SDK's base64 default) and `chat.completions.create` against `/r/<deployment>/v1`, with status codes restored.
- **Embed and rerank are the RAG pair,** the most common non-LLM production use (opinion). That matches the market note's best customer, who wants non-LLM or multi-model features [pd].
- **Detection gets tested where it can go wrong:**
  - a 1-label classifier tagged `text-classification` keeps its task and gains `/v1/rerank`.
  - a regression scorer gains nothing.
  - a `*ForCausalLM` reranker is refused on Ray.
- **Chat fixes the API before the engine.** It proves the chat contract and buffered SSE now, so the move to vLLM later changes the engine, not what clients call. It isn't production grade on Ray, so it doesn't deploy by default. That keeps the 2026-10-13 ruling.

**Order inside the slice:**
1. The catalog, the schema overlays and the contract runtime (with limits and constructor loading). Then the route parser and the GLiNER2 fixture's parser fix. All of these come with unit tests.
2. Text classification and image classification.
3. Rerank, with the architecture check, the sigmoid default and truncation.
4. Embeddings: the sentence-transformers metadata reader and its parity test. The image needs no new deps, because sentence-transformers is only needed in the test environment.
5. Chat, behind `allow_non_production`.
6. Then the `/r/` proxy surface with error mapping, the snippets and the UI route picker.

### 7.2 Then

| Step | What | Needs |
|---|---|---|
| Slice 2 | The other HF task routes on Ray. These are sparse embeddings, token and zero-shot classification, fill-mask, QA, summarization and text2text, and zero-shot image. Also image embeddings, detection and zero-shot detection, segmentation, captioning, audio classification, the ASR raw route, text to speech and completions. Also the `oip-v2` contract | nothing new |
| Spikes R1 and R2 | **R1 (a confirmation):** a multipart body to a Ray echo IC through `InvokeEndpoint`. AWS's middleware and the Ray adapter's source already say it passes through verbatim [dlc-vllm-route][dlc-ray-serve]. **R2:** `InvokeEndpointWithResponseStream` against the Ray adapter. It measures (i) whether a buffered response arrives as one `PayloadPart`. (ii) It measures whether a buffered response that takes more than 60 s completes under the 8 min streaming limit [sm-faq]. If it does, diffusion and long ASR on Ray get up to 8 minutes without async. (iii) The response-size ceiling, with 7, 20 and 26 MB responses. (iv) The caller-visible errors during a scale-out with constructor loading (6.2). Both run on one CPU IC, about $0.05–0.10 | test account, the usual teardown and verify |
| Upstream | A PR to aws/deep-learning-containers making the Ray adapter's `/ping` reflect application readiness (6.2) | R2 (iv) as evidence |
| ASR `/v1/audio/transcriptions`, image edits | after R1 | R1 |
| Translation | `/pipeline/translation` | M1b (sentencepiece) |
| Text to image, image to image | `/v1/images/generations` and `/v1/images/edits` on Ray CUDA with vendored diffusers | spike E [spec] |
| Slice 3: production engines | vLLM for chat, completions, vision chat, transcription, LLM embedders and LLM rerankers, with real streaming, `[engine_args]` for tool calling, and the security assertions of 4.1. Encoder embeddings and rerank also move to vLLM on GPU when the user's `goal` is `throughput` (the perf presets [pd]). TEI joins only under option (b) of 7.3, with its own contract. The engine is chosen by task and goal, never by model | **the decision in 7.3** |
| Slice 4 | vLLM-Omni (images, speech, video, with the sleep-route decision of 4.1). Bidirectional streaming for realtime audio. EKS. **Long jobs** go to a separate, private, non-IC async deployment shape. `InvokeEndpointAsync` has no `InferenceComponentName`, so it can't target an IC. Its inline body is at most 128,000 B (S3 otherwise), and `InvocationTimeoutSeconds` is at most 3600 [sm-inv-async] | the pending decisions [pd], the M4 gate |

### 7.3 The decision for the human

**Lift the 8-interview gate on the vLLM preset, and on TEI too, so LLM endpoints (and optionally encoder endpoints) run on production engines?**

- **What it unlocks.**
  - Part B Task 15: AWS's AL2023 vLLM image on an IC. M0 (j) already passed with it: chat and completions with no `route=`, streaming on an IC, and an honest `/ping` [m0][pd].
  - The same primary routes as Ray for chat, completions, embeddings and rerank (4.3), so no client changes.
  - Tool calling, through `[engine_args]` (6.4).
  - TEI: `tei-cpu` is already in `engines.lock.json`.
- **Why now (opinion).**
  - The gate was set on "template breadth", meaning presets per model. The 2026-10-13 ruling removed presets per model. A vLLM or TEI preset is now an engine chosen by task, like `ray`.
  - Without vLLM, the chat and completion rows can't be production grade on SageMaker. The Ray adapter buffers responses, and the image has no vLLM [dlc-ray-serve][spike-a].
  - The interviews wait for the employer check, so the gate has no date [pd].
- **Why TEI is a separate choice.** On SageMaker, TEI serves only its startup route, so it can't serve `/v1/embeddings` or `/v1/rerank` (4.3). Adding TEI adds a second contract for embedding, rerank and classification deployments. Its gain is CPU throughput for encoders. Ray CPU already covers small encoders, and vLLM covers large ones on GPU with the standard routes.
- **Cost.**
  - GPU T2 runs: `ml.g6.xlarge` at $1.1267/h, about $1–2 per vLLM run [spec]. Encoders on vLLM also need a GPU, because AWS's vLLM SageMaker images are CUDA builds (inferred).
  - Lock bumps for each engine added, and a wider support matrix.
- **Options:**
  - **(a)** Lift vLLM only. **Recommended (opinion).** The LLM rows, LLM embedders and LLM rerankers become production grade with the same routes as Ray. Encoders stay on Ray CPU, or on vLLM GPU for throughput.
  - **(b)** Lift both. TEI joins with a TEI-native contract (one startup route: `/embed`, `/embed_sparse`, `/rerank`, `/predict` or `/similarity`), and plan shows a switch to or from TEI as a contract change.
  - **(c)** Keep the gate. The LLM rows stay contracts on Ray CPU and deploy only with `allow_non_production = true`.

## 8. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| The route grammar differs (`;` today, AWS's regex stops only at `,` and whitespace) | `route=` with extra attributes breaks on vLLM images | writers put `route=` first and use `,`. One runtime parser that also stops at `;`. The fixture's parser fixed (2.3) |
| The Ray adapter's `/ping` is healthy before the model loads | callers get errors while a new copy loads, at every scale-out or wake | constructor loading. R2 (iv) measures it. An upstream fix. Plan's warning for slow loads (6.2) |
| The Ray adapter buffers | no real token streaming, and generation must finish in 60 s | buffered SSE now, a 55 s generation deadline, vLLM later (4.2, 7.3) |
| LLM rows on Ray aren't production grade | users deploy chat on CPU and judge gpubox by it | refused unless `allow_non_production`. Plan and consent label it. Decision 7.3 |
| An embedding fallback pools wrongly | vectors that don't match the model served anywhere else, with no error. Users re-index | the metadata reader, plan's module refusals, and the T1 parity test (6.3, 6.5) |
| A checkpoint gets a randomly initialised head | plausible-looking noise | the architecture check in plan. `missing_keys` fails `load-failed` (2.2, 6.3) |
| `pipeline_tag` is wrong or too coarse for some models | the wrong contract | explicit `task`, the generic corrections (tag first, then 1-label only without a tag, sparse detection), and the reason printed at init (2.2) |
| An engine change changes the contract | clients break on a move to or from TEI | Ray and vLLM share every primary route. TEI has its own contract, and plan shows the diff (4.3) |
| transformers bumps remove pipelines or private helpers | stubs break on a lock bump | Auto-class stubs where pipelines are gone. Per-task T1 tests on every bump |
| Payload limits are unclear (6 MiB documented, 25 MB in the FAQ, 20 MB accepted) and responses are unmeasured | big media seems to work, then fails. Large responses fail | 413 above 25 MB. Response caps per route under 6 MiB until R2 measures (4.6) |
| Multipart and streamed `PayloadPart`s are untested | transcription or streaming fails on SageMaker | spikes R1 and R2 before those routes ship |
| A bearer-key proxy surface weakens the Guard | a local web page or process calls the deployment | refuse `Origin`, keep the Host check, use a key file with mode 0600, and add no CORS (4.4) |
| AWS's vLLM and vLLM-Omni middleware accept any path | a direct caller reaches dev, LoRA, profiler or sleep routes | enforced in the engine preset. Plan asserts the dev, LoRA and profiler settings are off. The Omni sleep route is decided at the Omni decision. Invoke grants per endpoint ARN (4.1) |
| URL fetching from requests (SSRF) | a request makes the engine fetch internal URLs | `network = "isolated"` required for URL-accepting contracts, `data:` only on Ray, vLLM ≥ 0.14.1 (3, Notes) |
| Unmapped SageMaker errors | SDKs see 424 and retry what can't succeed | the proxy restores the original status. `x-should-retry: false` where retrying can't help (4.4) |
| Schemas drift (the OpenAI spec moves) or reject valid requests | validation rejects valid fields | pin by sha256, versioned overlays, examples validated in unit tests, unknown fields pass as extras (6.2) |
| Vendored schema licences | redistribution terms | huggingface.js and openai-openapi are believed MIT (unverified). Check before vendoring |
| Base models with chat templates get a chat route | poor chat output | plan says "base model with a chat template" (2.2) |
| Contract code runs in Ray workers | coverage gaps | in-process ASGI unit tests (6.5) |

## 9. Open questions

1. **Rerank shape.** Make Cohere/Jina `/v1/rerank` primary, with `/v2/rerank` for Cohere's SDK and TEI's `/rerank` as a Ray alias? Recommended: yes, since vLLM, llama.cpp, KServe, Cohere and Jina agree, while SGLang returns a bare list [vllm-score][llamacpp][kserve-gen]. One wrinkle: vLLM serves Cohere's shape at `/rerank`, so the same path has TEI's shape on Ray and Cohere's on vLLM. The catalog and plan mark it.
2. **Embeddings shape.** Make OpenAI `/v1/embeddings` primary and keep `/embed` as an alias? Recommended: yes. LiteLLM's SageMaker client defaults to the HF shape [litellm-sm], so serving both on Ray avoids breaking it.
3. **TEI's contract, if option (b) is chosen.** TEI deployments get the TEI-native contract (4.3). Should the proxy translate the two fields (`input` to `inputs`, `[[float]]` to `data[{embedding, index}]`), as LiteLLM does? Recommended: no. Direct callers would still see TEI's shape, so translation would give two behaviours. The proxy never rewrites bodies (opinion).
4. **SageMaker's native `/openai/v1` path** for vLLM chat. It needs `sagemaker:CallWithBearerToken` on `"*"` for the invoke role, chat only [sm-openai]. Adopt it when vLLM lands, or stay on `InvokeEndpoint` with `route=`? Recommended: stay, then revisit.
5. **The proxy key.** Use a stable key in gpubox's state directory (mode 0600, rotated with `gpubox ui --rotate-key`), or the per-launch token? And does `/r/` belong to `gpubox ui` or a separate `gpubox proxy`? Under P6 the broker is the `gpubox ui` process [pd].
6. **`/pipeline/<task>` naming** for the HF task routes, with `/predict` as the alias for the primary route? The alternative is `/predict` only. That's shorter, but it can't say which task a route is.
7. **Long jobs: answered.** `InvokeEndpointAsync` can't target an IC, because it has no `InferenceComponentName` [sm-inv-async]. Long jobs therefore need a separate, private, non-IC async deployment shape (slice 4). If R2 shows that a buffered Ray response gets the 8 min streaming limit, the short end of "long" is covered without async.
8. **Realtime audio** through bidirectional streaming (the WebSocket `/invocations-bidirectional-stream` with the `X-Amzn-SageMaker-Model-Invocation-Path` override [sm-bidi]): in scope, or deferred? Recommended: deferred.
9. **`[engine_args]`** (6.4) for the settings an engine needs per model family: tool-call and reasoning parsers, `hf_overrides` for LLM rerankers, pooling for embedders with no sentence-transformers config. Is this acceptable under "no model-specific code"? The user or the agent writes this data. Plan and consent show it, and detection only proposes values. Recommended: yes. The alternative would refuse tool calling on vLLM and accept only pre-converted `-seq-cls` reranker checkpoints.
10. **`[invoke] routes`** for own-code apps: add it to v2, or let the UI read routes from `playground.json`?

## 10. Build versus reuse

| Piece | Reuse | Build (glue only) |
|---|---|---|
| Request and response schemas | OpenAI `openapi.json`, `@huggingface/tasks` specs, TEI `openapi.json`, Cohere and Jina rerank, KServe V2 [oai-spec][hf-tasks][tei-api][cohere-rerank][jina-api][kserve-v2] | `catalog.json`, a bump script that extracts, bundles and hashes them, and small JSON-Patch overlays |
| Route grammar | AWS DLC `route=` regex [dlc-vllm-route] | one parser that also stops at `;` |
| Task detection | Hub `pipeline_tag`, TEI's `config.json` rule, HF library-to-tasks, sentence-transformers' `config_sentence_transformers.json` and `modules.json` [hf-models-tasks][tei-lib][hf-lib-tasks] | additions to `detect/rules.py` |
| Embedding pooling | the sentence-transformers files TEI reads, and sentence-transformers itself after M1b [tei-lib] | a metadata reader, held to sentence-transformers by the parity test |
| Example payloads | HF spec examples. `sagemaker-schema-inference-artifacts` bundles per-task samples [sm-schema-art] | `examples/` per route |
| Validation | `jsonschema` in the image [spike-a] | a thin wrapper |
| Model code | transformers pipelines and Auto classes, sentence-transformers, diffusers | one generic stub per task |
| LLM and embedding serving | vLLM through AWS images (gated), TEI with its own contract (option (b)), and Ray Serve LLM on EKS [dlc-vllm-route][ray-llm-ingress] | engine presets and the `[engine_args]` allowlist |
| SDK compatibility | the OpenAI SDK's `base_url`, and its `x-should-retry` header [oai-python] | the `/r/` proxy surface and its `ModelError` unwrapping |
| Streaming | the OpenAI SSE format, vLLM streaming | a buffered SSE encoder, `PayloadPart` line reassembly |
| Error shapes | the OpenAI error envelope, and Azure's unsupported-parameter pattern [azure-mi] | |
| Readiness | Serve's replica lifecycle and `check_health` | an upstream PR for the adapter's `/ping` |
| Own-image adapters (later) | AWS `model-hosting-container-standards` [mhcs] | |

## 11. Review notes

The 2026-10-13 review's findings are all applied. This doc deviates from the review in these places:
- **Finding 3:** the review offered either vLLM for encoders or a TEI-native contract. The doc does both. Ray and vLLM share the standard primaries, and TEI gets its own contract. The recommendation moves from "lift both" to (a), "lift vLLM only".
- **Finding 14:** loading in the constructor is adopted, but the review's hope that `/ping` might then be honest doesn't hold. Ray's `proxy_router.py` makes the head node's healthz 200 once a route exists, with or without a running replica [ray-proxy-router]. So the doc relies on Serve queueing early requests, R2's measurement and the upstream fix.
- **Finding 19:** the review said HF specs exist for `image-feature-extraction`. Its `spec/input.json` returns 404, so the row uses HF feature-extraction's output shape as the closest standard and marks this as an opinion.
- **Finding 22:** R2 also measures scale-out errors under constructor loading (finding 14).
- **Finding 7:** the sparse fixture is prithivida/Splade_PP_en_v1, because naver/splade-v3 is gated.

## 12. Sources

**Standards and specs**
- [oai-spec] https://github.com/openai/openai-openapi/blob/main/openapi.json (OpenAPI 3.1.0, info.version 2.3.0, read 2026-10-13. `required` lists checked for chat, completions, embeddings, speech, images and image edits. `CreateSpeechRequest.response_format` defaults to `mp3`. `/images/edits` takes multipart and JSON)
- [hf-tasks] https://github.com/huggingface/huggingface.js/tree/main/packages/tasks/src/tasks (per-task `spec/input.json` and `spec/output.json`. Read: text-ranking, feature-extraction, zero-shot-object-detection and image-to-image. image-feature-extraction has none)
- [hf-lib-tasks] https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/src/library-to-tasks.ts
- [hf-snippets] https://github.com/huggingface/huggingface.js/blob/main/packages/inference/src/snippets/getInferenceSnippets.ts
- [hf-inference] https://github.com/huggingface/huggingface.js/blob/main/packages/inference/src/providers/hf-inference.ts
- [hf-chat] https://huggingface.co/docs/inference-providers/tasks/chat-completion
- [hf-itt] https://huggingface.co/docs/inference-providers/tasks/image-text-to-text
- [hf-models-tasks] https://huggingface.co/docs/hub/en/models-tasks
- [cohere-rerank] https://docs.cohere.com/reference/rerank
- [jina-api] https://api.jina.ai/openapi.json
- [kserve-v2] https://kserve.github.io/website/docs/concepts/architecture/data-plane/v2-protocol
- [azure-mi] https://learn.microsoft.com/en-us/azure/machine-learning/reference-model-inference-api?view=azureml-api-2
- [cog-http] https://cog.run/http/

**Engines and clients**
- [tei-server] https://github.com/huggingface/text-embeddings-inference/blob/main/router/src/http/server.rs (the route table. `/invocations` bound to predict, rerank, similarity, embed_sparse or embed by model type and `TASK`)
- [tei-lib] https://github.com/huggingface/text-embeddings-inference/blob/main/router/src/lib.rs (the 1-label rule. It reads `1_Pooling/config.json` and the sentence-transformers prompts)
- [tei-api] https://github.com/huggingface/text-embeddings-inference/blob/main/docs/openapi.json (1.9.4)
- [vllm-sm] https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/sagemaker/api_router.py (`/invocations` validates the body against each supported request type and calls that endpoint's handler)
- [vllm-routers] https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/launchers/api_server/routers.py (`if envs.VLLM_SERVER_DEV_MODE: register_vllm_dev_api_routers(app)`)
- [vllm-serve-init] https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/__init__.py (the dev routers: cache, rpc, server_info, sleep, with a "SECURITY WARNING")
- [vllm-serve] https://docs.vllm.ai/en/latest/serving/online_serving/
- [vllm-score] https://docs.vllm.ai/en/latest/models/pooling_models/scoring/ (cross-encoder, bi-encoder and SPLADE architectures. `/rerank`, `/v1/rerank` and `/v2/rerank`. Also `use_activation`, `max_tokens_per_doc`, and `hf_overrides` for Qwen3-Reranker)
- [vllm-tools] https://docs.vllm.ai/en/latest/features/tool_calling/ (`--enable-auto-tool-choice`, `--tool-call-parser`, the `hf` parser reading `response_template`)
- [vllm-omni] https://github.com/vllm-project/vllm-omni/blob/main/docs/serving/README.md (including `POST /v1/omni/sleep` and `/v1/omni/wakeup`) and .../image_generation_api.md
- [llamacpp] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- [lmi-chat] https://docs.djl.ai/master/docs/serving/serving/docs/lmi/user_guides/chat_input_output_schema.html
- [ray-llm-ingress] https://github.com/ray-project/ray/blob/master/python/ray/llm/_internal/serve/core/ingress/ingress.py
- [ray-proxy-router] https://github.com/ray-project/ray/blob/master/python/ray/serve/_private/proxy_router.py (`ready_for_traffic`: on the head node, ready once the route table is populated) and `proxy.py` (`/-/healthz` uses it)
- [kserve-gen] https://kserve.github.io/website/docs/model-serving/generative-inference/overview
- [tf-pipelines] https://github.com/huggingface/transformers/blob/main/src/transformers/pipelines/__init__.py (`REMOVED_TASKS`, and the `image-to-text` and `text-to-speech` aliases)
- [tf-translation] transformers main: `models/nllb/tokenization_nllb.py`, `models/m2m_100/tokenization_m2m_100.py` and `models/mbart/tokenization_mbart.py` (`_build_translation_inputs`)
- [hf-ie-toolkit] https://github.com/huggingface/huggingface-inference-toolkit (`ENABLE_TASK_ROUTE`, `POST /pipeline/{task}`)
- [hf-ie-cfg] https://huggingface.co/docs/inference-endpoints/en/guides/configuration
- [sm-hf-toolkit] https://github.com/aws/sagemaker-huggingface-inference-toolkit (README, `content_types.py`)
- [litellm-sm] https://docs.litellm.ai/docs/providers/aws_sagemaker
- [oai-python] https://github.com/openai/openai-python: `src/openai/resources/embeddings.py` (sends `encoding_format: "base64"` when unset), `src/openai/_base_client.py` (`_should_retry`: `x-should-retry`, 408, 409, 429, ≥500), `src/openai/_constants.py` (`DEFAULT_MAX_RETRIES = 2`)
- [langchain-emb] https://github.com/langchain-ai/langchain/blob/master/libs/partners/openai/langchain_openai/embeddings/base.py (`check_embedding_ctx_length=True` by default)
- [ghsa-ssrf-1] https://github.com/advisories/GHSA-3f6c-7fw2-ppm4 (CVE-2025-6242, vLLM `MediaConnector` SSRF, fixed in 0.11.0)
- [ghsa-ssrf-2] https://github.com/advisories/GHSA-qh4c-xf7m-gxfc (CVE-2026-24779, vLLM `MediaConnector` SSRF, fixed in 0.14.1)

**AWS**
- [sm-inv] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html (request and response `Body` at most 6,291,456 B. `ModelError` with `OriginalStatusCode` and `OriginalMessage`)
- [sm-invs] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointWithResponseStream.html
- [sm-inv-async] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointAsync.html (no `InferenceComponentName`, inline `Body` at most 128,000 B, `InvocationTimeoutSeconds` 1–3600)
- [sm-faq] https://docs.aws.amazon.com/sagemaker/latest/dg/hosting-faqs.html ("payload limits are 25 MB for real-time endpoints". Also 60 s for regular and 8 min for streaming responses)
- [sm-byoc] https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html
- [sm-openai] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html (including `SM_VLLM_TOOL_CALL_PARSER=hermes`)
- [sm-bidi] https://aws.amazon.com/blogs/machine-learning/introducing-bidirectional-streaming-for-real-time-inference-on-amazon-sagemaker-ai/
- [sm-schema-art] https://pypi.org/project/sagemaker-schema-inference-artifacts/
- [dlc-vllm-route] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/vllm/sagemaker_serve.py (the `route=(/[^\s,]+)` middleware. "SageMaker passes ContentType and Body through to the container verbatim")
- [dlc-omni-route] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/vllm/omni_sagemaker_serve.py
- [dlc-omni] https://aws.github.io/deep-learning-containers/vllm-omni/deployment/sagemaker/
- [dlc-ray-serve] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_serve.py (only `/invocations` and `/ping`. `/ping` calls `/-/healthz`. Also the forwarded headers, the buffered `response.content`, and `RAYSERVE_BACKEND_TIMEOUT` default 300)
- [dlc-ray-entry] https://github.com/aws/deep-learning-containers/blob/main/scripts/docker/ray/sagemaker_entrypoint.sh (`serve start`, then `serve run` in the background, then a healthz wait loop)
- [dlc-ray-llm] https://aws.github.io/deep-learning-containers/ray-llm/
- [mhcs] https://github.com/aws/model-hosting-container-standards

**Hub**
- [hub-live] Hub API and file reads on 2026-10-13, by the research lenses and for this doc. They covered:
  - `pipeline_tag`, `library_name`, parameter counts and chat templates for every model in 6.5.
  - `config.json` label counts, `problem_type` and `sbert_ce_default_activation_function` for BAAI/bge-reranker-base, cross-encoder/ms-marco-MiniLM-L6-v2, cross-encoder/ms-marco-TinyBERT-L2-v2, HuggingFaceFW/fineweb-edu-classifier, Skywork/Skywork-Reward-V2-Llama-3.1-8B and distilbert/distilbert-base-uncased-finetuned-sst-2-english.
  - `architectures` for Qwen/Qwen3-Reranker-0.6B.
  - `modules.json` and `1_Pooling/config.json` for BAAI/bge-small-en-v1.5 (CLS plus Normalize), sentence-transformers/all-MiniLM-L6-v2 (mean plus Normalize) and Qwen/Qwen3-Embedding-0.6B (lasttoken, `include_prompt`, and its `prompts`).
  - `modules.json` and `config_sentence_transformers.json` for prithivida/Splade_PP_en_v1.
  - `task_specific_params` for Falconsai/text_summarization.
  - the file lists of Helsinki-NLP/opus-mt-en-de, Falconsai/text_summarization and HuggingFaceTB/SmolVLM-256M-Instruct.
  - that Qwen/Qwen2.5-0.5B-Instruct-AWQ and -GGUF exist, and that naver/splade-v3 is gated.

**Local evidence**
- [spike-a] `docs/spikes/ds/a-freeze-ray-cpu.json` and `a-freeze-ray-cuda.json`: the pinned Ray v1.5.0 images' `pip freeze`. It lists 138 packages. Among them are ray 2.59.0, torch 2.10.0, transformers 5.19.0 and tokenizers 0.23.2. It also has jsonschema 4.26.0, pydantic 2.13.5, starlette 1.7.0, soundfile 0.14.0, pillow, torchaudio and torchcodec. It has no vllm, sentence-transformers, sentencepiece, diffusers or accelerate.
- [ds-results] `docs/spikes/2026-10-12-ds-spikes-results.md` (spike C: request bodies of 6,291,457 B and 20,000,000 B accepted on an IC. Responses not measured)
- [m0] `docs/spikes/2026-10-11-m0-results.md` (c), (i) and (j): vLLM Qwen3-0.6B on an IC, chat and completions with no `route=`, streaming. (i) a new Ray copy answering 21 s after InService
- [spec] `docs/research/2026-10-12-deployment-spec.md` (v2 schema, `[invoke]`, `network`, `[env]`, sections 6.1–6.2, spike E, prices)
- [pd] `docs/product-decisions.md` (the template-breadth gate, Task 15 skipped, P6, perf presets, pending engines, the market note)
- [rules] `docs/working-rules.md`
- [testing] `docs/verification.md` (unit, integration/hub and integration/aws, plus parallel T2 and the verify sweep)
- Code on the `generic` worktree: `src/gpubox/config.py` (`task`, `[invoke]`), `src/gpubox/detect/rules.py`, `src/gpubox/ui/server.py` (the Guard and the routes), `src/gpubox/invoke/sagemaker.py` (`route_attributes`), `src/gpubox/snippets.py`, `src/gpubox/engines.lock.json`, `tests/fixtures/apps/gliner2/deployment.py` (`_route`)

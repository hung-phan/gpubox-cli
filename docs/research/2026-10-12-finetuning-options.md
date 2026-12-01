# Fine-tuning options for gpubox (2026-10-12)

Status: the human accepted the design on 2026-10-12 (M1c, after M1b's own-code work and P6). See [product-decisions](../product-decisions.md). Spikes S0–S3 passed the same day. Section 5.1 lists the five design changes they force.

**The ask** (human, 2026-10-12): "since i want to finetune model too, there may need sth like unsloth, bedrock or sagemaker fine-tuning etc".

**Inputs:**
- Four research lenses: SageMaker training, Bedrock customization, open-source trainers, and the agent fine-tuning landscape. An adversarial verifier checked each one. Refuted claims are dropped, and weakened claims use the corrected wording.
- My own spot check, 2026-10-12: the Unsloth 2026.10.3 PyPI metadata [unsloth-pypi] and its main-branch `pyproject.toml` [unsloth-pyproject].
- The current spec, interfaces doc, hosting research, market-fit note and M0 results.

**How to read this:**
- No AWS API was called and no account was touched. Prices come from AWS's public price-list files.
- `[key]` is a source key, defined in section 8.
- **(unverified)** means no primary source confirmed it. **(opinion)** means it's a judgment.
- **[H-n]** marks a choice that needs a human decision. Each one is listed in section 7.

---

## 1. Summary

**ML review (2026-10-12):** an `/ml-review` pass found a CRITICAL split leak and a HIGH gap. The leak: one random split both picked the checkpoint and reported the score. The gap: no machine-checked deploy gate. Both fixes are now in the design (sections 4.0 and 4.7). The full review is in section 9.

**There are five realistic ways to fine-tune in the user's own AWS account:**

1. **A SageMaker training job running an open-source trainer.** `CreateTrainingJob` runs an AWS training container (DLC) with gpubox's `train.py` and vendored trainer wheels: Unsloth, TRL + PEFT, GLiNER2, sentence-transformers, diffusers or HF Trainer [api-ctj][dlc-pt214][dlc-hf211].
   - It covers every model class gpubox serves.
   - The job ends by itself. It has a hard runtime cap. It can run with no network and no credentials in the container [sm-iso].
2. **SageMaker serverless model customization.** This is `CreateTrainingJob` with `ServerlessJobConfig` [api-sjc].
   - It covers 37 LLMs and VLMs, with SFT, DPO, RLVR or RLAIF, by LoRA or full fine-tune [sm-cust-models].
   - It's priced per token: $0.375 to $0.50 per 1M tokens for models up to 14B [sm-price]. AWS picks the hardware.
   - It doesn't cover encoders, NER, embeddings, diffusion or speech.
3. **Bedrock model customization.**
   - SFT and distillation for Nova and Llama 3.x. RFT for Nova 2 Lite, gpt-oss-20b and Qwen3 32B [br-ft][br-rft].
   - Pay-per-token serving works only for custom Nova and Llama 3.3 70B. Every other custom model needs Provisioned Throughput, at $24/h or more for Llama 3.1 8B [br-ondemand][br-price-usw2].
   - Weights can't be exported [br-sec].
4. **Bedrock Custom Model Import (CMI).** This isn't training. It's a serving path for merged open-LLM weights trained by option 1 or 2.
   - Supported: Llama, Qwen2, 2.5 and 3, Mistral and gpt-oss [cmi].
   - Billing stops after 5 idle minutes, and a cold start takes up to about a minute [cmi-qwen-blog].
5. **EKS.** A Ray Train RayJob or a plain Job in the user's namespace [dlc-raytrain][rayjob]. This is gated with M4.

**Recommendation (opinion):**
- **Build one verb, `gpubox train`, on option 1 first.**
  - It's the only backend that covers gpubox's own templates: GLiNER2, NER, embeddings, classifiers, diffusion and own code.
  - It fits the contract best. `MaxRuntimeInSeconds`, instance type and network isolation can be enforced in IAM [sm-svcref]. The receipt comes straight from `BillableTimeInSeconds` [api-dtj]. Nothing keeps billing compute after the job.
  - It reuses M1b's vendored-dependency packaging. Under network isolation the container gets no credentials [sm-iso], so the spec's rule "containers can't write S3 or read secrets" still holds.
- **First use case: GLiNER2 LoRA on the user's own entity types, redeployed into the M1a hero template.**
  - GLiNER2 2.1.0 trains LoRA adapters of about 2 to 10 MB and swaps them at run time [gliner2-lora][gliner2-switch].
  - It can train on CPU spot. AWS's documented default spot quota for ml.c5.xlarge and ml.m5.xlarge is 4 [sm-quotas], so it may need no quota request.
  - Cost: cents.
  - The only hosted alternative sends the data to Fastino at $4.20/h [fastino-price].
- **LLMs: route first, build later.**
  - LoRA SFT is a commodity: $0.34 to $0.50 per 1M tokens at Together, Fireworks and SageMaker serverless [together][fireworks][sm-price].
  - AWS already ships agent skills for it [aws-plugin][aws-aiml-train].
  - gpubox has no serving path for a tuned LLM today. Part B Task 15 (the vLLM template) is skipped, and CMI is v1.1 [pd].
  - So, for now, `routing.md` sends LLM fine-tuning to SageMaker serverless customization, or to Bedrock for Nova. A `--backend serverless` option and an Unsloth/TRL template come after the human picks a serving path for tuned LLMs (section 7, Q4).
- **Bedrock-native customization: route-only.** It brings lock-in, a third, Bedrock-trusted role, and a us-west-2 stack for Llama.
- **EKS stays gated with M4.**

**An honest caveat (opinion):**
- AWS's own agent tools already fine-tune in the user's account:
  - The `sagemaker-ai` plugin for Claude Code, Codex and Cursor covers serverless SFT, DPO and RL [aws-plugin].
  - The `aws-ai-ml` skill has run BYO-script training jobs, network-isolated or spot, since 2026-10-09 [aws-aiml-train].
  - HF documents an embedding fine-tune on a training job, deployed to TEI [hf-embed-sm].
- gpubox's edge is narrower than "nobody does this":
  - a dollar ceiling at consent that IAM enforces.
  - a ledger, verified teardown and a receipt.
  - train-then-redeploy into a scale-to-zero inference component (IC) for non-LLM templates.
- The market note's biggest risk also applies here: nobody has yet been seen asking [mkt].

---

## 2. Options compared

Prices are us-east-1 list prices from the price lists published 2026-10-09 (SageMaker) and 2026-10-10 (Bedrock) [sm-price][br-price-use1], unless noted.

| | **A. Training job + OSS trainer** | **B. SageMaker serverless customization** | **C. Bedrock customization** | **D. Bedrock CMI (serving only)** | **E. EKS (Ray Train / Job)** |
|---|---|---|---|---|---|
| **What it is** | `CreateTrainingJob` with an AWS DLC: PyTorch 2.14 AL2023 (GA 2026-09-28, end of patch 2027-09-28) or HF PyTorch training 2.11 (TRL 1.8.0, PEFT 0.19.1, transformers 5.13.1) [dlc-pt214][dlc-hf211] | `CreateTrainingJob` + `ServerlessJobConfig`. AWS provisions P5, P4de, P4d or G5 [api-sjc][sm-cust] | `CreateModelCustomizationJob`. Open-weight RFT goes through the separate OpenAI-compatible "Mantle" endpoint [br-ft][br-mantle] | `CreateModelImportJob` of merged HF safetensors, then `InvokeModel` [cmi-job] | KubeRay RayJob with AWS's Ray Train image (EC2/EKS only), or a Job [dlc-raytrain][rayjob] |
| **Model coverage** | All: LLM, VLM, GLiNER/NER, embeddings, rerankers, classifiers, diffusion, Whisper. Single node only | 37 LLM/VLMs: Qwen3 0.6B–32B, Qwen3.5/3.6/3.8, Qwen2.5, Gemma 4, Llama 3.1/3.2/3.3, Ministral 3, Nemotron 3/3.5, gpt-oss 20B/120B, R1 distills. Nova separately. No encoders, NER, embeddings, diffusion or speech [sm-cust-models][sm-price] | Nova Micro/Lite/Pro/2 Lite (us-east-1). Llama 3.1 8B/70B, 3.2 1B/3B/11B/90B, 3.3 70B (us-west-2). Titan Image v2 and Titan Multimodal Embeddings. Claude 3 Haiku and Nova Canvas reached end of life in Sept 2026 [br-ft][br-legacy] | Llama 2–3.3, Mllama, Mistral, Mixtral, Flan-T5, GPTBigCode, Qwen2/2.5/2-VL/2.5-VL, Qwen3 (CausalLM, MoE), gpt-oss (us-east-1 only). Not Qwen3.5, Gemma, Phi, Llama 4 or any embedding model [cmi] | All, plus multi-node |
| **Techniques** | Whatever the trainer does: LoRA, QLoRA, full, SFT, DPO, GRPO, KTO (TRL, Unsloth). Library trainers for GLiNER2, sentence-transformers, diffusers, Whisper [trl-cli][unsloth][gliner2-train] | SFT, DPO, RLVR, RLAIF. LoRA or full (full since 2026-08-03, not priced for every model). Multi-turn RL is `CreateJob` (AgentRFT only) [sm-fft][api-createjob] | SFT, distillation (fixed teacher-student pairs), RFT (GRPO with a Lambda or model-as-judge grader). Continued pre-training is effectively gone [br-distill][br-rft] | None. LoRA must be merged first [cmi-sample] | As A, plus multi-node DDP/FSDP [ray-train] |
| **Data stays in account?** | Yes. SageMaker moves data with the execution role. With network isolation the container has no network or credentials [sm-iso] | Data from your S3, AWS-managed compute. Evaluation features "may securely transmit data across AWS Regions within your geography" [sm-cust] | No, strictly: training runs in Bedrock-owned "Model Deployment Accounts", and the model sits in an AWS-controlled bucket [br-data][br-sec] | Bedrock copies the weights. Your copy stays in S3 [cmi] | Yes |
| **Cost model** | Instance $/h × `BillableTimeInSeconds`, which includes download and upload time [sm-env]. Spot bills fewer seconds, "up to 90%" off, with no on-demand fallback [sm-spot] | SFT and DPO per 1M tokens × epochs. RL per hour [sm-price] | Per 1M training tokens × epochs. RFT $80/h. Plus $1.95 per model per month [br-pricing] | $0.05718 per CMU-minute in 5-minute windows (gpt-oss $0.1433), plus $1.95 per CMU per month. Import is free [br-pricing][cmi-cost] | EC2 node $/h while the pod runs (not researched) |
| **Example small job** (opinion: my arithmetic) | GLiNER2 LoRA, 30 min on ml.c5.xlarge ($0.204/h): about $0.10, less on spot. Qwen3-1.7B QLoRA, 1 h on ml.g6.2xlarge ($1.222/h): $1.22 [sm-price] | Qwen3-0.6B LoRA SFT, 0.5M tokens × 1 epoch: about $0.19. An 8B LoRA SFT on 6M tokens: $3.00 [sm-price] | Nova Micro SFT on about 1.75M tokens: $1.75 at list ($2.18 in AWS's own example) plus $1.95/month. Llama 3.1 8B on 6M tokens: $8.94, then PT to serve [br-nova-blog][br-price-usw2] | An 8B model at 2 CMUs: $0.57 per 5-minute window, $6.86 per active hour [br-pricing] | n/a |
| **Quotas, new account** (documented defaults) | GPU training (on-demand, spot, warm pool): 0. CPU on-demand: 0. CPU spot: 4 for ml.m5/c5 `xlarge` and `2xlarge`, 2 for m5.4xlarge, 1 for c5.4xlarge (c6i: 0). 4 instances across all training jobs. Longest run 5 days [sm-quotas] | Concurrent serverless customization jobs (L-92BDBBEF): 0 [sm-quotas] | 100 custom models. 10 custom deployments, 2 in progress. No-commit PT units: 0 [br-quotas] | 3 imported models (adjustable). 1 import at a time (not adjustable) [br-quotas] | EC2 quotas and the namespace quota |
| **Cost after the job** | No compute (warm pools off). S3 for outputs. The shared log group keeps logs indefinitely by default [sm-logs] | As A, plus any side resources it creates: an MLflow app or a Model Package Group (unverified) [nemotron-blog] | $1.95/model/month until deleted. Nova and Llama 3.3 70B: per token only. Others: PT, e.g. $24.00/h per model unit for Llama 3.1 8B. Committed terms can't be deleted early [br-pt][br-price-usw2] | $1.95/CMU/month. Compute stops after 5 idle minutes [cmi-qwen-blog] | Node until Karpenter consolidates. Storage |
| **How the result is served** | `gpubox deploy`: Ray CPU (GLiNER2, NER, classifiers), TEI or Ray (embeddings), Ray CUDA (diffusion, Whisper). Merged LLM: vLLM IC (Task 15 skipped) or CMI (v1.1) | AWS documents SageMaker endpoints for customized open-weight models [sm-cust-deploy]. Bedrock import of these outputs isn't documented on that page (unverified). `gpubox deploy` works if outputs land in your bucket (medium) [nemotron-blog] | Bedrock only [br-ondemand] | `InvokeModel` with OpenAI chat or completion bodies. No Converse for Qwen or gpt-oss [cmi-invoke] | gpubox RayService (M4) |
| **Maturity** | High. Mature API, current DLCs | New (2025-12-03) and changing monthly. 4 regions [sm-serverless-news] | Medium. The model list is shrinking. One user saw jobs sit at "NotStarted" for over 24 h (low confidence) [br-stall] | Medium. Pinned to transformers 4.51.3 [cmi] | Upstream mature. gpubox EKS gated |
| **Lock-in** | Low: OSS trainer, weights in your bucket | Medium. The base model is "always the latest version", so it can't be pinned [api-sjc] | High: no weight export. Nova exists only on AWS | Low to medium: you keep the weights | Low |
| **Fit with gpubox's contract** (opinion) | Best: IAM-enforced ceiling, exact receipt, isolation | Partial: no IAM key bounds token spend. The receipt can use `BillableTokenCount` [api-dtj] | Partial: the API returns no billed-token count [botocore-br]. IAM can't bound PT commitments [br-svcref] | Good for serving. Needs two-step consent, because CMUs are known only after import [cmi-cost] | Good, but gated |

**Smaller findings that shape the design:**

- **Training images.**
  - The HF 2.11 training DLC is in private ECR only. Two spellings of its tag disagree, so resolve the tag with `ecr describe-images` [dlc-hf211][dlc-hf211-doc].
  - It doesn't ship sentence-transformers, gliner2 or Unsloth [dlc-hf-df], even though HF's page says it ships Sentence Transformers [hf-dlcs].
  - The Ubuntu 2.9 training line reaches end of patch on 2026-10-15 [dlc-pt29-eop].
- **Script mode under isolation.** The training toolkit downloads `s3://` code with boto3 inside the container, and it runs `pip install -r requirements.txt` when that file is present. Both fail under network isolation, so code and dependencies must arrive as input channels [smtk][sm-iso].
- **Stopping and outputs.**
  - A stopped job gets SIGTERM and 120 s to save [api-stop].
  - `CompressionType=NONE` writes uncompressed output, which AWS recommends for large models [api-out].
  - Adapter ICs need a tar.gz [sm-adapt], so LLM adapters need a repack step.
- **Spot.**
  - Spot jobs bill `BillableTimeInSeconds`, which can't exceed the productive training time [sm-spot]. So the cost ceiling is rate × `MaxRuntimeInSeconds`, not × `MaxWaitTimeInSeconds`.
  - A checkpoint deleted in the container is deleted in S3 too [sm-ckpt].
- **Warm pools.**
  - The API reference allows `KeepAlivePeriodInSeconds` up to 21,600 s, while the developer guide says 3,600 s [api-rc][sm-warm].
  - Warm pools are kept even after a job is stopped or fails [sm-warm].
- **Instance preference lists** (2026-09-15) take up to 5 types. They can't be combined with spot [api-rc][ip-blog]. They also clash with gpubox's rule that consent covers exactly one instance type [ifc].
- **Secondary status values.** `LaunchingMLInstances` is no longer a valid value. Current ones include Starting, Pending, Downloading, Training, Interrupted, Restarting and Uploading, and AWS says they are "subject to change" [api-dtj].
- **Unsloth** [unsloth-pypi][unsloth-pyproject]:
  - Release 2026.10.3 pins `trl<=1.13.0`, `datasets<5.0.0`, `transformers<=5.17.0` and `torch<2.15.0`. The main branch relaxes TRL to `<=1.15.0`.
  - Its `datasets<5` pin conflicts with the HF 2.11 DLC's datasets 5.0.0 [dlc-hf211]. A vendored Unsloth layer must carry its own lock.
  - The core is Apache-2.0, and it requires `unsloth_zoo`, which is LGPL-3.0. The Studio UI is AGPL-3.0 [unsloth][unsloth-zoo].
  - Its telemetry is off when `UNSLOTH_DISABLE_STATISTICS` or `HF_HUB_OFFLINE` is set [unsloth-stats].
  - There's no AWS-maintained training sample. The best community sample pip-installs Unsloth at start (10–15 min) and puts the HF token in the job environment [gemma4-unsloth].
- **Unsloth and Bedrock.** CMI's docs say to fine-tune with transformers 4.51.3 [cmi]. Unsloth needs at least 4.52.4, and TRL 1.15 needs at least 4.56.2 [unsloth-pypi][trl-rel]. Whether CMI accepts a config written by transformers 5.x is unknown (spike S6).
- **Not worth supporting:**
  - HyperPod recipes: every fine-tuning recipe needs at least ml.g6.12xlarge or ml.g5.12xlarge, even Qwen3 0.6B LoRA [hp-recipes][hp-qwen06].
  - torchtune and AutoTrain: both unmaintained [torchtune][autotrain].
  - Kubeflow Trainer: it needs a cluster-scoped install, and its SDK's built-in trainer is torchtune [kubeflow][kubeflow-sdk].

---

## 3. Recommendation per model class

| Model class | Backend | Trainer | Start instance | Output | Serve with | Notes |
|---|---|---|---|---|---|---|
| **GLiNER2 / GLiNER (NER)** — first use case | A | `gliner2[train]` `ExtractorTrainer` with `use_lora=True`, `save_adapter_only=True`. GLiNER v1 `train.py` + YAML [gliner2-lora][gliner] | CPU spot ml.c5.xlarge or ml.m5.xlarge (default spot quota 4), or ml.g6.xlarge if quota allows | Adapter, 2–10 MB | M1a hero (Ray CPU) with the adapter as a second data source and peft vendored (the Ray image has no peft [dlc-ray-py]) | Base 208.5M params, Apache-2.0 [gliner2-hf]. Public fine-tune demand is small: 23 fine-tunes and 19 adapters in a year [hf-ft-counts] |
| **Embeddings and rerankers** — second candidate | A | sentence-transformers v6 trainers (`[train]` extra) [st6]. Unsloth `FastSentenceTransformer` is an alternative [unsloth-embed] | CPU spot for bge-small-class models. ml.g6.xlarge for base and large | Full weights (safetensors) | TEI guard, then tei-cpu, else Ray | Must be vendored (not in the HF DLC [dlc-hf-df]). bge-small-en-v1.5 had 324 public fine-tunes in a year [hf-ft-counts] |
| **Token-classification NER and text classifiers** | A | HF Trainer examples (token and text classification) [tf-asr] | CPU spot or ml.g6.xlarge | Full weights | Ray CPU (TEI branch in M2) | Fine-tuned BERT-class encoders match or beat prompting frontier models on standard tasks at much lower cost [arxiv-bert] |
| **Small LLM (≤8B), LoRA/QLoRA SFT or DPO** | **Now:** route to B (if the model is listed and quota exists). **Later:** A | **Later:** Unsloth core behind gpubox's `train.py`, with a TRL-schema YAML. Fallback: plain TRL + PEFT, same YAML (opinion) | ml.g6.2xlarge (L4 24 GB, 32 GiB host, $1.222/h) for ≤4B. ml.g6e.xlarge or 2xlarge (L40S 48 GB) for 7–14B [sm-price] | Adapter and merged 16-bit (`save_method="merged_16bit"` [unsloth-save]) | CMI for Llama, Qwen3 and gpt-oss (v1.1), or a vLLM IC (Task 15) | Unsloth's minimum VRAM: 8B is 6 GB QLoRA and 22 GB 16-bit LoRA [unsloth-req]. ml.g6.xlarge has only 16 GiB of host RAM, tight for loading 7–8B shards (opinion). AWS's guide: QLoRA 7–14B on ml.g6e.2xlarge takes 4–8 h, dataset size unstated (medium) [aws-samples-recipes] |
| **VLM** | Route to B | As LLM | ml.g6e.xlarge | As LLM | No gpubox VLM serving template exists | Defer until a VLM serving template exists |
| **Diffusion LoRA** | A | diffusers scripts pinned to the v0.41.0 tag [diffusers-rel][diffusers-db] | SD 1.5: ml.g6.xlarge. FLUX.1-dev: ml.g6e.xlarge. DreamBooth LoRA at rank 16 "can exceed 40GB" [flux-lora], or QLoRA on 24 GB [flux-qlora] | Adapter (safetensors) | Ray CUDA app with `load_lora_weights` | FLUX.1-dev is gated, so it needs the M2 stager and a license check. The plan linter blocks `--remote_text_encoder`, which sends prompts to the HF Inference API [diffusers-db] |
| **Whisper** | A | `run_speech_recognition_seq2seq.py` (updated 2026-09-24) [tf-asr] | ml.g6.xlarge | Full weights | Ray CUDA with the transformers pipeline | WhisperX needs CTranslate2 weights, so a fine-tuned Whisper won't load there without conversion (unverified). The WhisperX template is still a pending decision (hosting change 22) |
| **Multi-GPU, full fine-tune, MoE, long context** | Later: A on ml.g6.12xlarge+, or E | Axolotl v0.20.0 (YAML plus `config-schema` for agents. Telemetry is on by default, so set `AXOLOTL_DO_NOT_TRACK=1`) [axolotl][axolotl-tel] | — | — | — | Out of v1 (opinion) |

---

## 4. Proposed gpubox design (for review)

Everything in this section is a proposal (opinion). It follows the spec's plan → consent → apply (ledger) → events → teardown → receipt contract [spec].

### 4.0 Amendments from the ML review (adopted 2026-10-12)

The `/ml-review` pass (section 9) found one CRITICAL and three HIGH issues. The design now includes:
- **Splits (finding 1):** train/val/test.
  - Dedup with hash plus MinHash, then group by `doc_id`. val is for early stopping, checkpoint choice and the threshold. Test is scored once, at the end.
  - Prefer a test file the user supplies.
  - `train plan` reports and blocks train/test overlap. The seed and split hashes go into `gpubox-run.json`.
- **Deploy gate (finding 2):** `deploy --from-run` refuses unless the gate passes:
  - strict entity-level micro-F1 on the new types, with one threshold chosen on val.
  - a paired bootstrap with its lower bound above 0 or `min_delta`.
  - a size floor, below which the result is "insufficient evidence".
  - a base-types regression slice and a precision floor.
  
  The result is shown at consent. Overriding it takes a flag the human types, and under P6 the agent can't.
- **Provenance (finding 3):** each row is marked human, synthetic or mixed. Synthetic training data needs a human-checked test set, never one split from the same generator.
- **Adapter serving (finding 4):** base and tuned are two model handles loaded at startup, or one adapter toggled under a lock. Never load per request.
- **Baseline and recipe (findings 5–7):** the best zero-shot setup is measured free in `train plan` and is the bar to beat.
  - The label schema is pinned.
  - Negatives and alignment are validated.
  - Defaults follow GLiNER2's size table, with early stopping on val micro-F1.
  - A data floor of about 50 mentions per type.
- **Parity and job discipline (findings 8–12):**
  - Parity: `golden.jsonl` is replayed after deploy. The library versions in train and serve are the same. The base sha is checked.
  - Before the job: a smoke run first, and MaxRuntime set from a measured run.
  - When it's cut short: a SIGTERM handler saves the best adapter.
  - Spot interruptions: no resume (restart from scratch on spot).
  - Logging: plain step lines.
  - Failure recovery: OOM recovery never changes the training method.

### 4.1 Shape

- **A training run is a deployment of kind `train`** [H-1]. It reuses the same state directory: pending plans, the ledger, events, the receipt and the lock under `~/.gpubox/deployments/<id>/`, with the same ID format [ifc]. The target is `sagemaker-training`.
- **One backend in the first build: `job`** (option A). `serverless` (option B) is a later backend [H-5]. Bedrock and EKS are route-only for now [H-6].
- **Templates:** `gliner2-lora` first. Then `st-embed` and the others, under the same interview gate as M1b template breadth [H-3].

### 4.2 Commands [H-2: the name]

| Command | Gated? | What it does |
|---|---|---|
| `gpubox train init <base-model> --task gliner2-lora --data ./train.jsonl [--eval ./eval.jsonl]` | No | Writes an editable app directory with `gpubox.toml` `[train]`, `recipe.yaml`, `train.py` and eval settings |
| `gpubox train plan [--json]` | No (read-only) | Builds the request set, checks data and quota, prices it, and hashes the plan |
| `gpubox train run` | Yes | Plan, consent, apply. It streams phases like `deploy`. Ctrl-C or an agent timeout doesn't stop the job |
| `gpubox status / events --follow / logs <id>` | No | Re-attach by polling `DescribeTrainingJob` read-only, and read the run's log streams |
| `gpubox stop <id>` | Yes [H-12] | `StopTrainingJob`: SIGTERM, then 120 s to save [api-stop] |
| `gpubox down <id> [--purge] [--keep-data]` | Yes | Teardown (4.10) |
| `gpubox deploy --from-run <id>` | Yes | Promotes the output into `weights/` (4.6), then runs a normal deploy plan |
| `gpubox train ls` | No | Lists runs |

A `gpubox-train` skill follows the `gpubox-deploy` pattern:
- it plans, relays `needs-approval`, follows events, then reports eval and the receipt.
- it never sets `AcceptEula`. AWS's own fine-tuning skill has the same rule [aws-plugin].

```toml
# gpubox.toml (sketch)
[train]
base = "fastino/gliner2-base-v1"     # resolved to a commit sha in plan
task = "gliner2-lora"
data = "data/train.jsonl"
eval = "data/eval.jsonl"              # or: split = 0.1
backend = "job"
instance_type = "ml.c5.xlarge"
spot = true
max_runtime = "2h"
max_cost_usd = 5                      # plan stops above this
network = "isolated"                  # "open" warns (H-8)
output = "adapter"                    # adapter | merged | full
```

### 4.3 What `train plan` shows

| Item | Detail |
|---|---|
| Account and region | As for deploys, with the identity pin [spec] |
| Base model | `repo@sha`, license from the model card. A gated repo stops with "needs the M2 stager" |
| Dataset | Path and sha256, rows, schema check per task, token-length percentiles from the base tokenizer, and the held-out split. The plan stops if there's no eval split and none can be made (the default is 90/10) |
| Recipe | Recipe hash and key hyperparameters (epochs, LoRA rank, learning rate) |
| Trainer and image | Trainer versions, bundle hash and image digest from `engines.lock.json` |
| Compute | Instance type, CPU or GPU, and spot on or off. `MaxRuntimeInSeconds`, and `MaxWaitTimeInSeconds` for spot |
| Quota | "<type> for training job usage" or "for spot training job usage", plus instances across all training jobs. Endpoint quotas are separate [sm-quotas] |
| Network | Isolated (default), or open, with a warning |
| Cost | Expected (an estimate, opinion), the **maximum** = rate × `MaxRuntimeInSeconds` × instance count, and storage that keeps billing (dataset, outputs) |
| Output | Adapter, merged or full, where it lands, and the next step (`deploy --from-run`) |
| Alternatives (like market proposal P5) | Hosted options with prices: Fastino for GLiNER at $4.20/h [fastino-price], HF Jobs [hf-jobs-price], and SageMaker serverless for listed LLMs [sm-price]. Plus "try zero-shot first" for GLiNER2 |

The plan stops when:
- the maximum cost is above `max_cost_usd`.
- the quota is 0.
- the dataset schema is invalid.
- the base model is gated.
- the bundle fails the secret scan.

### 4.4 Apply: ledger steps and events

1. **`stage-weights`:** the base model to `weights/<org>--<name>/<sha>/`. This is unchanged from deploy [spec].
2. **`stage-dataset`:** the dataset files to `datasets/<sha256>/`, with the manifest written last. It's recorded as a ledger `blob`. Nothing is uploaded before consent.
3. **`bundle`:**
   - The bundle holds `train.py`, the recipe and a vendored dependency layer. The M1b Processing stager runs `pip install --target` with the **training image** [pd]. Training images are Python 3.12 [dlc-pt214], and the Ray serving image is Python 3.13 [dlc-ray-py], so wheels are built per image.
   - It's stored as `bundles/<hash>`, with no `requirements.txt` [smtk].
4. **`create-training-job`:**
   - Write an `intent`, then call `CreateTrainingJob` with:
     - **name:** `gpubox-<id>-<hash8>`, at most 47 characters (the limit is 63) [api-ctj].
     - **tags:** the `gpubox:*` tags.
     - **input channels:** `code`, `model`, `train` and `eval`.
     - **flags:** `EnableNetworkIsolation=true`, `KeepAlivePeriodInSeconds=0` sent explicitly, and `CompressionType=NONE`.
     - **output:** `runs/<id>/<hash8>/output/`. Checkpoints go to `runs/<id>/<hash8>/checkpoints/`, for spot only.
     - **`MetricDefinitions`:** loss, eval loss and learning rate [sm-metrics].
     - **env:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `UNSLOTH_DISABLE_STATISTICS=1`. No secrets: AWS warns that env vars and hyperparameters are visible [api-ctj].
   - Then write `created` with the ARN.
5. **Job phases from `SecondaryStatus`:**
   - Starting and Pending become `starting`.
   - Downloading becomes `downloading`.
   - Training becomes `training`, with the step and loss from metrics.
   - Interrupted and Restarting become `interrupted`.
   - Uploading becomes `uploading`.
   - The job then ends as Completed, Failed, Stopped, MaxRuntimeExceeded or MaxWaitTimeExceeded.
   - Unknown values pass through, because AWS says the list may change [api-dtj].
6. **`eval`:** `train.py` writes `eval.json`, with base and tuned scores on the held-out split (4.7). Its summary goes into the event detail.
7. **`finalize`:** delete the checkpoints and write the receipt. This step is listed in the plan, so the same consent covers it.

### 4.5 Instance allowlist for training

This is a separate list from the endpoint allowlist [H-10].

| Type | $/h [sm-price] | Why |
|---|---|---|
| ml.c5.xlarge | 0.204 | CPU default. Spot default quota 4 [sm-quotas] |
| ml.m5.xlarge | 0.23 | CPU alternative. Spot default quota 4. The free tier lists 50 h/month of m5.xlarge training for 2 months [sm-pricing]. Whether that covers spot is unverified |
| ml.g6.xlarge | 1.127 | Small GPU jobs (GLiNER2, SD 1.5 LoRA, Whisper small) |
| ml.g6.2xlarge | 1.222 | LLM ≤4B. Same L4, but 32 GiB of host RAM |
| ml.g6e.xlarge | 2.61 | 7–14B LoRA, FLUX LoRA (L40S 48 GB) |

ml.c6i.xlarge, the first CPU type for endpoints, has a default *spot training* quota of 0 [sm-quotas], so it isn't the CPU training default.

### 4.6 Outputs and `deploy --from-run`

- **The job writes uncompressed output** to `runs/<id>/<hash8>/output/`, plus `gpubox-run.json`. That file records the base `repo@sha`, the dataset sha, the recipe, bundle and image hashes, the trainer versions and the eval scores. Where exactly AWS puts files under `CompressionType=NONE` is unverified. Read `ModelArtifacts.S3ModelArtifacts` [api-out].
- **`deploy --from-run`, plan side:**
  - Validates the output. It checks the manifest, safetensors only, and, for LLMs, a chat template in `tokenizer_config.json` [cmi-invoke]. Pickled heads aren't portable between Python 3.12 training and Python 3.13 Ray (opinion).
  - As built (M1c, 2026-10-19): no safetensors-only check. See ruling R20 in [product-decisions](../product-decisions.md).
  - Then plans the deploy.
- **Apply (one consent):**
  - Copies the output into content-addressed `weights/gpubox-run--<id>/<sha>/`, with the manifest last [H-11].
  - Deploys through `AdditionalModelDataSources` as today [m0].
- **What each class serves:**
  - **GLiNER2 and diffusion:** the base channel plus an adapter channel. Mounting two channels on one IC is unverified, and spike S3 checks it.
  - **Embeddings, classifiers and Whisper:** full weights.
  - **LLM:** merged 16-bit weights for CMI or vLLM. A tar.gz repack is needed if adapter ICs are ever used [sm-adapt].

### 4.7 Evaluation

- **In the job:**
  - `train.py` scores the base model on the held-out split *before* training, then scores the tuned model after. HF's sentence-transformers skill records a `baseline_eval` the same way [hf-st-skill].
  - The metric depends on the task. GLiNER2: F1 per entity type. Embeddings: NDCG and recall. Classifiers: F1. LLMs: eval loss plus fixed-prompt samples. Whisper: WER. Diffusion: fixed-seed samples.
- **In the plan (local, free):** a schema check, rendering rows through the chat template (LLMs), length percentiles and the split.
- **The deploy gate (ML review finding 2, section 4.0)** decides whether a run may be deployed. The playground compare is a demo, not the gate.
- **In the playground: base vs tuned, side by side.**
  - **GLiNER2:** one IC can serve both. It loads two model handles at startup, or one adapter toggled under a lock, and the request field `adapter: "none" | "tuned"` picks between them (ML review finding 4). Never `load_adapter` per request [gliner2-switch]. No second IC.
  - **LLMs:** vLLM `--lora-modules` gives two model names on one GPU (if the vLLM template exists [host]), or there are two CMI models.
- **Later, for LLMs:** `lm-eval --model local-chat-completions` through the local proxy, generate-only tasks [lm-eval].

### 4.8 Data handling

- **Local files only in the first build** [H-9]: JSONL, CSV or Parquet per task.
  - They are hashed in plan and uploaded only after consent.
  - The bucket already blocks public access and enforces TLS [ifc].
- **Ungated public Hub datasets** can be fetched on the CLI host, like M1a weights.
  - Gated datasets need a user token, and access can only be requested from a browser [hf-gated-ds]. That waits for the M2 stager.
- **Gated base models** (Llama, Gemma, FLUX.1-dev) stop in plan until the M2 stager exists.
  - JumpStart-listed models could instead be mounted from AWS's hub with `HubAccessConfig` and `ModelAccessConfig.AcceptEula`, gated by `sagemaker:DirectGatedModelAccess` [api-s3ds][sm-svcref]. That behaviour is unverified, and it trades gpubox's content addressing for AWS's versioning.
- **Datasets often contain PII.**
  - Events and receipts show counts only, never rows.
  - The existing log scrubber also runs on training logs.
  - `down` deletes `datasets/<sha>/` unless `--keep-data` is given, or another run still references it [H-13].
- **Licenses.** The plan shows the base model's license and the dataset's license when the Hub card has one. Unsloth's runtime pulls in LGPL-3.0 `unsloth_zoo` [unsloth-zoo], which matters if Unsloth is vendored [H-14].

### 4.9 IAM additions to the bootstrap stack

**A third role: `gpubox-train`** (the training execution role) [H-7]
- **Why a new role:** SageMaker uploads `/opt/ml/model` with the job's own role [sm-roles], so that role needs S3 write. `gpubox-runtime` must keep no write.
- **Trust:** sagemaker.amazonaws.com, with `aws:SourceAccount`. Scoping by `aws:SourceArn` to `training-job/gpubox-*` is unverified for training jobs.
- **Permissions:**
  - `s3:GetObject` on `weights/*`, `datasets/*` and `bundles/*`, and `s3:ListBucket` limited to those prefixes.
  - `s3:PutObject` on `runs/*` only, plus `s3:DeleteObject` on `runs/*/checkpoints/*` if spike S1 shows checkpoint sync needs it (unverified).
  - ECR pulls from the DLC accounts, training log streams, and `cloudwatch:PutMetricData` [sm-roles].
- **No** secrets, no SageMaker API and no IAM.
- Under network isolation, "No AWS credentials are made available to the container" [sm-iso]. So training code can't use even this role's S3 write.

**Operator role additions.** These are a draft for spike S2. The listed condition keys exist [sm-svcref]. Whether each one evaluates as expected is untested:

```json
[
  {"Sid": "TrainCreate", "Effect": "Allow",
   "Action": "sagemaker:CreateTrainingJob",
   "Resource": "arn:aws:sagemaker:*:<acct>:training-job/gpubox-*",
   "Condition": {
     "StringLike": {"aws:RequestTag/gpubox:app": "?*"},
     "Null": {"sagemaker:InstanceTypes": "false"},
     "ForAllValues:StringEquals": {"sagemaker:InstanceTypes": ["<TrainInstanceTypes>"]},
     "NumericLessThanEquals": {"sagemaker:MaxRuntimeInSeconds": "<TrainMaxRuntimeSeconds>"},
     "Bool": {"sagemaker:NetworkIsolation": "true"},
     "BoolIfExists": {"sagemaker:EnableRemoteDebug": "false"},
     "NumericEquals": {"sagemaker:KeepAlivePeriod": "0"},
     "StringEquals": {"aws:RequestedRegion": ["<AllowedRegions>"]}}},
  {"Sid": "TrainTagOnCreate", "Effect": "Allow",
   "Action": "sagemaker:AddTags",
   "Resource": "arn:aws:sagemaker:*:<acct>:training-job/gpubox-*",
   "Condition": {"StringLike": {"aws:RequestTag/gpubox:app": "?*"}}},
  {"Sid": "TrainManage", "Effect": "Allow",
   "Action": ["sagemaker:DescribeTrainingJob", "sagemaker:StopTrainingJob", "sagemaker:DeleteTrainingJob"],
   "Resource": "arn:aws:sagemaker:*:<acct>:training-job/gpubox-*",
   "Condition": {"StringLike": {"aws:ResourceTag/gpubox:app": "?*"}}},
  {"Sid": "TrainPassRole", "Effect": "Allow",
   "Action": "iam:PassRole",
   "Resource": "arn:aws:iam::<acct>:role/gpubox-train",
   "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}}
]
```

**Notes on the draft:**
- **Tags on create** need `sagemaker:AddTags` as well as `CreateTrainingJob` [sm-iam-ex]. Restricting AddTags to create time with `sagemaker:TaggingAction` is unverified.
- **`sagemaker:InstanceTypes` is multi-valued.**
  - `ForAllValues` "also returns true if there are no context keys in the request" [iam-multi]. So the `Null` check is required.
  - The check also keeps out serverless requests, which have no instance type, until serverless is adopted on purpose.
- **What IAM can't bound** [sm-svcref]:
  - spot, the image, and serverless token spend (no condition keys).
  - instance count (no key, inference). Count is bounded only by the account quota of 4 instances across all training jobs [sm-quotas]. gpubox always sends `InstanceCount=1`, and the plan shows the IAM-level worst case.
- **`ListTrainingJobs`** is a read on `*`.
- **No `UpdateTrainingJob`.** KeepAlive is always 0, so there's no warm pool to end. If warm pools ever arrive, condition it on `sagemaker:KeepAlivePeriod = 0`, or an agent could extend a pool after consent.
- **Logs:** reads on `/aws/sagemaker/TrainingJobs`, and `logs:DeleteLogStream` on `log-stream:gpubox-*` for teardown [H-13].
- **The tag condition may fail again.** If `aws:RequestTag` misbehaves as it did for `CreateInferenceComponent` in M0 (h) [m0], fall back to name-plus-region scoping.
- **New stack parameters:** `TrainInstanceTypes` and `TrainMaxRuntimeSeconds` (default 21,600 s, i.e. 6 h). The admin sets the IAM ceiling once [H-10].

**Later, only if adopted:**
- **Serverless** [H-5]:
  - A separate `CreateTrainingJob` statement that requires `Null sagemaker:InstanceTypes = true`, i.e. serverless only.
  - Public Hub reads (`ListHubContents`, `DescribeHubContent`), and model-package actions on `gpubox-*` (unverified list).
  - Spend is bounded only by gpubox's plan and the L-92BDBBEF concurrency quota.
  - Don't reuse AWS's `AmazonSageMakerModelCustomizationCoreAccess` policy. It grants S3 read and write on every bucket with `sagemaker` in its name, and `PassRole` on `*SageMaker*` roles [sm-mcpol].
- **Bedrock** (CMI or customization) [H-6]:
  - **A Bedrock-trusted role:** `gpubox-bedrock`, with `aws:SourceAccount` and `aws:SourceArn` [br-role]. It gets S3 read on `weights/*` and `datasets/*`, and write on `runs/bedrock/*` only for customization.
  - **Operator additions:**
    - `CreateModelImportJob` and `CreateCustomModel` on `Resource: "*"`, since they have no resource type.
    - `CreateModelCustomizationJob` on an allowlist of foundation-model ARNs plus `custom-model/*`.
    - `bedrock:TagResource` with `aws:RequestTag`.
    - get, delete and `InvokeModel` on imported and custom models, by `aws:ResourceTag`.
    - `PassRole` on `gpubox-bedrock` to bedrock.amazonaws.com [br-svcref].
  - **Never grant `CreateProvisionedModelThroughput`.** IAM can't block a 1- or 6-month commitment, and a committed PT can't be deleted early [br-pt][br-svcref].
  - **Add an explicit Deny** on `bedrock:CallWithBearerToken` and `bedrock-mantle:CallWithBearerToken`, which enforces the no-bearer rule [br-svcref][br-mantle-ref].
  - **Mantle can't be tag-gated.** `bedrock-mantle:CreateFineTuningJob` has no request-tag key [br-mantle-ref], which is one more reason to defer Mantle RFT.
- **P6 interplay:**
  - Under P6 the agent profile only plans, observes and invokes [pd]. Training Describe calls and log reads go in the agent profile. Create, stop and delete stay with the operator role.
  - Should the agent profile get `StopTrainingJob`? It only lowers spend [H-12].

### 4.10 Teardown (`gpubox down <id>`)

1. **Stop if running:** if the job is InProgress, call `StopTrainingJob` and wait for Stopped.
2. **Check warm pools:** verify there's none (`WarmPoolStatus` absent or Terminated). Warm pools survive stopped and failed jobs [sm-warm].
3. **Delete checkpoints:** remove `runs/<id>/*/checkpoints/` if `finalize` didn't.
4. **Delete the job:** `DeleteTrainingJob` works on terminal jobs and frees the name [api-del].
5. **Delete log streams:** remove the run's streams from the shared log group, which otherwise keeps them indefinitely [sm-logs] [H-13].
6. **Outputs:** keep the run outputs and promoted `weights/` by default. `--purge` deletes them, but only when no `gpubox-*` Model still references them (the spec's shared-object rule) [spec].
7. **Sweep:** search by the `gpubox:deployment` tag, Describe until "not found", and report foreign matches by ARN.
   - Task 9 found that endpoints leave lineage entities [progress]. Whether training jobs do is unverified (spike S1).
8. **Exit codes:** the same as deploy teardown. `down` exits `teardown` only while a billable resource remains.

### 4.11 Receipt

| Line | Source |
|---|---|
| Compute | `BillableTimeInSeconds` × `InstanceCount` × the $/h of the instance type (`SelectedInstanceType` if preference lists are ever used) [api-dtj][api-rc]. Spot savings are already in the billable seconds. `TrainingTimeInSeconds` is shown next to it |
| Warm pool | `ResourceRetainedBillableTimeInSeconds` (expected 0) [sm-warm] |
| Training volume | $0.14 per GB-month, prorated over the job (tiny) [sm-price] |
| S3 | Bytes kept in `datasets/`, `runs/` and `weights/`, at the bucket's storage rate (about $0.023/GB-month in us-east-1, unverified this session) [s3-price], marked "keeps billing until deleted" |
| Logs | Stream count and size (not priced in the first build) |
| Eval | Base vs tuned headline metric |
| Later: serverless | `BillableTokenCount` × $/1M tokens, or hours for RL [api-dtj] |
| Later: Bedrock | Bedrock customization: plan-time tokens × epochs × rate, as an estimate, since the API returns no token count [botocore-br]. CMI: CMU-minutes in 5-minute windows, plus $1.95 per CMU-month [cmi-cost] |

- **Rates:** a static, dated $/h, as M1a does. The Pricing API from M2 has the training rows in the same price list.
- **Missing from the price list:** Bedrock's RFT and fine-tuned gpt-oss/Qwen3 rates appear only on the marketing page [br-pricing], so they need a hard-coded fallback.

### 4.12 Out of the first build (opinion)

- **Compute:** multi-GPU and multi-node jobs, HyperPod, and warm pools.
- **Instance preference lists:** they conflict with one-type consent and with spot.
- **Training methods:** RL (route to serverless).
- **Packaging:** Docker Hub images such as `unsloth/unsloth`. A mirror would add ECR resources and a Docker Hub secret [unsloth-docker], so it's a v1.1 escape hatch.
- **Bedrock:** Bedrock PT, and Mantle.
- **EKS:** EKS training (M4 gate).

---

## 5. Spikes before building

All spikes follow the M0 rules [spec][m0]:
- account <test-account>, us-east-1.
- tagged `gpubox:app=test-<run>`.
- run as the draft roles where IAM is under test.
- torn down after each test, with a read-only verify.

**S0 runs first. It's read-only.** The human files any quota increases, because approval takes days [spec].

| # | Question | Setup | Est. cost | Pass criterion |
|---|---|---|---|---|
| **S0** | What training quotas does the account really have? | Read-only Service Quotas reads (SageMaker). Read these quotas for each type: "<type> for training job usage", "<type> for spot training job usage" and "<type> for training warm pool usage". The types are ml.c5.xlarge, ml.m5.xlarge, ml.c6i.xlarge, ml.g6.xlarge, ml.g6.2xlarge and ml.g6e.xlarge. Also "instances across all training jobs" (and its spot twin), L-33A961FD (longest run) and L-92BDBBEF (serverless). Optional: Bedrock imported models, import concurrency and no-commit PT units | $0 | Values recorded in `docs/spikes/`. If they're 0, the human files ml.g6.2xlarge training on-demand 1 and spot 1, and L-92BDBBEF 1 |
| **S1** | Does an isolated script-mode job run code and vendored deps from channels, and what does it leave behind? | Spot ml.m5.xlarge or ml.c5.xlarge. A PyTorch AL2023 `-sagemaker` CPU tag, resolved to a digest with read-only `ecr describe-images` (exact tag unverified). `code` and `deps` channels, `EnableNetworkIsolation`, `CompressionType=NONE`, KeepAlive 0, a checkpoint config, MaxRuntime 15 min, as the draft operator role passing `gpubox-train` | ~$0.05 | The code imports a vendored wheel with no pip. The output layout under NONE is recorded. Billable vs wall-clock seconds are recorded. Checkpoint sync is tried with and without `s3:DeleteObject`. Inside the container: no credentials, and `PutObject` fails. `DeleteTrainingJob` works. Log stream names and any lineage entities are recorded. Nothing is left |
| **S2** | Do the IAM bounds bite? | As the draft operator role, send bad requests: runtime over the cap, isolation off, an instance off the list, no `gpubox:app` tag. Also KeepAlive 600, KeepAlive absent, remote debug on. Also a `ServerlessJobConfig` request (no instance type), an `InstancePreferences` list with one bad type, and `PassRole` of a non-gpubox role. Then send one good request (reuse S1) | ~$0 (denials are free) | Every bad request is denied before any instance starts. The good one runs. `aws:RequestTag` behaviour is recorded against M0 (h) |
| **S3** | GLiNER2 LoRA end to end: train, promote, deploy, compare | `gliner2[train]` 2.1.0 vendored for Python 3.12. 500 synthetic examples of 3 new entity types, 100 held out, 3 epochs, spot ml.c5.xlarge (and ml.g6.xlarge if quota allows). Base from `weights/`. Promote the adapter, then deploy the hero on ml.c6i.xlarge with base + adapter channels and vendored peft. Compare in the playground | ~$0.30–0.60: training ≤ $0.20 (assumed duration), CPU IC run + 27.4 min tail ≈ $0.15 [m0] | A plumbing check only (ML review finding 3: synthetic test data can't show skill): train, val, test and the gate run end to end. `golden.jsonl` replays with the same spans through the IC. The adapter loads in the Python 3.13 Ray image. Two channels mount on one IC. Train and billable seconds and adapter size are recorded. `down` leaves nothing billable |
| **S4** | Which driver do training hosts run, and do the cu130/cu133 images work there? | A 10-minute job per image (PyTorch 2.14 cu133, HF 2.11 cu130) on ml.g6.2xlarge, with the entrypoint gpubox will use. It runs `nvidia-smi`, a torch matmul, one Triton kernel, bitsandbytes 4-bit and a flash-attn import | ~$0.20 per image (needs quota) | All pass. The driver version and whether cuda-compat switched on are recorded. Training jobs have no AMI field [api-ctj]. The PyTorch DLC turns on cuda-compat by itself [dlc-pt-index], and the HF DLC is unknown |
| **S5** | Which LLM trainer is the default: Unsloth or TRL? | Qwen3-1.7B (or 0.6B), 2k examples, 1 epoch, on ml.g6.2xlarge, isolated, with offline env. Run 1: vendored Unsloth 2026.10.3 with its own lock (datasets < 5, TRL ≤ 1.13). Run 2: TRL + PEFT from the HF 2.11 DLC | ~$1–2 for both (needs quota) | Both finish offline. Startup, steps/s, peak VRAM and billable time are recorded. Adapter and merged 16-bit outputs are produced. One default is picked |
| **S6** | Does CMI take gpubox's merged output? | The merged Qwen3-0.6B from S5 (transformers 5.x config). `CreateModelImportJob` straight from the content-addressed prefix, with gpubox's manifest file present, as a draft `gpubox-bedrock` role under tag conditions. Read the CMUs, invoke OpenAI chat cold and warm, then delete | <$2 (import free, ~$0.57 per 5-min window at 2 CMUs) | Either the import succeeds, or the exact rejection (e.g. transformers version) is recorded. CMUs, cold start and tag-scoped IAM behaviour are recorded. Deleted and verified |
| **S7** | What does serverless customization really do? | L-92BDBBEF = 1. Qwen3-0.6B SFT LoRA, about 0.5–1M tokens, `CreateTrainingJob` with `ServerlessJobConfig` from boto3 only | ~$0.20–0.40 | Recorded: the minimum IAM. Whether tags land. Whether a version suffix on `BaseModelArn` pins the base. Where the output goes (your bucket? adapter or merged?). `BillableTokenCount` vs the local token count. Side resources (MLflow app, Model Package Group, Studio domain). No orphans after teardown |
| **S8** | What is the real GPU spot discount, and do checkpoints sync? | S5's TRL run on spot with `CheckpointConfig` | ~$0.30–0.50 (needs spot quota) | Billable vs training seconds are recorded. Checkpoints appear in S3 and are deleted at `finalize` |
| **S9** | Does a fine-tuned embedder pass the TEI guard? | bge-small with sentence-transformers v6 vendored, on CPU spot, then a tei-cpu deploy | ~$0.30 | It passes the guard, serves, and its IR metric beats base |
| S10 | Only if Task 15 is un-skipped: LoRA on vLLM after scale to zero | Fold into hosting spike 5 [host] | ~$1–2 | Adapters re-register after a wake from 0 |
| S11 | Only if Bedrock-native becomes a backend: Nova Micro SFT plus an on-demand deployment | 200–500 records, us-east-1 | ~$1 | Queue time, deployment times, name reuse and token counts are recorded |
| S12 | Later: diffusion LoRA | SD 1.5 LoRA at the diffusers v0.41.0 tag, 500 steps, then Ray CUDA serve | ~$1.20 | It serves with `load_lora_weights` |

- **Order:** S0, then S1 and S2 (one session), S3, then S9. The LLM path comes only after the human picks it (Q4): S4, S5, then S6 or S7, then S8.
- **Total for S0–S9:** about $5–8.

**Open items the spikes settle:**
- the training-host driver (S4).
- Unsloth fully offline (S5).
- `CompressionType=NONE` layout and checkpoint `DeleteObject` (S1).
- two data channels on one IC (S3).
- CMI with transformers 5.x (S6).
- serverless version pinning, output location and side resources (S7).
- how `sagemaker:InstanceTypes` evaluates instance preference lists (S2).
- whether `SourceArn` trust works for training jobs (S1).

---

### 5.1 S0–S3 results (2026-10-12)

All four passed in the test account for about $0.14 in total, and none needed a quota request. Evidence and the full write-up are in `docs/spikes/2026-10-12-ft-spikes-results.md` and `docs/spikes/ft/` on branch `ft-spikes` (they reach main when that branch merges). The design holds, with these changes for M1c's plan:

1. **Section 4.4:** run `train.py` as the container entrypoint (`AlgorithmSpecification.ContainerEntrypoint`), not through the DLC's toolkit. Under the toolkit, SIGTERM never reaches the script, so `gpubox stop` and the ML review's finding-9 handler would save nothing.
2. **Sections 4.9 and 4.10:** every training job leaves a tagged Experiments trial component (`<job>-aws-training-job`) that outlives `DeleteTrainingJob`. `down` deletes it, and the operator role needs `sagemaker:DeleteTrialComponent` on `experiment-trial-component/gpubox-*`.
3. **Section 4.6:** with `CompressionType=NONE`, outputs land at `<S3OutputPath>/<job>/output/model/`. Read `S3ModelArtifacts` as a prefix.
4. **Sections 4.3 and 4.4:** train/serve parity is a lock problem. The training job vendors the serving image's torch (2.10 CPU) over the DLC's 2.14. The golden replay matched to 1.2e-7 on CPU fp32.
5. **The M1a GLiNER2 template:** `threshold` is applied after extraction at 0.5, so values below 0.5 do nothing. It must be passed into `extract_entities`. This is ledgered for Part B's final fix pass.

Two smaller findings are recorded there as well:
- A training job reading `weights/` is a reference that `down`'s shared-object rule doesn't see yet. The weights-lease fix in Part B's final review covers it.
- Spot billable time was 25–36% of training time. The measured run took 17 min wall and cost $0.016.

## 6. Where it fits in the roadmap

**Proposal (opinion): a small "M1c train" slot.** It comes after M1b's own-code block and network isolation, and after the P6 role design. It comes before M2.

- **Why there:**
  - Training reuses M1b's pieces: vendored dependencies built by the Processing stager, content-addressed bundles and network isolation [pd].
  - The new operator statements belong in the P6-shaped roles, so they're written once.
  - M1a already has the deploy side that `--from-run` needs: `AdditionalModelDataSources`, the ledger, consent and the receipt [m0][spec].
- **Depends on:**
  - M1a Part B finishing.
  - the M1b stager and isolation.
  - the P6 design.
  - S0 quotas filed early, which can happen now.
- **M1c scope:**
  - `train init`, `train plan` and `train run`, plus `stop`, `down` and `deploy --from-run`.
  - one template, `gliner2-lora`.
  - eval in the job, and base vs tuned in the playground.
  - the `gpubox-train` role, a receipt and a `gpubox-train` skill.
- **Gates respected:**
  - **M1b template breadth (8 interviews):** M1c ships only the hero's LoRA. `st-embed` and the other training templates wait for the same gate. Whether fine-tuning counts as "breadth" is the human's call [H-3].
  - **M4 (EKS):** no EKS training.
  - **Task 15 (vLLM) skipped:** no LLM fine-tune template until the human picks a serving path for tuned LLMs (Q4). Until then, `routing.md` points LLM fine-tuning at SageMaker serverless or Bedrock.
- **What it delays:** M2 by about 1–2 weeks (opinion estimate). M1a and M1b are unchanged.
- **Cut order inside M1c:**
  1. The playground compare (keep `eval.json` in the receipt).
  2. Spot.
  3. `deploy --from-run` (the user deploys the promoted prefix by hand).
- **Before M1c:** S0 to S3 cost under $1 and can run beside Part B, if the human allows.
- **If the human wants LLM fine-tuning first** (opinion), the cheapest path is:
  - S7, plus a routing recipe to serverless customization.
  - pulling CMI (hosting change 29) forward from v1.1, plus S6.
  - It overlaps most with AWS's own plugin, though [aws-plugin].

**Notes for other docs** (not edited here. The hosting research is only amended once the human decides):
- **Hosting change 29 (CMI):**
  - Billing stops after a 5-minute idle window, but eviction is "typically an hour" (re:Post, medium) [cmi-cold].
  - The pricing page's worked example uses a stale rate [br-pricing].
  - "3 copies per model by default" isn't on any quotas page (unverified).
- **Bedrock lifecycle:** models launched on or after 2026-09-07 may get only a 45-day Legacy period [br-lifecycle]. During Legacy, existing customers "may lose access after 15 days of inactivity" [br-legacy]. A rarely used scale-to-zero custom model fits exactly that pattern, so plan and status should show the base model's EOL date.

---

## 7. Questions for the human

1. **Recommendation:** one `gpubox train` verb on SageMaker training jobs, with GLiNER2 LoRA as the first use case, and LLM fine-tuning route-only for now? (yes / no / change)
2. **[H-2] Name:** `gpubox train`, `gpubox tune` or `gpubox finetune`? (pick)
3. **[H-3] Gate:** does fine-tuning count as M1b "template breadth", which waits for 8 interviews? Or may the GLiNER2 LoRA slot (M1c) start after M1b's own-code block? (gate / go)
4. **LLM serving path for tuned models:** un-skip Task 15 (vLLM IC), pull Bedrock CMI forward from v1.1, both, or neither for now? (pick)
5. **[H-5] Serverless customization:** a `--backend serverless` wrapper is fast and per token. But the base version can't be pinned, and IAM can't cap its spend. Wrap it later, or route to it only? (wrap / route)
6. **[H-6] Bedrock-native customization** (Nova, Llama 3.3 70B): route-only, or a later backend? A backend needs a Bedrock-trusted role and a us-west-2 stack for Llama. (route / backend)
7. **[H-7] Third role `gpubox-train`** in the bootstrap stack, with S3 write on `runs/*` only. This changes "two roles". (yes / no)
8. **[H-8] Network isolation:** on by default for training, with an `open` opt-out that warns? Or no opt-out in v1? (opt-out / none)
9. **[H-9] Datasets:** local files only at first, or also public HF Hub datasets? (local / both)
10. **[H-10] Caps:** a separate training instance allowlist (section 4.5), a 6 h `TrainMaxRuntimeSeconds` and a default `max_cost_usd` of $25 per run? (ok / your numbers)
11. **[H-11] Promoted weights path:** `weights/gpubox-run--<id>/<sha>/`? (ok / other)
12. **[H-12] Stop rights:** may `gpubox stop` on a training run skip consent, and may the agent profile call `StopTrainingJob`? It only lowers spend. (yes / no)
13. **[H-13] Teardown defaults:** delete dataset copies and the run's log streams at `down`, and keep outputs unless `--purge`? (yes / no)
14. **[H-14] Unsloth licensing:** is vendoring Apache-2.0 Unsloth with its LGPL-3.0 `unsloth_zoo` into users' buckets OK? Studio (AGPL) is never shipped. (ok / TRL only)
15. **Spikes:** may S0–S3 run now in <test-account> (under $1), and will you file the training quota increases after S0? (yes / no)
16. **Interviews:** once outreach is allowed, add "do you fine-tune, what, and where?" to the interview script? (yes / no)
17. **[H-1] State:** store a training run as a deployment of kind `train`? That reuses the same ledger, events, consent and receipt files, rather than a new object type. (yes / no)
18. **Eval gate numbers (ML review finding 2):** OK with these defaults? A minimum of about 30 gold mentions per new type (or 50 documents). The bootstrap lower bound above 0. A base-types regression tolerance of 2 F1. An override only you can type. (ok / your numbers)
19. **GLiNER2 base (finding 17):** keep `gliner2-base-v1` for the hero and the first adapters, or move to `gliner2.5-base-v1` (newer, smaller, different LoRA targets) before any adapters exist? (keep / move)

---

## 8. Sources

**Local**
- [pd] ../product-decisions.md
- [spec] ../specs/2026-10-11-gpubox-design.md
- [ifc] ../specs/2026-10-11-gpubox-interfaces.md
- [host] 2026-10-11-sagemaker-hosting-options.md
- [mkt] 2026-10-12-gpubox-market-fit.md
- [m0] ../spikes/2026-10-11-m0-results.md
- [progress] ../progress.md

**SageMaker training: images and API**
- [dlc-pt214] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/pytorch/2.14-cuda-sagemaker.yml
- [dlc-pt-index] https://github.com/aws/deep-learning-containers/blob/main/docs/pytorch/index.md
- [dlc-hf211] https://github.com/aws/deep-learning-containers/blob/main/.github/config/image/huggingface-pytorch-training/2.11-sagemaker.yml
- [dlc-hf211-doc] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/huggingface-pytorch-training/2.11-gpu-sagemaker.yml
- [dlc-hf-df] https://github.com/aws/deep-learning-containers/blob/main/docker/huggingface/pytorch/Dockerfile
- [dlc-pt29-eop] https://github.com/aws/deep-learning-containers/blob/main/docs/src/data/pytorch-training/2.9-gpu-sagemaker.yml
- [dlc-ray-py] https://github.com/aws/deep-learning-containers/blob/main/docker/ray/pyproject.toml
- [dlc-raytrain] https://github.com/aws/deep-learning-containers/blob/main/docs/ray-train/index.md
- [hf-dlcs] https://huggingface.co/docs/sagemaker/en/dlcs/available
- [smtk] https://github.com/aws/sagemaker-training-toolkit/blob/master/src/sagemaker_training/files.py and https://github.com/aws/sagemaker-training-toolkit/blob/master/src/sagemaker_training/modules.py
- [sm-env] https://docs.aws.amazon.com/sagemaker/latest/dg/model-train-storage-env-var-summary.html
- [api-ctj] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateTrainingJob.html
- [api-dtj] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DescribeTrainingJob.html
- [api-out] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_OutputDataConfig.html
- [api-stop] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_StoppingCondition.html
- [api-rc] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ResourceConfig.html
- [api-del] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_DeleteTrainingJob.html
- [api-s3ds] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_S3DataSource.html
- [api-sjc] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ServerlessJobConfig.html
- [api-createjob] https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateJob.html
- [sm-spot] https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html
- [sm-ckpt] https://docs.aws.amazon.com/sagemaker/latest/dg/model-checkpoints.html
- [sm-warm] https://docs.aws.amazon.com/sagemaker/latest/dg/train-warm-pools.html
- [sm-iso] https://docs.aws.amazon.com/sagemaker/latest/dg/mkt-algo-model-internet-free.html
- [sm-metrics] https://docs.aws.amazon.com/sagemaker/latest/dg/training-metrics.html
- [sm-logs] https://docs.aws.amazon.com/sagemaker/latest/dg/logging-cloudwatch.html
- [ip-blog] https://aws.amazon.com/blogs/machine-learning/announcing-instance-preference-lists-for-amazon-sagemaker-ai-training-jobs/

**SageMaker: IAM, quotas and prices**
- [sm-roles] https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-roles.html#sagemaker-roles-createtrainingjob-perms
- [sm-iam-ex] https://docs.aws.amazon.com/sagemaker/latest/dg/security_iam_id-based-policy-examples.html
- [sm-svcref] https://servicereference.us-east-1.amazonaws.com/v1/sagemaker/sagemaker.json and https://docs.aws.amazon.com/service-authorization/latest/reference/list_sagemaker.html
- [iam-multi] https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_condition-single-vs-multi-valued-context-keys.html
- [sm-quotas] https://docs.aws.amazon.com/general/latest/gr/sagemaker.html
- [sm-price] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/us-east-1/index.csv (published 2026-10-09)
- [sm-pricing] https://aws.amazon.com/sagemaker/ai/pricing/
- [sm-mcpol] https://docs.aws.amazon.com/en_us/sagemaker/latest/dg/security-iam-awsmanpol-model-customization.html
- [s3-price] https://aws.amazon.com/s3/pricing/

**SageMaker: managed customization and recipes**
- [sm-serverless-news] https://aws.amazon.com/about-aws/whats-new/2025/12/new-serverless-model-customization-capability-amazon-sagemaker-ai/
- [sm-fft] https://aws.amazon.com/about-aws/whats-new/2026/08/amazon-sagemaker-fft/
- [sm-cust] https://docs.aws.amazon.com/sagemaker/latest/dg/customize-model.html
- [sm-cust-models] https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models.html
- [sm-cust-deploy] https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-deployment.html
- [nemotron-blog] https://aws.amazon.com/blogs/machine-learning/fine-tune-nvidia-nemotron-3-models-with-amazon-sagemaker-ai-serverless-model-customization/
- [hp-recipes] https://github.com/aws/sagemaker-hyperpod-recipes
- [hp-qwen06] https://github.com/aws/sagemaker-hyperpod-recipes/blob/main/recipes_collection/recipes/fine-tuning/qwen/llmft_qwen3_0_dot_6b_seq4k_gpu_sft_lora.yaml
- [aws-samples-recipes] https://github.com/aws-samples/amazon-sagemaker-generativeai/blob/main/0_model_customization_recipes/README.md
- [sm-adapt] https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-adapt.html
- [hf-embed-sm] https://huggingface.co/docs/sagemaker/main/examples/sagemaker-sdk-fine-tune-embedding-models
- [gemma4-unsloth] https://github.com/dgallitelli/sagemaker-lab/tree/main/experiments/llm-training/gemma4-unsloth

**AWS agent tooling**
- [aws-plugin] https://github.com/awslabs/agent-plugins/tree/main/plugins/sagemaker-ai and https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-agent-skills.html
- [aws-aiml-train] https://github.com/aws/agent-toolkit-for-aws/blob/main/plugins/aws-core/skills/aws-ai-ml/references/training-jobs/overview.md

**Bedrock**
- [br-ft] https://docs.aws.amazon.com/bedrock/latest/userguide/custom-model-fine-tuning.html
- [br-legacy] https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle-legacy.html
- [br-lifecycle] https://docs.aws.amazon.com/bedrock/latest/userguide/model-lifecycle.html
- [br-rft] https://docs.aws.amazon.com/bedrock/latest/userguide/reinforcement-fine-tuning.html
- [br-mantle] https://docs.aws.amazon.com/bedrock/latest/userguide/fine-tuning-openai-apis.html
- [br-mantle-ref] https://servicereference.us-east-1.amazonaws.com/v1/bedrock-mantle/bedrock-mantle.json
- [br-distill] https://docs.aws.amazon.com/bedrock/latest/userguide/prequisites-model-distillation.html
- [br-role] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-iam-role.html
- [br-sec] https://docs.aws.amazon.com/bedrock/latest/userguide/custom-model-job-access-security.html
- [br-data] https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html
- [br-ondemand] https://docs.aws.amazon.com/bedrock/latest/userguide/deploy-custom-model-on-demand.html
- [br-pt] https://docs.aws.amazon.com/bedrock/latest/userguide/prov-throughput.html
- [br-quotas] https://docs.aws.amazon.com/general/latest/gr/bedrock.html
- [br-svcref] https://servicereference.us-east-1.amazonaws.com/v1/bedrock/bedrock.json
- [botocore-br] https://github.com/boto/botocore/blob/develop/botocore/data/bedrock/2023-04-20/service-2.json
- [br-price-use1] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.csv (published 2026-10-10)
- [br-price-usw2] https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-west-2/index.csv
- [br-pricing] https://aws.amazon.com/bedrock/pricing/
- [br-nova-blog] https://aws.amazon.com/blogs/machine-learning/customize-amazon-nova-models-with-amazon-bedrock-fine-tuning/
- [br-stall] https://repost.aws/questions/QU1an8M01LQ4yPV8cFNsrzVg/
- [cmi] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html
- [cmi-job] https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model-job.html
- [cmi-invoke] https://docs.aws.amazon.com/bedrock/latest/userguide/invoke-imported-model.html
- [cmi-cost] https://docs.aws.amazon.com/bedrock/latest/userguide/import-model-calculate-cost.html
- [cmi-cold] https://repost.aws/knowledge-center/bedrock-imported-models-modelnotreadyexception
- [cmi-qwen-blog] https://aws.amazon.com/blogs/machine-learning/deploy-qwen-models-with-amazon-bedrock-custom-model-import/
- [cmi-sample] https://github.com/aws-samples/amazon-bedrock-samples/blob/main/docs/custom-models/import_models/llama-3/llama3-sft-fine-tuning.md

**Open-source trainers**
- [unsloth-pypi] https://pypi.org/pypi/unsloth/json (2026.10.3, read 2026-10-12)
- [unsloth-pyproject] https://github.com/unslothai/unsloth/blob/main/pyproject.toml (read 2026-10-12)
- [unsloth] https://github.com/unslothai/unsloth
- [unsloth-zoo] https://pypi.org/project/unsloth_zoo/
- [unsloth-req] https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements
- [unsloth-embed] https://unsloth.ai/docs/new/embedding-finetuning
- [unsloth-docker] https://github.com/unslothai/unsloth/blob/main/docker/Dockerfile
- [unsloth-stats] https://github.com/unslothai/unsloth/blob/main/unsloth/models/_utils.py
- [unsloth-save] https://github.com/unslothai/unsloth/blob/main/unsloth/save.py
- [trl-rel] https://github.com/huggingface/trl/releases
- [trl-cli] https://huggingface.co/docs/trl/clis
- [diffusers-rel] https://github.com/huggingface/diffusers/releases
- [diffusers-db] https://github.com/huggingface/diffusers/tree/main/examples/dreambooth
- [flux-lora] https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_flux.md
- [flux-qlora] https://github.com/huggingface/diffusers/blob/main/examples/research_projects/flux_lora_quantization/README.md
- [st6] https://github.com/huggingface/sentence-transformers/releases/tag/v6.0.0
- [tf-asr] https://github.com/huggingface/transformers/tree/main/examples/pytorch
- [axolotl] https://github.com/axolotl-ai-cloud/axolotl
- [axolotl-tel] https://github.com/axolotl-ai-cloud/axolotl/blob/main/docs/telemetry.qmd
- [torchtune] https://github.com/meta-pytorch/torchtune/issues/2883
- [autotrain] https://github.com/huggingface/autotrain-advanced
- [kubeflow] https://github.com/kubeflow/trainer/releases/tag/v2.3.0
- [kubeflow-sdk] https://github.com/kubeflow/sdk/blob/main/kubeflow/trainer/types/types.py
- [ray-train] https://docs.ray.io/en/latest/train/getting-started-transformers.html
- [rayjob] https://docs.ray.io/en/latest/cluster/kubernetes/getting-started/rayjob-quick-start.html
- [gliner] https://github.com/urchade/GLiNER
- [gliner2-lora] https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/10-lora_adapters.md
- [gliner2-train] https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/9-training.md
- [gliner2-switch] https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/11-adapter_switching.md
- [gliner2-hf] https://huggingface.co/api/models/fastino/gliner2-base-v1
- [lm-eval] https://github.com/EleutherAI/lm-evaluation-harness
- [hf-gated-ds] https://huggingface.co/docs/hub/datasets-gated

**Landscape and demand**
- [hf-st-skill] https://github.com/huggingface/skills/blob/main/skills/train-sentence-transformers/SKILL.md
- [hf-jobs-price] https://huggingface.co/docs/hub/en/jobs-pricing
- [fastino-price] https://docs.fastino.ai/pricing
- [together] https://www.together.ai/pricing
- [fireworks] https://fireworks.ai/pricing
- [hf-ft-counts] https://huggingface.co/api/models?filter=base_model:finetune:fastino/gliner2-base-v1 (and the same `base_model` filters for bge-small-en-v1.5)
- [arxiv-bert] https://arxiv.org/abs/2602.06370v1

---

## 9. ML review (ml-review skill, 2026-10-12)

A read-only review of this design with the `/ml-review` skill (human: "remember to use /ml-review skill"). It read 15 wiki pages in full. It also checked GLiNER2 2.1.0's source and tutorials, the SageMaker spot and checkpoint docs, and the vLLM LoRA docs on 2026-10-12. Its fixes for findings 1–12 are adopted in section 4.0 and section 4.7. Findings 13–17 are for later templates.

**Confirmed:**
- GLiNER2 2.1.0 (PyPI 2026-10-09) supports LoRA: `use_lora=True` freezes the base and applies peft. Default targets are `encoder`, `span_rep`, `classifier`, `count_embed` and `count_pred`. `save_adapter_only=True` is the default, `load_adapter`/`unload_adapter` exist, and adapters are about 2–10 MB.
- With no CUDA, the trainer falls back to CPU in fp32.
- peft is a hard requirement of `gliner2[local]` and `gliner2[train]`, so vendoring it into the Ray image is right.
- Scoring the base model in-job and showing token-length percentiles in `train plan` are already in the design.

**Findings (most severe first):**
1. **CRITICAL: the held-out split can leak, and it both picks the checkpoint and reports the score.**
   - A random 90/10 row split with no dedup or grouping puts near-identical sentences and entity strings on both sides.
   - GLiNER2 keeps a `best` checkpoint chosen on eval loss over that same split.
   - Fix: train/val/test. Dedup (hash + MinHash). Group by `doc_id` (GroupShuffleSplit). Use val for early stopping, checkpoint choice and threshold. Score test once at the end. Prefer a user-supplied test file. Report and block train/test overlap. Record the seed and split hashes.
   - (wiki: ml-training/evaluation §"Leakage families to audit explicitly". ml-training/training-workflow §"1. Splitting Strategies". data-prep/dataset-curation §"5. Deduplication")
2. **HIGH: nothing blocks `deploy --from-run` on eval, and a playground compare can't decide.**
   - Small n makes F1 noisy: about ±14 points at 30 gold mentions, ±8 at 100 (heuristic).
   - Fix: a machine-checked gate:
     - strict entity-level micro-F1 over the new types (count repeated mentions).
     - one threshold chosen on val for both models.
     - a paired bootstrap over test documents (pass only if the 95% lower bound > 0 or `min_delta`).
     - a size floor (about 30 gold mentions per new type or 50 documents, else "insufficient evidence").
     - a base-types regression slice (fail on a drop of more than about 2 F1).
     - a precision floor.
     - the result shown at consent, with an override the human types (never the agent under P6).
     - n and the interval on the receipt.
   - (wiki: ml-training/evaluation §"6. Statistical Model Comparison", §"5. Threshold Optimization". ml-training/llm-evaluation §"Step 2", §"Step 4". [Berg-Kirkpatrick et al. 2012](https://aclanthology.org/D12-1091/))
3. **HIGH: synthetic or agent-written training data is scored on data from the same generator.**
   - Fix:
     - record provenance (`human` / `synthetic` / `mixed`).
     - with synthetic training data, require a real, human-checked test set (50–100 rows) and never split test from synthetic data.
     - dedup synthetic rows before any split.
     - spike S3's pass criterion becomes a plumbing check only.
   - (wiki: data-prep/dataset-curation §"7.7 Caveats". ml-training/llm-evaluation §"Step 2")
4. **HIGH (conditional): switching the adapter per request mixes base and tuned answers** when a replica serves requests concurrently. `load_adapter`/`unload_adapter` mutate one shared model, and the side-by-side compare sends both at once.
   - Fix: two model handles at startup (about 0.8 GB each in fp32, fits ml.c6i.xlarge). Or one adapter toggled under a lock. Or one request in flight. Never load from disk per request.
5. **MEDIUM: the baseline must be the best zero-shot setup, measured free in `train plan`.** Try raw labels, labels with descriptions and a few thresholds on the CLI host. Suggest "don't train" if it already meets the target, and gate against it. ([GLiNER2 training tutorial](https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/9-training.md) best practice 6. Wiki: ml-architectures/llm §"Fine-tuning decision tree")
6. **MEDIUM: label-schema skew, negatives and alignment.**
   - Pin the exact label strings and descriptions in `gpubox-run.json`, and make them the serving and playground defaults.
   - Include negative rows.
   - Run `TrainingDataset.validate(strict=True)`, plus `find_unalignable_entities` for 2.5 bases.
   - Report mentions past `max_len` and chunk the same way everywhere.
   - Flag strings labelled with different types.
7. **MEDIUM: the recipe for tiny datasets.**
   - Use GLiNER2's size table (under 1K examples: `lora_r=4`, `lora_alpha=8`, 10 epochs).
   - Stop early on val micro-F1 through `compute_metrics`, not eval loss, and restore the best weights.
   - Set a floor of about 50 training mentions per new type.
   - Offer an optional learning curve on 25/50/100% of the data.
   - ([GLiNER2 LoRA tutorial](https://github.com/fastino-ai/GLiNER2/blob/main/tutorial/10-lora_adapters.md))
8. **MEDIUM: check that the served adapter behaves like the scored one.**
   - Write `golden.jsonl` (base and tuned predictions with scores on about 20 test rows) in the job.
   - `deploy --from-run` replays it through the IC: same spans, scores within tolerance.
   - Use the same gliner2, peft, transformers and torch versions in both locks.
   - Refuse a base `repo@sha` mismatch.
9. **MEDIUM: job discipline** (wiki: ml-training/hf-jobs-workflow):
   - A pre-flight list in `train plan`.
   - A smoke run first (1 epoch, 32 samples) that times one step.
   - MaxRuntime about 1.5 × the measured time.
   - A SIGTERM handler that writes the best adapter so far and an `eval.json` marked `incomplete` within 120 s.
   - A durable best-adapter copy under `/opt/ml/checkpoints` on every run.
   - Re-plan, never resubmit unchanged. Submit one job before any sweep.
10. **MEDIUM: spot "resume" doesn't resume.**
    - GLiNER2's `load_checkpoint` restores weights only, and its `save_total_limit` rotation deletes through to S3.
    - Fix: for `gliner2-lora`, restart from scratch on interruption, with fixed seeds and a cached base eval. Interrupted time in the first hour isn't billed ([spot docs](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html)).
    - Never point `output_dir` at `/opt/ml/checkpoints`.
    - For future LLM jobs over an hour, use TRL's `resume_from_checkpoint`.
11. **MEDIUM: GLiNER2's per-step loss only reaches tqdm.** Set `TQDM_DISABLE=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1` and `TRANSFORMERS_VERBOSITY=warning`. Have `train.py` print `step=.. loss=.. lr=..` lines, and add val micro-F1 to `MetricDefinitions`.
12. **MEDIUM: on OOM or timeout, the agent must not change the training method.**
    - Safe order: smaller per-device batch with more accumulation (same effective batch), then gradient checkpointing, then a bigger instance (re-consent).
    - The re-plan diff marks method-changing fields in red: task, base, max_length, LoRA vs full, quantisation, eval settings.
13. **MEDIUM, deferred to the LLM path:**
    - Evaluate the merged artifact that will actually be served. QLoRA's NF4 vs merged bf16 can shift outputs.
    - Put QLoRA vs 16-bit LoRA in the consented recipe.
    - Use 100–300 held-out task examples and a capability regression slice.
    - Mask so only assistant tokens are trained, add EOS, and use the same chat template at training and serving.
    - vLLM `max_lora_rank` defaults to 16 and `max_loras` to 1. `modules_to_save` is only for classifier heads ([vLLM LoRA](https://github.com/vllm-project/vllm/blob/main/docs/features/lora.md)).
14. **MEDIUM: quantising a tuned model needs the same task gate.** Don't serve bitsandbytes 4-bit. Use llm-compressor for AWQ (AutoAWQ is deprecated). (wiki: ml-architectures/quantization)
15. **MEDIUM, HIGH once `st-embed` ships: embeddings.**
    - At least about 1K pairs.
    - Split by query.
    - Correct prefixes for the baseline and at serving.
    - Cached MNRL/GradCache for small batches.
    - Warn that a tuned embedder means re-embedding the whole corpus. (wiki: ml-architectures/embeddings)
16. **LOW: diffusion and Whisper evals.**
    - Diffusion: CLIP-I/DINO + CLIP-T and a class-prompt drift check. Rank 4–8 and 500–1500 steps.
    - Whisper: normalised WER plus a general-speech/silence slice.
    - Classifiers: macro-F1 with a stratified split.
17. **LOW: choose the GLiNER2 base first.** `fastino/gliner2.5-base-v1` (193.6M, boundary architecture) shipped 2026-10-08 next to `gliner2-base-v1` (208.5M). Adapters don't transfer, and a base change invalidates every adapter.

**Verdict:**
- **Reviewed:** data pipeline and splits, evaluation and the deploy gate, the training recipe, job operations, serving of tuned outputs, and spot cost.
- **Skipped:** IAM except where it affects ML outcomes, the Bedrock and serverless backends, multi-node/EKS, RL and licensing.
- **Conclusion:** GLiNER2-LoRA-first on CPU spot is sound and supported upstream. M1c shouldn't be built until the split/eval protocol (1) and the machine-checked deploy gate (2) are in the design. They now are, in sections 4.0 and 4.7.

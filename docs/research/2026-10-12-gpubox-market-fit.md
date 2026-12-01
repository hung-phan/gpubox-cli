# gpubox market fit (2026-10-12)

Status: draft for the human to review. This note is about market fit only. It contains no launch plan.

**What it evaluates:** the current, human-decided shape ([product-decisions](../product-decisions.md)):
- SageMaker inference components first, then a new namespace in an existing EKS cluster.
- Private-only, scale to zero by default.
- An agent drives it and a human approves.

**Inputs:**
- Four research lenses (competitors, demand and ICP, willingness to pay, distribution and risk), each checked by an adversarial verifier. Refuted claims are dropped and weakened claims use the corrected wording.
- My own spot checks:
  - HF's measured-behaviour table, read in the installed plugin copy v1.0.29
  - AWS's Ray DLC SageMaker docs and the SageMaker Serverless docs
  - the AWS Startups SA plugin README
  - the EHR-backend issues
  - the local Claude Code auto-mode rules

**Rules followed:**
- No cloud calls, no posts, and no contact with anyone.
- Numbers were checked on 2026-10-12 unless dated otherwise.
- **(unverified)** means I couldn't confirm it on a primary source. **(opinion)** means it's a judgment.
- `[F#]` points to the Key findings list below.

---

## 1. Verdict

**Today the current shape has weak fit as a general tool and plausible fit as a narrow wedge. Neither is proven.** (opinion)

- **As "your agent deploys a Hugging Face model to your SageMaker", gpubox matches free, official tools and is behind on distribution.**
  - HF's skills already ship inference-component scale to zero, plan-then-approve, quota checks and teardown [F1–F5].
  - AWS's skill deploys JumpStart and Hub LLMs [F6].
  - Every SageMaker endpoint is private, whoever creates it [F8].
  - AWS sets the idle tail for everyone, and gpubox's GPU wake is a little slower than HF's [F2].
- **There is fit potential for one group: small AWS-native teams that must run a non-LLM, non-transformers or own-code model inside their own account.** Usually a customer or a security review requires it.
  - It matters most when the model needs a GPU, more than 6 GB, or network isolation. Then SageMaker Serverless and the HF toolkit don't fit [F5, F13, F14, F23].
  - For that group, gpubox's edge is real:
    - tested Ray DLC templates
    - own-code bundles with vendored dependencies
    - the enforced lifecycle: plan hash, scoped roles, ledger, verify sweep and receipt
  - The edge is also thin. AWS documents the mechanism, and HF's script would accept it unchanged [F9]. HF is also building a successor toolkit [F10].
  - A second group, SageMaker teams pushed off TorchServe and the HF toolkit [F10], has a concrete trigger but an unknown size.
- **The single biggest reason it might not fit: nobody has yet been seen asking for this job** [F21].
  - The hero's own users run GLiNER2 in-process, buy it at $0.03 per 1M tokens, or try Serverless and give up [F11, F12, F14].
  - Earlier "HF to SageMaker" CLIs stalled [F21].
- **Money:** a single user pays about $0 [F27, F28]. Realistic year-1 revenue is $0 to $15k, mostly from concierge deploys, and only if the employer question allows paid work (sections 6 and 7).
- **What would make it stronger:**
  - Get proof of pull from 12–15 interviews before adding more templates.
  - Pick a hero where a separate private endpoint is clearly worth it (GPU, compliance, or more than 6 GB).
  - Add an honest "do you need an endpoint at all?" step to `plan`.
  - Make consent a real boundary.
  - Hand LLMs to HF and AWS instead of competing with them.

---

## Key findings (evidence base)

Confidence is high, medium or low. Where a verifier corrected a lens, the corrected version is used.

**A. The free incumbents on SageMaker**

1. **HF already scripts inference-component scale to zero** with the same four pieces gpubox uses (MinInstanceCount 0, target tracking, a step policy, the `NoCapacityInvocationFailures` alarm). It was added on 2026-08-03 in PR #215. LLMs still default to an always-on real-time endpoint, and the skill says "Do not use it for interactive traffic with an SLA". [PR #215](https://github.com/huggingface/skills/pull/215), [SKILL.md](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-production-defaults/SKILL.md). **High.**
2. **AWS sets the idle tail, and the two wake times differ by about 2.5 minutes. The runs aren't like-for-like.**
   - **Idle tail:** Application Auto Scaling's scale-in alarm uses 10 s periods × 90, so nobody can tune it.
   - **HF** (g5.xlarge, Qwen3-0.6B pulled from the Hub, July 2026): 11 min to 0 copies, then +12 min to 0 instances. Its wake rows are incremental: 67 s + 1 min 42 s + 9 min 24 s, about **12.2 min** from the first request. I read this in the installed copy.
   - **gpubox M0** (g6.xlarge, AL2023 vLLM, staged weights):
     - GPU: 12.7 min to 0 copies, 25.4 min to 0 instances, and a **14.7 min** wake.
     - CPU: 14.7 min to 0 copies, 27.4 min to 0 instances, and a 6.1 min wake.

   Sources: [SKILL.md](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-production-defaults/SKILL.md), [M0 results](../spikes/2026-10-11-m0-results.md). **High.**
3. **HF's consent is prose. AWS shows the agent writing a plan file.**
   - The HF planner says "Then wait for confirmation" and "The plan lives in the conversation". It also says the quota check "is an optimization, not a gate".
   - The AWS/HF post (2026-09-18) shows the agent writing a plan file with $/h and waiting for approval before creating billable resources.
   - So plan-then-approve is at parity. Only enforcement in code is missing.

   Sources: [planner](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-deployment-planner/SKILL.md), [AWS ML blog](https://aws.amazon.com/blogs/machine-learning/deploy-hugging-face-models-on-amazon-sagemaker-ai-with-coding-agents/). **High.**
4. **HF's teardown is only partly verified, and its role is broad.**
   - Teardown finds resources by name and prefix. It fires `delete-endpoint` without checking the result.
   - It leaves the IAM role, data capture and S3 artifacts behind.
   - There is no cost receipt, and progress is reported as one final JSON blob.
   - The role it creates has `AmazonSageMakerFullAccess`.

   Sources: [teardown.py](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-production-defaults/scripts/teardown.py), [AWS ML blog](https://aws.amazon.com/blogs/machine-learning/deploy-hugging-face-models-on-amazon-sagemaker-ai-with-coding-agents/). **High.**
5. **HF's model coverage stops at transformers-shaped models.**
   - Classifiers, NER and QA go to the HF Inference Toolkit on CPU ("GPU tags broken").
   - Diffusion goes to DJL, and async is scripted.
   - Custom code is "BYOC | User provides URI".

   Source: [model-to-image.md](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-serving-image-selection/references/model-to-image.md). **High.**
6. **AWS's `aws-ai-ml` skill (2,948 installs) does deploy, but only LLMs.**
   - It covers JumpStart, Nova, SageMaker fine-tunes, and HF Hub LLMs (staged to S3, then a recommendation job).
   - HF-trained models and BYO containers are out of scope.
   - It has no scale to zero. Its docs warn the endpoint is "billed by the hour while running, even when idle".
   - AWS's 2026-10-05 blog says the agent can't deploy a model, but the skill repo contradicts that.

   Sources: [toolkit](https://github.com/aws/agent-toolkit-for-aws), [skills.sh](https://skills.sh/api/search?q=aws-ai-ml), [blog](https://aws.amazon.com/blogs/machine-learning/new-agent-skill-amazon-sagemaker-optimized-generative-ai-inference-for-your-coding-agent/). **High.**
7. **SageMaker's 2026 launches, and what's missing:**
   - **OpenAI-compatible API (May):** `/openai/v1` on endpoints and inference components, with bearer tokens valid up to 12 h. It covers chat completions only and needs `sagemaker:CallWithBearerToken` on `"*"`.
   - **Container caching (June):** startup fell from 525 s to 258 s. It is automatic on supported accelerators.
   - **Instance pools (May).**
   - **Not launched:** scale to zero, and any agent-deploy feature.

   Sources: [YTD review](https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-inference-2026-year-to-date-launches-in-review/), [OpenAI-compatible docs](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html). **High.**
8. **Private is everyone's baseline on SageMaker.** The InvokeEndpoint reference says "Endpoints are scoped to an individual account, and are not public", and calls are SigV4-signed. [InvokeEndpoint](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html). **High.**
9. **AWS documents gpubox's core mechanism: own code on the Ray Serve DLC with no image build.**
   - The recipe: a tarball with `config.yaml` (or `SM_RAYSERVE_APP`) and `code/requirements.txt`, with optional CodeArtifact. It runs on a plain endpoint, with no inference components and no scale to zero.
   - HF's `deploy_ic.py` accepts any image URI.
   - So a capable agent could combine the two today. That is untested.

   Source: [Ray DLC on SageMaker](https://aws.github.io/deep-learning-containers/ray/deployment/sagemaker/), checked by me. **High** for the docs.
10. **The non-LLM serving stack on SageMaker is mid-migration.**
    - TorchServe, `sagemaker-inference` and MMS are archived.
    - The HF SageMaker toolkit is "on route to deprecation".
    - AWS presented the Ray Serve DLC as the TorchServe successor (2026-09-09).
    - HF's successor toolkit is active, supports a custom `handler.py`, and lists SageMaker on its roadmap.

    Sources: [pytorch/serve](https://github.com/pytorch/serve), [HF SageMaker toolkit](https://github.com/aws/sagemaker-huggingface-inference-toolkit), [AWS blog](https://aws.amazon.com/blogs/machine-learning/simplify-and-support-your-torchserve-workloads-using-ray-serve-deep-learning-containers/), [HF successor](https://github.com/huggingface/huggingface-inference-toolkit). **High.**

**B. Substitutes for the hero (GLiNER2 on CPU)**

11. **GLiNER2 is popular but built for local use.**
    - `fastino/gliner2-base-v1` has 683,316 downloads in 30 days (3.7M all-time), and the Fastino family totals about 1.7M a month (medium).
    - `pipeline_tag` is null and `library_name` is `gliner2`. No HF inference provider serves it.
    - Its README pitches "CPU first … 100% local processing".
    - The `gliner2` package had 211,284 PyPI downloads last month.

    Sources: [HF API](https://huggingface.co/api/models/fastino/gliner2-base-v1), [GLiNER2](https://github.com/fastino-ai/GLiNER2), [pypistats](https://pypistats.org/api/packages/gliner2/recent). **High.**
12. **Fastino hosts GLiNER2 at $0.03 per 1M input tokens ($0 output) and ships an agent skill** (37 + 9 installs). An always-on ml.c6i.xlarge (about $149 a month) buys about 5B tokens at that price (my arithmetic). Sources: [pricing](https://docs.fastino.ai/pricing), [skill](https://docs.fastino.ai/concepts/gliner-agent-skill). **High.**
13. **SageMaker Serverless covers small CPU models natively.**
    - It is CPU only, 1–6 GB of memory, a 10 GB image, and it scales to 0.
    - It has no GPU, VPC configuration or network isolation.
    - HF estimates cold starts of "~10s+" (15–30 s for Qwen3-0.6B — an estimate, not a measurement).
    - gpubox's hosting research lists the Ray DLC as not serverless-capable.

    Sources: [Serverless docs](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html) (checked), [planner](https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-deployment-planner/SKILL.md), [hosting options](2026-10-11-sagemaker-hosting-options.md). **High.**
14. **A real team hit this exact wall.**
    - EHR-backend (82 stars) moved GLiNER-ReLex to SageMaker Serverless on 2026-07-02.
    - On 2026-07-09 it disabled SageMaker by default because of "AWS Serverless memory limitations".
    - On 2026-09-22 it documented a local ML workflow.

    Sources: [#123](https://github.com/harsh-vardhhan/EHR-backend/issues/123), [#157](https://github.com/harsh-vardhhan/EHR-backend/issues/157), [#222](https://github.com/harsh-vardhhan/EHR-backend/issues/222). **High** for the facts. It is one repo.
15. **PII already has in-account options.**
    - The JumpStart privacy-filter (2026-07-13) has 331,907 downloads and 1,784 likes.
    - Comprehend Medical DetectPHI exists.
    - Fastino's `gliner2-privacy-filter-PII-multi` has 203,568 downloads.

    Sources: [What's New](https://aws.amazon.com/about-aws/whats-new/2026/07/privacy-filter-on-sagemaker-jumpstart/), [HF API](https://huggingface.co/api/models/openai/privacy-filter), [Comprehend Medical](https://docs.aws.amazon.com/comprehend-medical/latest/dev/textanalysis-phi.html). **High.**
16. **HF Inference Endpoints is cheaper per hour but runs in HF's account.**
    - It runs custom handlers with any pip libraries (the docs use pyannote and flair as examples), reachable through PrivateLink.
    - L4: $0.80/h, against $1.1267/h for ml.g6.xlarge.
    - Intel SPR x4: $0.134/h, against $0.204/h for ml.c6i.xlarge.
    - The SageMaker rates come from a third-party list.

    Sources: [custom handler](https://huggingface.co/docs/inference-endpoints/guides/custom_handler), [pricing](https://huggingface.co/docs/inference-endpoints/en/pricing), [cloudprice](https://cloudprice.net/aws/sagemaker). **High / medium.**

**C. The planned EKS target**

17. **KubeRay needs an admin.** Its CRDs "can only be installed at the cluster scope". The Ray head pod stays up while idle, and the idle-termination proposal #4768 is still open. Sources: [values.yaml](https://github.com/ray-project/kuberay/blob/master/helm-chart/kuberay-operator/values.yaml), [#4768](https://github.com/ray-project/kuberay/issues/4768). **High.**
18. **The EKS slot is already crowded.**

    | Tool | What it does there | Notes |
    |---|---|---|
    | SIE | Helm plus KEDA scale to zero. Its catalog includes GLiNER2 | 3,386 stars, but its first release was 2026-04-01, and `sie-sdk` had 2,229 downloads a month |
    | AI Runway | Kubernetes-generic, KubeRay provider and local UI | 102 stars |
    | Qovery | Namespace-scoped agent workspaces with scoped RBAC, audit and GPU | BYO Kubernetes is Enterprise |
    | SkyPilot | Runs in an existing namespace with no CRDs. SkyServe supports `min_replicas: 0` | Creates a LoadBalancer |
    | HyperPod Inference Operator | Namespaced, KEDA `minReplicaCount: 0` | HyperPod clusters only |
    | Anyscale | Agent skills for Ray Serve and EKS | Needs an Anyscale account |

    Sources: [SIE](https://github.com/superlinked/sie), [AI Runway](https://github.com/ai-runway/airunway), [Qovery](https://www.qovery.com/pricing), [SkyPilot k8s](https://docs.skypilot.ai/en/latest/reference/kubernetes/kubernetes-setup.html), [HyperPod](https://docs.aws.amazon.com/en_us/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-autoscaling.html), [Anyscale](https://docs.anyscale.com/agent-skills). **High / medium.**

**D. Demand and distribution**

19. **Install counts measure distribution, not demand.**
    - skills.sh counts only installs made through its own CLI ([docs](https://skills.sh/docs)).
    - HF ships through `hf skills add`, the Claude marketplace plugin, Cursor and Kiro. So 490–498 per `hf-cloud-*` skill is a lower bound.
    - For comparison: `runpodctl` 11,668, `aws-ai-ml` 2,948, `northflank` 846, official `skypilot` 121.
    - Bundles inflate counts: `azure-skills` entries show 340K–560K.

    Sources: [skills.sh API](https://skills.sh/api/search?q=hf-cloud), [HF docs](https://huggingface.co/docs/sagemaker/agents/sagemaker-skills). **Medium.**
20. **The incumbents are discoverable by default, not pre-installed.**
    - HF and AWS sit in Claude Code's default marketplace.
    - AWS's MCP server can load skills on demand.
    - The wider Claude plugin directory holds about 3,250 listings, including RunPod and many solo developers (local cache, unverified).
    - Vercel's `find-skills` says to "Be cautious with anything under 100" installs.

    Sources: [AWS toolkit README](https://github.com/aws/agent-toolkit-for-aws/blob/main/README.md), [AWS blog](https://aws.amazon.com/blogs/machine-learning/new-agent-skill-amazon-sagemaker-optimized-generative-ai-inference-for-your-coding-agent/), [find-skills](https://github.com/vercel-labs/skills/blob/main/skills/find-skills/SKILL.md). **High / medium.**
21. **No first-hand demand found.** I found no issue, thread or post from a developer who wants this job. The job is: an agent deploys a non-LLM or own-code model into their own AWS behind consent. The demand signals found are vendor content or generic agent incidents. Earlier tools for this wedge stalled: [model_manager](https://github.com/openfoundry-ai/model_manager) (350 stars, no push since 2024-05-20) and [magemaker](https://github.com/slashml/magemaker) (6 stars). **Medium** (this is absence of evidence).
22. **AWS's own startup architects name the gpubox topics as recurring problems.** The AWS Startups SA plugin lists "Verified gaps", each "a recurring startup engagement topic":
    - self-hosted inference serving
    - scale-to-zero architectures
    - quota strategy
    - SOC 2 and HIPAA groundwork
    - cost regression detection

    It is a call for AWS SAs to contribute these for free. Source: [README](https://github.com/awslabs/startups/blob/main/solution-architecture/plugins/aws-startups-solution-architecture/README.md) (checked). **High.**
23. **Data residency is a stated reason, mostly in vendor docs.**
    - Voyage: "Deploy models in your account and VPC to maintain full control over data flow". Its endpoint quotas are "typically set to zero by default".
    - Pipecat/Deepgram (2026-10-01): "Audio stays within your VPC".

    Sources: [Voyage](https://www.mongodb.com/docs/voyageai/management/aws-marketplace/), [Pipecat](https://aws.amazon.com/aws-startups/insights/deploy-voice-agents-with-pipecat-deepgram-and-amazon-sagemaker-ai/). **High.**
24. **Users reject multi-minute wakes for interactive use.** A user on HN (2026-05-18) called a roughly 9-minute SageMaker cold start "pretty much useless without many warm instances". This argues against relying on gpubox's wake for interactive traffic. [HN](https://news.ycombinator.com/item?id=48184342). **High.**
25. **Fear of agents is loud, but gate-only tools draw little interest, and harnesses already gate applies.**
    - Incidents: an agent's AWS bill (1,467 points) and an agent deleting a production database (860 points).
    - Indie approval-gate tools get 2–8 HN points.
    - Claude Code users approve 93% of permission prompts.
    - Claude Code's auto mode blocks "Blind Apply" (`--yes`, or plan and apply chained together) and "Production Deploy". It has no rule about cloud spend. I checked the locally installed 2.1.296 build, an internal distribution. The public build may differ (unverified).

    Sources: [HN DN42](https://news.ycombinator.com/item?id=48500012), [HN DB](https://news.ycombinator.com/item?id=47911524), [Anthropic](https://www.anthropic.com/engineering/claude-code-auto-mode). **High.**
26. **Most teams buy inference rather than build it.** In Amplify's 2026 report (over 1,000 engineers):
    - 45% bought the inference layer and 23% built their own.
    - 45% use open-weight models.
    - Image use rose from 18% to 36%, and audio from 17% to 24%.

    It skews toward app developers. [Amplify](https://www.amplifypartners.com/blog-posts/the-2026-ai-engineering-report). **High.**

**E. Willingness to pay**

27. **Running in your own cloud is cheap or free elsewhere.**
    - dstack charges nothing for BYOC.
    - Northflank has "No added cost for running in your VPC" on pay-as-you-go, though Enterprise pricing may apply.
    - SkyPilot's open source includes SSO and two-role RBAC.
    - Team tiers sit around $100 for 3 users (Dagster, Prefect). HF Team is $20 per user. Pulumi is $40 to $400, and Qovery $299 a month per cluster.

    Sources: [dstack terms](https://dstack.ai/terms/), [Northflank](https://northflank.com/pricing), [SkyPilot auth](https://docs.skypilot.co/en/latest/reference/auth.html), [Dagster](https://dagster.io/pricing), [Prefect](https://www.prefect.io/pricing), [HF](https://huggingface.co/pricing), [Pulumi](https://www.pulumi.com/pricing/), [Qovery](https://www.qovery.com/pricing). **High.**
28. **AWS credits can't pay gpubox, and Marketplace takes a cut.**
    - Promotional credits exclude "AWS Marketplace" and "AWS Professional Services".
    - Activate allows Marketplace only for Bedrock third-party model spend.
    - Marketplace fees are 3% for SaaS and 20% for container listings.

    Sources: [credits](https://aws.amazon.com/awscredits/), [Activate terms](https://aws.amazon.com/activate/terms/), [fees](https://docs.aws.amazon.com/marketplace/latest/userguide/listing-fees.html). **High.**
29. **The concierge price band is roughly $400–1,200.**
    - Freelance MLOps senior medians are $48/h overall and $74/h in the US (Q3 2026), so 1–2 days costs about $400–1,200.
    - A recruiter post quotes $1,000–1,750 a day for US agencies.

    Sources: [Lemon.io](https://lemon.io/rate-calculator/mlops-developers/), [Acceler8](https://www.acceler8talent.com/resources/blog/mlops-contractor-salary---day-rate-guide-us-2026/). **Medium.**
30. **AWS gives away basic agent governance.**
    - IAM condition keys distinguish agents from humans, but only for calls through AWS MCP servers. Direct CLI or boto3 calls bypass them.
    - CloudTrail is available.
    - AWS Budgets: the first two action-enabled budgets are free.

    Sources: [toolkit](https://github.com/aws/agent-toolkit-for-aws), [analysis](https://hidekazu-konishi.com/entry/agent_toolkit_for_aws_and_the_aws_mcp_server.html), [Budgets](https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/). **High.**
31. **HF's ownership may change.** NVIDIA "agreed to acquire" HF for $12.93B (2026-09-03), and antitrust review is pending. [NVIDIA](https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/). **High.**

---

## 2. What changed since the 2026-10-10 note

| 2026-10-10 conclusion ([E-market-fit](../../../research/oss-study/E-market-fit.md)) | Status now | Evidence |
|---|---|---|
| HF and AWS give the SageMaker path away, so don't build it | **Half holds.** It holds, and is stronger, for LLMs, embeddings and transformers pipelines. It flips for non-transformers libraries and own code, where HF stops at "BYOC image URI" and AWS calls it out of scope | F1, F5, F6, F7 |
| AWS `aws-ai-ml` covers SageMaker deploys | **Holds, for LLMs.** One lens said AWS "doesn't deploy". The skill repo refutes that | F6 |
| The wedge is one EC2 GPU box | **Dropped by the human** (2026-10-11). Not re-tested here, and I found no new evidence either way (opinion) | — |
| The primary ICP is seed to Series A startups with Activate credits | **Weakened.** Credits can't pay gpubox. Bedrock absorbs LLM credit spend. AWS's startup SAs are writing free guidance on these topics. Data residency is now a stronger reason than credits | F22, F23, F28 |
| The value sits in guardrails and receipts, not in the AWS calls | **Holds, but softer.** HF and AWS write a plan with $/h when asked, and Claude Code blocks blind applies. gpubox's own spec says consent isn't a boundary without MFA, and MFA fails with role sessions (M0 (h)) | F3, F25, [spec §7](../specs/2026-10-11-gpubox-design.md) |
| SageMaker has a roughly 9-minute cold start that still needs measuring | **Measured:** a 6.1 min CPU wake, a 14.7 min GPU wake, and 25–27 min until instances are released. HF's GPU wake is about 12 min | F2 |
| The niche is small, judging by installs | **Still small**, but skills.sh undercounts HF. Read installs as distribution, not demand | F19 |
| Don't build EKS/KubeRay in v1 | **The human chose EKS second.** Since then the slot has filled up, and KubeRay needs admin-installed CRDs | F17, F18 |
| First revenue comes from concierge deploys at $500–2,000 | **Holds, with a lower band:** $400–1,200 at freelance rates | F29 |
| Top threats: HF/AWS, SkyPilot/dstack, Northflank/Anyscale | **New ones:** SageMaker Serverless, in-process use and Fastino's API (substitutes for the hero). SIE and AI Runway (EKS). Qovery (agent-scoped namespaces) | F12–F18 |

**New since 10-10:**
- SageMaker's native OpenAI path and container caching [F7].
- The Ray DLC as TorchServe's successor, and the HF toolkit's deprecation [F10].
- The JumpStart privacy-filter [F15].
- AWS Startups' "verified gaps" list [F22].
- Fastino's hosted GLiNER2 plus its skill [F12].

**The SageMaker-first tension, resolved: neither side was fully right** (opinion, on the evidence above).
- The 10-10 note was right that "HF models on SageMaker" is given away free.
- It went too far. The free tools stop at transformers-shaped models, and they need a container image for custom code [F5, F6].
- So SageMaker-first holds up only if SageMaker is the backend for the long-tail and own-code wedge, not the product.
- **For:** F5, F6, F10, F14.
- **Against:**
  - The gap is packaging, not capability [F9].
  - It may close when HF's successor toolkit reaches SageMaker [F10].
  - Demand is unproven [F21].
- **Net:** keep SageMaker first. The work is mostly built (Part B Tasks 1–9 are done), and the wedge lives there today. Add no more SageMaker breadth until interviews show pull.

---

## 3. Competitive position

**Feature matrix** (D = differentiated, P = parity, B = behind):

| Capability | gpubox (current) | HF `hf-cloud-*` | AWS `aws-ai-ml` | Agent + AWS CLI + AWS docs | Best other option | gpubox |
|---|---|---|---|---|---|---|
| Runs in your AWS, private | Yes, SigV4 through a local proxy | Yes | Yes | Yes | On k8s, SkyServe and Northflank expose URLs by default | **P** on SageMaker [F8] |
| Scale to zero | IC, on by default | IC, opt-in script | No | DIY (4 pieces) | Serverless, natively (CPU, ≤6 GB) | **P** (on by default is a small UX edge) [F1, F13] |
| Idle tail / wake | 25–27 min / 6.1 min CPU, 14.7 min GPU | About 23 min / about 12 min GPU (g5) | Always on | Same AWS limits | Serverless cold start of seconds | **P** on the tail. **B** slightly on GPU wake. **B** against Serverless for small CPU models [F2, F13] |
| Plan with $/h and quota | Deterministic | Plan file when asked. The quota check doesn't block | Confirmation gates | DIY | dstack plan with cost | **P** [F3] |
| Approval enforced in code | Plan hash, `needs-approval`. A real boundary only with MFA | Prose | Prose gates | None, but Claude Code blocks blind applies | dstack (skipped by `-y`) | **D, soft** [F25] |
| Scoped IAM | Tag-scoped operator. The runtime role can't write. One `*` broadening | `AmazonSageMakerFullAccess` | (unverified) | Whatever the user has | — | **D** [F4, M0 (h)] |
| Verified teardown | Tag sweep. Non-zero exit while billable | Name-based. Endpoint delete unchecked | Manual | DIY | `sky down` | **D**, modest [F4] |
| Cost receipt | Yes | No | No | DIY | `sky cost-report` | **D** against SageMaker tools. **P** against SkyPilot |
| Events, `--json`, exit codes | Yes | One final JSON blob | No | Polling `describe-*` | SkyPilot `-o json`, dstack `--json` | **D** against HF/AWS |
| LLM serving | AL2023 vLLM, SigV4 proxy | HF vLLM. Bedrock CMI handoff | JumpStart, Hub LLMs, Bedrock | Native `/openai/v1` | Bedrock, hosted APIs | **B** on distribution [F6, F7] |
| Transformers non-LLM (TEI, classifiers, NER, diffusion) | TEI, Ray CPU and CUDA | TEI, HF toolkit on CPU, DJL, vLLM-Omni, async | LLM-centric | DIY | JumpStart privacy-filter, Comprehend | **P or B** [F5, F15] |
| Non-transformers libraries and own code, no image build, incl. GPU | Ray DLC bundles. Vendored deps in M1b | Needs a BYOC image | Out of scope | AWS documents the Ray DLC tarball (no IC) | SIE (k8s). HF Endpoints handlers (HF's account) | **D, thin** [F5, F9, F16] |
| Network isolation, no pip at wake | Possible once deps are vendored (M1b) | (unverified) | (unverified) | DIY | Serverless can't | **D**, if built (opinion) [F13] |
| Async (>60 s), voice streaming | Cut from v1 | Async yes | — | DIY | — | **B** |
| Several models per endpoint | One IC per app | One per endpoint | Base plus adapters | DIY | SIE (LRU) | **B** against SIE |
| Local playground | Yes | No | No | No | HF Spaces/Endpoints (hosted) | **D** against agent tools |
| Existing EKS namespace | Planned (M4). Needs an admin to install the KubeRay CRDs | No | Guidance only | ai-on-eks blueprints | SIE, AI Runway, Qovery, SkyPilot, HyperPod operator | **Unbuilt, crowded** [F17, F18] |
| Distribution | None yet | Default marketplace, AWS co-marketing | Default marketplace, MCP on-demand loading | n/a | RunPod at about 10K installs per skill | **B** [F19, F20] |
| Price | Free | Free | Free | Free | Fastino $0.03 per 1M tokens. Northflank no BYOC fee | **P** |

The no-tool substitute does fail without help: unguided Kiro and Claude Code picked TGI, failed health checks and skipped autoscaling ([AWS ML blog](https://aws.amazon.com/blogs/machine-learning/deploy-hugging-face-models-on-amazon-sagemaker-ai-with-coding-agents/)). But the free HF skills fix that for transformers models.

**Defensible advantages (1–3, all opinion):**
1. **A tested long-tail and own-code template matrix on AWS's Ray DLC, including GPU.**
   - It uses vendored dependencies, so nothing runs pip at wake and network isolation becomes possible.
   - It encodes M0's undocumented behaviours: the IC sizing rule, stuck-IC teardown, and the wake and loading signals.
   - Defensibility: low to medium, a lead of months at best. HF's successor toolkit or an AWS recipe could close it [F9, F10].
2. **One enforced lifecycle contract:** plan hash, `needs-approval`, tag-scoped roles, a write-ahead ledger, a verify sweep and a receipt. No incumbent enforces all of it.
   - Defensibility: medium-low. It's easy to copy.
   - It's real only when the agent can't hold the apply credential (section 9, P6).
   - No evidence yet that anyone chooses a tool for this [F25].
3. **A namespace-only, private EKS deploy that needs no cluster-wide install** (future).
   - Defensibility: medium, but it's unbuilt.
   - KubeRay's cluster-scoped CRDs undercut "namespace-only" unless gpubox can avoid KubeRay [F17].

---

## 4. ICP ranking

The frequency and reach estimates are opinion.

| # | ICP | Pain | Job frequency | Budget owner | Reachability for a solo founder | Evidence |
|---|---|---|---|---|---|---|
| **A** | **Small AWS-native teams (about 5–50 engineers) that sell to regulated customers (health, legal, finance, PII)**. They need a non-LLM or own model inside their own account, often GPU or larger than 6 GB | High when a customer or review asks for residency. Medium on deploy effort | Bursty: evaluation windows of 4–8 weeks with several candidate models. About 0.5–2 deploys a month per engineer on average | Eng lead or CTO. Small spend, plus a security review | Low to medium: public repos, model-library issue threads, the founder's network | For: F14, F22, F23. Against: F11–F13, F15 |
| **B** | **SageMaker teams with custom PyTorch inference code on TorchServe, MMS or the HF toolkit**, now pushed toward the Ray DLC | Medium to high once a CVE or upgrade forces the move. A trigger with a deadline | One migration per model, then routine redeploys | An eng manager with existing SageMaker spend | Low to medium: public repos that use TorchServe on SageMaker, and the [KServe thread](https://github.com/kserve/kserve/issues/5638) | F10, F9. No customer voice found yet |
| C | Seed to Series A startups with Activate credits (the prior primary) | Medium: quotas start at 0, idle cost | Low | The founder. Cash is tight, and credits can't pay gpubox | Medium | F22, F23, F28. Fold the regulated subset into A |
| D | Platform teams on EKS | Medium, and quiet in public | Highest (perhaps 10–50 deploys a month) | Platform lead, with a real budget | Medium-low, with long sales cycles | F17, F18, a Qovery anecdote ([blog](https://www.qovery.com/blog/claude-code-codex-self-hosted-model-deployment-stack)). The highest willingness to pay, but the path is unbuilt and crowded |
| E | Agencies and consultants | Medium: repeatable, auditable handover | Repeats across clients | The client | Medium | None found. Test it in interviews only |
| F | Indie developers and researchers | Low to medium | Low | None | High | Quotas start at 0 (M0 step 0). Useful for distribution only |

**Primary: A.** Its reason to buy ("it must run in our account") is the one gpubox serves and the hosted substitutes can't. **Secondary: B.** It has a concrete trigger and already runs SageMaker, so quota and account setup are done. **Later: D**, if two design partners pull for it. (opinion)

---

## 5. Positioning

**One-liner for ICP A (to test in interviews, not to publish):**
> Your coding agent runs the models the SageMaker skills skip: GLiNER2, pyannote or your own PyTorch code. It runs them as a private endpoint in your own AWS account. You approve the spend, it scales to zero, and it tears down with a receipt.

**Variant for ICP B:**
> Move a TorchServe model onto AWS's Ray Serve container on SageMaker, with scale to zero and a verified teardown, without building an image.

**What NOT to claim:**

| Don't claim | Why |
|---|---|
| "Private by default" as a differentiator | Every SageMaker endpoint is private [F8] |
| "Scale to zero" as unique | HF scripts it, and Serverless does it natively [F1, F13] |
| Demo quality like Spaces, or fast wakes | Wakes take 6–15 min, and users reject 9 min [F2, F24] |
| "The agent can't spend without you" | Not true without MFA, and MFA fails with role sessions (spec §7, M0 (h)). Claim it only after P6 (section 9) |
| "Pay with your credits" for gpubox itself | Credits pay for compute, not for gpubox [F28] |
| "No image build" as unique | AWS documents it [F9]. Say "tested templates and lifecycle" instead |
| "Any Hugging Face model" | LLMs and transformers tasks are better served by HF and AWS [F5, F6] |
| "Cheaper" | SageMaker costs about 40% more per GPU-hour than HF Endpoints, and more than EC2 [F16] |
| "Production-ready" | There's no SLA, wakes take minutes, and it's single-region |
| Any AWS endorsement or affiliation | Employer question (section 7) |

---

## 6. Willingness to pay

**What a single user pays: about $0.** Free official tools, plus "my agent can do it", cap the price for one user (opinion) [F27, F30].

**Free forever (proposal):** the CLI, skills, templates, local UI, consent, receipts, teardown, and the EKS target for one person. Charge only for what needs more than one person. This matches the "no platform fee" edge in [product-decisions](../product-decisions.md). Any paid tier changes that stance, and that's the human's call.

| | Offer | Price | Evidence | Main risk |
|---|---|---|---|---|
| **H1 (test first)** | Concierge: "your model live in your AWS in one session, IaC handed over, torn down with a receipt" | $500–1,200 fixed (test at $750). Optional $250/mo support | Freelance $48–74/h, so 1–2 days costs $400–1,200 [F29]. Vendors bundle engineers at the top tier (Modal, Northflank, Modular) | Employer rules. A ceiling set by free AWS SA help [F22] |
| H2 | Team: a hosted control plane holding metadata only. Second-person approval routing, an org audit export, budget caps with auto-stop, a shared deployment index, SSO included | $99/mo for 3 users, then $19 per user | Dagster and Prefect at $100 for 3 users. HF Team at $20/user. Pulumi at $40–400 [F27] | Clashes with "private-only" and "no platform fee". AWS gives CloudTrail and Budgets free [F30] |
| H3 | Platform licence per EKS cluster: unlimited namespaces, group RBAC, a policy pack and support | $500/mo or $6k/yr per cluster | Qovery at $299/mo per cluster, with extra clusters at $4,788/yr [F27] | Unbuilt. Long sales cycle and SOC 2 questions |
| Rejected | A percentage of compute | — | With scale to zero, about 70 GPU-hours a month (about $79) earns about $20, and it's hostile to buyers spending credits | — |
| Rejected (year 1) | An AWS Marketplace listing | 3% (SaaS) or 20% (containers) | Credits can't pay for it, and it needs a seller entity [F28] | — |

**Realistic first-year revenue** (opinion, assuming part-time work at about 10–15 h/week and that paid work is allowed):

| Case | Revenue | Assumptions |
|---|---|---|
| Not allowed | **$0** | gpubox stays an open-source and portfolio piece |
| Low | $0–2k | 0–2 concierge deploys. No team tier |
| Base | **$5k–15k** | 6–12 concierge deploys at $500–1,200. 0–3 teams on H2 for a few months |
| High | $25k–40k | About 20 concierge deploys. 5 teams. 1 cluster licence |

The verifiers pushed the funnel down. HF's real reach is above its skills.sh count, and gpubox has none of HF's channels [F19, F20].

---

## 7. Risks

Likelihood is over 12 months (opinion).

| Risk | Likelihood | Trigger to watch | Mitigation |
|---|---|---|---|
| Nobody pulls: the job isn't felt as a separate job | **High** | Interviews show in-process, API or Serverless as the norm | Validate before building more (section 8). Park if it fails |
| AWS fills the gap for free | Medium-high | re:Invent (early December, 2026 dates unverified). `aws-ai-ml` gains scale to zero. Contributions to the [startups plugin](https://github.com/awslabs/startups) [F22] | Build on AWS primitives. Keep the value in own code and the lifecycle contract |
| HF closes the long-tail gap | Medium | HF's successor toolkit ships on SageMaker. A Ray DLC route appears in `hf-cloud-*` [F10] | Route to it and interoperate. Don't race it |
| Substitutes win for the CPU hero | **High** | Users say "we just load it in-process" [F11, F12] | A GPU or compliance hero. An honest alternatives step in `plan` (P5) |
| Wake time rules out interactive use | High | Partners keep warm copies, losing the savings [F24] | `start` before demos, a priced `idle off`, wake estimates in `plan` |
| A security review rejects the operator role | Medium | `AutoScalingCallerCheck` grants alarm and copy-count changes on `*`. An agent can bypass consent without MFA | P6 (an agent profile that can't apply). A manual-scaling mode with no broadening (P13). Document both |
| Default quotas of 0 block the first run | High for new accounts | First runs fail at `plan` | Target teams already on SageMaker. Print quota requests |
| Distribution stays behind | High | Agents pick HF or AWS skills first [F19, F20] | Design partners first. Route LLMs to the incumbents |
| Monetization stays near zero | High | Nobody pays for concierge | Concierge first. Decide a paid layer only on evidence |
| The EKS path is crowded and needs an admin | Medium | Partners won't install CRDs [F17, F18] | Gate M4 on demand (P9) |
| Founder bandwidth (solo, part-time) | Medium | M1b slips | The cuts in section 9 |
| HF/NVIDIA changes HF's neutrality | Low-medium | Deal close. HF skills favour NVIDIA paths [F31] | Use AWS's own DLCs (already decided) |

**Founder employment: a human decision. I didn't research any internal policy.**
- gpubox is AWS-specific. It overlaps with AWS's own agent skills and with HF skills that AWS co-markets [F1, F6].
- AWS's startup SA team asks SAs to contribute these same topics [F22].
- Interviews would reach AWS customers, and a paid concierge is consulting on AWS.
- The spec's test credentials come from a company credential helper, which suggests employer-provided accounts (unverified). If so, whether they may be used for a project with commercial intent is part of the same question.
- **Proposal:** settle outside-activity, conflict-of-interest, IP and employer-resource questions before any outreach, paid offer, or public positioning against AWS-co-marketed tools.

---

## 8. Validation without launching (2–3 weeks)

No public launch, no Show HN, no posts. The human does all outreach. This agent contacts no one. Outreach needs the employment question answered first (step 0).

**Plan:**

| When (2026) | Step | Human's part |
|---|---|---|
| Oct 13–14 | **Step 0:** settle which activities are allowed (interviews, free supervised sessions, paid concierge) | Decide |
| Oct 13–16 | Build a list of 40 targets from the table below and the human's network. Write one short, personal note. No product pitch | Send the notes (personal channels only) |
| Oct 13–19 | Finish Part B Tasks 10–13, so a supervised session can run on a partner's own account (section 9, P1) | — |
| Oct 15–26 | 12–15 interviews of 30 min each, using the script below | Lead or join. Take notes |
| Oct 22–Nov 1 | 2–4 supervised sessions: the partner's model, their account, them at the keyboard, the founder guiding. Make the concierge offer at the end | Join one session |
| Nov 2 | Decide: continue on the wedge, pivot to D, or park | Decide |

**Who to talk to** (public evidence only, checked 2026-10-12):

| Prospect or community | Why | Fit |
|---|---|---|
| [harsh-vardhhan/EHR-backend](https://github.com/harsh-vardhhan/EHR-backend) (82 stars) | GLiNER models plus BERT and SapBERT for HIPAA-aligned PII. Tried Serverless, then hit memory limits [F14] | A, close to the hero |
| [EVERYTHING-studios/infra-aws #5](https://github.com/EVERYTHING-studios/infra-aws/issues/5) | Image-to-3D on SageMaker async across g5 and g6e, with a home-built capacity "sentinel" | A, own GPU code |
| [MynorXico/es-kaq-translator-v2 #48](https://github.com/MynorXico/es-kaq-translator-v2/issues/48) | Translation on Serverless, designing around cold starts | A/F, scale to zero |
| GLiNER serving threads: [#155](https://github.com/urchade/GLiNER/issues/155), [#349](https://github.com/urchade/GLiNER/issues/349) | People asking how to serve GLiNER | A, hero users (tests the in-process substitute) |
| Teams on TorchServe with SageMaker (GitHub code search), [KServe #5638](https://github.com/kserve/kserve/issues/5638) | TorchServe is archived [F10] | B |
| Pipecat voice builders on AWS ([post](https://aws.amazon.com/aws-startups/insights/deploy-voice-agents-with-pipecat-deepgram-and-amazon-sagemaker-ai/)) | "Audio stays within your VPC" | A, speech (needs streaming, which gpubox lacks) |
| KubeRay idle and isolation threads: [#4768](https://github.com/ray-project/kuberay/issues/4768), [#4638](https://github.com/ray-project/kuberay/issues/4638) | Platform-team voices | D |
| [ed-donner/alex](https://github.com/ed-donner/alex) cohort (138 forks) | Learners putting MiniLM on SageMaker | F, low priority |
| The human's own network: startup engineers on AWS, health and fintech teams | Warmest path | A, B, E |
| Model vendors selling into customer VPCs (Voyage, [Deepgram](https://developers.deepgram.com/docs/request-sagemaker-quota)) | Possible channel, not users | Partner idea. Ask later |

Don't comment on issues to advertise. AWS-run channels (AWS Startups, re:Post) wait for the employer answer.

**Interview script** (non-leading: ask about the past, not the future):
1. Tell me about the last model you put into a product or internal tool that wasn't a hosted LLM API. What was it, and where does it run today?
2. Walk me through how you got it running. What took longest? What broke?
3. Why does it run there and not in-process, on a hosted API, or with a vendor? Who decided?
4. Where must the data it sees stay? Has a customer or a security review asked? What exactly did they ask for?
5. In the last 6 months, how many times did you deploy, swap or tear down a model like this? How many are you running or evaluating now?
6. What does it cost per month, and who sees that bill? Has an idle or forgotten resource ever surprised you? What happened?
7. Does a coding agent touch your AWS account today? What do you let it do, and what would it have to show you first?
8. After the model has been idle, how long can the first request take before that's a problem for this use?
9. What have you tried or paid for to make this easier: scripts, IaC, a consultant, a platform, AWS help? What did it cost in time or money?
10. If this stopped being a problem tomorrow, what would change for you, and whose budget would pay for that? Who else would have to agree?

Close with: "Can you show me the script or IaC you use?" and "Who else should I talk to?"

**Signals** (thresholds are opinion, based on 12–15 interviews):

| | Pass | Fail |
|---|---|---|
| Pain | At least 5 describe a concrete in-account deploy of a non-LLM or own model in the last 6 months that cost at least a day | Most run in-process, on an API or on Serverless, and are fine |
| Must be in our account | At least 3 cite a customer or security requirement | "Nice to have" only |
| Frequency | At least 3 deploy or swap monthly during evaluations, or have a TorchServe migration in the next 3 months | Less than once a quarter |
| Wake | Most accept `start` before use, or tolerate minutes | Most need seconds |
| Commitment | At least 3 give 2 hours with their real model and account. At least 1 pays the concierge fee or signs a letter of intent at a stated price | Nobody gives time or access |

**Concierge offer** (only if step 0 allows paid work):
> In one working session I'll get your model, or your TorchServe handler, running as a private, scale-to-zero SageMaker endpoint in your account. You get the scripts, the teardown and a receipt. $750 fixed, and free if it never serves a real request.

- **Ladder:** the first 2 sessions are free design-partner sessions in exchange for feedback. Quote the next 3 at $750. A purchase order, or a card payment, counts as a pass.
- **If payment isn't allowed:** use non-cash commitments instead. Take a letter of intent at $750, two hours with their real account, or an introduction to their security reviewer.
- **Safety:** the partner runs everything in their own account, as the gpubox role from their own bootstrap stack. The founder never holds their credentials.

**Outcomes:**
- **Pass:** continue on the narrow wedge (section 9).
- **D pulls instead:** reorder to make EKS next.
- **Fail:** park gpubox as an open-source portfolio piece.

---

## 9. Implications for the build plan (proposals for the human)

Part B Tasks 1–9 are done (git log, `f547df8`). Remaining: Task 10 (stop/start/status/logs), 11 (CLI wiring), 12 (UI proxy and playground), 13 (end-to-end run), 15 (vLLM) and 16 (skill and docs).

| # | Proposal | Where | Market reason |
|---|---|---|---|
| **P1** | Finish Part B Tasks 10–13 and 16. Make Task 15 (vLLM) optional, and skip it unless a design partner needs an LLM | M1a | Supervised sessions need the working slice. LLMs are at parity [F1, F6, F7] |
| **P2** | Gate M1b's template list on the first 8 interviews, then pick 2–3 templates | Before M1b | Avoids building templates that only match the incumbents |
| **P3** | **Reorder M1b around the wedge.** First own code (`init --blank`, vendored deps, Ray CUDA on GPU). Then `idle on\|off` and `doctor`. Then network isolation as a tested option. Then 1–2 templates picked in interviews (candidates: speech diarization with pyannote or WhisperX, or vision with timm, ultralytics or open_clip). Demote TEI embeddings and rerankers, the classifier and SD 1.5. Cut the generative reranker and Riffusion | M1b | HF covers TEI, toolkit tasks and DJL [F5]. Own code and isolation are the edge [F9, F13] |
| **P4** | Cut or shrink the LLM `/v1` proxy. SageMaker serves `/openai/v1` natively for chat. It needs a `*` permission, which is a trade-off to note. Keep SigV4 `/invoke` for non-LLM templates | M1b | F7 |
| **P5** | Add an honest alternatives block to `plan`: "fits in-process?", "hosted API exists?" (with its price), "fits Serverless?" (≤6 GB CPU, no isolation needed), and LLMs routed to HF/AWS/Bedrock. Show break-even against always-on and the wake time. Static rules | M1b | Buyers' real choice is among these [F11–F13]. Honesty builds trust (opinion) |
| **P6** | **Make consent a real boundary without MFA.** The agent's profile can plan, observe and invoke only. Only the human's TTY or the `gpubox ui` process assumes the operator role. This revisits the 2026-10-11 decision "no separate observe, invoke or stager roles" | Before any "safe for agents" claim | Only then is the main differentiator true [F25, spec §7] |
| **P7** | Route rather than deny. `routing.md` sends LLMs, TEI and transformers pipelines to `hf-cloud-*`, `aws-ai-ml` or Bedrock, and gpubox takes long-tail models and own code. Drop "deny overlapping hf-cloud skills" at install | M1a Task 16 / M3 | The incumbents own distribution [F19, F20] |
| **P8** | Defer the hosted LLM providers (Together, Fireworks, Groq) until someone asks | M2 | Not the wedge. Free gateways already exist (opinion) |
| **P9** | Gate M4 on at least 2 design partners with EKS and an admin willing to install KubeRay CRDs. First compare it with a single-node Ray Serve Deployment in the namespace (no CRDs, so truly namespace-only) and with deploying SIE | M4 | F17, F18 |
| P10 | Add an "eject" that exports the deployment as CloudFormation or CDK, but only if interviews show teams leaving at the move to production | M2 candidate | Production users move to Terraform, CDK or boto3 (demand lens, opinion) |
| P11 | Replace M3's "alpha launch" exit with: 3 design partners ran their own model in their own account, and 1 paid or committed. No publishing until the human says | M3 | The user's instruction: market fit, not launch |
| P12 | Run one cheap wake test (same model on g5 with staged weights, both images) to explain the roughly 2.5 min gap to HF. Show wake estimates in `plan` | M1b, low priority | F2 |
| P13 | A manual-scaling mode (`stop` and `start` only, no autoscaling, so no `*` broadening) for strict security reviews. Validate it in interviews first | Candidate | M0 (h) |

---

## 10. Questions for the human

1. Before any outreach, will you check the outside-activity, conflict-of-interest, IP and employer-resource rules? Until then, is desk research all that's allowed? (yes/no)
2. Once checked, which are OK: interviews, free supervised sessions, paid concierge, public open source? (tick each)
3. Are the test accounts (<test-account>, <eks-test-account>) employer-provided? (yes/no)
4. Do you accept "SageMaker is the backend for the long-tail and own-code wedge. LLMs are routed to HF, AWS or Bedrock"? (yes/no)
5. Primary ICP A (regulated AWS-native small teams) and secondary B (TorchServe and HF-toolkit migrators): agree, or pick another? (A+B / other)
6. Keep GLiNER2 as the demo hero, or switch to a GPU or own-code hero where an endpoint is clearly worth it? (keep/switch)
7. Skip Part B Task 15 (vLLM) for now? (yes/no)
8. Pause M1b template breadth until 8 interviews are done? (yes/no)
9. Revisit "agents use the same operator role" so consent holds without MFA (P6)? (yes/no/later)
10. Gate M4 EKS on two design-partner asks (P9)? (yes/no)
11. Pricing stance: keep "no platform fee" (open source plus concierge only), or leave room for a paid team tier? (pick)
12. Can you run or join the interviews, and about how many people in your network fit ICP A or B? (a number)

**Open research questions (for later, not for you):**
- How many teams run TorchServe or the HF toolkit on SageMaker today?
- When does HF's successor toolkit reach SageMaker?
- Does re:Invent bring scale to zero or deploy-with-approval to AWS's skill?
- What is the real reach of `hf-cloud-*` outside skills.sh?
- At what throughput does self-hosted GLiNER2 beat $0.03 per 1M tokens? That needs a benchmark.
- How common is a KubeRay operator on EKS?

---

## 11. Sources

**Local**
- [product-decisions.md](../product-decisions.md), [design spec](../specs/2026-10-11-gpubox-design.md), [M0 results](../spikes/2026-10-11-m0-results.md), [hosting options](2026-10-11-sagemaker-hosting-options.md), [E-market-fit.md](../../../research/oss-study/E-market-fit.md)
- The installed HF plugin, v1.0.29: `~/.claude/plugins/cache/claude-plugins-official/huggingface-skills/1.0.29/skills/`
- Claude Code 2.1.296 `claude auto-mode defaults` (the local build)

**Hugging Face**
- https://github.com/huggingface/skills/pull/215
- https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-production-defaults/SKILL.md
- https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-production-defaults/scripts/teardown.py
- https://github.com/huggingface/skills/blob/main/skills/hf-cloud-sagemaker-deployment-planner/SKILL.md
- https://github.com/huggingface/skills/blob/main/skills/hf-cloud-serving-image-selection/references/model-to-image.md
- https://huggingface.co/docs/sagemaker/agents/sagemaker-skills
- https://github.com/aws/sagemaker-huggingface-inference-toolkit
- https://github.com/huggingface/huggingface-inference-toolkit
- https://huggingface.co/docs/inference-endpoints/guides/custom_handler
- https://huggingface.co/docs/inference-endpoints/en/pricing
- https://huggingface.co/pricing
- https://blogs.nvidia.com/blog/nvidia-to-acquire-hugging-face/

**AWS**
- https://github.com/aws/agent-toolkit-for-aws, https://github.com/aws/agent-toolkit-for-aws/blob/main/README.md
- https://aws.amazon.com/blogs/machine-learning/deploy-hugging-face-models-on-amazon-sagemaker-ai-with-coding-agents/
- https://aws.amazon.com/blogs/machine-learning/new-agent-skill-amazon-sagemaker-optimized-generative-ai-inference-for-your-coding-agent/
- https://aws.amazon.com/blogs/machine-learning/amazon-sagemaker-inference-2026-year-to-date-launches-in-review/
- https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-openai-compatible.html
- https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html
- https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html
- https://aws.github.io/deep-learning-containers/ray/deployment/sagemaker/
- https://aws.amazon.com/blogs/machine-learning/simplify-and-support-your-torchserve-workloads-using-ray-serve-deep-learning-containers/
- https://aws.amazon.com/about-aws/whats-new/2026/07/privacy-filter-on-sagemaker-jumpstart/
- https://docs.aws.amazon.com/comprehend-medical/latest/dev/textanalysis-phi.html
- https://docs.aws.amazon.com/en_us/sagemaker/latest/dg/sagemaker-hyperpod-model-deployment-autoscaling.html
- https://github.com/awslabs/startups/blob/main/solution-architecture/plugins/aws-startups-solution-architecture/README.md
- https://github.com/awslabs/startups
- https://aws.amazon.com/aws-startups/insights/deploy-voice-agents-with-pipecat-deepgram-and-amazon-sagemaker-ai/
- https://aws.amazon.com/awscredits/, https://aws.amazon.com/activate/terms/
- https://docs.aws.amazon.com/marketplace/latest/userguide/listing-fees.html
- https://aws.amazon.com/aws-cost-management/aws-budgets/pricing/
- https://cloudprice.net/aws/sagemaker (third-party SageMaker prices)

**Hero model and substitutes**
- https://huggingface.co/api/models/fastino/gliner2-base-v1
- https://huggingface.co/api/models/openai/privacy-filter
- https://github.com/fastino-ai/GLiNER2
- https://pypistats.org/api/packages/gliner2/recent
- https://docs.fastino.ai/pricing, https://docs.fastino.ai/concepts/gliner-agent-skill
- https://github.com/harsh-vardhhan/EHR-backend, https://github.com/harsh-vardhhan/EHR-backend/issues/123, https://github.com/harsh-vardhhan/EHR-backend/issues/157, https://github.com/harsh-vardhhan/EHR-backend/issues/222

**EKS and other competitors**
- https://github.com/ray-project/kuberay/blob/master/helm-chart/kuberay-operator/values.yaml, https://github.com/ray-project/kuberay/issues/4768, https://github.com/ray-project/kuberay/issues/4638
- https://github.com/superlinked/sie, https://pypistats.org/api/packages/sie-sdk/recent
- https://github.com/ai-runway/airunway
- https://www.qovery.com/pricing, https://www.qovery.com/blog/claude-code-codex-self-hosted-model-deployment-stack
- https://docs.skypilot.ai/en/latest/reference/kubernetes/kubernetes-setup.html, https://docs.skypilot.ai/en/latest/serving/sky-serve.html, https://docs.skypilot.co/en/latest/reference/auth.html
- https://docs.anyscale.com/agent-skills
- https://dstack.ai/terms/
- https://northflank.com/pricing
- https://github.com/openfoundry-ai/model_manager, https://github.com/slashml/magemaker
- https://github.com/kserve/kserve/issues/5638

**Demand, distribution and agents**
- https://skills.sh/api/search?q=hf-cloud, https://skills.sh/api/search?q=aws-ai-ml, https://skills.sh/docs
- https://github.com/vercel-labs/skills/blob/main/skills/find-skills/SKILL.md
- https://www.anthropic.com/engineering/claude-code-auto-mode
- https://hidekazu-konishi.com/entry/agent_toolkit_for_aws_and_the_aws_mcp_server.html
- https://news.ycombinator.com/item?id=48184342, https://news.ycombinator.com/item?id=48500012, https://news.ycombinator.com/item?id=47911524
- https://www.amplifypartners.com/blog-posts/the-2026-ai-engineering-report
- https://www.mongodb.com/docs/voyageai/management/aws-marketplace/
- https://developers.deepgram.com/docs/request-sagemaker-quota
- https://github.com/urchade/GLiNER/issues/155, https://github.com/urchade/GLiNER/issues/349
- https://github.com/EVERYTHING-studios/infra-aws/issues/5, https://github.com/MynorXico/es-kaq-translator-v2/issues/48
- https://github.com/ed-donner/alex

**Pricing comparables**
- https://dagster.io/pricing, https://www.prefect.io/pricing, https://www.pulumi.com/pricing/
- https://lemon.io/rate-calculator/mlops-developers/
- https://www.acceler8talent.com/resources/blog/mlops-contractor-salary---day-rate-guide-us-2026/

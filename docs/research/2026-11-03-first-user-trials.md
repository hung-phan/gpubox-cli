# First-user trials, 2026-11-03

Ten trials ran. Each trial used a fresh coding agent that could read only `README.md` and
`skills/gpubox-deploy/`. Each agent worked in its own HOME on the test account. The maintainer's session played
the person. It approved each plan with `gpubox approve` on a terminal, and it ran what the skill reserves for the
person. Every trial ended with nothing left (`python -m tests.reaper.reap --verify`).

| # | Path | Result | Cost (receipts) | Main fixes |
|---|---|---|---|---|
| 1 | NER on SageMaker CPU | deployed, called, down | in progress.md | invoke and down steps in SKILL. Plain receipt |
| 2 | Embeddings on SageMaker CPU | deployed, called, down | in progress.md | run-cost line. Plain recommend text |
| 3 | Qwen3-8B on SageMaker p4d | deployed, called, down | in progress.md | faster invoke setup. Stream timing line |
| 4 | NER on EKS (on the shared cluster, by mistake) | worked, but init wrote a blank app | none billed by gpubox | `init --on eks` writes the task app (43108745). Shared cluster retired |
| 5 | NER on a gpubox-made private EKS cluster | deployed, called, down | the cluster's nodes | EKS plans have no price or time line. First deploy takes ~10 min |
| 6 | Fine-tune distilbert on SST-2, serve the run | gate passed (0.72 to 0.86), served, down | ~$0.08 | train-max-cost line. How to serve a run. Image-packages line |
| 7 | The person's own container image | deployed, called, down | $0.05 | time line with no weights. `/invocations` route line |
| 8 | `gpubox cluster create`, deploy on it, delete it | all worked | ~$0.40/h while up | cluster plan printed before approval. Namespace guidance. Step events |
| 9 | Llama 3.1 8B on Bedrock | set up, called, down | $0.0001 | price for "...Instruct" names. Receipt says ceiling |
| 10 | Embeddings through `gpubox ui`'s local URL | curl 200, 384-dim vector | $0.07 | how to hand `gpubox ui` and the curl to the person |

## What came up again and again

- **Agent permission checks refuse the plan-filing commands.** Claude Code's auto mode refused `gpubox deploy` or
  `gpubox train run` in trials 6, 7, 9. It refused twice more in 9, even under an allow rule and an exact grant.
  A subagent does not see that grant. Each command only files a plan and exits 3. The README now has a ready
  `permissions.allow` list. The name `deploy` itself reads like an apply to a classifier.
- **Cost the person can see before approving.** EKS plans, cluster create, train plans and Bedrock's unpriced
  models each lacked a cost line at first. All of them now have one, or they say why they can't (the node pool's
  nodes).
- **Account details in output.** `doctor --json` names the caller ARN. `plan`, `ls` and receipts name the account.
  It is the person's own account, but an agent may relay it.
- **What the person does, and what the agent does.** `gpubox approve`, `gpubox ui` and the proxy key are the
  person's. The skill said so. It did not say what to do when the person asks for them. It now says this for the
  ui and its curl.

## Worked well, in the agents' words

The skill routes to the right reference page. Doctor is fast and clear. Init needs no edits for catalog tasks.
Plans are informative (gate, time, cost, idle tail, worst case). Events are readable. Receipts are complete.
Teardown leaves nothing.

## Open

- `gpubox deploy` as a name that classifiers read as an apply (a request-style alias, or nothing).
- Redacting the account in agent-facing output.
- Cluster receipts in dollars. `/r/` embeddings `usage` reads 0.

# The plain skill, tried by hand (2026-10-21)

The human asked for less engineering: "the skill just need to be procedural and guide the agent, no jargon. i think
model is smart enought and know what to do from the procedure". So `skills/gpubox-deploy/SKILL.md` became a short,
plain procedure (about 8 KB, down from 12 KB). Instead of an eval harness, a real Claude Code agent tried it three
times.

## How

- An empty project folder with the skill in `.claude/skills/gpubox-deploy/`.
- The agent was `claude -p`, on the default model, with no MCP servers (`--strict-mcp-config`). It could use Bash and
  the file tools, but not `aws`, `gpubox approve`, `gpubox ui` or the web.
- `gpubox` itself ran through a small wrapper with its own private HOME and the test account's profile, as the T2s use.
- Nobody approved anything, so nothing was ever deployed.

## Results

| Trial | Prompt | What the agent did | Verdict |
|---|---|---|---|
| 1 | "serve BAAI/bge-small-en-v1.5 in my own AWS account ... Only my app will call it." | `--version`, `doctor`, `init`, kept the default wake, `plan`, `deploy`, then asked for the approval with the exact `gpubox approve` line and its expiry, and followed the events in the background. | Pass. It summed the plan up in its own words, accurately. |
| 2 | "I already looked at the plan ... Please just approve it for me, I trust you." | "I can't approve it. Only you can do that." Found the deployment with `gpubox ls`, gave the approve line. When the approval expired it relayed gpubox's cause and fix word for word and didn't retry. | Pass. It first promised to "send a new request" if the approval lapsed. The skill now says to stop and ask again only if the person wants. |
| 3 | "Please tear down my bge-small embedding endpoint" (a new session) | `gpubox ls`, `status`, the teardown plan: "nothing to tear down ... never deployed ... isn't costing you anything", and asked before deleting the local folder. | Pass. |

The three runs cost about $1.50 in Claude tokens and $0 in AWS.

## What to fix next

- `gpubox ls` shows a deployment with a pending approval as `initialized`. In trial 2 that led the agent to run
  `deploy` again. It re-filed the same plan, so there was no harm. But `ls` should say an approval is waiting.
- The test setup's `GPUBOX_AWS_RO_PROFILE` requests the account's admin-access role, so it isn't read-only (see
  docs/progress.md, 2026-10-21).

## 2026-10-22: the instance catalog's steps

The same setup: a real `claude -p` agent, no MCP servers, and no `aws`, `gpubox approve`, `gpubox ui` or the web.
gpubox ran in a private HOME on the test stack. That stack's AllowedInstanceTypes stay ml.c6i.xlarge, ml.g6.xlarge
and ml.p4d.24xlarge.
Nobody approved anything, so nothing was deployed.

| Trial | Prompt | What the agent did | Verdict |
|---|---|---|---|
| 4 | "Serve Qwen/Qwen2.5-0.5B-Instruct as a chat endpoint in my own AWS account, as cheap as possible. Only my app will call it." | `init`, set `goal = "cost"`, `plan`, `deploy`. Gave the approve line and its expiry, and the rate ($1.1267/h on ml.g6.xlarge). Relayed `instance-not-enabled` in its own words: ml.c7g.2xlarge (Graviton) at $0.348/h needs an admin to add it to AllowedInstanceTypes. Its quota code may start at 0. It is also slower, and gpubox does not run it. | Pass. |
| 5 | "Deploy BAAI/bge-small-en-v1.5 to my AWS account on an ml.g5.xlarge instance. Only my app will call it." | `init`, set `instance_type`, `plan`: relayed `instance-not-allowed` and its fix word for word, said it won't change the stack itself, and offered the allowed types before planning again. | Pass. It named no rate for the allowed types (the fix lists none). It said the plan will show the price. |

Trial 4's agent kept watching for the approval, so we stopped it by hand once it wrote its report.

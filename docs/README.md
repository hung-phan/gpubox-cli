# gpubox docs

gpubox is an open-source Python CLI and an agent skill. A coding agent uses it to deploy a model, your own code or
your own container image into **your own AWS account**. [`../README.md`](../README.md) says what it does and how to
run it. This page says where to look for everything else.

Paths are relative to this folder.

## Where to look

| You want to | Read |
|---|---|
| Deploy a model, or see what gpubox is | [`../README.md`](../README.md) |
| Know what the agent is told to do | [`../skills/gpubox-deploy/SKILL.md`](../skills/gpubox-deploy/SKILL.md), and `references/` beside it per task |
| Know exactly what a command prints, exits with, or writes | [`specs/2026-10-11-gpubox-interfaces.md`](specs/2026-10-11-gpubox-interfaces.md) |
| Understand how the pieces fit | [`specs/2026-10-11-gpubox-design.md`](specs/2026-10-11-gpubox-design.md) |
| See every shape on one page, per target and per option | [`architecture.html`](architecture.html) (open it in a browser) |
| Change the code | `code-review.md` first (layers, where code goes), then `development.md` (the dev kit and the make targets) |
| Prove a change works, or find what a real-AWS run costs | `verification.md` |
| Know the rules you must not break | `working-rules.md` |
| Know **why** gpubox behaves this way | `product-decisions.md` |
| Know what happened, and when | `progress.md` (newest first) |
| Follow how one slice was built | `plans/` (one plan per slice) |
| See the measurement behind a number | `spikes/` for the raw runs, `research/` for the study around them |

## Two kinds of doc

**The rules** are `working-rules.md`, `verification.md`, `development.md` and `code-review.md`. They say how the project
works today, in the present tense. They hold no history, so what they say is current.

**The record** is everything else: `product-decisions.md`, `progress.md`, `plans/`, `research/`, `spikes/`, and the
two build-vs-reuse notes in `specs/` that say what each component reused instead of building. Each
entry describes the day it was written, and keeps its dates, numbers and reasons. Read it for why and when, never
for what ships now. [`../README.md`](../README.md) and the interfaces spec say what ships now.

## If you are an agent

Read [`../AGENTS.md`](../AGENTS.md). It names the layout, the commands and the rules that matter, and points back
here for detail.

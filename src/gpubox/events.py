"""Event contract v1 (interfaces doc section 4) and the --json document schemas (section 3).

The skills' events.md and cli.md references are generated from these schemas (M3).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, TextIO, TypedDict

from jsonschema import Draft202012Validator
from rich.console import Console

from gpubox import ndjson
from gpubox.config import GOALS, SPAN_MAX_S, SPAN_MIN_S, WARM_S_SCHEMA, TargetName
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import on_terminal, printable
from gpubox.ids import ID_RE

LICENCE_MAX = 200  # M2b: the longest licence a plan carries (detect.hub.licence_of cuts the card's)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

V = 1
STATUSES = ["started", "succeeded", "failed", "needs-approval"]
STATES = ["scaled-to-zero", "waking", "serving", "updating"]
ERROR_CLASSES = [
    "preflight",
    "ship",
    "capacity",
    "container",
    "health",
    "model-load",
    "invoke",
    "teardown",
    "internal",
    "usage",
]
FLOWS = {
    "sagemaker-deploy": [
        "plan",
        "consent",
        "stage-weights",
        "bundle",
        "create-model",
        "create-endpoint-config",
        "create-endpoint",
        "create-ic",
        "container-start",
        "model-load",
        "ic-in-service",
        "smoke",
        "scaling-armed",
        "ready",
    ],
    # Task 17A: a serving IC updated in place (a first deploy keeps its own flow exactly); rollback-ic only after a
    # failed smoke, inside it (its events come before the smoke's failed one)
    "sagemaker-update": [
        "plan",
        "consent",
        "stage-weights",
        "bundle",
        "create-model",
        "create-endpoint-config",
        "create-endpoint",
        "update-ic",
        "smoke",
        "rollback-ic",
        "scaling-armed",
        "ready",
    ],
    # Ruling 6: plan and consent first, as every target's; the read-only preflight and render are steps inside `plan`,
    # and `kubectl diff --server-side` runs after consent, in apply-check, before S3 mode stages (2026-11-02); ConfigMap
    # mode's stage-weights says it was skipped (the worker fetches)
    "eks-deploy": [
        "plan",
        "consent",
        "bundle",
        "apply-check",
        "stage-weights",
        "apply",
        "operator-reconcile",
        "pods-scheduled",
        "image-pull",
        "serve-deploy",
        "smoke",
        "ready",
    ],
    "provider-deploy": ["validate-key", "validate-access", "smoke", "ready"],
    "bedrock-deploy": ["plan", "consent", "validate-access", "create-inference-profile", "smoke", "ready"],  # M2a: B4
    "sagemaker-redeploy-swap": [
        "plan",
        "consent",
        "bundle",
        "create-model",
        "scaling-suspended",
        "drain",
        "swap",
        "wake",
        "smoke",
        "scaling-resumed",
        "ready",
    ],
    "eks-code-redeploy": [  # M4b
        "plan",
        "consent",
        "bundle",
        "apply-check",
        "apply",
        "serve-deploy",
        "smoke",
        "ready",
    ],
    # Task 18: late-wake only when a call woke a wake = "traffic" deployment just as the stop capped it, and within
    # stop: its events come before stop's own terminal one (as rollback-ic's come before the smoke's failed one)
    "stop": ["plan", "consent", "stop", "late-wake"],
    "start": ["plan", "consent", "start", "smoke"],
    "idle": ["plan", "consent", "idle"],
    "benchmark": ["plan", "consent", "benchmark"],  # the approved run, bench.run
    "sagemaker-train": ["plan", "consent", "stage-weights", "bundle", "stage-dataset", "create-training-job"],  # M1c
    # spec 2026-11-06 B: a run on EKS, its RayJob last; create-training-job ends it, as SageMaker's
    "eks-train": ["plan", "consent", "bundle", "apply-check", "stage-weights", "stage-dataset", "create-training-job"],
    "down": ["plan", "consent", "down-stop-billing", "down-delete", "down-sweep", "receipt"],
}
PHASES = sorted({p for flow in FLOWS.values() for p in flow} | {"state", "result"})
TERMINAL_PHASE = {
    "deploy": "ready",
    "stop": "stop",
    "start": "smoke",
    "idle": "idle",
    "benchmark": "benchmark",
    "train": "create-training-job",  # it returns once the job exists; status and logs follow it from there
    "down": "receipt",
}
TS_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z\Z"
HASH_PATTERN = r"^[0-9a-f]{64}\Z"
LINK_PATTERN = r"^http://[^/?#]+/\Z"
ID_PATTERN = ID_RE.pattern
# Where a filed plan is approved: the page of a gpubox ui the person started, or `gpubox approve` in their own
# terminal. consent.APPROVE_AT is this list, and both schemas below take only its items, so they stay in step (P6 T2).
APPROVE_AT = ("gpubox ui", "gpubox approve")

ERROR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["class", "code", "cause", "fix", "logs_tail"],
    "properties": {
        "class": {"enum": ERROR_CLASSES},
        "code": {"type": "string", "minLength": 1},
        "cause": {"type": "string"},
        "fix": {"type": "string"},
        "logs_tail": {"type": "string"},
    },
}
DETAIL_SCHEMAS: dict[str, dict] = {
    "plan": {
        "type": "object",
        "required": ["command"],
        "properties": {
            "command": {"type": "string"},
            "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
            "resources": {"type": "integer", "minimum": 0},
        },
    },
    "consent": {
        "type": "object",
        "required": ["plan_hash"],
        "properties": {
            "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
            "via": {"enum": ["approve", "ui", "fixture"]},  # gpubox approve, gpubox ui, or a library test
            "expires_at": {"type": "string"},
            "approve_at": {"type": "array", "items": {"enum": list(APPROVE_AT)}},
        },
    },
    "state": {"type": "object", "required": ["state"], "properties": {"state": {"enum": STATES}}},
    "result": {"type": "object"},
}
_INT, _NUM, _BOOL = {"type": "integer", "minimum": 0}, {"type": "number", "minimum": 0}, {"type": "boolean"}
# A vLLM or TEI deploy's `bundle` phase: the one reason it uploads nothing (apply.bundle_phases). A constant, so the
# detail still holds no name or body.
BUNDLE_SKIPPED = "the engine serves the model with no app code"
WEIGHTS_SKIPPED = "no model: nothing to stage"
CONFIGMAP_SKIPPED = "ConfigMap mode: the worker fetches the weights itself"  # EKS (M4b ruling 36)
# gpubox cluster create's steps (ruling 53) and delete's (ruling 55), as its apply events name them
HYPERPOD_STEPS = (
    "app_signals",
    "stack",
    "lifecycle",
    "ssm",
    "forward",
    "addons",
    "namespace",
    "hyperpod_chart",
    "hyperpod",
    "kuberay",
    "observability",
    "priority_classes",
    "nodepool",
    "cloudwatch",
    "task_governance",
    "kubeconfig",
    "quotas",
    "cluster",
    "bucket",
    "logs",
    "verify",
)
PHASE_DETAIL = {  # the SageMaker phases' detail (M1a part B): counts and timings only, never names or bodies
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "seconds": _NUM,
        "reused": _BOOL,
        "files": _INT,
        "bytes": _INT,
        "attempt": _INT,
        "copies": _INT,
        "http_status": _INT,
        "recreated": _BOOL,
        "stuck_ic": _BOOL,
        "log_groups_again": _INT,  # down-delete: log groups deleted again after late log delivery made them again
        "min_copies": _INT,  # idle: the scalable target's bounds after `gpubox idle on|off`
        "max_copies": _INT,
        "held": _BOOL,  # start's smoke: it held its copy (min 1 copy) and released it after (N5)
        "instances": _INT,  # update-ic, rollback-ic: the most instances the endpoint had (the surge's)
        "rolling": _BOOL,  # update-ic, rollback-ic: the rolling policy went (2 or more copies), else blue/green
        # When the warm window ends (P6 design 3.6): scaling-armed's; start's first one; start's smoke's, from its end
        "warm_until": {"type": "string"},
        # When the hold after a serving apply ends (human, 2026-10-17): its done plus the idle tail to 0 copies, so no
        # copy scales to zero before; scaling-armed's, start's smoke's and idle's
        "idle_from": {"type": "string"},
        "legacy_wake_left": _BOOL,  # scaling-armed: a legacy wake path's best-effort delete failed (status warns)
        "deleted": _INT,
        "kept": _INT,
        "released": _INT,  # ready: the earlier model prefixes the deploy removed (kept: held by another deployment)
        "left": _INT,  # ready: the ones it could not remove (the result names them)
        "leftovers": _INT,
        "mount_sync_s": _INT,  # an EKS in-place redeploy's apply: its wait for the kubelet's mount sync (M4b ruling 30)
        "pod_identity_writes": _INT,  # an EKS deploy's apply on a gpubox-made cluster: its role, policy, association writes
        # an EKS deploy's apply above one node: its EFA launch template and node group writes (efa_pool)
        "efa_pool_writes": _INT,
        "billable": _INT,
        "usd": _NUM,
        "instance_type": {"type": "string"},
        "traceback_id": {"type": "string"},
        "input_tokens": _INT,  # a Bedrock smoke's, down's receipt
        "output_tokens": _INT,
        # bundle: a vLLM or TEI deploy has no app code; stage-weights: no model, or EKS's ConfigMap mode
        "skipped": {"enum": [BUNDLE_SKIPPED, WEIGHTS_SKIPPED, CONFIGMAP_SKIPPED]},
        "step": {"enum": list(HYPERPOD_STEPS)},  # a gpubox-made HyperPod cluster's create and delete steps (M4d)
        # a cluster step's progress while it waits (trial 16): the stack's status, its resources done of total
        "stack": {"type": "string"},
        "done": _INT,
        "total": _INT,
        "elapsed_s": _INT,  # with them: the seconds since the apply began, and what that command usually takes
        "usual_s": _INT,
        "network": {"enum": ["efa"]},  # an SGLang deploy over [eks] nodes > 1: the smoke found NCCL on EFA
    },
}


class PhaseDetail(TypedDict, total=False):
    """PHASE_DETAIL's keys as a type, so pyrefly checks every key a SageMaker phase writes (Phases.run's detail, and what
    a callee returns into it), which only AWS runs."""

    seconds: float
    reused: bool
    files: int
    bytes: int
    attempt: int
    copies: int
    http_status: int
    recreated: bool
    stuck_ic: bool
    log_groups_again: int
    min_copies: int
    max_copies: int
    held: bool
    instances: int
    rolling: bool
    warm_until: str
    idle_from: str
    legacy_wake_left: bool
    deleted: int
    kept: int
    released: int
    left: int
    leftovers: int
    mount_sync_s: int
    pod_identity_writes: int
    efa_pool_writes: int
    billable: int
    usd: float
    instance_type: str
    traceback_id: str
    input_tokens: int
    output_tokens: int
    skipped: str
    step: str
    network: str
    stack: str
    done: int
    total: int
    elapsed_s: int
    usual_s: int


DETAIL_SCHEMAS.update(
    dict.fromkeys(
        FLOWS["sagemaker-deploy"][2:]
        + FLOWS["down"][2:]
        + ["stop", "start", "idle", "benchmark"]
        + ["update-ic", "rollback-ic"]
        + ["late-wake"]
        + ["stage-dataset", "create-training-job"]
        + ["validate-access", "create-inference-profile"]
        + FLOWS["eks-deploy"][2:],
        PHASE_DETAIL,
    )
)
EVENT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["v", "ts", "deployment", "phase", "status", "detail"],
    "properties": {
        "v": {"const": V},
        "ts": {"type": "string", "pattern": TS_PATTERN},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "phase": {"enum": PHASES},
        "status": {"enum": STATUSES},
        "detail": {"type": "object"},
        "error": ERROR_SCHEMA,
    },
    "allOf": [
        {
            "if": {"properties": {"status": {"const": "failed"}}},
            "then": {"required": ["error"]},
            "else": {"not": {"required": ["error"]}},
        },
        {
            "if": {"properties": {"phase": {"const": "state"}}},
            "then": {"properties": {"status": {"const": "succeeded"}}},
        },
    ],
}
PRICE_SCHEMA = {
    "oneOf": [
        {"const": "unknown"},
        {
            "type": "object",
            "required": ["usd", "source", "as_of"],
            "properties": {
                "usd": {"type": "number"},
                "source": {"type": "string"},
                "as_of": {"type": "string"},
                "parts": {"type": "string"},  # a cluster plan's parts and their rates (trial 15)
            },
        },
    ]
}
TOKEN_PRICE_SCHEMA = {  # targets.bedrock.target.rates
    "oneOf": [
        {"const": "unknown"},
        {
            "type": "object",
            "required": ["input_per_1k", "output_per_1k", "source", "as_of"],
            "properties": {
                "input_per_1k": {"type": "number", "exclusiveMinimum": 0},
                "output_per_1k": {"type": "number", "exclusiveMinimum": 0},
                "source": {"type": "string"},
                "as_of": {"type": "string"},
            },
        },
    ]
}
SPAN_SCHEMA = {"type": "integer", "minimum": SPAN_MIN_S, "maximum": SPAN_MAX_S, "multipleOf": 60}
IDLE_TAIL_SCHEMA = {
    "oneOf": [
        {"const": "unknown"},
        {
            "type": "object",
            "required": ["to_zero_copies_s", "to_zero_instances_s"],
            # null: when the instance goes isn't gpubox's to know (EKS: the node pool's consolidation, M4b ruling 27)
            "properties": {"to_zero_copies_s": {"type": "number"}, "to_zero_instances_s": {"type": ["number", "null"]}},
        },
    ]
}
EVIDENCE_ENUM = {"enum": ["measured", "AWS-published", "estimate", "unknown"]}  # recommend.EVIDENCE
ROW_SCHEMA = {  # recommend.Row.to_dict: every number carries its own label (pd:121, review E-16)
    "type": "object",
    "additionalProperties": False,
    "required": [
        "instance_type",
        "accelerator",
        "preset",
        "usd_per_hour",
        "fits",
        "reason",
        "first_200_s",
        "price_evidence",
        "fit_evidence",
        "start_evidence",
        "feasible",
        "quota",
        "idle_usd_per_hour",
        "idle_usd_per_month",
        "idle_hour_evidence",
        "idle_month_evidence",
        "idle_basis",
        "start_basis",
        "price_source",
        "price_as_of",
    ],
    "properties": {
        "instance_type": {"type": "string"},
        "accelerator": {"enum": ["cpu", "gpu"]},
        "preset": {"enum": ["demo", "warm"]},
        "usd_per_hour": {"type": "number", "minimum": 0},
        "fits": {"type": "boolean"},
        "reason": {"type": "string"},  # every failing check (fit, engine, quota), or what fits
        "first_200_s": {"type": ["integer", "null"], "minimum": 0},  # None: a warm row has no cold start
        "price_evidence": EVIDENCE_ENUM,
        "fit_evidence": EVIDENCE_ENUM,
        "start_evidence": {"enum": ["measured", "AWS-published", "estimate", "unknown", None]},  # None with no number
        "feasible": {"type": "boolean"},  # serves the engine, fits, and has quota (or quota unknown)
        "quota": {"enum": ["ok", "fail", "unknown"]},
        "idle_usd_per_hour": {"type": "number", "minimum": 0},  # what an idle copy bills
        "idle_usd_per_month": {"type": "number", "minimum": 0},
        "idle_hour_evidence": EVIDENCE_ENUM,
        "idle_month_evidence": EVIDENCE_ENUM,
        "idle_basis": {"type": "string"},
        "start_basis": {"type": "string"},
        "price_source": {"type": "string"},
        "price_as_of": {"type": "string"},
    },
}
BENCH_STEP_SCHEMA = {  # bench.summary: one closed-loop step of a benchmark run
    "type": "object",
    "additionalProperties": False,
    "required": ["concurrency", "calls", "ok", "failed", "seconds", "rps", "p50_ms", "p95_ms"],
    "properties": {
        "concurrency": {"type": "integer", "minimum": 1},
        "calls": {"type": "integer", "minimum": 0},
        "ok": {"type": "integer", "minimum": 0},
        "failed": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},  # gpubox code: count
        "seconds": {"type": "number", "minimum": 0},
        "rps": {"type": "number", "minimum": 0},  # answered calls per second
        "p50_ms": {"type": ["integer", "null"], "minimum": 0},  # None: fewer than bench.MIN_P50 answered calls
        "p95_ms": {"type": ["integer", "null"], "minimum": 0},  # None: fewer than bench.MIN_P95
        "in_flight": {"type": "number", "minimum": 0},  # the calls in flight achieved; absent from runs before it
        "tokens_per_s": {"type": "number", "minimum": 0},  # a generative LLM's step (bench.summary's llm) only
        "ttft_p50_ms": {"type": ["integer", "null"], "minimum": 0},
        "ttft_p95_ms": {"type": ["integer", "null"], "minimum": 0},
        "itl_p50_ms": {"type": ["number", "null"], "minimum": 0},
        # the median of the answered calls' 95th-percentile gaps between pieces of text: what shows a server that
        # holds pieces back and sends them together, which the average above cannot (bench_client.stream)
        "itl_gap_p95_ms": {"type": ["number", "null"], "minimum": 0},
        # an EKS LLM's: the most OpenAiIngress replicas RUNNING in the step (None: unread), and its rendered max
        "ingress_replicas": {"type": ["integer", "null"], "minimum": 0},
        "ingress_max": {"type": "integer", "minimum": 1},
    },
    "dependentRequired": {
        # not itl_gap_p95_ms: a run recorded before gpubox measured gaps has none, and the schema still has to read it
        "tokens_per_s": ["ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms"],
        "ingress_max": ["ingress_replicas"],
    },
}
BENCH_SCHEMA = {  # bench.cost_of, then the last run's keys (bench.last_run, MEASURED): every number labelled (pd:121)
    "type": "object",
    "additionalProperties": False,
    "required": ["instance_type", "max_s", "usd_up_to", "cost_evidence", "cost_basis"],
    "properties": {
        "instance_type": {"type": "string"},
        "max_s": {"type": "integer", "minimum": 1},
        "usd_up_to": {"type": ["number", "null"], "minimum": 0},  # None: no recorded rate (cost_evidence unknown)
        "cost_evidence": EVIDENCE_ENUM,
        "cost_basis": {"type": "string"},
        "at": {"type": "string", "pattern": TS_PATTERN},  # when the run started (events.now_ts)
        "engine": {"type": "string"},
        "copies": {"type": "integer", "minimum": 1},  # serving when it ran
        "evidence": {"const": "measured"},
        "basis": {"type": "string"},
        "steps": {"type": "array", "minItems": 1, "items": BENCH_STEP_SCHEMA},
    },
    "dependentRequired": {"steps": ["at", "engine", "copies", "evidence", "basis"]},
}
RECOMMEND_DOC_SCHEMA = {  # gpubox recommend --json: no AWS call, so no account or region
    "type": "object",
    "required": ["v", "deployment", "goal", "rows"],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "goal": {"enum": list(GOALS)},
        "rows": {"type": "array", "maxItems": 4, "items": ROW_SCHEMA},
        "note": {"type": "string"},  # why there are no rows (vLLM's sizing is plan's own)
        "benchmark": BENCH_SCHEMA,
        "error": ERROR_SCHEMA,
    },
}
PLAN_RESOURCE_SCHEMA = {  # plan.resource: one thing a plan makes, changes or deletes
    "type": "object",
    "required": ["kind", "name", "action"],
    "properties": {
        "kind": {"type": "string"},
        "name": {"type": "string"},
        "action": {"enum": ["create", "update", "delete", "none"]},
        "step": {"enum": ["hold", "release", "release-at", "release-prefix", "rollback"]},
        "wakes": {"type": "boolean"},  # a deploy's hold that brings a copy up (it found 0 copies)
        "retention_days": {"type": "integer"},  # a log group's [logs] retention_days
    },
}
PLAN_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "command", "target"],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "command": {"type": "string"},
        "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
        "target": {"enum": [t.value for t in TargetName]},
        "account": {"type": "string"},
        "region": {"type": "string"},
        "context": {"type": "string"},
        "cluster_arn": {"type": "string"},
        "cluster_server": {"type": "string"},
        "cluster_ca_sha256": {"type": "string"},
        "namespace": {"type": "string"},
        "hyperpod_arn": {"type": "string"},
        "ship_mode": {"enum": ["s3", "configmap"]},
        "model": {"type": "string"},
        "revision": {"type": "string"},
        "template": {"type": "string"},
        "task": {"type": "string"},
        "contract": {"type": "object", "required": ["task", "engine", "routes"]},  # Contract.to_dict (Task 8)
        # Task 10: the engine plan rendered and why this task and engine (target.engine_doc, selection_doc)
        "engine": {"type": "object", "required": ["family", "version", "accelerator", "network"]},
        "selection": {"type": "object", "required": ["task", "task_reason", "engine_reason", "goal"]},
        "quality_risk": {"type": "array", "items": {"type": "string"}},
        "gate": {"type": "object", "required": ["verdict"]},  # deploy --from-run: gate.verdict, hashed (R9)
        "recommendation": ROW_SCHEMA,  # recommend.rank(...)[0]: the feasible pick, shown at consent (non-LLM); not hashed: advice
        "recommendation_note": {"type": "string"},  # why there is no pick (not hashed: advice, never applied)
        # instance_walk.InstanceWalk.pick: the pick's next 2 types with quota, best first, for an apply-time refusal (not hashed: advice)
        "alternatives": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
        "smoke": {  # plan.smoke_summary: never the body (deployment spec 7.1)
            "type": "object",
            "additionalProperties": False,
            "required": ["content_type", "bytes", "sha256"],
            "properties": {
                "content_type": {"type": "string"},
                "accept": {"type": "string"},
                "custom_attributes": {"type": "string"},
                "bytes": {"type": "integer", "minimum": 0},
                "sha256": {"type": "string", "pattern": HASH_PATTERN},
            },
        },
        "resources": {"type": "array", "items": PLAN_RESOURCE_SCHEMA},
        "instance_type": {"type": ["string", "null"]},
        "price_per_hour": PRICE_SCHEMA,
        "token_price": TOKEN_PRICE_SCHEMA,  # Bedrock (B6): hashed, the card shows it
        "per_instance": {"type": "integer", "minimum": 2},  # copies an instance runs, written above 1 only
        "hold_s": SPAN_SCHEMA,  # [scale] hold or start --hold, written only when set
        "idle_after_s": SPAN_SCHEMA,  # [scale] idle_after, written only when set
        "models": {  # part D's [models.<name>]: each extra model's slot, engine, GPUs, IC, smoke and contract
            "type": "array",
            "maxItems": 3,
            "items": {"type": "object", "required": ["name", "slot", "model", "revision", "engine", "gpus", "ic"]},
        },
        "hub_access": {  # M2b: hashed, the card shows it
            "type": "object",
            "required": ["gated", "private", "licence"],
            "additionalProperties": False,
            "properties": {
                "gated": {"enum": ["auto", "manual", None]},
                "private": {"type": "boolean"},
                "licence": {"type": "string", "maxLength": LICENCE_MAX},
            },
        },
        "weights_source": {  # ship.sources: a folder's or S3 prefix's weights, which the plan and the card name
            "type": "object",
            "required": ["where", "bytes"],
            "additionalProperties": False,
            "properties": {
                "where": {"type": "string"},
                "bytes": {"type": "integer", "minimum": 0},
                "region": {"type": "string"},  # an S3 prefix's bucket region, when it isn't the deployment's
                "keys": {"type": "array", "items": {"type": "string"}},  # the KMS keys staging decrypts with
                "left_out": {"type": "integer", "minimum": 1},  # the source's files the deploy doesn't stage
            },
        },
        "idle_tail": IDLE_TAIL_SCHEMA,
        "quota_checks": {
            "type": "array",
            "items": {"type": "object", "required": ["quota_code", "name", "needed", "available", "ok", "request_url"]},
        },
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
        # bundle.Bundle.excluded: each path is already escaped with escape.shown; display it as is, never again
        "excluded": {"type": "array", "items": {"type": "object", "required": ["path", "pattern"]}},
        "wake": {"enum": ["start", "traffic", None]},  # P6 design 3.6; None: a plan with no wake (down)
        "warm_s": WARM_S_SCHEMA,  # the warm window, relative, in whole minutes; None: no window
        "idle": {"enum": ["on", "off"]},  # "off": always warm, the human's choice (gpubox.toml `idle`)
        "app_dir": {"type": ["string", "null"]},  # a deploy's app dir, absolute and lexically normal; None otherwise
        "error": ERROR_SCHEMA,
    },
    "if": {"not": {"required": ["error"]}},
    "then": {"required": ["plan_hash", "resources", "price_per_hour", "idle_tail", "quota_checks", "warnings"]},
}
NEEDS_APPROVAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,  # still no ui_url or token (test_events)
    "required": ["v", "command", "deployment", "plan_hash", "expires_at", "approve_at", "approve_line"],
    "properties": {
        "v": {"const": V},
        "command": {"type": "string"},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "plan_hash": {"type": "string", "pattern": HASH_PATTERN},
        "expires_at": {"type": "string", "pattern": TS_PATTERN},
        "approve_at": {"type": "array", "items": {"enum": list(APPROVE_AT)}},  # a failed eval gate's: approve only
        "approve_line": {"type": "string"},  # what the person runs in their own terminal, as the text output says it
        "resources": {"type": "array", "items": PLAN_RESOURCE_SCHEMA},  # a cluster's only: it has no read-only plan
    },
}
LS_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployments"],
    "properties": {
        "v": {"const": V},
        "deleted_hidden": {"type": "integer", "minimum": 1},  # taken down, so not listed: gpubox ls --all lists them
        "deployments": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "target", "state"],
                "properties": {
                    "id": {"type": "string", "pattern": ID_PATTERN},
                    "target": {"enum": [t.value for t in TargetName]},
                    "state": {"type": "string"},
                    "awaiting_approval": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["command", "expires_at"],
                            "properties": {"command": {"type": "string"}, "expires_at": {"type": "string"}},
                        },
                    },
                },
            },
        },
    },
}
INIT_DOC_SCHEMA = {
    "type": "object",
    "required": [
        "v",
        "deployment",
        "app_dir",
        "model",
        "revision",
        "task",
        "accelerator",
        "instance_type",
        "target",
        "gated",
        "edit",
        "files",
        "warnings",
    ],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "app_dir": {"type": "string"},
        "model": {"type": "string"},
        "revision": {"type": "string"},  # the commit sha init read (I7), "" for --blank
        "task": {"type": ["string", "null"]},  # the catalog task init chose (or custom); null for --blank
        # Task 10: the engine init chose ("" when selection refused it), the contract's routes InvokeEndpoint serves,
        # and those only gpubox ui's /r/ serves, translated (review M9)
        "engine": {"type": "string"},  # "image" for init --image
        "image": {"type": "string"},  # init --image: the ECR image URI gpubox.toml records
        "routes": {"type": "array", "items": {"type": "string"}},
        "ui_routes": {"type": "array", "items": {"type": "string"}},
        "engine_args": {"type": "object"},  # what init proposed into gpubox.toml from vendored engine data
        # plan's default hardware when gpubox.toml sets no instance_type; null for Bedrock (no hardware)
        "accelerator": {"enum": ["cpu", "gpu", None]},
        # --instance-type, as gpubox.toml's instance_type records it (the accelerator follows it); null when plan picks
        "instance_type": {"type": ["string", "null"]},
        "target": {"enum": [t.value for t in TargetName]},
        "gated": {"type": "boolean"},
        "edit": {"type": "array", "items": {"type": "string"}},  # the files the agent writes to load and call it
        # The model files plan stages under GPUBOX_WEIGHTS at that revision (M8): what load() reads.
        "files": {"type": "array", "items": {"type": "string"}},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
        # --weights (part C): each [weights.<name>]'s repo, pinned revision and the files it stages, read at
        # weights_of(name)
        "weights": {
            "type": "object",
            "additionalProperties": {"type": "object", "required": ["model", "revision", "files"]},
        },
    },
}
ERROR_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "command", "error"],
    "properties": {
        "v": {"const": V},
        "command": {"type": "string"},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "error": ERROR_SCHEMA,
    },
}
_COUNT = {
    "type": "object",
    "required": ["current", "desired"],
    "properties": {"current": {"type": "integer"}, "desired": {"type": "integer"}},
}
# What `gpubox status` reports: status.state_of's answers, and the index states it reports as they are.
STATUS_STATES = [
    "initialized",
    "deploying",
    "not-deployed",
    "creating",
    "updating",
    "waking",
    "serving",
    "scaled-to-zero",
    "failed",
    "down-incomplete",
    "deleted",
    "training",  # a training run's (train.job_state): its last job is InProgress or Stopping
    "trained",
    "stopped",
    "ready",  # a gpubox-made HyperPod cluster (M4d): created and every node Running
    "deleting",  # a gpubox-made HyperPod cluster being deleted: it bills until it is gone
]
_MEAN = {  # a histogram's mean since the copy started, over `count` observations
    "type": "object",
    "required": ["mean", "count"],
    "additionalProperties": False,
    "properties": {"mean": {"type": "number"}, "count": {"type": "integer", "minimum": 1}},
}
_NOW = {"type": "object", "required": ["now"], "additionalProperties": False, "properties": {"now": {"type": "number"}}}
SERVING_SCHEMA = {  # targets/sagemaker/status.serving_doc: a family with no samples is left out
    "type": "object",
    "required": ["source", "since"],
    "additionalProperties": False,
    "properties": {
        "source": {"type": "string"},
        "since": {"type": "string"},
        "ttft_s": _MEAN,
        "itl_s": _MEAN,
        "waiting": _NOW,
        "kv_cache_used": _NOW,
    },
}
STATUS_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "target", "state"],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "target": {"enum": [t.value for t in TargetName]},
        "state": {"enum": STATUS_STATES},
        "fix": {"type": "string"},
        "account": {"type": "string"},
        "region": {"type": "string"},
        "instance_type": {"type": ["string", "null"]},
        "price_per_hour": PRICE_SCHEMA,
        "endpoint_status": {"type": ["string", "null"]},
        "ic_status": {"type": ["string", "null"]},
        "copies": _COUNT,
        "instances": _COUNT,
        # SageMaker instance pools: each pool's running instances (DescribeEndpoint), by type
        "instance_pools": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
        "scaling_armed": {"type": "boolean"},
        "warm_until": {"type": ["string", "null"]},  # when the warm window ends (its first action); null: no window
        "context": {"type": "string"},  # an EKS deployment's: where it runs (kube context and namespace)
        "namespace": {"type": "string"},
        "workers": {"type": "object", "required": ["ready", "desired"]},  # EKS: Ready worker pods, of those asked for
        "hyperpod": {"type": "object"},  # M4c: the worker's HyperPod group and its nodes (hyperpod.health)
        # M4d, a gpubox-made HyperPod cluster's: its stack's and EKS's states, its $/h and its SSM tunnel
        "stack": {"type": ["string", "null"]},
        "eks": {"type": ["string", "null"]},
        "usd_per_hour": {"type": "number", "minimum": 0},
        "tunnel": {"enum": ["up", "down"]},
        # M4e, a gpubox-made cluster's Auto Mode pools and its running instances by type
        "auto": {"type": "object", "required": ["pools", "instances"]},
        "cloudwatch": {"type": "string"},  # its CloudWatch add-on's DescribeAddon status
        # an EKS deployment on HyperPod: the Inference Add-on beside it (hyperpod.addon_of)
        "inference_addon": {"type": "object", "required": ["present", "version"]},
        "receipt": {"type": "object"},  # a deleted deployment's: the down's receipt.json
        # a training run's last job (its name, counts and seconds only) and its eval gate (gate.verdict: no unit of it)
        "job": {"type": "object", "required": ["status"]},
        "gate": {"type": "object", "required": ["verdict"]},
        # `gpubox status --serving` only (Task 20): one of serving, serving_error, serving_skipped; never without it
        "serving": SERVING_SCHEMA,  # vLLM's /metrics on one copy that was serving
        "serving_error": {"type": "string"},  # the failed describe's or read's error code; status itself succeeded
        # with serving_error zero-copies or waking: what the refused read did (under wake = "traffic" it fired the
        # wake alarm) and what releases the copy
        "serving_fix": {"type": "string"},
        # why no request was sent (targets/sagemaker/status.serving_skip)
        "serving_skipped": {"enum": ["no copy serving", "not a vLLM deployment", "an apply is running"]},
        # the warm window's and a legacy wake path's (status.window_warnings)
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
    },
}
# a JSON reply as `body`, any other (image, audio, mislabelled) as `body_base64`, --output as `bytes` and `output` (the
# reply is in that file), --job as `job`
INVOKE_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "content_type"],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "content_type": {"type": "string"},
        "body": {},
        "summary": {"type": "object", "required": ["type", "bytes"]},  # with `body`: what it is, in a few keys
        "body_base64": {"type": "string"},
        "bytes": {"type": "integer", "minimum": 0},  # --output: the reply's size
        "output": {"type": "string"},  # --output: the file it was written to
        "ms": {"type": "integer", "minimum": 0},  # InvokeEndpoint and its body read (Reply.ms; Task 18 concern 5)
        # the reply's CustomAttributes, escaped (a Ray app's gpubox-cut=max_time: final re-review RT4-A)
        "custom_attributes": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
        "job": {  # gpubox invoke --job (invoke.sagemaker.run_job): the result went to `output`
            "type": "object",
            "required": ["id", "status", "bytes", "output", "media_type", "job_s"],
        },
    },
    "oneOf": [
        {"required": ["body"]},
        {"required": ["body_base64"]},
        {"required": ["bytes", "output"]},
        {"required": ["job"]},
    ],
}
BOOTSTRAP_PRINT_SCHEMA = {
    "type": "object",
    "required": [
        "v",
        "account",
        "region",
        "stack",
        "principal",
        "template",
        "commands",
        "quota_requests",
        "aws_config_profile",
        "warnings",
    ],
    "properties": {
        "v": {"const": V},
        "account": {"type": "string"},
        "region": {"type": "string"},
        "stack": {"type": "string"},
        "principal": {"type": "string"},
        "template": {"type": "string"},
        "commands": {"type": "array", "items": {"type": "string"}},
        "quota_requests": {
            "type": "array",
            "items": {"type": "object", "required": ["instance_type", "quota_code", "command"]},
        },
        "aws_config_profile": {"type": "string"},
        "warnings": {"type": "array", "items": {"type": "object", "required": ["code", "message"]}},
    },
}
BOOTSTRAP_STATUS_SCHEMA = {
    "type": "object",
    "required": ["v", "account", "region", "stack", "bootstrap_version", "role_arn", "runtime_role_arn", "bucket"],
    "properties": {
        "v": {"const": V},
        "account": {"type": "string"},
        "region": {"type": "string"},
        "stack": {"type": "string"},
        "bootstrap_version": {"type": "string"},
        "role_arn": {"type": "string"},
        "runtime_role_arn": {"type": "string"},
        "bucket": {"type": "string"},
    },
}
UI_DOC_SCHEMA = {  # gpubox ui --json, once it listens. Its links carry no token: that goes to the terminal only
    "type": "object",
    "required": ["v", "port", "listening", "exposed", "allowed_hosts", "links"],
    "properties": {
        "v": {"const": V},
        "port": {"type": "integer", "minimum": 1, "maximum": 65535},
        "listening": {"type": "array", "minItems": 1, "items": {"type": "string"}},  # ["127.0.0.1:8000", "[::1]:8000"]
        "exposed": {"type": "boolean"},  # --host put it where other machines can reach it
        # the Host allowlist: names without a port (["127.0.0.1", "localhost"]), answered on any port that reaches
        # the server (web.host_allowed). `links` carries the URLs to open, with gpubox ui's own port.
        "allowed_hosts": {"type": "array", "minItems": 1, "items": {"type": "string"}},
        "links": {"type": "array", "minItems": 1, "items": {"type": "string", "pattern": LINK_PATTERN}},
    },
}
DOCTOR_DOC_SCHEMA = {  # gpubox doctor --json: ok is false when any check failed (a warning is allowed)
    "type": "object",
    "required": ["v", "ok", "version", "checks"],
    "properties": {
        "v": {"const": V},
        "ok": {"type": "boolean"},
        "version": {"type": "string"},
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "status", "detail", "fix"],
                "properties": {
                    "name": {
                        "enum": [
                            "config",
                            "region",
                            "credentials",
                            "stack",
                            "role",
                            "vendoring",
                            "isolation",
                            "image-pull",
                            "ui-port",
                            "kubectl",
                            "context",
                            "namespace",  # trial 15: the plan's namespace is on the cluster
                            "kuberay",
                            "kubernetes-version",
                            "hyperpod",
                            "autoscaling",
                            "access",
                            "private-quota",
                            "cluster-tools",  # M4d: what gpubox cluster create and tunnel run
                            "tunnel",  # M4d: a gpubox-made cluster's SSM tunnel on 127.0.0.1
                            "inference-addon",  # M4d: the HyperPod Inference Add-on, read-only
                        ]
                    },
                    "status": {"enum": ["ok", "fail", "warn", "skip"]},
                    "detail": {"type": "string"},
                    "fix": {"type": "string"},  # "" when there is nothing to do
                },
            },
        },
    },
}
UPGRADE_DOC_SCHEMA = {
    "type": "object",
    "required": ["v", "deployment", "app_dir", "from_v", "to_v", "moved"],
    "properties": {
        "v": {"const": V},
        "deployment": {"type": "string", "pattern": ID_PATTERN},
        "app_dir": {"type": "string"},
        "from_v": {"enum": [1, 2, 3]},
        "to_v": {"const": 3},
        "moved": {"type": "array", "items": {"type": "string"}},
        "error": ERROR_SCHEMA,
    },
}
DOC_SCHEMAS = {
    "plan": PLAN_DOC_SCHEMA,
    "needs-approval": NEEDS_APPROVAL_SCHEMA,
    "ls": LS_DOC_SCHEMA,
    "init": INIT_DOC_SCHEMA,
    "upgrade": UPGRADE_DOC_SCHEMA,
    "error": ERROR_DOC_SCHEMA,
    "status": STATUS_DOC_SCHEMA,
    "invoke": INVOKE_DOC_SCHEMA,
    "bootstrap-print": BOOTSTRAP_PRINT_SCHEMA,
    "bootstrap-status": BOOTSTRAP_STATUS_SCHEMA,
    "ui": UI_DOC_SCHEMA,
    "doctor": DOCTOR_DOC_SCHEMA,
    "recommend": RECOMMEND_DOC_SCHEMA,
}


_VALIDATORS: dict[int, Draft202012Validator] = {}  # by the module-level schema's id: built on first use


def _validator(schema: dict) -> Draft202012Validator:
    """Built when first used: checking every schema at import cost every command ~0.2 s (trial 3)."""
    if (v := _VALIDATORS.get(id(schema))) is None:
        Draft202012Validator.check_schema(schema)
        v = _VALIDATORS[id(schema)] = Draft202012Validator(schema)
    return v


class SchemaError(ValueError):
    """An event or document doesn't match its schema (a gpubox bug, or a hand-edited file)."""


def _check(validator: Draft202012Validator, obj, what: str) -> None:
    errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        raise SchemaError(
            f"{what}: " + "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors)
        )


def validate_event(e: dict) -> None:
    _check(_validator(EVENT_SCHEMA), e, "event")
    detail = DETAIL_SCHEMAS.get(e["phase"])
    if detail is not None:
        _check(_validator(detail), e["detail"], f"{e['phase']} detail")


def validate_doc(kind: str, doc: dict) -> None:
    _check(_validator(DOC_SCHEMAS[kind]), doc, f"{kind} document")


def now_ts(now: datetime | None = None) -> str:
    return (
        (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def render(e: dict) -> str:
    """One event as a person reads it (the deploy and start TTY, gpubox events). Every field is escaped
    (escape.printable; merge re-review N3): an error's cause can be the deployed app's own words (its load-failed
    detail, a ModelError message), which the project's code chooses, so neither a control sequence nor a line break of its own
    reaches the terminal."""
    p = printable
    line = f"{p(str(e['ts'])[11:23])}  {p(str(e['phase'])):<24} {p(str(e['status']))}"
    if e["phase"] == "state":
        line += f"  {p(str(e['detail'].get('state')))}"
    elif step := e["detail"].get("step"):  # a cluster's create and delete steps (trial 8: which one is running)
        line += f"  {p(str(step))}"
        if "total" in e["detail"]:  # trial 16: a long wait's progress
            d = e["detail"]
            line += f"  {p(str(d.get('stack')))}, {p(str(d.get('done')))} of {p(str(d['total']))} resources"
            if "elapsed_s" in d:  # the total can grow: the time says how far along the step is
                line += f", {p(str(d['elapsed_s']))} s in (usually about {p(str(int(d['usual_s']) // 60))} min)"
    if "error" in e:
        err = e["error"]
        line += f"\n    {p(str(err['class']))}/{p(str(err['code']))}: {p(str(err['cause']))}"
        if err["fix"]:
            line += f"\n    fix: {p(str(err['fix']))}"
    return line


class Emitter:
    """Appends validated events to one deployment's events.ndjson and shows them (JSON lines or Rich)."""

    def __init__(
        self,
        deployment: str,
        *,
        path: Path | None,
        json_out: bool,
        echo: bool = True,
        out: TextIO | None = None,
        console: Console | None = None,
    ):
        self.deployment, self.path, self.json_out, self.echo = deployment, path, json_out, echo
        self._gone = False  # the stdout reader went away
        self.last: dict | None = None  # the last event emit wrote: where a run stood when something ended it
        self.out = out or sys.stdout
        self.console = console or Console(highlight=False, emoji=False)  # an event holds the app's text (R4)
        self.unshown: list[dict] = []  # emit(show=False): written, for the caller to show (show_unshown)

    def event(self, phase: str, status: str, detail: dict | None = None, error=None) -> dict:
        """One validated event, stamped now."""
        e = {
            "v": V,
            "ts": now_ts(),
            "deployment": self.deployment,
            "phase": phase,
            "status": status,
            "detail": detail or {},
        }
        if error is not None:
            e["error"] = error.to_dict() if isinstance(error, GpuboxError) else error
        validate_event(e)
        return e

    def _show(self, show: Callable[[], object]) -> None:
        """Write to the terminal or pipe, unless its reader went away (`gpubox deploy --json | head`, or a terminal that
        closed: EIO after SIGHUP): then the run goes on without it, since events.ndjson is the record, rather than
        stopping part way, or replacing the error being reported with an OSError."""
        if self._gone:
            return
        try:
            show()
        except OSError:  # BrokenPipeError, and EIO from a hung-up terminal
            self._gone = True
            if self.out is sys.stdout:
                stdout_gone()

    def _write_json(self, e: dict) -> None:
        def write() -> None:
            # \u-escaped on a terminal (merge re-review R2): an event's error can hold the app's text
            self.out.write(json.dumps(e, separators=(",", ":"), ensure_ascii=on_terminal(self.out)) + "\n")
            self.out.flush()

        self._show(write)

    def emit(self, phase: str, status: str, detail: dict | None = None, error=None, *, show: bool = True) -> dict:
        """Write one event and show it. `show=False`: written now, shown when the caller calls show_unshown, as
        begin_apply does under the pending-dir lock, where a stopped terminal must never hold the lock."""
        e = self.event(phase, status, detail, error)
        if self.path is not None:
            ndjson.append(self.path, e)
        self.last = e
        if show:
            self.show(e)
        else:
            self.unshown.append(e)
        return e

    def show_unshown(self) -> None:
        """Show what emit(show=False) wrote, in order, once each."""
        held, self.unshown = self.unshown, []
        for e in held:
            self.show(e)

    def show(self, e: dict) -> None:
        """Print an event as JSON or as a line, unchanged, so its `ts` is the one a `--since` follow names. Writes
        nothing."""
        if not self.echo:
            return
        if self.json_out:
            self._write_json(e)
        else:
            self._show(lambda: self.console.print(render(e), markup=False))

    def emit_if(
        self, phase: str, status: str, detail: dict | None = None, error=None, *, when: Callable[[list[dict]], bool]
    ) -> dict | None:
        """Append one event only if `when(lines)` holds for the file's lines, checked and written under the file's
        flock (ndjson.append), so two writers can't both append it. Returns the event, or None when skipped. It goes
        to the file only."""
        e = self.event(phase, status, detail, error)

        class Skip(Exception):  # noqa: N818  internal signal: `when` said no
            pass

        def build(lines: list[dict]) -> dict:
            if not when(lines):
                raise Skip
            return e

        if self.path is None:
            return None
        try:
            ndjson.append(self.path, build)
        except Skip:
            return None
        return e

    def result(self, detail: dict, *, status: str = "succeeded", error=None) -> dict:
        """The terminal `result` line: stdout only with --json, never written to the file."""
        e = self.event("result", status, detail, error)
        if self.json_out:
            self._write_json(e)
        return e


def stdout_gone() -> None:
    """Point stdout's file descriptor at /dev/null once its reader has gone (a closed pipe), so later writes and the
    flush at exit don't fail again."""
    try:
        fd = sys.stdout.fileno()
    except (OSError, ValueError):  # not a real file (a test runner's capture)
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
    finally:
        os.close(devnull)


def read_events(path: Path, since: datetime | None = None) -> list[dict]:
    return [e for e in ndjson.read(path) if since is None or parse_ts(e["ts"]) >= since]


def _read_from(path: Path, offset: int, limit: int = -1) -> bytes:
    """The record's bytes from `offset` (`limit` of them, or to its end), or none while it isn't there: not written
    yet, or removed between its size and its read (a person's rm during a follow; review T-6)."""
    try:
        with open(path, "rb") as fh:  # noqa: PTH123  the builtin, which the follow race test meets right here
            fh.seek(offset)
            return fh.read(limit)
    except FileNotFoundError:
        return b""


def follow(
    path: Path,
    since: datetime | None = None,
    *,
    poll_s: float = 0.5,
    until: Callable[[dict], bool] | None = None,
    timeout_s: float | None = None,
    on_idle: Callable[[], object] | None = None,
) -> Iterator[dict]:
    """Yield events as they're appended. `until` sees every line (so it can track which command is running), but
    stops only on lines written after follow started, or, with `since`, on a terminal line already in the window
    that no later needs-approval follows. A `needs-approval` there doesn't count: it's usually the very line the
    agent's `since` names. And a failure before it (an older plan's `superseded`, often in the same millisecond)
    isn't the outcome: the newer plan still waits. `on_idle` runs once per poll (the CLI expires due plans and ends
    dead applies there)."""
    try:
        start = path.stat().st_size
    except FileNotFoundError:
        start = 0
    offset, t0 = 0, time.monotonic()
    if since is not None and start:
        head = _read_from(path, 0, start)
        offset = head.rfind(b"\n") + 1  # complete lines only; a torn tail is read by the loop below
        seen, outcome = [], None
        for line in head[:offset].split(b"\n")[:-1]:
            if not line.strip():
                continue
            e = json.loads(line)
            stop = until(e) if until is not None else False
            if parse_ts(e["ts"]) < since:
                continue
            seen.append(e)
            if e["status"] == "needs-approval":
                outcome = None  # a newer plan waits: nothing before it is the outcome
            elif stop:
                outcome = len(seen)
        if outcome is not None:
            yield from seen[:outcome]
            return
        yield from seen
    while True:
        chunk = _read_from(path, offset)
        end = chunk.rfind(b"\n") + 1  # consume complete lines only; a torn tail is re-read later
        pos = offset
        for line in chunk[:end].split(b"\n")[:-1]:
            line_start, pos = pos, pos + len(line) + 1
            if not line.strip():
                continue
            e = json.loads(line)
            stop = until(e) if until is not None else False
            in_window = since is not None and parse_ts(e["ts"]) >= since
            if since is None or in_window:
                yield e
            if stop and (line_start >= start or (in_window and e["status"] != "needs-approval")):
                return
        offset += end
        if timeout_s is not None and time.monotonic() - t0 > timeout_s:
            return
        if on_idle is not None:
            on_idle()
        time.sleep(poll_s)


def until_terminal() -> Callable[[dict], bool]:
    """True on a failure, a new needs-approval, or the last phase of the command the latest plan event names."""
    current: dict = {"command": None}

    def check(e: dict) -> bool:
        if e["phase"] == "plan" and e["status"] == "started":
            current["command"] = e["detail"].get("command")
        if e["status"] in ("failed", "needs-approval"):  # noqa: PLR6201  status read from events.ndjson, so it may be unhashable
            return True
        return e["status"] == "succeeded" and e["phase"] == TERMINAL_PHASE.get(current["command"])

    return check


_DURATION = re.compile(r"(\d+)([smhd])")
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


def parse_since(s: str, now: datetime | None = None) -> datetime:
    m = _DURATION.fullmatch(s)
    if m:
        return (now or datetime.now(timezone.utc)) - timedelta(**{_UNITS[m[2]]: int(m[1])})
    try:
        dt = parse_ts(s)
    except ValueError:
        dt = None
    if dt is None or dt.tzinfo is None:
        raise UsageError(f"--since takes a duration like 10m or an RFC 3339 time with a zone, not {s!r}")
    return dt

"""Plan documents and the plan hash (spec section 4 `plan`, interfaces doc section 3).

The hash covers exactly what consent approves: the target, the full request set (each shared blob's create or reuse
excepted: hashed_requests), the instance type, the price, (P6
design 5.4 step 3) the wake mode, the warm window, the idle setting and the app dir, the smoke request the apply
sends (its headers, and its body through the body's sha256), the deployment's contract (the routes gpubox ui's /r/
proxy serves, Task 8) and a deploy --from-run's eval gate verdict (R9). `template` is provenance and `task` a hint
(deployment spec 2.2). The smoke body itself stays in the pending plan and plan.json: `plan --json`, the plan text and
both consent surfaces show its summary (deployment spec 7.1).
"""

from __future__ import annotations

import base64
import hashlib
import os
from typing import TYPE_CHECKING

from gpubox.escape import ascii_name
from gpubox.ids import content_hash
from gpubox.ship.leases import BLOB_KINDS

if TYPE_CHECKING:
    from pathlib import Path

    from gpubox.config import AppConfig
    from gpubox.targets.base import TargetPlan

TARGET_FIELDS = (
    "account",
    "region",
    "context",
    "cluster_arn",
    "cluster_server",
    "cluster_ca_sha256",
    "namespace",
    "ship_mode",
    "hyperpod_arn",  # M4c ruling 41: the HyperPod cluster that orchestrates the EKS cluster, when one does
)
HASHED = (
    "v",
    "deployment",
    "command",
    "target",
    *TARGET_FIELDS,
    "model",
    "revision",
    "template",
    "instance_type",
    "price_per_hour",
    "wake",
    "warm_s",
    "idle",
    "app_dir",
    "requests",
    "smoke",
    "contract",
    "quality_risk",  # the [engine_args] risks the human accepts (Task 10); `engine` and `selection` describe the rest
    "benchmark",  # recommend --benchmark: what it runs on, its caps and its bound (bench.plan_benchmark)
    "purge",  # down --purge of a training run: its outputs go too (M1c Task 10)
    "gate",  # deploy --from-run: the run's eval gate verdict, which the person approves (R9; Task 11a)
    "token_price",  # Bedrock's per-1K rates or unknown, which the card shows (B6)
    "hub_access",  # a gated or private repo's gating, privacy and licence, which the card shows (M2b)
    "per_instance",  # copies one instance runs, written only above 1 (fill the node): the requests' counts are in it
    "hold_s",  # [scale] hold or start --hold, written only when set: the hold's end (apply.idle_from_at)
    "idle_after_s",  # [scale] idle_after, written only when set: the idle alarm's periods are in the requests
    "models",  # part D's [models], written only when set: each model's slot, smoke and contract
)
ACTIONS = ("create", "update", "delete", "none")
BROWSER_FIELDS = (
    "deployment",
    "command",
    "plan_hash",
    "target",
    "account",
    "region",
    "context",
    "cluster_arn",
    "namespace",
    "instance_type",
    "price_per_hour",
    "idle_tail",
    "warnings",
    "smoke",
)  # no task, engine, selection, quality risk or contract: the page draws only the card (ConsentView.card, escaped), whose
# engine section shows them (card.lines.EngineCard; merge review consent-3)


SMOKE_HEADERS = ("content_type", "accept", "custom_attributes")


def smoke_digest(req: dict) -> dict:
    """The smoke request as the plan hash covers it (N2): the headers, and the size and sha256 of the body's own
    bytes. It reads `body_base64` only (a missing one is the empty body the apply would send) and never trusts a
    `bytes` or `sha256` the record carries, so a body swapped for its summary can't keep the hash."""
    body = base64.b64decode(req.get("body_base64", ""))
    return {
        **{k: req[k] for k in SMOKE_HEADERS if k in req},
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }


def smoke_summary(req: dict) -> dict:
    """The smoke request as plan, `plan --json` and both consent surfaces show it: smoke_digest, never the body (an
    `[invoke] example` may be a 6 MiB image). For display only, a summary passes through as it is."""
    if "body_base64" not in req:
        return {k: req[k] for k in (*SMOKE_HEADERS, "bytes", "sha256") if k in req}
    return smoke_digest(req)


# Shared blobs in the hash (worker's ruling, 2026-10-16, docs/product-decisions.md): a content-addressed weights prefix
# or bundle is shared by every deployment of the same model and code, so whether a render creates it or reuses it is
# the bucket's state at that moment, not what the person approves. Its kind, name (the destination, by its digest),
# request (files, oids, sizes, lease) and a delete stay hashed; `create` and `none` hash as one value.
SHARED_BLOBS = BLOB_KINDS
STAGED_EITHER_WAY = ("create", "none")
BLOB_HASHED_ACTION = "create-or-reuse"


def hashed_requests(reqs):
    """A plan's requests as plan_hash covers them (pure): each shared blob's `create` or `none` made one value, so two
    pending plans of one model stay valid when one of them stages the blob. What an apply runs is always the approving
    process's own fresh render, which re-reads the bucket, never a record (consent.rendered, aws.approve_operator),
    and blobs.blob_step uploads a planned `create` and re-checks a planned `none`. The plan and its card keep the
    render's action, which they show. Anything that isn't a list of requests passes through unchanged."""
    if not isinstance(reqs, list):
        return reqs
    return [
        {**r, "action": BLOB_HASHED_ACTION}
        if isinstance(r, dict) and r.get("kind") in SHARED_BLOBS and r.get("action") in STAGED_EITHER_WAY
        else r
        for r in reqs
    ]


def _hashed(doc: dict, k: str):
    if k == "smoke":
        return smoke_digest(doc[k])
    return hashed_requests(doc[k]) if k == "requests" else doc[k]


def plan_hash(doc: dict) -> str:
    return content_hash({k: _hashed(doc, k) for k in HASHED if k in doc})


def resource(req: dict) -> dict:
    """A request as the plan's `resources` list it: kind, name, action, and its `step` (start's hold and release,
    which are updates like any other) when it has one (R3), and `wakes` on a deploy's hold that brings a copy up (it
    found 0 copies: render._reconcile, fix 6 review M1), which the card says, and a log group's `retention_days`."""
    return {k: req[k] for k in ("kind", "name", "action", "step", "wakes", "retention_days") if k in req}


def build_plan(
    *,
    command: str,
    app: AppConfig,
    revision_sha: str,
    tp: TargetPlan,
    app_dir: str | Path | None = None,
    access: dict | None = None,
) -> dict:
    """The plan document. `app_dir` is hashed as one absolute, lexically normal path (the CLI resolves --dir first, R6),
    so `--dir ./hero` and the absolute path hash the same, and another checkout path doesn't. `access`: a gated or
    private repo's (detect.hub.access_of), hashed; None leaves the plan as it was."""
    bad = [r for r in tp.requests if r.get("action") not in ACTIONS or not r.get("kind") or not r.get("name")]
    if bad:
        raise ValueError(f"malformed requests: {bad}")
    extra = set(tp.target_fields) - set(TARGET_FIELDS)
    if extra:
        raise ValueError(f"unknown target fields: {sorted(extra)}")
    ascii_name(app.deployment, "deployment ID")  # R167, R-T9: no look-alike names reach the consent view
    for r in tp.requests:
        ascii_name(r["name"], "resource name")
    src = next((r["request"] for r in tp.requests if r["kind"] == "weights" and "Source" in r.get("request", {})), None)
    doc = {
        "v": 1,
        "deployment": app.deployment,
        "command": command,
        "target": app.target,
        **tp.target_fields,
        "model": app.model,
        "revision": revision_sha,
        "template": app.template,
        # the task plan chose (Task 10), else gpubox.toml's: a hint, not hashed (the contract carries it, hashed)
        **({"task": tp.selection["task"]} if tp.selection else ({"task": app.task} if app.task else {})),
        "resources": [resource(r) for r in tp.requests],
        "instance_type": tp.instance_type,
        "price_per_hour": tp.price_per_hour,
        "idle_tail": tp.idle_tail,
        "quota_checks": list(tp.quota_checks),
        "warnings": list(tp.warnings),
        "excluded": list(tp.excluded),  # commit 4135ac1: what the bundle left out; shown, never hashed
        "wake": tp.wake,
        "warm_s": tp.warm_s,
        "idle": app.idle,  # "off": an always-warm copy, the one start wake with no window (N1); hashed with it
        **({"purge": True} if app.purge else {}),  # only when set: every other plan hashes as before
        "app_dir": None if app_dir is None else os.path.abspath(app_dir),  # noqa: PTH100  lexical: never re-resolved
        "requests": list(tp.requests),
        **({"smoke": dict(tp.smoke)} if tp.smoke is not None else {}),
        **({"contract": dict(tp.contract)} if tp.contract is not None else {}),
        **({"engine": dict(tp.engine)} if tp.engine else {}),
        **({"selection": dict(tp.selection)} if tp.selection else {}),
        **({"quality_risk": list(tp.quality_risk)} if tp.quality_risk else {}),
        **({"benchmark": dict(tp.benchmark)} if tp.benchmark else {}),
        **({"gate": dict(tp.gate)} if tp.gate else {}),
        **({"token_price": tp.token_price} if tp.token_price is not None else {}),
        **({"per_instance": tp.per_instance} if tp.per_instance > 1 else {}),
        **({"hold_s": tp.hold_s} if tp.hold_s else {}),
        **({"idle_after_s": tp.idle_after_s} if tp.idle_after_s else {}),
        **({"models": [dict(m) for m in tp.models]} if tp.models else {}),
        **({"hub_access": dict(access)} if access else {}),
        # where a folder's or S3 prefix's weights come from (its request, hashed, carries it): plan prints it
        **(
            {
                "weights_source": {
                    "where": src["Source"],
                    "bytes": sum(int(n or 0) for n in src["Sizes"].values()),
                    **({"left_out": left} if (left := src.get("SourceFiles", 0) - len(src["Files"])) > 0 else {}),
                    **({"region": src["SourceRegion"]} if src.get("SourceRegion") else {}),
                    **({"keys": list(src["SourceKeys"])} if src.get("SourceKeys") else {}),
                }
            }
            if src
            else {}
        ),
        **({"recommendation": dict(tp.recommendation)} if tp.recommendation else {}),
        **({"recommendation_note": tp.recommendation_note} if tp.recommendation_note else {}),
        **({"alternatives": list(tp.alternatives)} if tp.alternatives else {}),
        **({"deps": dict(tp.deps)} if tp.deps else {}),
    }
    doc["plan_hash"] = plan_hash(doc)
    return doc


def public_view(doc: dict) -> dict:
    """The `plan --json` document: everything but the raw request bodies and the smoke body (those live in the
    pending plan); the smoke request as its summary."""
    out = {k: v for k, v in doc.items() if k != "requests"}
    if "smoke" in out:
        out["smoke"] = smoke_summary(out["smoke"])
    if "models" in out:
        out["models"] = [{**m, "smoke": smoke_summary(m["smoke"])} for m in out["models"]]
    return out


def browser_view(doc: dict) -> dict:
    """What the consent page's item carries beside its card (spec section 6): where, what it costs, the warnings and
    the smoke request's summary. No names, no requests; what kind it is (task, engine, routes) is the card's."""
    out = {k: doc[k] for k in BROWSER_FIELDS if k in doc}
    if "smoke" in out:
        out["smoke"] = smoke_summary(out["smoke"])
    out["resources"] = [{k: r[k] for k in ("kind", "action", "step") if k in r} for r in doc["resources"]]
    return out

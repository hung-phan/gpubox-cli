"""Shared, content-addressed S3 blobs (weights prefixes, bundles, model prefixes, datasets) every target stages and
`down` removes: the lease before a stage or a reuse, the shared-blob holder rule, and the deletes (spec section 4,
Teardown; final review item 1)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.phases import FIX
from gpubox.ship import leases, sources, weights
from gpubox.ship.weights import MANIFEST
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker.resources import is_gone

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from gpubox.events import PhaseDetail
    from gpubox.ledger import Ledger

UPLOAD, REUSE = "upload", "reuse"  # blob_step's answers
HELD_REASON = "a gpubox deployment leased it while down ran"


def still_there(kind: str, present: bool) -> None:
    """A reused (`none`) weights prefix or bundle is checked again once its lease is written: another deployment's
    `down` may have removed it after the approval's re-render, and a Model on a missing blob would bill while its IC
    fails to load. Stop before any Model is created instead."""
    if not present:
        what = {
            "weights": "staged weights",
            "bundle": "code bundle",
            "model-dir": "model prefix",
            "dataset": "training data",
        }[kind]
        raise GpuboxError(
            "preflight",
            "plan-changed",
            f"the shared {what} this plan reuses was removed after the plan was approved",
            "plan again and approve the new plan (it stages it again)",
        )


def blob_step(kind: str, action: str, present: Callable[[], bool]) -> str:
    """What the apply does with one shared, content-addressed blob (a weights prefix or a bundle) of the approved plan.
    Its action is the approving process's render (consent.rendered, aws.approve_operator), never the filed
    record's, and the plan hash doesn't bind it (plan.hashed_requests: a blob's create or reuse is the bucket's state,
    not what the person approves), so it may be minutes old. Neither answer skips an upload the bucket needs now: a
    planned `create` uploads without asking (UPLOAD; staging reuses a complete prefix by its manifest's verdict, and
    the bundle's IfNoneMatch PUT reuses the key), and a planned `none` asks `present` once its lease is written and
    reuses it (REUSE), or refuses plan-changed before any Model when another deployment's `down` removed it
    (still_there)."""
    if action == "create":
        return UPLOAD
    still_there(kind, present())
    return REUSE


def stage_one(r: dict, plan: dict, *, s3, ledger: Ledger, target: str | None = None) -> PhaseDetail:
    """One weights request: recorded, leased (`target`: the lease body's, M4b ruling 36), then staged or reused; the
    phase detail. EKS's S3 mode stages through it too (targets/eks/workload.stage)."""
    q = r["request"]
    ledger.append("blob", bucket=q["Bucket"], prefix=q["Prefix"], content_hash=q["Revision"], role="weights")
    # The lease goes before staging or reusing (a resume re-PUTs it), so another down keeps the blob.
    leases.LeaseStore(s3, q["Bucket"]).put(q["Lease"], plan["deployment"], plan["plan_hash"], target=target)
    # planned as reused: it must still be there; planned or not, stage() then reads the bucket's own state
    blob_step("weights", r["action"], lambda q=q: weights.staged(s3, q["Bucket"], q["Prefix"]))
    # Each file against the Hub oid the plan pinned (G10; no `Oids` key fails closed). A staged prefix is reused
    # only when its manifest records those very pins, staged again when it records none (staged before
    # pinning), and refused when one differs (M5, weights.reuse_verdict). Staged file by file under
    # ~/.gpubox/staging, each refused before its download when the disk can't take it (its Hub size, `Sizes`).
    return weights.stage(
        s3,
        bucket=q["Bucket"],
        prefix=q["Prefix"],
        repo=q["Repo"],
        sha=q["Revision"],
        files=q["Files"],
        oids=q["Oids"],
        sizes=q.get("Sizes"),  # every render since 2026-10-16 has them; a library caller may not
        # a folder or an S3 prefix (ship.sources): uploaded from there, or copied inside S3 with the apply's own client
        source=sources.source_of(q["Source"], s3=s3, region=plan.get("region") or "") if q.get("Source") else None,
    )


def release_prefixes(plan: dict, out: PhaseDetail, *, aws, ledger: Ledger, reconnect=None) -> list[dict]:
    """After a deploy that serves: run exactly the plan's approved release requests (earlier model prefixes of this
    deployment, a full copy of the weights each) through down's holder rule, with the apply's session and then the
    reconnect one (teardown.run_release). Counts go in the `ready` event's detail (`out`); the prefixes, kept or left
    and why, are returned as the result's warnings. A prefix left is storage only: the next deploy's plan renders its
    release again, and `gpubox down` removes it."""
    from gpubox.targets.sagemaker import teardown

    try:
        got = teardown.run_release(plan, [lambda: aws, *([reconnect] if reconnect is not None else [])])
    except Exception as e:  # the deploy serves: a release that crashed is left and named, never a failure
        got = {
            "removed": [],
            "kept": [],
            "left": [{"name": r["name"], "why": scrub(str(e))} for r in teardown.release_requests(plan)],
        }
    teardown.record_release(ledger, got, teardown.release_requests(plan))
    if got["removed"] or got["kept"] or got["left"]:
        out.update(released=len(got["removed"]), kept=len(got["kept"]), left=len(got["left"]))
    return [{"code": "release-kept", "message": f"{k['name']} was kept: {k['reason']}"} for k in got["kept"]] + [
        {
            "code": "release-left",
            "message": f"{x['name']} was not removed ({x['why']}); it stays as stored weights until the next deploy "
            "or `gpubox down` removes it",
        }
        for x in got["left"]
    ]


def blob_request(role: str, bucket: str, prefix: str, dep: str | None = None) -> dict:
    """One weights prefix or bundle to delete. With `dep`, the request carries that deployment's own lease, which
    `down` deletes first (so consent covers the lease delete too)."""
    return {
        "kind": role,
        "name": f"s3://{bucket}/{prefix}",
        "action": "delete",
        "api": "s3:DeleteObjects",
        "request": {"Bucket": bucket, "Prefix": prefix, **({"Lease": leases.lease_key(prefix, dep)} if dep else {})},
    }


def uses(blob: str, ref: str) -> bool:
    """Whether an S3 reference reads a blob: a reference inside the blob's prefix, or an S3Prefix that covers it."""
    return bool(ref) and (ref.startswith(blob) or blob.startswith(ref))


def keep_reason(models: list[str], live: list[str]) -> str:
    """Why `down` keeps a blob, naming its holders: gpubox Model and deployment names, never ARNs or account IDs."""
    parts = [f"the gpubox Model {m} uses it" for m in models]
    parts += [f"gpubox deployment {d} holds a lease on it" for d in live]
    return "; ".join(parts)


def split_blobs(
    blobs: list[dict],
    models: dict[str, set[str]],
    held: dict[str, list[tuple[str, datetime]]],
    dep: str,
    now: datetime,
    pinned: dict[str, frozenset[str]] | None = None,
) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    """The shared-blob rule (pure): keep a blob while another gpubox-* Model in the account and region references
    it, or another deployment holds a live lease on it (ship.leases.holders: this deployment's own lease never
    counts). `models` maps each listed Model to its S3 references, `held` each blob's name to its leases, `pinned`
    each blob's name to its EKS holders (never stale). Returns (drop, keep with a reason naming the holders, the stale
    leases to delete per blob name)."""
    drop, keep, stale = [], [], {}
    for b in blobs:
        users = sorted(m for m, refs in models.items() if any(uses(b["name"], ref) for ref in refs))
        live, old = leases.holders(
            held.get(b["name"], []), models, dep, now, (pinned or {}).get(b["name"], frozenset())
        )
        if old:
            stale[b["name"]] = old
        if users or live:
            keep.append({**b, "reason": keep_reason(users, live)})
        else:
            drop.append(b)
    return drop, keep, stale


def refs_of(d: dict) -> set[str]:
    """Every S3 URI one DescribeModel answer (or CreateModel request) references."""
    refs: set[str] = set()
    for c in [d.get("PrimaryContainer") or {}, *d.get("Containers", [])]:
        uri = c.get("ModelDataSource", {}).get("S3DataSource", {}).get("S3Uri")
        refs.update(u for u in (uri, c.get("ModelDataUrl")) if u)
        refs.update(a["S3DataSource"]["S3Uri"] for a in c.get("AdditionalModelDataSources", []))
    return refs


def named_refs(described: Iterable[dict | ClientError]) -> dict[str, set[str]]:
    """Each listed Model's S3 references, by name, from its DescribeModel answer or its ClientError (pure). A Model
    removed while gpubox listed (is_gone) is skipped. Any other error (AccessDenied, throttling) is raised: a Model
    gpubox couldn't read may still use the weights, so `down` stops rather than delete them (fail closed)."""
    out: dict[str, set[str]] = {}
    for d in described:
        if isinstance(d, ClientError):
            if is_gone(d):
                continue
            raise d
        out[d["ModelName"]] = refs_of(d)
    return out


def other_models(aws) -> dict[str, set[str]]:
    """Every gpubox-* Model in the account and region, with what it references. NameContains also matches
    `x-gpubox-y`, so a name that doesn't start with gpubox- is skipped before any Describe (the operator role may
    describe gpubox-* Models only). This deployment's own Models are deleted before its blobs, so what's left is other
    deployments' (and spikes')."""
    sm = aws.client("sagemaker")

    def described() -> Iterator[dict | ClientError]:
        for page in sm.get_paginator("list_models").paginate(NameContains="gpubox-"):
            for m in page["Models"]:
                if m["ModelName"].startswith("gpubox-"):
                    try:
                        yield sm.describe_model(ModelName=m["ModelName"])
                    except ClientError as e:
                        yield e

    return named_refs(described())


def blob_batches(req: dict, keys: list[str]) -> list[list[str]]:
    """The DeleteObjects batches for one blob (pure): a bundle is its own key only (never a sibling that shares the
    prefix), and a weights or model prefix loses its manifest in a call of its own before the rest, so a half-removed
    prefix never looks complete. At most 1000 keys per call (the DeleteObjects limit)."""
    if req["kind"] == "bundle":
        keys = [k for k in keys if k == req["request"]["Prefix"]]
    # a model prefix or dataset holds the app's own files at its root: only its root manifest goes first
    root = req["request"]["Prefix"] + MANIFEST if req["kind"] in {"model-dir", "dataset"} else None
    is_manifest = (lambda k: k == root) if root else (lambda k: k.endswith(MANIFEST))
    first = [k for k in keys if is_manifest(k)]
    rest = [k for k in keys if not is_manifest(k)]
    return [batch[i : i + 1000] for batch in (first, rest) for i in range(0, len(batch), 1000)]


def delete_blob(s3, req: dict, still_free: Callable[[], bool] | None = None) -> str:
    """Delete one bundle or weights prefix (blob_batches): "deleted", "absent" (nothing was there), or "held" when
    `still_free` says a lease appeared once the manifest was gone (the rest stays, and the new holder's re-check or
    restage sees no manifest, so nobody reuses a half-removed prefix)."""
    bucket, prefix = req["request"]["Bucket"], req["request"]["Prefix"]
    keys = [
        o["Key"]
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for o in page.get("Contents", [])
    ]
    batches = blob_batches(req, keys)
    for i, batch in enumerate(batches):
        if i == 1 and still_free is not None and not still_free():
            return "held"
        out = s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True})
        if out.get("Errors"):
            e = out["Errors"][0]
            raise GpuboxError(
                "teardown",
                e.get("Code", "s3-delete"),
                scrub(f"the {req['kind']} object {e.get('Key')} wasn't deleted: {e.get('Message')}"),
                FIX["teardown"],
            )
    return "deleted" if batches else "absent"


def down_blobs(
    aws,
    dep: str,
    blobs: list[dict],
    models: dict[str, set[str]] | None = None,
    *,
    delete_stale: bool = True,
    held_reason: str = HELD_REASON,
) -> tuple[list[dict], list[dict]]:
    """The S3 step of `down` (final review item 1): for each ledger blob, delete this deployment's own lease first
    (so two concurrent downs converge), list the blob's leases, then keep it while another live lease or gpubox-*
    Model holds it (split_blobs, from one Model listing). Stale leases are deleted; a blob goes only when no holder
    is left. Returns (removed, kept)."""
    s3, now = aws.client("s3"), datetime.now(timezone.utc)
    models = other_models(aws) if models is None else models
    held, pinned = {}, {}
    for b in blobs:
        bucket, key = b["request"]["Bucket"], b["request"]["Prefix"]
        store = leases.LeaseStore(s3, bucket)
        store.delete(leases.lease_key(key, dep))
        held[b["name"]] = store.listed(key)
        # M4b ruling 36: only a lease it would call stale has its body read, and an EKS deployment's never is
        pinned[b["name"]] = store.eks_held(key, leases.holders(held[b["name"]], models, dep, now)[1])
    drop, keep, stale = split_blobs(blobs, models, held, dep, now, pinned)
    for b in blobs if delete_stale else []:  # a deploy's release deletes only the leases its plan rendered
        for holder in stale.get(b["name"], []):
            leases.LeaseStore(s3, b["request"]["Bucket"]).delete(leases.lease_key(b["request"]["Prefix"], holder))
    removed, kept = [], [{"kind": b["kind"], "name": b["name"], "reason": b["reason"]} for b in keep]
    for b in drop:
        bucket, key = b["request"]["Bucket"], b["request"]["Prefix"]

        def free(bucket=bucket, key=key, eks=pinned[b["name"]]) -> bool:
            return not leases.holders(leases.LeaseStore(s3, bucket).listed(key), models, dep, now, eks)[0]

        outcome = delete_blob(s3, b, free)
        if outcome == "deleted":
            removed.append({"kind": b["kind"], "name": b["name"]})
        elif outcome == "held":
            kept.append({"kind": b["kind"], "name": b["name"], "reason": held_reason})
    return removed, kept

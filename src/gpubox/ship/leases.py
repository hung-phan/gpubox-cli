"""Per-deployment leases on the shared, content-addressed blobs (final review item 1).

Two deployments of one model and revision share `weights/<org>--<name>/<sha>/`, and an unedited app shares
`bundles/<sha256>.tar.gz`; a v 3 Ray app's whole model prefix `bundles/models/<digest>/` is one too. A deployment that staged or reused a blob writes a lease before it goes on, and `down`
deletes a blob only when no other live lease and no other gpubox-* Model holds it, so a deployment that has no Model
yet can't lose its weights to another deployment's `down`.

A lease is `leases/<blob key>/<deployment>` with the JSON body `{v, deployment, plan_hash}` (an EKS deployment's adds
`"target": "eks"`: M4b ruling 36), and S3's LastModified is its clock. It never lives under the blob's own prefix: the weights channel is an S3Prefix that SageMaker mounts
into the container, and `down` lists and deletes a weights prefix whole.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

LEASES = "leases/"
# content-addressed and shared: consent hashes their create-or-reuse as one value, down keeps them while another lease lives
BLOB_KINDS = ("weights", "bundle", "model-dir", "dataset")
STALE = timedelta(hours=24)  # older, with no gpubox-<holder>-* Model, a lease is stale and `down` deletes it


def lease_prefix(blob_key: str) -> str:
    """Where every lease on one blob lives: `leases/<blob key>/`."""
    return f"{LEASES}{blob_key.rstrip('/')}/"


def lease_key(blob_key: str, dep: str) -> str:
    return lease_prefix(blob_key) + dep


def holder(key: str) -> str:
    """The deployment a lease key names (its last path segment)."""
    return key.rsplit("/", 1)[-1]


def body(dep: str, plan_hash: str, *, target: str | None = None) -> bytes:
    doc = {"v": 1, "deployment": dep, "plan_hash": plan_hash, **({"target": target} if target else {})}
    return json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()


@dataclass(frozen=True)
class LeaseStore:
    """The leases in one bucket, through one S3 client."""

    s3: Any  # a boto3 S3 client
    bucket: str

    def put(self, key: str, dep: str, plan_hash: str, *, target: str | None = None) -> None:
        """Write (or refresh) this deployment's lease: a plain PutObject, so a resume re-PUTs it and LastModified
        moves."""
        self.s3.put_object(
            Bucket=self.bucket, Key=key, Body=body(dep, plan_hash, target=target), ContentType="application/json"
        )

    def eks_held(self, blob_key: str, deps: Iterable[str]) -> frozenset[str]:
        """Which of these holders' leases on one blob are an EKS deployment's (M4b ruling 36), read from their bodies:
        a lease gone since, or a body that isn't gpubox's JSON, is none."""
        from botocore.exceptions import ClientError  # lazy: plan.py imports this module, and gpubox ui stays free of it

        out = set()
        for dep in deps:
            try:
                doc = json.loads(self.s3.get_object(Bucket=self.bucket, Key=lease_key(blob_key, dep))["Body"].read())
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") not in {"NoSuchKey", "404"}:
                    raise
                continue
            except ValueError:
                continue
            if isinstance(doc, dict) and doc.get("target") == "eks":
                out.add(dep)
        return frozenset(out)

    def listed(self, blob_key: str) -> list[tuple[str, datetime]]:
        """Every lease on one blob, as (deployment, LastModified)."""
        return [
            (holder(o["Key"]), o["LastModified"])
            for page in self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=lease_prefix(blob_key)
            )
            for o in page.get("Contents", [])
        ]

    def delete(self, key: str) -> None:
        # S3 answers a missing key with success: a repeat is harmless
        self.s3.delete_object(Bucket=self.bucket, Key=key)


def has_model(dep: str, models: Iterable[str]) -> bool:
    """Whether any gpubox-<dep>-* Model exists (never one of a deployment whose ID only starts the same way)."""
    return any(m.startswith(f"gpubox-{dep}-") for m in models)


def holders(
    found: Iterable[tuple[str, datetime]],
    models: Iterable[str],
    own: str,
    now: datetime,
    pinned: frozenset[str] = frozenset(),
) -> tuple[list[str], list[str]]:
    """(live, stale) holders among one blob's leases (pure). This deployment's own lease never counts. A lease is
    stale only when it is older than 24 h AND the same Model listing finds no gpubox-<holder>-* Model; S3's state
    decides, never the local index or ledger, which can't see other hosts. `pinned` (eks_held: an EKS deployment's,
    which has no Model and re-copies the blob at every wake) is never stale."""
    names = list(models)
    live, stale = [], []
    for dep, modified in found:
        if dep == own:
            continue
        (stale if now - modified > STALE and dep not in pinned and not has_model(dep, names) else live).append(dep)
    return sorted(set(live)), sorted(set(stale))

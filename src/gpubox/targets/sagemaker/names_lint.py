"""Exact names for `down` plans (P6 design 5.4 step 2, R-X1). IDs are `<slug>-<6 hex>` and a slug may hold `-`, so
`gpubox-<id>-*` would also match a deployment whose ID starts with this one's whole ID, which an agent can create on
purpose. Only these names pass: gpubox-<id> (endpoint, IC), gpubox-<id>-<8 hex> (Model, endpoint config),
inference-component/gpubox-<id> (scalable target), -tt, -guard, -wake and -idle (policies), -wake-alarm and
-idle-alarm, the two warm-window actions
(R374) and -idle-from (the hold's end at the idle tail, 2026-10-17), the two log groups, a training run's jobs
(gpubox-<id>-<8 hex>), each job's streams and trial component, and its outputs (runs/<id>/), and blobs under gpubox's
own prefixes in this account's gpubox bucket, whose lease is this deployment's. Each request must also be exactly
the delete gpubox renders for its name: apply runs an entry's `api` with its `request`, so an own name over another
call, or a blob delete with a wider prefix, would still reach another deployment's resources. Pure: no AWS call."""

from __future__ import annotations

import os
import re
from pathlib import Path

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ship.leases import lease_key
from gpubox.targets.sagemaker import render

# gpubox-<id>-<hash8> (ids.model_name: a model, an endpoint config and a training job), and what
# down derives from a job's name: its streams (the job's name) and its trial component (<job>-aws-training-job)
HASHED = ("model", "endpoint-config", "training-job")
OF_JOB = {"log-streams": "", "trial-component": render.TRIAL_SUFFIX}
BLOB_KEYS = {
    # One whole weights prefix (render.weights_prefix: weights/<org>--<name>/<40-hex sha>/, or <sha>-nocode/ for a
    # vLLM or TEI deploy's code-free staging, R53; either may end in -files-<16 hex>, a model_files selection's own
    # prefix) or one bundle, never a parent prefix: down lists and deletes a
    # weights prefix whole.
    "weights": re.compile(
        rf"weights/[A-Za-z0-9._-]+--[A-Za-z0-9._-]+/[0-9a-f]{{40}}(?:{re.escape(render.CODE_FREE)})?"
        rf"(?:{re.escape(render.FILES_TAG)}[0-9a-f]{{16}})?/"
    ),
    "bundle": re.compile(r"bundles/[0-9a-f]{64}\.tar\.gz"),
    # one whole model prefix (ship.model_dir.prefix), or an EKS deployment's own copy (bundles/eks/<id>/<digest>/)
    "model-dir": re.compile(r"bundles/(?:models|eks/[a-z0-9][a-z0-9-]*)/[0-9a-f]{64}/"),
    # one whole training-data prefix (ship.dataset.Dataset.prefix), or an EKS run's in its own bundles/eks/<id>/
    "dataset": re.compile(r"(?:datasets|bundles/eks/[a-z0-9][a-z0-9-]*)/[0-9a-f]{64}/"),
}


def exact(dep: str) -> set[tuple[str, str]]:
    """Every fixed (kind, name) a `down` of a single-model `dep` may delete. Models and endpoint configs have hashed
    names (HASHED)."""
    return render.own_names(dep)


def slots(dep: str) -> set[tuple[str, str]]:
    """A [models] deployment's (part D): each slot's names, gpubox-<dep>-m0 to -m3 (render.own_names)."""
    return set().union(*(render.own_names(dep, s) for s in range(render.SLOTS)))


def _blob(kind: str, bucket: str, key: str, dep: str) -> dict:
    """The delete blobs.blob_request renders for one blob, with this deployment's own lease."""
    return {
        "kind": kind,
        "name": f"s3://{bucket}/{key}",
        "action": "delete",
        "api": "s3:DeleteObjects",
        "request": {"Bucket": bucket, "Prefix": key, "Lease": lease_key(key, dep)},
    }


def _expected(r: dict, dep: str, own: set[tuple[str, str]], bucket: str) -> dict | None:
    """The one delete gpubox renders for this entry's kind and name, or None when the name isn't exactly `dep`'s."""
    kind, name = r.get("kind"), r.get("name")
    if not isinstance(kind, str) or not isinstance(name, str):
        return None
    if kind in BLOB_KEYS:
        key = name.removeprefix(f"s3://{bucket}/")
        if key == name or not BLOB_KEYS[kind].fullmatch(key):
            return None
        if key.startswith("bundles/eks/") and not key.startswith(f"bundles/eks/{dep}/"):  # another deployment's own
            return None
        return _blob(kind, bucket, key, dep)
    if kind in HASHED or kind in OF_JOB:
        suffix = re.escape(OF_JOB.get(kind, ""))
        ok = re.fullmatch(rf"gpubox-{re.escape(dep)}-[0-9a-f]{{8}}{suffix}", name) is not None
    elif kind in {"runs", "jobs"}:  # the deployment's whole output or job prefix, never a wider one
        ok = name == f"s3://{bucket}/{kind}/{dep}/"
    else:
        ok = (kind, name) in own
    return render.delete_request(kind, name) if ok else None


def _shown_path(path: Path) -> str:
    """A state path for a fix line, HOME shown as ~ (state.root() is a realpath, so HOME's realpath counts too)."""
    s = str(path)
    for home in dict.fromkeys((str(Path.home()), os.path.realpath(Path.home()))):
        if s.startswith(home + os.sep):
            return shown("~" + s[len(home) :])
    return shown(s)


def _foreign(dep: str, kind: object, name: object) -> GpuboxError:
    """A name that isn't one of `dep`'s, or a ledger record gpubox can't delete (teardown.delete_entry's call-less
    entry): either way the record is in the ledger, so the fix points there (running down again would refuse again)."""
    return GpuboxError(
        "preflight",
        "foreign-resource",
        "this down plan names a resource that isn't exactly one of this deployment's own, so nothing was deleted",
        f"the ledger '{_shown_path(state.ledger_path(dep))}' records the {shown(str(kind))} '{shown(str(name))}', "
        f"which isn't a resource gpubox records for '{shown(dep)}': check what wrote that record, remove it if the "
        "resource isn't this deployment's, then run gpubox down again",
    )


def _changed(dep: str, kind: str, name: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "foreign-resource",
        "this down plan holds a request that isn't the delete gpubox makes for its name, so nothing was deleted",
        f"the {shown(kind)} request for '{shown(name)}' in the down plan for '{shown(dep)}' changed after gpubox "
        "rendered it: run gpubox down again and approve the fresh plan",
    )


def check(reqs: list[dict], dep: str, *, account: str, region: str) -> None:
    """Refuse the plan (preflight/foreign-resource) unless every request is exactly the delete gpubox renders for one
    of `dep`'s own names. `account` and `region` are the plan's: its gpubox bucket is gpubox-<account>-<region>."""
    own, bucket = exact(dep) | slots(dep), f"gpubox-{account}-{region}"
    for r in reqs:
        want = _expected(r, dep, own, bucket)
        if want is None or not r.get("api"):  # no call: a record gpubox never writes (teardown.delete_entry)
            raise _foreign(dep, r.get("kind"), r.get("name"))
        if r != want:
            raise _changed(dep, r["kind"], r["name"])

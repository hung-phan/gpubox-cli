"""~/.gpubox/ (interfaces doc 5.4): private directories, the deployments index, deployment resolution."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox import capped
from gpubox.config import APP_FILE, load_app_if_present
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


def root() -> Path:
    return Path.home() / ".gpubox"


def _private_dir(p: Path) -> Path:
    # audit 2026-11-17 said to refuse a linked folder here, and that was WRONG for this layer: a person may link
    # ~/.gpubox, or the cache and staging folders, onto a bigger disk, and consent._deployments() follows the links
    # above `deployments` on purpose. Refusing them here would have broken both, and it broke the two tests that pin
    # that policy. What must not be followed is a link BELOW the state root, and safe_read.open_dir already walks
    # those one no-follow level at a time, which is what consent.py uses.
    p.mkdir(mode=0o700, exist_ok=True)
    p.chmod(0o700)
    return p


def ensure_root() -> Path:
    return _private_dir(root())


def deps_cache_dir() -> Path:
    """~/.gpubox/cache/deps, made private (0700) with its parent: the vendored deps artifacts (ship.deps.keep)."""
    return _private_dir(_private_dir(ensure_root() / "cache") / "deps")


def infra_cache_dir() -> Path:
    """~/.gpubox/cache/infra, made private (0700) with its parent: the cluster synth's npm packages and its work dirs."""
    return _private_dir(_private_dir(ensure_root() / "cache") / "infra")


def rates_cache_dir() -> Path:
    """~/.gpubox/cache/rates, made private (0700) with its parent: a region's AWS Price List reads (allowlist.ensure_rates)."""
    return _private_dir(_private_dir(ensure_root() / "cache") / "rates")


def staging_path() -> Path:
    """Where weights are staged on this machine (ship.weights.staging_run), as a path only: nothing is made."""
    return root() / "staging"


def staging_dir() -> Path:
    """~/.gpubox/staging, made private (0700): one directory per staging run, each removed when its run ends. On
    disk under the gpubox home, never the temp directory, which can be a RAM tmpfs (2026-10-16)."""
    ensure_root()
    return _private_dir(staging_path())


def dep_dir(dep: str) -> Path:
    deployments = _private_dir(ensure_root() / "deployments")
    return _private_dir(deployments / dep)


def events_path(dep: str) -> Path:
    return dep_dir(dep) / "events.ndjson"


def ledger_path(dep: str) -> Path:
    return dep_dir(dep) / "ledger.ndjson"


def pending_dir(dep: str) -> Path:
    return _private_dir(dep_dir(dep) / "pending")


def lock_path(dep: str) -> Path:
    return dep_dir(dep) / "lock"


def plan_path(dep: str) -> Path:
    """The last approved plan (interfaces 5.4)."""
    return dep_dir(dep) / "plan.json"


def kubeconfig_path() -> Path:
    """gpubox's own kubeconfig: one entry per gpubox-made HyperPod cluster (M4d ruling 56); ~/.kube/config is never
    written."""
    return root() / "kubeconfig"


def cluster_spec_path(dep: str) -> Path:
    """A gpubox-made HyperPod cluster's inputs (M4d ruling 50), its gpubox.toml."""
    return dep_dir(dep) / "cluster.json"


def receipt_path(dep: str) -> Path:
    return dep_dir(dep) / "receipt.json"


def benchmark_path(dep: str) -> Path:
    """The last `recommend --benchmark` run (bench.save), which plain recommend shows (bench.last_run)."""
    return dep_dir(dep) / "benchmark.json"


PLAN_CAP = 16 << 20  # a plan holds a smoke body of up to 6 MiB, base64 (8 MiB), and room for the rest


def deployed_path(dep: str) -> Path:
    """deployments/<id>/deployed.json (Task 17 review M-6): the last deploy's bundle request, which plan.json loses to
    a stop or a start, so the next deploy's consent card still diffs its code."""
    return dep_dir(dep) / "deployed.json"


def _read_json(p: Path, cap: int = PLAN_CAP) -> dict | None:
    """A JSON file of gpubox's own, read the way gpubox reads every file it parses (capped.read_small): through no
    link, a regular file only, at most `cap` bytes (M9). None when there is none."""
    if not os.path.lexists(p):
        return None
    return json.loads(capped.read_small(p, cap))


def last_plan(dep: str, cap: int = PLAN_CAP) -> dict | None:
    """The last approved plan (deployments/<id>/plan.json), or None when there is none."""
    return _read_json(root() / "deployments" / dep / "plan.json", cap)


def last_deploy(dep: str) -> dict | None:
    """What deployed_path holds (apply.record_deployed), or None before the first deploy."""
    return _read_json(root() / "deployments" / dep / "deployed.json")


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    Path(tmp).replace(path)


@contextlib.contextmanager
def dir_lock(path: Path) -> Generator[None, None, None]:
    """An exclusive flock on a directory fd. It serializes read-modify-write of the files in it."""
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def load_index() -> dict:
    """Every deployment gpubox knows (~/.gpubox/index.json), read capped and through no link (audit 2026-11-17, so a
    huge or linked index fails with a cause instead of hanging). Only a MISSING file is an empty index.

    Anything else that does not hold a `deployments` object is refused, and that distinction is the whole point:
    `update_index` writes back what this returns, so a falsy read treated as "no index yet" would replace every
    deployment the person has with the one entry being added. One odd read would lose the lot, silently, and the
    ledgers left behind would keep billing with nothing watching them. A refusal keeps the file as it is."""
    path = root() / "index.json"
    if not os.path.lexists(path):  # no file yet, and only this: the first command to write one makes it
        return {"v": 1, "deployments": {}}
    # not `_read_json(...) is None`: a file holding the text `null` parses to None too, and that must not read as
    # "no index yet" either, for the reason above
    doc = _read_json(path)
    if not isinstance(doc, dict) or not isinstance(doc.get("deployments"), dict):
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"{path} is not a gpubox index (no deployments object)",
            "move that file aside and run gpubox init again; a deployment it listed is still in "
            f"{root() / 'deployments'}, and `gpubox down` needs its entry to find what to delete",
        )
    return doc


def update_index(fn: Callable[[dict], None]) -> dict:
    r = ensure_root()
    with dir_lock(r):
        idx = load_index()
        fn(idx)
        atomic_write_json(r / "index.json", idx)
    return idx


def put_deployment(dep: str, entry: dict) -> None:
    def put(idx: dict) -> None:
        idx["deployments"][dep] = entry

    update_index(put)


def update_deployment(dep: str, **fields) -> None:
    """Merge fields into one index entry under the index lock."""

    def merge(idx: dict) -> None:
        idx["deployments"].setdefault(dep, {}).update(fields)

    update_index(merge)


def get_deployment(dep: str) -> dict | None:
    return load_index()["deployments"].get(dep)


# A record gpubox can forget: one whose deployment is already gone from the cloud. `deleted` is what `down` leaves,
# and `initialized` never reached a cloud resource. Any other state means something may still be running, and its
# record is how `down` finds it, so forgetting it would orphan what it names.
FORGETTABLE = ("deleted", "initialized")


def forgettable(dep: str, row: dict) -> GpuboxError | None:
    """Why `dep` cannot be forgotten, or None (pure). The refusal names `down` because that is the order: take the
    deployment down, which deletes what it made, and then the record is free to go."""
    state = str(row.get("state") or "")
    if state in FORGETTABLE:
        return None
    return GpuboxError(
        "preflight",
        "forget-not-down",
        f"{dep} is {shown(state) if state else 'still deployed'}, so it may still have resources that bill",
        f"run gpubox down -d {dep} first (it deletes what the deployment made), then forget it",
    )


def to_forget(rows: dict[str, dict]) -> list[str]:
    """Every deployment in the index whose record may go (pure): the ones already gone, sorted."""
    return sorted(d for d, r in rows.items() if forgettable(d, r) is None)


def orphan_dirs(rows: dict[str, dict]) -> list[str]:
    """Folders under ~/.gpubox/deployments that no index record names, sorted. Found on a real home 2026-11-18, one
    folder against seven records. Nothing can reach such a folder: every command finds a deployment through the
    index, `down` included, so it is dead weight whatever it holds."""
    where = root() / "deployments"
    if not where.is_dir():
        return []
    return sorted(d.name for d in where.iterdir() if d.is_dir() and d.name not in rows)


def dep_path(dep: str) -> Path:
    """Where a deployment's folder would be, WITHOUT making it (dep_dir creates, which an existence check must not:
    the first version of forget reported removing deployments that never existed, because asking created them)."""
    return root() / "deployments" / dep


def forget(deps: list[str]) -> list[str]:
    """Remove each deployment's index entry and its folder under ~/.gpubox/deployments. Returns what it removed, so
    a record with no folder and a folder with no record both count. The index entry goes first, so an interrupted
    forget leaves a folder with no record rather than a record pointing at nothing."""
    gone: list[str] = []

    def drop(idx: dict) -> None:
        for dep in deps:
            if idx["deployments"].pop(dep, None) is not None or dep_path(dep).exists():
                gone.append(dep)

    update_index(drop)
    for dep in gone:
        shutil.rmtree(dep_path(dep), ignore_errors=True)
    return gone


def no_app_dir(deployment: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "bad-config",
        f"{deployment} has no app directory in the index",
        "run gpubox init <model> --dir <new dir> (--custom for your own app in app/) and plan that directory. A "
        "gpubox.toml copied from another folder, such as an example, keeps that folder's ID: delete it before init",
    )


def resolved(path: Path) -> Path:
    """path.resolve(), classified (review S3): Python 3.10-3.12 raise RuntimeError on a symlink loop (3.13 on returns
    the loop as it is, and the no-follow walks refuse it), and an OSError (a relative path in a working folder that
    was removed) is the person's to fix. Neither is an internal error."""
    try:
        return path.resolve()
    except RuntimeError:  # pragma: no cover  Python 3.10-3.12 only; the suite runs on 3.13+
        raise GpuboxError(
            "preflight",
            "bundle-symlink",
            f"the folder '{shown(str(path))}' is a symlink loop",
            "pass the app directory's real path, or a new directory (gpubox follows no link to an app directory)",
        ) from None
    except OSError as e:
        raise GpuboxError(
            "preflight",
            "bad-app-dir",
            f"the folder '{shown(str(path))}' can't be resolved: {shown(e.strerror or str(e))}",
            "run gpubox from a folder that exists, or pass --dir as an absolute path",
        ) from None


def indexed_app_dir(deployment: str, planned: Path | None = None) -> Path:
    """The app directory the index recorded at init. A plan for any other directory (a copy of the app dir) is
    refused: the bundle would hash the indexed copy's app/, not the code being planned. Both paths are shown escaped:
    a cloned project names its own folders."""
    entry = get_deployment(deployment) or {}
    if not entry.get("app_dir"):
        raise no_app_dir(deployment)
    indexed = Path(entry["app_dir"])
    if planned is not None and resolved(planned) != resolved(indexed):
        raise GpuboxError(
            "preflight",
            "app-dir-moved",
            f"{deployment} was initialized in '{shown(str(indexed))}', but this plan is for '{shown(str(planned))}'",
            "run gpubox init in the new location (or plan from the original directory)",
        )
    return indexed


@dataclass(frozen=True)
class Resolved:
    deployment: str
    app_dir: Path | None


def resolve_deployment(deployment: str | None, directory: Path | None, *, gated: bool) -> Resolved:
    """Interfaces doc section 1: -d, then gpubox.toml in --dir or the cwd, then (read-only only) the only deployment."""
    if deployment:
        entry = get_deployment(deployment)
        if entry is None:
            raise UsageError(f"unknown deployment {deployment}; see gpubox ls")
        return Resolved(deployment, Path(entry["app_dir"]) if entry.get("app_dir") else None)
    toml = (directory or Path.cwd()) / APP_FILE
    found = load_app_if_present(toml)  # a safe read (safe_read.app_file): the project writes gpubox.toml
    if found is not None:
        return Resolved(found.deployment, toml.parent)
    known = sorted(load_index()["deployments"])
    # --dir names a location, so a directory with no gpubox.toml is that directory's problem: never some other
    # deployment of the index. Measured 2026-11-22: `plan --dir <a path that isn't there>` planned the only one
    # instead, naming the path it was given only inside that other app's file paths, and an agent passing an empty
    # --dir would deploy the wrong app. With nothing in the index there is nothing to confuse it with, and "no
    # deployments yet" below is the more useful answer.
    if directory is not None and known:
        where = shown(str(directory))
        missing = f"the folder '{where}' isn't there" if not directory.is_dir() else f"'{where}' has no {APP_FILE}"
        raise UsageError(f"{missing}; run gpubox init --dir '{where}' to make one there, or pass -d <id>")
    if gated:
        raise UsageError("consent-gated commands need -d <id> or a gpubox.toml in --dir or the current directory")
    if len(known) == 1:
        entry = get_deployment(known[0])
        return Resolved(known[0], Path(entry["app_dir"]) if entry.get("app_dir") else None)  # pyrefly: ignore[unsupported-operation, missing-attribute]  known[0] came from the index, so the entry exists
    if not known:
        raise UsageError("no deployments yet; run gpubox init <model-id>")
    raise UsageError("several deployments; pass -d with one of: " + ", ".join(known))

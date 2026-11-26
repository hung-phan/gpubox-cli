"""One S3 prefix per Ray model (Task 15, perf design 8.1): the app's files at its root, the weights under
gpubox-weights/, the vendored deps under gpubox-deps/ and a deploy --from-run's run output under gpubox-run/ (M1c
R19), so the Model has one data source.
Content-addressed by ModelDirSpec.digest(), leased like every shared blob (leases.BLOB_KINDS), and built once: the manifest goes
last with IfNoneMatch, so a half-built prefix is never taken as complete."""

from __future__ import annotations

import contextlib
import io
import json
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

from gpubox.errors import GpuboxError
from gpubox.ids import content_hash
from gpubox.ship.weights import MANIFEST as _WEIGHTS_MANIFEST, conditional_outcome, ship_error

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from gpubox.events import PhaseDetail
    from gpubox.ship.bundle import Bundle

PREFIX = "bundles/models/"  # under bundles/: the session policy's scope (ruling R2)
WEIGHTS, DEPS, MANIFEST = "gpubox-weights", "gpubox-deps", _WEIGHTS_MANIFEST  # "gpubox-manifest.json"
RUN = "gpubox-run"  # deploy --from-run: the training run's output, which the app reads at GPUBOX_RUN
EXTRA = "gpubox-extra"  # [weights.<name>] (part C): each repo under gpubox-extra/<name>/, read at GPUBOX_WEIGHTS_OF
RESERVED = "gpubox-"  # the prefix's own top-level names start with it; app/'s may not (review E-17)
COPIES = 8  # server-side weight copies in flight at once
MISSING = {"404", "NoSuchKey", "NotFound"}


def check_files(files: Iterable[str]) -> None:
    """Refuse an app/ file or directory at the top level whose name starts with gpubox- (pure): the app's files sit at
    the prefix's root beside gpubox-weights/, gpubox-deps/ and the manifest, so one of those names would be overwritten
    or mixed in (gpubox-run/ and gpubox-extra/ too). gpubox_serve/ (the runtime's package) has an underscore and
    passes."""
    for name in sorted({f.split("/", 1)[0] for f in files if f.split("/", 1)[0].startswith(RESERVED)}):
        raise GpuboxError(
            "preflight",
            "bundle-reserved-name",
            f"app/{name} uses a name gpubox keeps for the model's prefix ({WEIGHTS}/, {DEPS}/, {MANIFEST})",
            "rename it: top-level names in app/ that start with gpubox- are gpubox's under the one-prefix layout",
        )


@dataclass(frozen=True)
class ModelDirSpec:
    """What names one model prefix: digest() hashes exactly these. `run`: deploy --from-run's {"prefix", "etags"},
    and `extras`: [weights.<name>]'s {name: {"weights", "oids"}}, each hashed only when given, so every prefix
    without one keeps its digest."""

    bundle_sha256: str
    deps_sha256: str | None
    weights_prefix: str | None
    oids: dict[str, str]
    run: dict | None = None
    extras: dict | None = None

    def digest(self) -> str:
        return content_hash(
            {
                "v": 1,
                "bundle": self.bundle_sha256,
                "deps": self.deps_sha256,
                "weights": self.weights_prefix,
                "oids": dict(sorted(self.oids.items())),
                **({"run": self.run} if self.run else {}),
                **({"extras": self.extras} if self.extras else {}),
            }
        )


def prefix(d: str) -> str:
    return f"{PREFIX}{d}/"


def tar_files(tar: tarfile.TarFile) -> list[str]:
    """The regular files of a tarball, in its order (pure): the only members that become objects."""
    return [m.name for m in tar if m.isfile()]


def bundle_key(root: str, name: str) -> str:
    return root + name


def deps_key(root: str, name: str) -> str:
    return f"{root}{DEPS}/{name}"


def weight_pair(root: str, weights_prefix: str, name: str) -> tuple[str, str]:
    """(the shared staging's key, its copy under the model prefix)."""
    return weights_prefix + name, f"{root}{WEIGHTS}/{name}"


def manifest(digest: str, objects: int) -> bytes:
    return json.dumps({"v": 1, "digest": digest, "objects": objects}, sort_keys=True).encode()


SHARED_OBJECT = re.compile(r"\.so(\.[0-9]+)*$")


def _executable(tar: tarfile.TarFile, label: str = "") -> list[str]:
    return [label + m.name for m in tar if m.isfile() and m.mode & 0o111 and not SHARED_OBJECT.search(m.name)]


def executables(bundle: Bundle, deps_path: Path | None) -> list[str]:
    """Every file of the shipped tree, code then deps (as `gpubox-deps/<name>`), with an exec bit that isn't a shared
    object. S3 keeps no file mode, so under the one prefix they all arrive without +x (the Gzip bundle and deps tarball
    kept it). Read from the tarballs' headers."""
    with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
        out = _executable(tar)
    if deps_path is not None:
        with tarfile.open(deps_path, mode="r:gz") as tar:
            out += _executable(tar, f"{DEPS}/")
    return out


EXEC_SHOWN = 40


def exec_warning(names: list[str]) -> dict | None:
    if not names:
        return None
    from gpubox.escape import shown

    listed = ", ".join(shown(n) for n in names[:EXEC_SHOWN]) + (
        f" and {len(names) - EXEC_SHOWN} more" if len(names) > EXEC_SHOWN else ""
    )
    return {
        "code": "exec-bit-lost",
        "message": f"{len(names)} file(s) have an exec bit and ship without +x under the model's one S3 prefix: "
        f"{listed}. A script your code runs must be run with an explicit interpreter (`python x.py`, `sh x.sh`)",
    }


RUN_CHANGED_FIX = "the run's output changed while gpubox read it: plan again"
RUN_GONE_FIX = (
    "plan again (the run's output is gone if it was purged); if it fails again, check the gpubox role can "
    "read runs/<id>/ (gpubox bootstrap status)"
)  # a real IAM 403 would loop on "plan again"


def run_error(e: ClientError, cls: str) -> GpuboxError | None:
    """A deploy --from-run read or copy of the run's output that S3 refused at the ETag the plan listed (pure): a 412,
    the object changed since (run-changed); a 403 or 404 on the copy's HeadObject, it is gone, as after a down --purge
    between plan and apply (run-gone). None: anything else, which the caller maps as it does every S3 error."""
    code = e.response.get("Error", {}).get("Code", "")
    if code in {"412", "PreconditionFailed"}:
        return GpuboxError(
            cls,
            "run-changed",
            f"S3 refused {e.operation_name} of the run's output: it isn't the version gpubox listed",
            RUN_CHANGED_FIX,
        )
    if e.operation_name == "HeadObject" and code in {"403", "404", "AccessDenied", "NoSuchKey", "NotFound"}:
        return GpuboxError(cls, "run-gone", f"a file of the run's output wasn't there to copy ({code})", RUN_GONE_FIX)
    return None


def run_copies(copy, items: list, *, workers: int = COPIES) -> None:
    """Run `copy(item)` for each item on a pool. A failure or an interrupt (Ctrl-C) cancels the ones not started and
    returns without waiting for the rest: only the copies already running finish."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for f in [pool.submit(copy, i) for i in items]:
            f.result()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()


def detail(written: int | None) -> PhaseDetail:
    """A build's outcome as the `bundle` phase's detail, which apply.model_dir_step passes on as it is, so it holds
    events.PHASE_DETAIL's keys only (pure): `reused` when the prefix was complete already (`written` None), else the
    `files` the build wrote, the manifest aside (the manifest's own `objects` count is S3's, never an event's)."""
    return {"reused": True} if written is None else {"reused": False, "files": written}


@dataclass(frozen=True)
class ModelDir:
    """One model prefix (`root`) in `bucket`, through one S3 client: prefix(digest), or an EKS deployment's own
    bundles/eks/<id>/<digest>/ (M4b ruling 36 as amended in Task 9's fix round). A dataset's prefix writes its manifest
    through it too."""

    s3: Any  # a boto3 S3 client
    bucket: str
    root: str

    def _present(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code", "") in MISSING:
                return False
            raise
        return True

    def put_manifest(self, body: bytes) -> bool:
        """The manifest goes last, with IfNoneMatch: True when another writer completed the prefix first ("reused");
        any other ClientError is raised."""
        key = self.root + MANIFEST
        try:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, IfNoneMatch="*", ContentType="application/json")
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            exists = False
            if code in {"ConditionalRequestConflict", "409"}:
                # shortcut: S3's 409 needs two conditional PUTs in flight at once, which no test can time; the race T2
                # (test_t2_ship_paths) meets 412. Covered only if a run happens to overlap them
                with contextlib.suppress(ClientError, BotoCoreError):
                    exists = self._present(key)
            if conditional_outcome(code, exists) == "reused":
                return True
            raise
        return False

    def _upload_tar(self, tar: tarfile.TarFile, key) -> int:
        # shortcut: one PutObject at a time (perf only: a large vendored tree spends minutes here), submit the puts to
        # run_copies' pool once a first deploy's bundle phase is measured too slow
        n = 0
        for m in tar:
            # shortcut: bundles.build and deps.pack write regular files only, so this never skips today; it keeps a
            # tarball's directories and links out of S3 if a writer ever adds them
            if m.isfile():
                self.s3.upload_fileobj(tar.extractfile(m), self.bucket, key(m.name))
                n += 1
        return n

    def build(
        self,
        *,
        digest: str,
        bundle: Bundle,
        deps_path: Path | None,
        weights_prefix: str | None,
        files: list[str],
        run_prefix: str | None = None,
        run_files: Sequence[tuple[str, str]] = (),
        extras: Sequence[tuple[str, str, Sequence[str]]] = (),
    ) -> PhaseDetail:
        """Make the prefix: the bundle's files and the deps tree's (streamed from their tarballs), then the weights and a
        --from-run's run output (`run_files`: (name under `run_prefix`, ETag)) by server-side copy (s3.copy: multipart for
        files over 5 GB), then the manifest. Returns detail(): a prefix whose manifest is there already is complete and
        untouched (reused, no count). `extras`: [weights.<name>]'s (name,
        staged prefix, files), each copied under gpubox-extra/<name>/ (part C)."""
        root, s3, bucket = self.root, self.s3, self.bucket
        try:
            if self._present(root + MANIFEST):
                return detail(None)
            with tarfile.open(fileobj=io.BytesIO(bundle.data), mode="r:gz") as tar:
                n = self._upload_tar(tar, lambda name: bundle_key(root, name))
            if deps_path is not None:
                with tarfile.open(deps_path, mode="r:gz") as tar:
                    n += self._upload_tar(tar, lambda name: deps_key(root, name))
            names = list(files) if weights_prefix else []

            def copy(name: str) -> None:
                src, dst = weight_pair(root, weights_prefix or "", name)
                s3.copy({"Bucket": bucket, "Key": src}, bucket, dst)

            run_copies(copy, names)
            n += len(names)
            extra = [(f"{src}{f}", f"{root}{EXTRA}/{name}/{f}") for name, src, files in extras for f in files]
            run_copies(lambda pair: s3.copy({"Bucket": bucket, "Key": pair[0]}, bucket, pair[1]), extra)
            n += len(extra)

            def copy_run(item: tuple[str, str]) -> None:  # only the bytes the plan's gate read: a changed object fails
                name, etag = item
                try:
                    s3.copy(
                        {"Bucket": bucket, "Key": f"{run_prefix}{name}"},
                        bucket,
                        f"{root}{RUN}/{name}",
                        ExtraArgs={"CopySourceIfMatch": etag},
                    )
                except ClientError as e:
                    if mapped := run_error(e, "ship"):
                        raise mapped from e
                    raise

            pairs = list(run_files) if run_prefix else []
            run_copies(copy_run, pairs)
            n += len(pairs)
            if self.put_manifest(manifest(digest, n)):
                return detail(None)
        except ClientError as e:
            raise ship_error(e, "build the model's prefix") from e
        except (Boto3Error, BotoCoreError, OSError, tarfile.TarError) as e:
            raise ship_error(e, "build the model's prefix") from e
        return detail(n)

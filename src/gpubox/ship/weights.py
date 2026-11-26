"""Weights staged from the CLI host to the content-addressed prefix `weights/<org>--<name>/<sha>/` (spec section 4,
`stage-weights`). The manifest is written last, with IfNoneMatch, so a readable manifest means a complete prefix.

Staging goes file by file under ~/.gpubox/staging (2026-10-16): one file is downloaded at the pinned sha, checked
against its pinned oid, uploaded and deleted before the next, so the disk holds the largest file at most, never the
whole model, and never in the temp directory (a RAM tmpfs on some hosts). A file the disk can't take is refused
before its download, from the Hub size the plan carries."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError
from huggingface_hub.errors import (
    EntryNotFoundError,
    GatedRepoError,
    HTTPError,
    RemoteEntryNotFoundError,
    RepositoryNotFoundError,
)

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.ship.sources import HubSource, WeightsSource
from gpubox.targets.aws_session import CREDENTIALS_FIX, NO_CREDENTIALS, scrub
from gpubox.targets.sagemaker.aws import missing_bucket

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Sequence

    from gpubox.events import PhaseDetail

SKIP_DIRS = {"onnx", "openvino", "coreml"}  # export folders, at any depth
SKIP_PREFIXES = ("image/", "images/", "assets/")
DOC_SUFFIXES = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf")
ALWAYS_DROP = (".onnx",)  # never staged: tei-cpu keeps its candle backend (design 4 step 3)
ONNX_DATA = re.compile(
    r"\.onnx[._]data"
)  # an ONNX model's external tensors (model.onnx_data, model.onnx.data): same rule
OTHER_WEIGHTS = (".h5", ".msgpack", ".ot", ".gguf", ".tflite")
FALLBACK_ORDER = ((".bin",), (".pt", ".pth"), (".ckpt",))  # one pickled format when there are no safetensors
DROP = (".gitattributes",)
# Training leftovers (Task 13 review M9): TensorBoard runs (a runs/ folder at any depth, and its event files wherever
# they are) and logs. No engine or pipeline reads them; staged, they only inflate weights_bytes, which sizes TEI's
# batch and in-flight cap, the fit check and the start's download.
TRAINING_DIRS = {"runs"}
TRAINING_LOGS = (".log",)
TFEVENTS = "events.out.tfevents."
# The Hub Trainer's own checkpoint folders (checkpoint-<step>/, last-checkpoint/, at any depth), each with its own
# config.json, pickles and optimizer state, and its training_args.bin wherever it is (final re-review SEL-RR-2): a
# second copy of the weights and the training state, never what a deployment serves
TRAINER_DIRS = re.compile(r"checkpoint-\d+|last-checkpoint")
TRAINER_FILES = {"training_args.bin"}
# Python source, sourceless bytecode and extension modules: what an import loads (Task 10 review M5, R53)
CODE_SUFFIXES = (".py", ".pyc", ".so", ".pyd")
REQUIREMENTS = "requirements"  # requirements.txt, requirements-*.txt, the requirements/ wheel folder
MANIFEST = "gpubox-manifest.json"
MANIFEST_CAP = 1 << 20  # a manifest lists a repo's selected files and their oids: far under 1 MiB
REUSE, RESTAGE = "reuse", "restage"  # reuse_verdict's two answers; a mismatch raises
MISMATCH_FIX = (
    "plan again; if it fails again, the staged copy isn't what the Hub lists at this revision: gpubox down each "
    "deployment of this model at this revision (that removes it), then deploy"
)
# A file needs its own size free in the staging directory, and a margin: 5% of it, at least 64 MiB (the Hub client's
# download metadata, and room the rest of the machine may take meanwhile).
STAGING_MARGIN_MIN = 64 << 20
STAGING_MARGIN_SHARE = 20
# True on both paths (round 1, staging-3): a fresh prefix gets no manifest; a restage over a legacy one (complete, with
# no oids) keeps its old manifest, and the files it rewrote before the mismatch are the Hub's, each checked first
OID_FIX = "plan again; gpubox wrote no new manifest, so a prefix it hadn't staged yet is not read as staged"
# M2b: the Hub refused the person's login while staging (access revoked, or logged out, since the approval's render)
RELOGIN_FIX = (
    "plan again (gpubox plan, or gpubox train plan for a training run): it checks your Hugging Face login's access "
    "first, and its refusal says what to do"
)
DISK_FIX = "free disk space on the disk that holds {} (gpubox stages the weights there, one file at a time), then retry"


def staging_where() -> str:
    """The staging directory's path, as a fix names it (nothing is made)."""
    return str(state.staging_path())


class Staged(NamedTuple):
    """A staged prefix's manifest and the ETag it was read at (a re-stage replaces exactly that object)."""

    doc: dict
    etag: str | None


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")


def is_code(name: str) -> bool:
    """A file an engine image would run as code from its model dir (preflight R53): Python source, which AWS's vLLM
    image imports (model.py), bytecode and extension modules an import loads as well, and requirements files or a
    requirements/ folder, which its supervisor pip-installs."""
    low = name.lower()
    return low.endswith(CODE_SUFFIXES) or any(part.startswith(REQUIREMENTS) for part in low.split("/"))


def _folder(name: str) -> str:
    return name.rsplit("/", 1)[0].lower() if "/" in name else ""


def _one_format(files: list[tuple[str, int]], among: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """`files` in the one weight format `among` decides: safetensors when it has any; else exactly one pickled format
    (.bin, then .pt/.pth, then .ckpt)."""
    pickled = tuple(e for g in FALLBACK_ORDER for e in g)
    if any(n.lower().endswith(".safetensors") for n, _ in among):
        return [(n, s) for n, s in files if not n.lower().endswith(OTHER_WEIGHTS + pickled)]
    chosen = next((g for g in FALLBACK_ORDER if any(n.lower().endswith(g) for n, _ in among)), ())
    return [(n, s) for n, s in files if not n.lower().endswith(OTHER_WEIGHTS + pickled) or n.lower().endswith(chosen)]


def _plain(name: str) -> bool:
    return not name.startswith("/") and ".." not in PurePosixPath(name).parts


def select(
    files: list[tuple[str, int]] | tuple[tuple[str, int], ...], *, code: bool = True, patterns: Sequence[str] = ()
) -> list[tuple[str, int]]:
    """The files a deployment needs: configs, tokenizers and weights. The weight format is chosen per model folder,
    the root or a folder with its own config.json (a sentence-encoder Dense layer's, final review F1): safetensors
    win; without them in that folder exactly one pickled format is kept (.bin, then .pt/.pth, then .ckpt), so a Dense
    folder holding only a pickle beside root safetensors keeps it. Any other folder follows the repo-wide rule: no
    pickle once the repo has safetensors (a second copy of the weights, as an original/ folder holds), else the repo's
    one format. ONNX (and its external-data files), export folders, docs, images and training leftovers (TensorBoard
    runs, logs, the Trainer's checkpoint folders and training_args.bin) are left out. Names are compared in lower case, since a Hub repo can hold MODEL.BIN or ONNX/.
    `code=False` (a vLLM or TEI deployment) also leaves out every file the image would run as code (is_code).
    `patterns` (gpubox.toml model_files) replace the selection: every file that matches one of them, never a name that
    climbs out of the repo, and with `code=False` still never a file the image would run as code (is_code, R53: the
    -nocode prefix's reason to exist)."""
    if patterns:
        return sorted(
            (n, s)
            for n, s in files
            if _plain(n) and (code or not is_code(n)) and any(fnmatch.fnmatchcase(n, p) for p in patterns)
        )
    keep = [
        (n, s)
        for n, s in files
        if not n.lower().startswith(SKIP_PREFIXES)
        and not {d.lower() for d in n.split("/")[:-1]} & (SKIP_DIRS | TRAINING_DIRS)
        and not any(TRAINER_DIRS.fullmatch(d.lower()) for d in n.split("/")[:-1])
        and not n.lower().endswith(DOC_SUFFIXES + ALWAYS_DROP + TRAINING_LOGS)
        and not n.rsplit("/", 1)[-1].lower().startswith(TFEVENTS)
        and not ONNX_DATA.search(n.rsplit("/", 1)[-1].lower())
        and n.rsplit("/", 1)[-1].lower() not in {*DROP, *TRAINER_FILES}
        and (code or not is_code(n))
    ]
    models = {""} | {_folder(n) for n, _ in keep if n.lower().endswith("/config.json")}
    out = _one_format([(n, s) for n, s in keep if _folder(n) not in models], keep)
    for folder in models:
        own = [(n, s) for n, s in keep if _folder(n) == folder]
        out += _one_format(own, own)
    return sorted(out)


INDEX = ".safetensors.index.json"
SHARD = re.compile(r"(?P<stem>.+?)(?:-\d{5}-of-(?P<total>\d{5}))?\.safetensors\Z")


def _sets(names: set[str], index: str) -> set[str]:
    """The weight sets beside `index` (a <stem>.safetensors.index.json): the one-file <stem>.safetensors ("1") and
    each <stem>-NNNNN-of-MMMMM shard total; more than one is a second copy of the same weights."""
    folder, _, base = index.rpartition("/")
    stem = base.removesuffix(INDEX)
    found = set()
    for n in names:
        nf, _, nb = n.rpartition("/")
        if nf == folder and (m := SHARD.fullmatch(nb)) and m["stem"] == stem:
            found.add(m["total"] or "1")
    return found


def index_reads(names: Sequence[str]) -> list[str]:
    """The safetensors indexes plan reads (detect.configs): only one beside more than one set of its weights, which
    only its weight_map tells apart (a single file and shards, or two shard counts)."""
    present = set(names)
    return sorted(n for n in present if n.endswith(INDEX) and len(_sets(present, n)) > 1)


def indexed(selected: list[tuple[str, int]], docs: dict) -> list[tuple[str, int]]:
    """`selected` without the safetensors a read index (index_reads, in `docs`) doesn't name, among its own folder's
    files of its stem: the loader reads the index's set, so the other set would be staged and copied for nothing."""
    drop: set[str] = set()
    for path, doc in docs.items():
        named = doc.get("weight_map") if path.endswith(INDEX) and isinstance(doc, dict) else None
        if not isinstance(named, dict) or not named:
            continue
        folder, _, base = path.rpartition("/")
        keep = {f"{folder}/{v}" if folder else v for v in named.values() if isinstance(v, str)}
        stem = base.removesuffix(INDEX)
        for n, _ in selected:
            nf, _, nb = n.rpartition("/")
            if nf == folder and (m := SHARD.fullmatch(nb)) and m["stem"] == stem and n not in keep:
                drop.add(n)
    return [x for x in selected if x[0] not in drop]


def has_weights(kept: list[tuple[str, int]]) -> bool:
    return any(n.lower().endswith(WEIGHT_SUFFIXES) for n, _ in kept)


def weight_formats(files: list[tuple[str, int]] | tuple[tuple[str, int], ...]) -> list[str]:
    """Extensions of every weight-like file in the repo, whether or not select keeps it (for the no-weights message)."""
    like = WEIGHT_SUFFIXES + OTHER_WEIGHTS + ALWAYS_DROP
    return sorted({"." + n.rsplit(".", 1)[-1].lower() for n, _ in files if n.lower().endswith(like)})


def unmatched(files: Sequence[tuple[str, int]], patterns: Sequence[str]) -> list[str]:
    """The model_files globs that match no file of the repo."""
    return [p for p in patterns if not any(fnmatch.fnmatchcase(n, p) for n, _ in files)]


DROPPED_FORMATS = OTHER_WEIGHTS + ALWAYS_DROP  # the weight formats the default selection never stages (spec 2.3)


def dropped_formats(files: Sequence[tuple[str, int]]) -> list[str]:
    """The weight formats (weight_formats: '.' + the lower-case suffix) of a repo the default selection stages no
    weights of, keeping only formats it drops: what model_files can choose. [] for a repo with weights it stages, or
    with no weight file at all (that is no-weights)."""
    if has_weights(select(list(files))):
        return []
    return [f for f in weight_formats(list(files)) if f in DROPPED_FORMATS]


def left_out(files: Sequence[tuple[str, int]], kept: Sequence[tuple[str, int]]) -> list[str]:
    """The weight formats of the repo's files a selection doesn't stage: plan's card names them (spec 7.1)."""
    names = {n for n, _ in kept}
    return weight_formats([(n, s) for n, s in files if n not in names])


def manifest_key(prefix: str) -> str:
    return prefix + MANIFEST


def ship_error(e: Exception, what: str) -> GpuboxError:
    """Every S3 or Hub failure while shipping is class `ship` (exit 17); causes are scrubbed of ARNs, URLs and names."""
    fix = "check the bucket and the gpubox role's S3 rights (gpubox bootstrap status)"
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})  # pyrefly: ignore[missing-attribute]  botocore is untyped here, so isinstance does not narrow to ClientError
        return GpuboxError("ship", err.get("Code") or "ClientError", f"{what}: {scrub(err.get('Message', ''))}", fix)
    if isinstance(e, Boto3Error):  # the transfer manager: S3UploadFailedError, RetriesExceededError
        return GpuboxError("ship", "s3-upload", f"{what}: {scrub(str(e))}", fix)
    if isinstance(e, NO_CREDENTIALS):  # none, or expired and not refreshable: not the network
        return GpuboxError("ship", "no-credentials", f"{what}: {scrub(str(e))}", CREDENTIALS_FIX)
    if isinstance(e, BotoCoreError):
        return GpuboxError("ship", "s3-unreachable", f"{what}: {scrub(str(e))}", "check your network, then retry")
    # Hub errors are OSErrors too (HfHubHTTPError, LocalEntryNotFoundError), so they are checked before the disk ones.
    if isinstance(e, (HTTPError, EntryNotFoundError)):
        return GpuboxError(
            "ship",
            "hub-download",
            f"{what}: {type(e).__name__}: {scrub(str(e))}",
            "retry; the Hub may be rate limiting",
        )
    # hf_xet's RuntimeError too (round 1): out of space or quota is the disk's room; another local write failure (an
    # I/O error, a read-only file system, a permission, the file-size limit) gets the neutral fix (round 2, M2)
    if out_of_room(e):
        return GpuboxError("ship", "local-disk", f"{what}: {scrub(str(e))}", DISK_FIX.format(shown(staging_where())))
    if write_failed(e):
        return GpuboxError("ship", "local-file", f"{what}: {scrub(str(e))}", write_fix())
    if isinstance(e, OSError):
        return GpuboxError("ship", "local-file", f"{what}: {scrub(str(e))}", "check the local files and retry")
    return GpuboxError(
        "ship", "hub-download", f"{what}: {type(e).__name__}: {scrub(str(e))}", "retry; the Hub may be rate limiting"
    )


def conditional_outcome(error_code: str, exists_now: bool) -> str:
    """A losing conditional PUT: 412 means the object exists; 409 (concurrent conditional write) is settled by
    re-checking. Anything else is a real failure."""
    if error_code in {"PreconditionFailed", "412"}:
        return "reused"
    if error_code in {"ConditionalRequestConflict", "409"} and exists_now:
        return "reused"
    return "raise"


def staged(s3, bucket: str, prefix: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=manifest_key(prefix))
        return True
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise ship_error(e, "check the staged weights") from e
    except BotoCoreError as e:
        raise ship_error(e, "check the staged weights") from e


def parse_manifest(body: bytes) -> dict:
    """A manifest's bytes as an object; anything else (garbled, a list, not UTF-8) is {}, which records no pins, so
    reuse_verdict has the prefix staged again."""
    try:
        doc = json.loads(body)
    except ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def staged_manifest(s3, bucket: str, prefix: str) -> Staged | None:
    """A complete prefix's manifest (staged writes it last) and its ETag, or None when the prefix isn't staged. A
    missing bucket is refused here, before any download (aws.missing_bucket: not-bootstrapped, as at plan time)."""
    try:
        got = s3.get_object(Bucket=bucket, Key=manifest_key(prefix))
        body = got["Body"].read(MANIFEST_CAP)
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise (missing_bucket(e, s3.meta.region_name) or ship_error(e, "read the staged weights' manifest")) from e
    except BotoCoreError as e:
        raise ship_error(e, "read the staged weights' manifest") from e
    return Staged(parse_manifest(body), got.get("ETag"))


def manifest_condition(replacing: str | None) -> dict:
    """The manifest PUT's condition: a fresh prefix's is written only if none exists; a re-stage replaces the oid-less
    manifest only if it is still the object read (its ETag), so a stager that replaced it meanwhile is never clobbered."""
    return {"IfMatch": replacing} if replacing else {"IfNoneMatch": "*"}


def manifest_doc(repo: str, sha: str, files: list[str], oids: dict[str, str] | None) -> dict:
    """What staged writes last: the files, and with a plan's pins the oid each one was checked against (M5)."""
    doc: dict = {"repo": repo, "sha": sha, "files": sorted(files)}
    if oids is not None:
        doc["oids"] = {f: oids[f] for f in sorted(files)}
    return doc


def _mismatch(repo: str, sha: str, name: str, why: str) -> GpuboxError:
    return GpuboxError("ship", "hub-mismatch", f"{repo}@{sha[:12]}: '{shown(name)}' {why}", MISMATCH_FIX)


def reuse_verdict(manifest: dict, files: list[str], oids: dict[str, str] | None, *, repo: str, sha: str) -> str:
    """Whether a complete prefix, reused with no download, can stand for this plan's weights (M5): its manifest is the
    evidence. REUSE: it records, for every file the plan stages, the very oid the plan pinned (or the caller has no
    pins: a library caller). RESTAGE: it records none, or not one for every file (written before oid pinning, or by a
    library caller), so the copy was never checked: stage it again with the pins checked as it downloads (the
    controller's ruling). A recorded oid that differs (a copy that isn't the Hub's at this sha), a record of oids that
    isn't one, or a plan with no pin for a file it stages is hub-mismatch."""
    if oids is None:
        return REUSE
    unpinned = next((f for f in files if oids.get(f) is None), None)
    if unpinned is not None:
        raise _mismatch(repo, sha, unpinned, "has no oid in the plan")
    if "oids" not in manifest:
        return RESTAGE
    recorded = manifest["oids"]
    if not isinstance(recorded, dict):
        raise _mismatch(repo, sha, MANIFEST, "records its oids in a form gpubox can't read")
    differs = next((f for f in files if f in recorded and recorded[f] != oids[f]), None)
    if differs is not None:
        raise _mismatch(repo, sha, differs, "was staged from other bytes than the oid the plan pinned")
    return REUSE if all(f in recorded for f in files) else RESTAGE


def verify_file(path: Path, oid: str) -> bool:
    """A downloaded file against the oid the plan pinned: an LFS file's sha256, else its git blob id (sha1 of
    "blob <size>\\0" + bytes). Only LFS files carry a sha256 on the Hub (design 5.4 step 11)."""
    kind, _, want = oid.partition(":")
    if kind == "sha256":
        h = hashlib.sha256()
    elif kind == "git-blob":
        h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)  # noqa: S324  git's own object id, not a security hash
    else:
        return False
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest() == want


def check_oids(local: Path, files: list[str], oids: dict[str, str] | None, *, repo: str, sha: str) -> None:
    """Before any upload: every file matches the oid the plan pinned for it (G10, R199). A plan that pins oids pins
    every file it stages, so a file with no oid is refused too, never waved through. `None`: a library caller with no
    plan, which has only the pinned sha."""
    if oids is None:
        return
    for name in files:
        check_oid(local / name, name, oids, repo=repo, sha=sha)


def check_oid(path: Path, name: str, oids: dict[str, str] | None, *, repo: str, sha: str) -> None:
    """One downloaded file against the oid the plan pinned for it, before its upload (check_oids' rule)."""
    if oids is None:
        return
    oid = oids.get(name)
    if oid is None or not verify_file(path, oid):
        raise GpuboxError(
            "ship", "hub-mismatch", f"{repo}@{sha[:12]}: '{shown(name)}' doesn't match the oid the plan pinned", OID_FIX
        )


def room_needed(size: int) -> int:
    """The free bytes a file of `size` needs in the staging directory: itself and a margin (pure)."""
    return size + max(STAGING_MARGIN_MIN, size // STAGING_MARGIN_SHARE)


def room_fix(need: int | None, free: int) -> str:
    """The fix of every out-of-room refusal (room_error, disk_error): the staging directory, never the run's own
    directory (removed before the person reads it; round 1, staging-4), and the bytes this file needs there when its
    size is known (`need` None: no number to claim; round 3, R2-2)."""
    if need is None:
        return (
            f"free disk space on the disk that holds {shown(staging_where())} (staging needs room there for this file, "
            "one file at a time), then retry"
        )
    more = f"at least {need - free} more bytes" if free < need else "disk space"
    return (
        f"free {more} on the disk that holds {shown(staging_where())} (staging needs {need} bytes free there for this "
        "file, one file at a time), then retry"
    )


def known_need(size: int | None) -> int | None:
    """The room a file needs, when its size is known: None for a library caller's None or the listing's 0 (no number),
    so no fix claims the margin alone as what the file needs (round 3, R2-2)."""
    return room_needed(size) if size else None


def room_error(where: Path, name: str, size: int, free: int) -> GpuboxError | None:
    """Pure but for the staging directory's name: None when `free` bytes take a file of `size`, else the classified
    refusal, whose fix names the staging directory and the bytes needed. `where` is the run's directory, measured."""
    need = room_needed(size)
    if free >= need:
        return None
    return GpuboxError(
        "ship",
        "local-disk",
        f"'{shown(name)}' ({size} bytes) needs {need} bytes free to stage, and the disk has {free}; refused before its "
        "download",
        room_fix(need, free),
    )


def check_room(where: Path, name: str, size: int) -> None:
    """Refuse a file the staging directory's disk can't take now (room_error), before any byte of it is fetched."""
    err = room_error(where, name, size, shutil.disk_usage(where).free)
    if err is not None:
        raise err


# A local write's failures, as an OSError's errno or in the text of hf_xet's RuntimeError ("IO Error: ... (os error
# 28)"; round 1, staging-2). Out of room is only out of space or out of quota (round 2, M2); the rest (over the file
# size limit, an I/O error, a read-only file system, a permission) is a local write that failed.
ROOM_ERRNOS = (errno.ENOSPC, errno.EDQUOT)
WRITE_ERRNOS = (*ROOM_ERRNOS, errno.EFBIG, errno.EIO, errno.EROFS, errno.EACCES, errno.EPERM)
OS_ERROR = re.compile(r"\(os error (\d+)\)")
# hf_xet 1.7.0's other report of a local write failure, measured: about one in three downloads past RLIMIT_FSIZE ends
# with the reconstruction's own error ("Internal Writer Error: Failed to send data: receiver dropped"), not the
# writer's `(os error 27)`: its file writer, the task that writes the local file, died first, and its error is lost.
# It says a local write failed, never why: out of room only with the room evidence (no_room_now).
XET_WRITER = "Internal Writer Error"


def _errnos(e: BaseException) -> set[int]:
    """The OS errors a failure names: its own errno, and each `(os error N)` in its text (pure)."""
    found = {int(n) for n in OS_ERROR.findall(str(e))}
    return found | ({e.errno} if isinstance(e, OSError) and isinstance(e.errno, int) else set())


def out_of_room(e: BaseException) -> bool:
    """Whether a failure says the disk is out of space or out of quota (ROOM_ERRNOS), as an errno or in xet's text."""
    return bool(_errnos(e) & set(ROOM_ERRNOS))


def write_failed(e: BaseException) -> bool:
    """Whether a failure is a local write's (WRITE_ERRNOS, as an errno or in xet's text, or xet's XET_WRITER): out of
    room or not."""
    return bool(_errnos(e) & set(WRITE_ERRNOS)) or XET_WRITER in str(e)


def no_room_now(where: Path, size: int | None) -> bool:
    """After a download failed for a reason its text doesn't name: whether the disk now has less than the file needs
    (another stager or program took the room meanwhile), so the failure is the disk's."""
    try:
        return room_error(where, "", size or 0, shutil.disk_usage(where).free) is not None
    except OSError:
        return False


def disk_error(where: Path, name: str, size: int | None, e: BaseException) -> GpuboxError:
    """A download the disk refused part way for want of room (out_of_room, or a local write failure with no_room_now),
    classified as room_error's refusal is, with its fix: the staging directory and the bytes the file needs, against
    what is free now (its partial file gone)."""
    try:
        free = shutil.disk_usage(where).free
    except OSError:
        free = 0
    return GpuboxError(
        "ship",
        "local-disk",
        f"'{shown(name)}' ran out of room while it downloaded: {scrub(str(e))}",
        room_fix(known_need(size), free),
    )


def write_fix(need: int | None = None) -> str:
    """The neutral fix of a local write that failed for another reason than room (round 2, M2): every cause it can
    have, where, and (when known) the bytes the file needs. The file-size limit is the gpubox process's own, the one
    that applies under gpubox ui and gpubox approve too (round 3, R2-2)."""
    bytes_ = f" (this file needs {need} bytes free there)" if need is not None else ""
    return (
        f"check the disk that holds {shown(staging_where())}{bytes_}: its free space, your quota on it, your write "
        "permission there, and the gpubox process's file-size limit (ulimit -f where gpubox runs), then retry"
    )


def write_error(name: str, size: int | None, e: BaseException) -> GpuboxError:
    """A download whose local write failed with the disk's room still there (an over-the-limit file, an I/O error, a
    read-only file system, a permission, xet's writer error): ship/local-file, never "out of room"."""
    return GpuboxError(
        "ship",
        "local-file",
        f"a local write failed while '{shown(name)}' downloaded: {scrub(str(e))}",
        write_fix(known_need(size)),
    )


def download_error(e: Exception, where: Path, name: str, size: int | None, *, repo: str, sha: str) -> GpuboxError:
    """A failed download, classified by the exception first, then by the room (round 2, M2 and N2): a Hub HTTP error or
    a missing entry is the Hub's whatever the disk did meanwhile; out of space or quota is out of room; another local
    write failure is out of room only when the disk now lacks the file's room (no_room_now), else a neutral local
    write failure; anything else (xet's network errors included) is out of room with the room evidence, else
    ship_error's; a login the Hub refuses is ship's gated-repo or model-not-found (M2b)."""
    from gpubox.detect.hub import hub_status  # here: gpubox.detect imports this module

    what = f"download {repo}@{sha[:12]}"
    # GatedRepoError too, and a plain 403 (a token without hub.GATED_SCOPE): a retry won't change a refused login (W7)
    if isinstance(e, RepositoryNotFoundError) or hub_status(e) == 403:
        missing = isinstance(e, RepositoryNotFoundError) and not isinstance(e, GatedRepoError)
        return GpuboxError(
            "ship",
            "model-not-found" if missing else "gated-repo",
            f"{what}: the Hub refused this login, or the repo is gone ({type(e).__name__})",
            RELOGIN_FIX,
        )
    if isinstance(e, (HTTPError, EntryNotFoundError)):
        return ship_error(e, what)
    if out_of_room(e) or no_room_now(where, size):
        return disk_error(where, name, size, e)
    if write_failed(e):
        return write_error(name, size, e)
    return ship_error(e, what)


def size_of(sizes: dict | None, name: str) -> int | None:
    """A file's Hub size from the plan's `Sizes`: None when the caller has none (a library caller: nothing to check),
    0 for a file the listing gave no number for (the margin is still checked)."""
    if sizes is None:
        return None
    n = sizes.get(name)
    return n if isinstance(n, int) and not isinstance(n, bool) else 0


SWEEP_AGE_S = 300  # a run directory younger than this is never swept, locked or not (it may be taking its lock)
# A run's layout (round 3, R2-1): downloads land in run-*/files/ (hf_hub_download's local_dir), and the run's flock is
# on the regular file run-*/.lock beside it, so no repo file name can reach the lock (round 2, M1: a repo's `.lock`
# lands in files/). A regular file opened read-write, because on NFS flock is a POSIX lock that needs a writable fd,
# and a directory can't be opened for writing.
RUN_FILES = "files"
RUN_LOCK = ".lock"
LOCK_FLAGS = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
LOCK_FIX = (
    "gpubox needs a lockable staging directory: check the disk that holds {} (its free space, your quota and write "
    "permission there, and the gpubox process's open-file limit); on an NFS home, check that file locking works "
    "there (the NFS lock service), or point HOME at a local disk for gpubox, then retry"
)


def lock_error(e: OSError) -> GpuboxError:
    """A run's lock that couldn't be opened or taken (NFS without working locks: ENOLCK or EBADF; no file descriptor
    left; a permission): a classified error naming the staging directory, never a bare OSError (round 3, R2-1)."""
    return GpuboxError(
        "ship",
        "local-file",
        f"gpubox couldn't lock its staging run: {scrub(str(e))}",
        LOCK_FIX.format(shown(staging_where())),
    )


def _swept(run: Path, now: float, older_than_s: float) -> bool:
    """Remove one run directory if no stager holds it: its lock file's flock free and it older than `older_than_s`.
    Removed under that lock, so a stager can't take it meanwhile. Opened read-write as the stager opens it, so a sweep
    on an NFS home can lock it too (a lock it can't take at all reads as held: the run stays)."""
    try:
        if now - run.stat().st_mtime < older_than_s:
            return False
        fd = os.open(run / RUN_LOCK, LOCK_FLAGS, 0o600)
    except OSError:  # gone meanwhile (another sweep), or not a directory gpubox can read: leave it
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:  # a live stager holds it
        os.close(fd)
        return False
    try:
        shutil.rmtree(run, ignore_errors=True)
    finally:
        os.close(fd)
    return not run.exists()


def sweep_staging(older_than_s: float = SWEEP_AGE_S) -> list[Path]:
    """Round 1, staging-1: the run directories a stager left when it couldn't reach staging_run's `finally` (SIGKILL,
    the OOM killer, a power loss), each holding up to a whole file. Every run-* under ~/.gpubox/staging whose lock no
    live stager holds and that is older than `older_than_s` is removed; a locked one never is. Returns those removed.
    Best-effort: a staging directory it can't list (no file descriptor left, say) sweeps nothing, and the stage goes
    on."""
    root, now = state.staging_dir(), time.time()
    try:
        runs = sorted(p for p in root.iterdir() if p.name.startswith("run-") and p.is_dir() and not p.is_symlink())
    except OSError:
        return []
    return [run for run in runs if _swept(run, now, older_than_s)]


@contextlib.contextmanager
def staging_run() -> Generator[Path, None, None]:
    """One staging run's own private directory under ~/.gpubox/staging (mkdtemp: 0700), removed when the run ends,
    however it ends; it yields the run's files/ (0700), where downloads land. Two stagers at once (two deployments)
    each get their own. It holds an flock on the run's .lock (RUN_LOCK, beside files/: no download can reach it) while
    it lasts, so a later stage's sweep (sweep_staging, run first) never removes it; a run that died with no `finally`
    leaves its lock free, and that sweep removes it. A lock that can't be opened or taken is lock_error's classified
    refusal, and the run directory just made goes with it (round 3, R2-1 and R2-3)."""
    sweep_staging()
    run = Path(tempfile.mkdtemp(prefix="run-", dir=state.staging_dir()))
    fd = None
    try:
        try:
            fd = os.open(run / RUN_LOCK, LOCK_FLAGS, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as e:
            raise lock_error(e) from e
        files = run / RUN_FILES
        files.mkdir(mode=0o700)
        yield files
    finally:
        shutil.rmtree(run, ignore_errors=True)
        with contextlib.suppress(OSError):  # a run still empty whose rmtree had no file descriptor to work with
            run.rmdir()
        if fd is not None:
            os.close(fd)


def fetch_each(
    repo: str, sha: str, files: list[str], oids: dict[str, str] | None, sizes: dict[str, int] | None, where: Path
) -> Iterator[tuple[str, Path]]:
    """Each selected file, one at a time, downloaded into `where` at the pinned sha (hf_hub_download with local_dir:
    its partial file and its metadata stay there too) and checked against its pinned oid, then handed over; it is
    deleted before the next download, or when the caller stops. A file the disk can't take (its Hub size, `sizes`) is
    refused before its download. A file the repo lacks at the sha is hub-download, "plan again"."""
    from huggingface_hub import hf_hub_download

    for name in files:
        size = size_of(sizes, name)
        if size is not None:
            check_room(where, name, size)
        try:
            path = Path(hf_hub_download(repo, name, revision=sha, local_dir=where))
        except RemoteEntryNotFoundError as e:
            raise GpuboxError("ship", "hub-download", f"{repo}@{sha[:12]} has no '{shown(name)}'", "plan again") from e
        except Exception as e:  # Hub errors of every kind: HTTP, network, the local disk (xet's RuntimeError included)
            raise download_error(e, where, name, size, repo=repo, sha=sha) from e
        try:
            check_oid(path, name, oids, repo=repo, sha=sha)
            yield name, path
        finally:
            path.unlink(missing_ok=True)


def stage(
    s3,
    *,
    bucket: str,
    prefix: str,
    repo: str,
    sha: str,
    files: list[str],
    oids: dict[str, str] | None = None,
    sizes: dict[str, int] | None = None,
    source: WeightsSource | None = None,
) -> PhaseDetail:
    """Stage the selected files at the pinned sha from `source` (the Hub repo by default: from this machine, one at a
    time, fetch_each under a staging_run directory in ~/.gpubox/staging; ship.sources for a folder or an S3 prefix):
    each is checked against its pinned oid, uploaded and deleted before the next, so
    the disk holds the largest file at most; then the manifest is written, last. A complete prefix (its manifest
    exists) is reused when its manifest records the plan's pins, staged again when it records none (reuse_verdict:
    then its manifest is replaced on its ETag), and refused when they differ. A stager that loses the manifest write
    reuses the winner's only on the same verdict (N2). A failure part way leaves the files uploaded so far with no
    manifest: nothing reads them as staged, and the next stage uploads them again."""
    found = staged_manifest(s3, bucket, prefix)
    if found is not None and reuse_verdict(found.doc, files, oids, repo=repo, sha=sha) == REUSE:
        return {"reused": True, "files": len(files)}
    replacing = found.etag if found is not None else None
    lost = False
    try:  # the run and its lock are taken inside the error handling too (round 3, R2-1): never a bare OSError
        total = (source or HubSource(repo, sha)).put(s3, bucket, prefix, files, oids, sizes)
        manifest = json.dumps(manifest_doc(repo, sha, files, oids), sort_keys=True).encode()
        s3.put_object(
            Bucket=bucket,
            Key=manifest_key(prefix),
            Body=manifest,
            ContentType="application/json",
            **manifest_condition(replacing),
        )
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        exists = code in {"ConditionalRequestConflict", "409"} and staged(s3, bucket, prefix)
        if conditional_outcome(code, exists) == "raise":
            raise ship_error(e, "upload the weights") from e
        lost = True  # another stager wrote (or replaced) the manifest first
    except (Boto3Error, BotoCoreError, OSError) as e:
        raise ship_error(e, "upload the weights") from e
    if lost:
        winner = staged_manifest(s3, bucket, prefix)
        if winner is None or reuse_verdict(winner.doc, files, oids, repo=repo, sha=sha) != REUSE:
            raise _mismatch(repo, sha, MANIFEST, "was written meanwhile by another stager without this plan's oids")
        return {"reused": True, "files": len(files)}
    return {"reused": False, "files": len(files), "bytes": total}

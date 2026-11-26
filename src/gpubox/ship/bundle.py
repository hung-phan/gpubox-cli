"""Deterministic code bundles (spec section 4, `bundle`): a tar.gz of app/, scanned for secrets, named by its sha256.

The same app/ always gives the same bytes (sorted entries, zeroed times and owners), so `plan` can hash the bundle
locally, and `apply` refuses to upload anything consent didn't cover.
"""

from __future__ import annotations

import contextlib
import fnmatch
import gzip
import hashlib
import io
import os
import re
import stat
import tarfile
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import safe_read
from gpubox.config import APP_FILE
from gpubox.errors import GpuboxError
from gpubox.escape import NAME_SHOWN, cut
from gpubox.ship.weights import conditional_outcome, ship_error

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path, PurePosixPath

    from gpubox.events import PhaseDetail

# File names only (fnmatch on the last part: excluded_by). Key files by their OpenSSH names, never `id_*` (which took
# id_utils.py, progress.md:485). Credential files as main's `*credentials*` found them, but never Python code (which
# it took: credentials_helper.py): `credentials` itself, a name ending in it (.git-credentials, aws_credentials) or
# with it before an extension (credentials.txt, gcp-credentials.json), unless the name ends in .py.
CREDENTIAL_FILES = ("*credentials", "*credentials.*")
EXCLUDE_FILES = (
    ".env*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    *CREDENTIAL_FILES,
    ".netrc",  # tokens in plain text: pip and curl, twine, npm
    ".pypirc",
    ".npmrc",
    "service-account*.json",  # Google's key files
    "client_secret*.json",
    "*.pyc",
)
EXCLUDE_DIRS = (".aws", ".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints")


def excluded_by(name: str) -> str | None:
    """The EXCLUDE_FILES pattern a file name matches, or None: the one rule `included` and `excluded_from` apply. A
    credential-file name that ends in .py is code, never excluded."""
    for pat in EXCLUDE_FILES:
        if fnmatch.fnmatch(name, pat) and not (pat in CREDENTIAL_FILES and name.endswith(".py")):
            return pat
    return None


# The token shapes, once: the bundle's byte scan (SECRET_PATTERNS) and render's env-value lint (render.SECRET_VALUE,
# their alternation) both read this list, so they never drift apart.
SECRET_SHAPES = (
    r"hf_[A-Za-z0-9_]{30,}",
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"\bsk-[A-Za-z0-9_-]{32,}",  # deployment spec 12.3 (OpenAI-style keys)
    r"\bghp_[A-Za-z0-9]{36}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{22,}",
    r"\bxox[bp]-[A-Za-z0-9-]{10,}",
)
SECRET_PATTERNS = tuple(re.compile(s.encode()) for s in SECRET_SHAPES)
MAX_BYTES = 50 * 2**20
# The most files a bundle holds (Task 17 review M-7): the consent card lists each one, the bundle request hashes each,
# and gpubox approve prints them all, so a project can't fill app/ with empty files. The weights' Files take it too (Task
# 17 re-review N3-1), and so do the folders the walk enters, counted on their own (N3-4): each costs an open and a
# listing on every render, though none goes into the plan.
MAX_FILES = 2000
EXCLUDED_MAX = 2**20  # the most characters of excluded paths and patterns a plan carries (Task 17 re-review N-2)
# Task 17 re-review N2-1: every name goes into the pending record that each poll of the consent page parses (twice
# for a bundle file: Files and FileSha256), so one path holds at most MAX_PATH_BYTES bytes (UTF-8), and all of a
# bundle's paths, the ones the excludes skip included, at most MAX_NAMES_BYTES. The weights' file list takes the same.
MAX_PATH_BYTES = 1024
MAX_NAMES_BYTES = 256 * 1024


def check_names(names: Iterable[str], *, code: str, what: str, fix: str | None = None) -> None:
    """The bundle's caps on a list of names (the weights request's Files, at render): past MAX_FILES names (Task 17
    re-review N3-1), a path past MAX_PATH_BYTES, or past MAX_NAMES_BYTES of names in all, is preflight/`code`.
    `what` is escaped already; `fix` replaces the repo advice (a run's output: train.RUN_TOO_LARGE)."""
    total = 0
    for count, name in enumerate(names, 1):
        if count > MAX_FILES:  # refused at the cap + 1st name, before it is measured
            raise GpuboxError(
                "preflight",
                code,
                f"{what} holds more than {MAX_FILES} files",
                fix or "pick a repo with fewer files: each one is listed on the consent card",
            )
        n = len(name.encode("utf-8", "surrogateescape"))
        if n > MAX_PATH_BYTES:
            raise GpuboxError(
                "preflight",
                code,
                f"{what} has a path of {n} bytes (the cap is {MAX_PATH_BYTES})",
                fix or "pick a repo whose file names are shorter",
            )
        total += n
        if total > MAX_NAMES_BYTES:
            raise GpuboxError(
                "preflight",
                code,
                f"{what} holds more than {MAX_NAMES_BYTES} bytes of file names",
                fix or "pick a repo with fewer files, or shorter names",
            )


APP_LINK_FIX = "replace the link with the folder itself; bundles hold app/'s own files only"


@dataclass(frozen=True)
class Bundle:
    data: bytes
    sha256: str
    files: tuple[str, ...]
    # [{"path": "app/...", "pattern": ...}]: what the default excludes left out. Each path is already escaped with
    # escape.shown (excluded_from): display it as is, never escape it again, and don't use it to find the file.
    excluded: tuple[dict, ...] = ()
    # (path, sha256) for each file, in `files`' order: the consent view's diff against the deployed bundle (Task 17,
    # design 5.5). In the bundle request only; the tarball's bytes hold no hash.
    file_sha256: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> str:
        return f"bundles/{self.sha256}.tar.gz"


def included(rel: PurePosixPath, is_dir: bool) -> bool:
    """M1a's excludes, applied to a path relative to app/. A directory is skipped whole only when it is one of
    EXCLUDE_DIRS; M1a matched EXCLUDE_FILES against file names only, so `.env.d/x.py` is still bundled."""
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    return is_dir or excluded_by(rel.name) is None


QUIET_EXCLUDES = (
    "*.pyc",
    ".git",
    "__pycache__",
    ".venv",
    "node_modules",
    ".ipynb_checkpoints",
)  # build junk: never listed


def excluded_from(skipped: Iterable[tuple[PurePosixPath, bool]], *, max_chars: int = EXCLUDED_MAX) -> list[dict]:
    """What the default excludes left out (commit 4135ac1's `excluded`, from the safe walk's skipped entries rather
    than an rglob that could follow a swapped link): a file by its own path, an excluded directory once, build junk
    (QUIET_EXCLUDES) never. Names only: nothing skipped was opened, nor name-checked, so each is shown escaped (the
    plan prints them, and the project may have named them), and cut past NAME_SHOWN characters (escape.cut). The list
    stops at `max_chars` characters of paths and patterns (Task 17 re-review N-2: a project holds as many as it likes),
    then one entry says how many more aren't shown."""
    out: dict[str, str] = {}
    for rel, is_dir in sorted(skipped, key=lambda s: s[0].parts):
        hit = next((i for i, part in enumerate(rel.parts) if part in EXCLUDE_DIRS), None)
        if hit is not None:
            if rel.parts[hit] not in QUIET_EXCLUDES:
                out.setdefault(cut(f"app/{'/'.join(rel.parts[: hit + 1])}/", NAME_SHOWN), rel.parts[hit])
        elif not is_dir:
            pat = excluded_by(rel.name)
            if pat and pat not in QUIET_EXCLUDES:
                out[cut(f"app/{rel.as_posix()}", NAME_SHOWN)] = pat
    kept, left = [], max_chars
    for path, pat in out.items():
        left -= len(path) + len(pat)
        if left < 0:
            break
        kept.append({"path": path, "pattern": pat})
    more = len(out) - len(kept)
    return kept + ([{"path": f"({more} more not shown)", "pattern": ""}] if more else [])


# init writes app/ only into a new directory (app-dir-exists), so the fix copies one over
NO_APP_FIX = (
    "write your Ray Serve app in app/ (deployment.py with load() and predict()), or run gpubox init <model> "
    "--custom --dir <new dir> and copy its app/ and requirements.txt here"
)


def _no_app(root: Path, why: str) -> GpuboxError:
    return GpuboxError("preflight", "no-app", f"{root} {why}", NO_APP_FIX)


def scan(rel: str, data: bytes) -> None:
    if any(pat.search(data) for pat in SECRET_PATTERNS):
        raise GpuboxError(
            "preflight",
            "secret-scan",
            f"app/{rel} looks like it holds a secret",
            "remove it from app/; bundles already leave out .env*, *.pem, *.key, .aws/, .netrc, credential files and SSH keys",
        )


def build_files(files: list[safe_read.File], *, excluded: Sequence[dict] = (), max_bytes: int = MAX_BYTES) -> Bundle:
    """The deterministic tar.gz of files already read (in safe_read.read_tree's order): sorted entries, zeroed times
    and owners, so the same app/ always gives the same bytes and the same sha256. `excluded` rides along unhashed.
    Packed past `max_bytes` (MAX_BYTES; lowered only by tests, which pack kilobytes, never megabytes) it is
    bundle-too-large."""
    buf, rels = io.BytesIO(), []
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for f in files:
            scan(f.rel, f.data)
            info = tarfile.TarInfo(f.rel)
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(f.data), 0, 0, 0, "", ""
            info.mode = 0o755 if f.executable else 0o644
            tar.addfile(info, io.BytesIO(f.data))
            rels.append(f.rel)
    data = buf.getvalue()
    if len(data) > max_bytes:
        raise GpuboxError(
            "preflight",
            "bundle-too-large",
            f"app/ packs to {len(data)} bytes (the cap is {max_bytes})",
            "keep weights and data out of app/; gpubox stages weights itself",
        )
    return Bundle(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        files=tuple(rels),
        excluded=tuple(excluded),
        file_sha256=tuple((f.rel, hashlib.sha256(f.data).hexdigest()) for f in files),
    )


def _app_kind(root: Path, mode: int) -> None:
    """What app/ is, by its lstat: a link, or anything but a folder, stops the bundle with a cause that says so."""
    if stat.S_ISLNK(mode):
        raise GpuboxError("preflight", "bundle-symlink", f"{root.name}/ is a symlink", APP_LINK_FIX)
    if not stat.S_ISDIR(mode):
        raise _no_app(root, "is a file, not a folder" if stat.S_ISREG(mode) else "isn't a folder")


def build(root: Path, *, max_bytes: int = MAX_BYTES, extra: dict[str, bytes] | None = None) -> Bundle:
    """Bundle `root` (an app dir's app/), read under R6: from the realpath above the app dir, with no link followed
    anywhere. A symlinked app dir, gpubox.toml or app/, any symlink or hard-linked file inside, a FIFO or a bad name
    stops it; causes name the path, never what it points at. Then `extra` (path in the bundle -> bytes), each a
    regular file (mode 0644, time 0) in sorted order after app/'s, scanned like the others: plan's contract.json,
    from the contract plan showed, which no file on disk at that path overrides (that one is left out)."""
    extra = dict(extra or {})
    trusted, rel = safe_read.split(root.parent)
    dfd = safe_read.open_split(trusted, rel)  # a linked app dir: the directory fix
    if dfd is None:
        raise _no_app(root, "is missing")
    try:
        with contextlib.suppress(FileNotFoundError):  # refuses a symlinked gpubox.toml
            safe_read.read_at(dfd, APP_FILE, shown=APP_FILE, cap=safe_read.SMALL_CAP)
        with contextlib.suppress(FileNotFoundError):  # a missing app/ is the walk's to report, below
            _app_kind(root, os.stat(root.name, dir_fd=dfd, follow_symlinks=False).st_mode)
    finally:
        os.close(dfd)
    skipped: list[tuple[PurePosixPath, bool]] = []
    try:  # the walk is no-follow itself, so app/ swapped for a link after the lstat is refused there
        files = safe_read.read_tree(
            trusted,
            rel / root.name,
            include=included,
            shown="app/",
            skipped=skipped,
            max_files=MAX_FILES,
            max_path_bytes=MAX_PATH_BYTES,
            max_names_bytes=MAX_NAMES_BYTES,
            max_dirs=MAX_FILES,  # the folders it enters: a cap of their own, as many (Task 17 re-review N3-4)
        )
    except GpuboxError as e:
        if e.code == "missing":
            raise _no_app(root, "is missing") from None
        raise
    files = [f for f in files if f.rel not in extra]
    if not files:
        raise _no_app(root, "holds no files")
    files += [safe_read.File(rel, extra[rel], executable=False) for rel in sorted(extra)]
    return build_files(files, excluded=excluded_from(skipped), max_bytes=max_bytes)


# The SGLang adapter's bundle (adapter_bundle): its package's files, and the distribution that registers its hook as
# SGLang's plugin `gpubox`, found by importlib.metadata on PYTHONPATH=/opt/ml/model
ADAPTER_FILES = ("__init__.py", "adapter.py", "hook.py")
ADAPTER_DIST = {
    "gpubox_sglang-1.dist-info/METADATA": b"Metadata-Version: 2.1\nName: gpubox-sglang\nVersion: 1\n",
    "gpubox_sglang-1.dist-info/entry_points.txt": b"[sglang.srt.plugins]\ngpubox = gpubox_sglang.hook:main\n",
}
JOBS_FILES = ("__init__.py", "sglang_jobs.py")  # the Serve app of an SGLang deployment on Ray Serve, and its package


def adapter_bundle(*, jobs: bool = False) -> Bundle:
    """The code bundle an sglang deployment's copy runs (plan Task 3): gpubox.sglang_adapter as gpubox_sglang, and its
    plugin registration; with `jobs` ([eks] nodes = 1, research 2026-11-13) also serve_runtime's Serve app as
    gpubox_serve/ (JOBS_FILES), which the Ray containers import from the same ConfigMap. build_files' fixed order and
    times: the same gpubox gives the same sha256."""
    package, runtime = resources.files("gpubox.sglang_adapter"), resources.files("gpubox.serve_runtime")
    files = [safe_read.File(f"gpubox_sglang/{n}", package.joinpath(n).read_bytes(), False) for n in ADAPTER_FILES]
    files += [safe_read.File(rel, data, False) for rel, data in ADAPTER_DIST.items()]
    files += [safe_read.File(f"gpubox_serve/{n}", runtime.joinpath(n).read_bytes(), False) for n in JOBS_FILES if jobs]
    return build_files(files)


def upload(s3, bucket: str, bundle: Bundle, key: str | None = None) -> PhaseDetail:
    """Content-addressed, so an existing key already holds these bytes: IfNoneMatch makes the upload write-once."""
    try:
        s3.put_object(
            Bucket=bucket, Key=key or bundle.key, Body=bundle.data, IfNoneMatch="*", ContentType="application/gzip"
        )
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        exists = False
        if code in {"ConditionalRequestConflict", "409"}:
            try:
                s3.head_object(Bucket=bucket, Key=key or bundle.key)
                exists = True
            except (ClientError, BotoCoreError):
                pass
        if conditional_outcome(code, exists) == "reused":
            return {"reused": True, "bytes": len(bundle.data)}
        raise ship_error(e, "upload the bundle") from e
    except (Boto3Error, BotoCoreError) as e:
        raise ship_error(e, "upload the bundle") from e
    return {"reused": False, "bytes": len(bundle.data)}

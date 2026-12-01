"""A training run's data (M1c ruling R4): the files of the app's data/ folder, content-addressed under
datasets/<digest>/ (one S3 object per file, gpubox-manifest.json last with IfNoneMatch, as ship/model_dir), leased
like every shared blob, uploaded only after consent. Read no-follow and capped (safe_read)."""

from __future__ import annotations

import codecs
import functools
import hashlib
import io
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from boto3.exceptions import Boto3Error
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import safe_read
from gpubox.errors import GpuboxError
from gpubox.ids import content_hash
from gpubox.ship import model_dir
from gpubox.ship.weights import MANIFEST, ship_error

if TYPE_CHECKING:
    from pathlib import Path

PREFIX, MAX_FILES, SHOWN = "datasets/", 10_000, 20
DATA_CAP = 1 << 30  # shortcut: the whole data/ folder is read into memory at plan; add S3 input before larger data
_refuse = functools.partial(GpuboxError, "preflight")


@dataclass(frozen=True)
class Dataset:
    digest: str
    files: tuple[tuple[str, int, str], ...]  # (rel, bytes, sha256)
    test: str
    test_sha256: str
    root: str = PREFIX  # an EKS run's: bundles/eks/<id>/, the one prefix its Pod Identity role reads

    @property
    def prefix(self) -> str:
        return f"{self.root}{self.digest}/"

    @property
    def size(self) -> int:
        return sum(n for _, n, _ in self.files)


def scan(root: Path, test: str) -> tuple[Dataset, list[safe_read.File]]:
    trusted, rel = safe_read.split(root.parent)  # as bundle.build: no link followed below the app dir
    try:
        files = safe_read.read_tree(
            trusted,
            rel / root.name,
            include=lambda _rel, _is_dir: True,
            shown=f"{root.name}/",
            cap_total=DATA_CAP,
            max_files=MAX_FILES,
            max_dirs=MAX_FILES,
        )
    except GpuboxError as e:
        if e.code == "bundle-too-large":  # safe_read's advice is about app/
            raise _refuse(
                "train-data-too-large",
                f"{root.name}/ holds more than 1 GiB or {MAX_FILES:,} files",
                "sample or shard it (S3 input comes later)",
            ) from e
        if e.code != "missing":
            raise
        files = []
    if not files:
        raise _refuse("train-data-empty", f"{root.name}/ holds no files", "put the training and test files there")
    if any(f.rel == MANIFEST for f in files):
        raise _refuse("dataset-reserved-name", f"{root.name}/{MANIFEST} is gpubox's own name", "rename it")
    if test not in {f.rel for f in files}:
        raise _refuse(
            "train-test-missing",
            f"the test file {root.name}/{test} isn't there",
            "put the held-out test split there, or set [train] test",
        )
    rows = tuple((f.rel, len(f.data), hashlib.sha256(f.data).hexdigest()) for f in files)
    sha = {r: s for r, _, s in rows}
    return Dataset(content_hash(sha), rows, test, sha[test]), files


def is_text(data: bytes) -> bool:
    dec = codecs.getincrementaldecoder("utf-8")()  # slices: a 1 GiB file never gets a second full-size copy
    try:
        for i in range(0, len(data), 1 << 20):
            dec.decode(data[i : i + (1 << 20)])
        dec.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def _lines(data: bytes):  # lazily: a 1 GiB file never becomes a second list of lines
    return (x.strip() for x in io.BytesIO(data))


def _header(line: bytes) -> bool:
    """A first line both files share is a header (a CSV's column names, quoted or numeric ones too) unless it is a
    JSON row of its own: an object or an array."""
    try:
        return not isinstance(json.loads(line), (dict, list))
    except ValueError:
        return True


def overlap(files: list[safe_read.File], test: str) -> list[str]:
    """Rows of the test file seen again elsewhere (R8): a byte-identical file, or, when both are text, a line
    (whitespace-stripped, blank lines and a shared header left out). Pure."""
    t = next(f for f in files if f.rel == test)
    text = is_text(t.data)
    rows, hits = {x for x in _lines(t.data) if x} if text else set(), []
    first = next(_lines(t.data), b"")
    for f in files:
        if f.rel == test:
            continue
        if f.data == t.data:
            hits.append(f.rel)
        elif text and is_text(f.data):
            for i, x in enumerate(_lines(f.data), 1):
                header = i == 1 and x == first and _header(x)
                if x and x in rows and not header:
                    hits.append(f"{f.rel}:{i}")
                    if len(hits) >= SHOWN:
                        return hits
    return hits[:SHOWN]


def upload(s3, bucket: str, ds: Dataset, files: list[safe_read.File]) -> dict:
    """Each file to ds.prefix + rel, then the manifest last (model_dir.ModelDir.put_manifest): {"files", "bytes"}, or
    {"reused": True} when another writer completed the prefix first."""
    try:
        model_dir.run_copies(lambda f: s3.put_object(Bucket=bucket, Key=ds.prefix + f.rel, Body=f.data), files)
        if model_dir.ModelDir(s3, bucket, ds.prefix).put_manifest(model_dir.manifest(ds.digest, len(files))):
            return {"reused": True}
    except (ClientError, Boto3Error, BotoCoreError) as e:
        raise ship_error(e, "upload the training data") from e
    return {"files": len(files), "bytes": ds.size}

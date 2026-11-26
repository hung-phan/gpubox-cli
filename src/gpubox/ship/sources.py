"""Where a model's files come from (WeightsSource): a Hugging Face Hub repo, a folder on this machine, or an S3 prefix
the account can read (human, 2026-11-13: deploy a model the person built or trained, with no Hub repo). Each gives
the files' metadata as detection reads a Hub repo's (HubMeta), the small files detection parses, and puts the
selected files into the account's gpubox bucket under the content-addressed weights layout (ship.weights.stage), so
SageMaker and EKS read them as they read staged Hub weights.

A folder's or a prefix's revision is a content digest of its files (digest): a new digest when a file changes, the
same one (and a `none` plan) when none does. Its model ID is local/<name> or s3/<name>, a name for the weights layout
only: the Hub is never read for it."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from gpubox import ids
from gpubox.detect import configs
from gpubox.detect.hub import HubMeta, fetch, licence_of
from gpubox.detect.rules import ENCODER_LIBRARY
from gpubox.errors import GpuboxError
from gpubox.escape import shown

if TYPE_CHECKING:
    from collections.abc import Sequence

# no * or ? in the prefix: an operator session's policy names it (session_policy.build), where they would be wildcards
S3_URI = re.compile(r"s3://(?P<bucket>[a-z0-9][a-z0-9.-]{1,61}[a-z0-9])(?:/(?P<prefix>[^\x00-\x1f*?\"\\]*))?\Z")
CARD = "README.md"  # a model card's front matter: pipeline_tag, library_name, tags, licence (as the Hub reads it)
# The Hub's pipeline_tag for a model with no card, by its architecture's head (the auto classes' suffixes)
HEADS = (
    ("ForCausalLM", "text-generation"),
    ("LMHeadModel", "text-generation"),
    ("ForSequenceClassification", "text-classification"),
    ("ForTokenClassification", "token-classification"),
    ("ForQuestionAnswering", "question-answering"),
    ("ForMaskedLM", "fill-mask"),
)
# A sentence-encoder save's module list: it names the library, whose models embed text (rules.LIBRARY_TASKS); a
# cross-encoder save has none, and its head and its config make it a reranker (rules.choose_task)
ENCODER_FILE = "modules.json"
NOT_A_MODEL_FIX = (
    "point gpubox init at the folder (or s3:// prefix) that holds the model in the Hugging Face layout: config.json, "
    "the weights (*.safetensors or *.bin) and the tokenizer files, as save_pretrained writes them"
)


class WeightsSource(Protocol):
    """Where one model's files come from."""

    def meta(self, patterns: Sequence[str] = ()) -> HubMeta:
        """The files, their sizes and pins, and the metadata detection reads."""
        ...

    def read(self, meta: HubMeta, name: str) -> bytes:
        """One small file (a config), capped at configs.MAX_FILE."""
        ...

    def put(self, s3, bucket: str, prefix: str, files: list[str], oids: dict[str, str] | None, sizes) -> int:
        """Each file to s3://bucket/prefix<file>, checked against its pin first; returns the bytes put."""
        ...


@dataclass(frozen=True)
class HubSource:
    """A Hub repo at a revision: read with the person's own login (hub.fetch), staged file by file through
    ~/.gpubox/staging (ship.weights.fetch_each)."""

    repo: str
    revision: str = "main"

    def meta(self, patterns: Sequence[str] = ()) -> HubMeta:
        return fetch(self.repo, self.revision)

    def read(self, meta: HubMeta, name: str) -> bytes:
        return configs._download(meta, name)  # noqa: SLF001  the Hub's own capped read

    def put(self, s3, bucket: str, prefix: str, files: list[str], oids: dict[str, str] | None, sizes) -> int:
        from gpubox.ship.weights import fetch_each, staging_run

        total = 0
        with staging_run() as where:
            for f, path in fetch_each(self.repo, self.revision, files, oids, sizes, where):
                total += path.stat().st_size
                s3.upload_file(str(path), bucket, prefix + f)
        return total


def digest(oids: dict[str, str]) -> str:
    """The content digest a folder's or a prefix's plan pins as its revision (pure): sha256 over each staged name and
    its pin, cut to 40 hex characters, the weights layout's revision width (a Hub commit sha's)."""
    return ids.content_hash(sorted(oids.items()))[:40]


def model_name(kind: str, name: str) -> str:
    """local/<name> or s3/<name>, the folder's or prefix's last name made a valid model ID part (pure)."""
    part = re.sub(r"[^A-Za-z0-9_.-]+", "-", name)
    part = re.sub(r"-{2,}", "-", re.sub(r"\.{2,}", ".", part)).strip(".-")[:96].strip(".-")
    return f"{kind}/{part or 'model'}"


def not_a_model(where: str, why: str) -> GpuboxError:
    return GpuboxError("preflight", "not-a-model", f"{shown(where)} {why}", NOT_A_MODEL_FIX)


def card_of(text: str):
    """A model card's metadata (huggingface_hub's ModelCardData), or None for a README with no front matter or one
    that doesn't parse (it is the person's own text: a bad card only loses the hints)."""
    from huggingface_hub import ModelCard

    if not text.startswith("---"):
        return None
    try:
        return ModelCard(text, ignore_metadata_errors=True).data
    except Exception:
        return None


def files_meta(repo: str, sha: str, files: list[tuple[str, int]], oids: dict[str, str], source: str, read) -> HubMeta:
    """A folder's or prefix's HubMeta, as the Hub would list it: the card's pipeline_tag, library and tags, else the
    library a sentence-encoder save's files name (ENCODER_FILE) and the task the architecture's head names (HEADS). `read(name)` gives a small
    file's bytes."""
    names = {n for n, _ in files}
    card = card_of(read(CARD).decode("utf-8", errors="replace")) if CARD in names else None
    c = vars(card) if card else {}
    config = configs.parse(names, {"config.json": read("config.json")}).config if "config.json" in names else {}
    arch = tuple(a for a in config.get("architectures") or () if isinstance(a, str))
    library = c.get("library_name") or (ENCODER_LIBRARY if ENCODER_FILE in names else None)
    tag = c.get("pipeline_tag") or next((t for a in arch for head, t in HEADS if a.endswith(head)), None)
    tags = tuple(t for t in c.get("tags") or () if isinstance(t, str)) + ((library,) if library else ())
    return HubMeta(
        repo=repo,
        sha=sha,
        library_name=library,
        pipeline_tag=tag if isinstance(tag, str) else None,
        architectures=arch,
        tags=tags,
        gated=False,
        files=tuple(files),
        oids=tuple(sorted(oids.items())),
        licence=licence_of(card),
        source=source,
    )


def check_model(where: str, files: list[tuple[str, int]]) -> None:
    """not-a-model: no file at all, or neither a config.json nor a weight file of any format (pure)."""
    from gpubox.ship.weights import weight_formats

    if not files:
        raise not_a_model(where, "holds no files")
    if "config.json" not in {n for n, _ in files} and not weight_formats(files):
        raise not_a_model(where, "has no config.json and no weight file, so it isn't a model")


def hidden(name: str) -> bool:
    """A name under a dot folder or a dot file (.git, .cache/huggingface, .ipynb_checkpoints): never the model's."""
    return any(part.startswith(".") for part in name.split("/"))


def staged_names(files: list[tuple[str, int]], patterns: Sequence[str]) -> list[str]:
    """What any deploy of these files can stage, a Ray app's selection (the widest: an engine's is inside it), so
    only those are hashed and pinned."""
    from gpubox.ship.weights import select

    return [n for n, _ in select(files, code=True, patterns=patterns)]


@dataclass(frozen=True)
class LocalSource:
    """A folder on this machine in the Hugging Face layout. Its files are hashed at every plan (sha256, the oid
    ship.weights.verify_file checks) and uploaded from where they are: no staging copy on this disk."""

    root: Path

    def listing(self) -> list[tuple[str, int]]:
        """Every regular file under the folder (a link to one counts: a Hub cache snapshot is links), no dot names."""
        if not self.root.is_dir():
            raise not_a_model(str(self.root), "is not a folder on this machine")
        out = []
        for top, dirs, names in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for n in sorted(names):
                p = Path(top) / n
                rel = p.relative_to(self.root).as_posix()
                if not hidden(rel) and p.is_file():
                    out.append((rel, p.stat().st_size))
        return out

    def meta(self, patterns: Sequence[str] = ()) -> HubMeta:
        # shortcut: every plan hashes the staged files again (about 1 s a GB); cache by (path, size, mtime) when big
        # folders make plans slow
        files = self.listing()
        check_model(str(self.root), files)
        oids = {n: f"sha256:{sha256_of(self.root / n)}" for n in staged_names(files, patterns)}
        name = model_name("local", self.root.name)
        return files_meta(name, digest(oids), files, oids, str(self.root), self.read_file)

    def read_file(self, name: str) -> bytes:
        real = (self.root / name).resolve()
        if not real.is_file():
            raise not_a_model(str(self.root / name), "is not a regular file")
        return configs._read_capped(real, str(self.root), name)  # noqa: SLF001  the same cap as a Hub file's

    def read(self, meta: HubMeta, name: str) -> bytes:
        return self.read_file(name)

    def put(self, s3, bucket: str, prefix: str, files: list[str], oids: dict[str, str] | None, sizes) -> int:
        from gpubox.ship.weights import check_oid

        total = 0
        for name in files:
            path = self.root / name
            # shortcut: a file edited between this check and its upload goes up unchecked; hash while uploading if
            # that race ever matters (the person's own folder, seconds apart)
            check_oid(path, name, oids, repo=str(self.root), sha=prefix.rstrip("/").rsplit("/", 1)[-1])
            s3.upload_file(str(path), bucket, prefix + name)
            total += path.stat().st_size
        return total


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def unreadable_fix(bucket: str, prefix: str, region: str) -> str:
    """How to let the gpubox operator role read a prefix of the person's bucket: one bucket policy statement (same
    account), naming the role the gpubox stack in `region` made."""
    from gpubox.targets.sagemaker.session_policy import role_suffix

    role = f"gpubox{role_suffix(region)}" if region else ""
    statement = (
        '{"Effect": "Allow", "Principal": {"AWS": "arn:aws:iam::<account-id>:role/'
        + shown(role or "<operator role>")
        + '"}, '
        '"Action": ["s3:GetObject", "s3:ListBucket"], "Resource": ["arn:aws:s3:::' + shown(bucket) + '", '
        '"arn:aws:s3:::' + shown(bucket) + "/" + shown(prefix) + '*"]}'
    )
    return (
        f"add this statement to the bucket policy of {shown(bucket)}, so gpubox's operator role can read the prefix "
        f"(it copies the files from there): {statement}; then plan again"
    )


def key_fix(key: str, region: str) -> str:
    """How to let the gpubox operator role decrypt objects encrypted with a customer-managed KMS key: one key policy
    statement (a key policy, not IAM, because the role's own policy grants no kms: action)."""
    from gpubox.targets.sagemaker.session_policy import role_suffix

    role = f"gpubox{role_suffix(region)}" if region else "<operator role>"
    statement = (
        '{"Sid": "gpubox-decrypt", "Effect": "Allow", "Principal": {"AWS": "arn:aws:iam::<account-id>:role/'
        + shown(role)
        + '"}, "Action": "kms:Decrypt", "Resource": "*"}'
    )
    return (
        f"add this statement to the key policy of {shown(key)}, so gpubox's operator role can decrypt the objects it "
        f"copies (each apply's session may use this key only): {statement}; then plan again"
    )


# HeadObject's SSEKMSKeyId: a full key ARN (a multi-Region key's ID starts mrk-); the session policy names it
KMS_KEY_ARN = re.compile(r"arn:aws[a-z-]*:kms:[a-z0-9-]+:[0-9]{12}:key/[A-Za-z0-9-]+\Z")


def request_fields(meta: HubMeta) -> dict:
    """A weights request's source fields (hashed, so the approval covers them): Source, and for an S3 prefix its
    bucket's region when the copy crosses regions (SourceRegion) and the KMS keys staging decrypts with
    (SourceKeys, the session policy's kms:Decrypt), and how many files it lists (SourceFiles: the plan says how many
    of them aren't staged)."""
    return {
        **({"Source": meta.source, "SourceFiles": len(meta.files)} if meta.source else {}),
        **({"SourceRegion": meta.source_region} if meta.source_region else {}),
        **({"SourceKeys": list(meta.source_keys)} if meta.source_keys else {}),
    }


@dataclass(frozen=True)
class S3Source:
    """An S3 prefix in the Hugging Face layout. Its pins are the objects' ETags; staging copies each object inside S3
    into the gpubox bucket (CopySourceIfMatch: the copy is the object the plan listed), never through this machine.
    gpubox's operator role reads it, so the bucket's policy must let that role read the prefix (unreadable_fix)."""

    bucket: str
    prefix: str  # "" or ending in "/"
    s3: Any = None  # a boto3 S3 client as the operator role: plan's read; staging copies with the apply's own
    region: str = ""  # the gpubox stack's region: its operator role's name, for the fix

    @classmethod
    def parse(cls, uri: str, **kw) -> S3Source:
        m = S3_URI.match(uri)
        if not m:
            raise GpuboxError(
                "preflight",
                "bad-config",
                f"{shown(uri)} is not an S3 URI like s3://<bucket>/<prefix>",
                "give the bucket and the prefix that holds the model",
            )
        prefix = (m["prefix"] or "").strip("/")
        return cls(m["bucket"], f"{prefix}/" if prefix else "", **kw)

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}"

    def error(self, e, what: str, cls: str = "preflight") -> GpuboxError:
        from gpubox.targets.aws_session import scrub

        code = str((getattr(e, "response", None) or {}).get("Error", {}).get("Code", ""))
        if code in {"AccessDenied", "403", "AllAccessDisabled"}:
            return GpuboxError(
                cls,
                "source-unreadable",
                f"gpubox's operator role can't {what} {shown(self.uri)} ({code})",
                unreadable_fix(self.bucket, self.prefix, self.region),
            )
        if code in {"NoSuchBucket", "404", "NoSuchKey", "NotFound"}:
            return GpuboxError(
                cls,
                "source-not-found",
                f"{shown(self.uri)}: {code}",
                "check the bucket and the prefix, then plan again",
            )
        if code in {"PreconditionFailed", "412"}:
            return GpuboxError(
                cls,
                "source-changed",
                f"an object under {shown(self.uri)} changed after the plan listed it",
                "plan again and approve the new plan",
            )
        return GpuboxError(
            cls, "source-unreadable", f"{what} {shown(self.uri)}: {scrub(str(e))}", "check the bucket, then retry"
        )

    def listing(self) -> tuple[list[tuple[str, int]], dict[str, str]]:
        from botocore.exceptions import BotoCoreError, ClientError

        files, etags = [], {}
        try:
            for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix):
                for o in page.get("Contents") or []:
                    name = o["Key"][len(self.prefix) :]
                    if name and not name.endswith("/") and not hidden(name):
                        files.append((name, int(o.get("Size") or 0)))
                        etags[name] = str(o.get("ETag") or "").strip('"')
        except (ClientError, BotoCoreError) as e:
            raise self.error(e, "list") from e
        return sorted(files), etags

    def meta(self, patterns: Sequence[str] = ()) -> HubMeta:
        files, etags = self.listing()
        check_model(self.uri, files)
        oids = {n: f"s3-etag:{etags[n]}" for n in staged_names(files, patterns)}
        region, keys = self.bucket_region(), self.keys(list(oids), dict(files))  # before the reads: they may need a key
        last = self.prefix.rstrip("/").rsplit("/", 1)[-1] or self.bucket
        meta = files_meta(model_name("s3", last), digest(oids), files, oids, self.uri, self.read_file)
        return replace(meta, source_region="" if region in {"", self.region} else region, source_keys=keys)

    def bucket_region(self) -> str:
        """The bucket's region (HeadBucket: s3:ListBucket, which the bucket policy already grants)."""
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return str(self.s3.head_bucket(Bucket=self.bucket).get("BucketRegion") or "")
        except (ClientError, BotoCoreError) as e:
            raise self.error(e, "read the region of") from e

    def keys(self, names: Sequence[str], sizes: dict[str, int]) -> tuple[str, ...]:
        """The KMS keys the staged objects are encrypted with (HeadObject needs no decrypt), each checked with a
        one-byte read that does decrypt: a key whose policy doesn't let the operator role use it stops the plan."""
        from botocore.exceptions import BotoCoreError, ClientError

        found: dict[str, str] = {}
        try:
            for name in names:
                key = self.s3.head_object(Bucket=self.bucket, Key=self.prefix + name).get("SSEKMSKeyId")
                if key and (key not in found or not sizes.get(found[key])):
                    found[key] = name  # a non-empty object to read: an empty one's range read is InvalidRange
        except (ClientError, BotoCoreError) as e:
            raise self.error(e, "read") from e
        for key, name in found.items():
            if not sizes.get(name):
                continue
            try:
                self.s3.get_object(Bucket=self.bucket, Key=self.prefix + name, Range="bytes=0-0")["Body"].read()
            except ClientError as e:
                if str(e.response.get("Error", {}).get("Code", "")) not in {"AccessDenied", "403"}:
                    raise self.error(e, "read") from e
                raise GpuboxError(
                    "preflight",
                    "source-unreadable",
                    f"gpubox's operator role can't decrypt {shown(self.uri)}'s objects with KMS key {shown(key)}",
                    key_fix(key, self.region),
                ) from e
            except BotoCoreError as e:
                raise self.error(e, "read") from e
        return tuple(sorted(found))

    def read_file(self, name: str) -> bytes:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            got = self.s3.get_object(Bucket=self.bucket, Key=self.prefix + name)
            if int(got.get("ContentLength") or 0) > configs.MAX_FILE:
                raise configs._too_large(self.uri, name, int(got["ContentLength"]))  # noqa: SLF001
            return got["Body"].read(configs.MAX_FILE + 1)
        except (ClientError, BotoCoreError) as e:
            raise self.error(e, "read") from e

    def read(self, meta: HubMeta, name: str) -> bytes:
        return self.read_file(name)

    def put(self, s3, bucket: str, prefix: str, files: list[str], oids: dict[str, str] | None, sizes) -> int:
        from boto3.exceptions import Boto3Error
        from botocore.exceptions import BotoCoreError, ClientError

        total = 0
        for name in files:
            oid = (oids or {}).get(name, "")
            if oids is not None and not oid.startswith("s3-etag:"):
                raise GpuboxError("ship", "hub-mismatch", f"'{shown(name)}' has no ETag pin in the plan", "plan again")
            extra = {"CopySourceIfMatch": oid.removeprefix("s3-etag:")} if oid else {}
            try:
                s3.copy({"Bucket": self.bucket, "Key": self.prefix + name}, bucket, prefix + name, ExtraArgs=extra)
            except (ClientError, BotoCoreError, Boto3Error) as e:  # its own codes: stage reads a 412 as the manifest's
                raise self.error(e, "copy from", cls="ship") from e
            total += int((sizes or {}).get(name) or 0)
        return total


def source_of(text: str, *, base: Path | None = None, s3=None, region: str = "") -> LocalSource | S3Source:
    """gpubox.toml's `source` (or a plan request's): s3://<bucket>/<prefix>, else a folder, relative to `base` (the
    app dir) when it isn't absolute."""
    if text.startswith("s3://"):
        return S3Source.parse(text, s3=s3, region=region)
    path = Path(text).expanduser()
    return LocalSource((path if path.is_absolute() or base is None else base / path).resolve())


def is_source(text: str | None) -> bool:
    """Whether init's argument names a folder or an S3 prefix rather than a Hub ID (pure, but for the folder test)."""
    if not text:
        return False
    return text.startswith(("s3://", "/", "./", "../", "~")) or (
        not ids.MODEL_ID_RE.match(text) and Path(text).is_dir()
    )

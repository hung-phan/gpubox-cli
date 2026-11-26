"""Deployment IDs, resource names, content hashes and tags (interfaces doc section 5.7)."""

from __future__ import annotations

import hashlib
import json
import re
import secrets

from gpubox import __version__

SLUG_MAX = 24
ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,22}[a-z0-9])?-[0-9a-f]{6}\Z")
# The Hub client's repo-id rules (huggingface_hub.utils.validate_repo_id), for the org/name form gpubox needs: each part
# 1 to 96 of [A-Za-z0-9_.-], starting and ending with a letter, digit or `_`; no `--` or `..`; no trailing `.git`.
# \Z, not `$`, which would let a trailing newline through.
_ID_PART = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?"
MODEL_ID_RE = re.compile(rf"^(?!.*(?:--|\.\.))(?!.*\.git\Z){_ID_PART}/{_ID_PART}\Z")
# A Bedrock model ID (B3): a foundation model's <provider>.<name>, or a geographic cross-Region profile's
# <geo>.<provider>.<name> (GEOS, AWS's geographies: the CDK's CrossRegionInferenceProfileRegion but GovCloud's), as
# ListFoundationModels and ListInferenceProfiles write them; never a Hub ID (no "/"). No region prefix is a provider
# (P7), and "us.vendor" is no model. global. profiles, which route worldwide, are not in this build.
GEOS = ("us", "eu", "apac", "jp", "au")
BEDROCK_MODEL_RE = re.compile(
    r"(?:(?:us|eu|apac|jp|au)\.)?(?!(?:us|eu|apac|jp|au|global|us-gov)\.)[a-z0-9-]{1,32}\.[a-z0-9][a-z0-9._:-]{0,95}\Z"
)


def bedrock_fm(model: str) -> str:
    """The foundation model ID a geographic profile's ID holds (its ID with <geo>. in front, every one AWS lists), else
    the ID itself (pure)."""
    geo, _, rest = model.partition(".")
    return rest if geo in GEOS else model


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:SLUG_MAX].strip("-")
    return slug or "app"


def new_id(app: str) -> str:
    return f"{slugify(app)}-{secrets.token_hex(3)}"


def is_id(value: str) -> bool:
    return bool(ID_RE.fullmatch(value))  # `$` alone would let a trailing newline through


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_hash(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def hash8(request: dict) -> str:
    return content_hash(request)[:8]


def app_name(model_id: str) -> str:
    return model_id.split("/", 1)[1]


def bedrock_dir_name(model_id: str) -> str:
    return model_id.replace(":", "-")  # the whole ID: slugify cuts at SLUG_MAX and two versions would collide


def app_dir_name(model_id: str) -> str:
    org, name = model_id.split("/", 1)
    return f"{org}--{name}"


def endpoint_name(dep: str) -> str:
    return f"gpubox-{dep}"


def model_name(dep: str, request: dict) -> str:
    return f"gpubox-{dep}-{hash8(request)}"


def aws_tags(app: str, dep: str) -> list[dict]:
    return [
        {"Key": "gpubox:app", "Value": app},
        {"Key": "gpubox:deployment", "Value": dep},
        {"Key": "gpubox:version", "Value": __version__},
    ]

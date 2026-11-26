"""`gpubox config`: create, show and change ~/.gpubox/config.toml (interfaces doc 5.3). No AWS or Kubernetes call:
a profile is checked against the person's AWS config files, a region against the ones gpubox pins images in."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from pathlib import Path

import tomli_w

from gpubox import config
from gpubox.capped import read_small
from gpubox.errors import UsageError

KEYS = tuple(sorted([f"aws.{k}" for k in config.AWS_KEYS] + [f"eks.{k}" for k in config.USER_EKS_KEYS]))
STACK_RE = re.compile(r"[A-Za-z][-A-Za-z0-9]{0,127}\Z")  # a CloudFormation stack name


def split_key(key: str) -> tuple[str, str]:
    if key not in KEYS:
        raise UsageError(f"unknown key {key!r}: config.toml takes {', '.join(KEYS)} (it never holds keys or tokens)")
    table, name = key.split(".")
    return table, name


def check_value(key: str, value: str) -> None:
    """Refuse a value gpubox would not use; botocore and the region list are read lazily (cli loads neither)."""
    if key == "aws.profile":
        from botocore.session import Session  # reads the AWS config files only

        profiles = sorted(Session().available_profiles)
        if value not in profiles:
            raise UsageError(
                f"AWS profile {value!r} isn't in your AWS config; it defines: {', '.join(profiles) or 'none'}"
            )
    elif key == "aws.region":
        from gpubox.targets.sagemaker.aws import offered_in

        if value not in offered_in("ec2"):  # AWS's list (botocore's endpoint data); plan checks the target's service
            raise UsageError(
                f"{value!r} isn't a commercial AWS region (botocore's list of the aws partition's regions)"
            )
    elif key == "aws.stack":
        if not STACK_RE.match(value):
            raise UsageError("a stack name starts with a letter, then letters, digits and -, at most 128 characters")
    elif not config.CONTEXT_RE.match(value):
        raise UsageError("a kube context is printable ASCII with no spaces, at most 253 characters")


def _text(path: Path) -> str:
    return read_small(path, follow=True).decode()


def show(path: Path | None = None) -> dict:
    """The file, and each effective value with where it comes from. A file UserConfig.load refuses raises its error."""
    path = path or config.UserConfig.path()
    user = config.UserConfig.load(path)
    raw = config.tomllib.loads(_text(path)) if path.exists() else {}
    values = {
        "aws.profile": user.aws.profile,
        "aws.region": user.aws.region,
        "aws.stack": user.aws.stack,
        "eks.context": user.eks_context or None,
    }
    return {
        "v": 1,
        "path": str(path),
        "exists": path.exists(),
        "values": {
            k: {"value": v, "source": "file" if split_key(k)[1] in raw.get(split_key(k)[0], {}) else "default"}
            for k, v in values.items()
        },
    }


def edit(key: str, value: str | None, path: Path | None = None) -> tuple[str, bool, bool]:
    """Set (or, with None, remove) a key; returns the new file text, whether it changed and whether the old file had
    comments (a rewrite drops them). The new file is checked by UserConfig.load before it replaces the old one."""
    table, name = split_key(key)
    path = path or config.UserConfig.path()
    config.UserConfig.load(path)  # an existing file gpubox refuses is left alone, with its own error
    if value is not None:
        check_value(key, value)
    old = _text(path) if path.exists() else ""
    data = config.tomllib.loads(old)
    if value is None:
        if name not in data.get(table, {}):
            return old, False, False
        del data[table][name]
        if not data[table]:
            del data[table]
    else:
        data.setdefault(table, {})[name] = value
    new = tomli_w.dumps(data)
    if new == old:
        return old, False, False
    # shortcut: "#" anywhere counts as a comment (a value holding one is told too), fine for a one-line note
    commented = "#" in old
    target = Path(os.path.realpath(path))  # a dotfiles link stays a link
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".config-", suffix=".toml")  # mode 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(new)
            f.flush()
            os.fsync(f.fileno())
        config.UserConfig.load(Path(tmp))
        Path(tmp).replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise
    return new, True, commented

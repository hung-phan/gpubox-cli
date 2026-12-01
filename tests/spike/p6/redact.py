"""Redaction for everything the P6 spikes write into the worktree (human rule, 2026-10-12: no credentials or account
information in any file that may be committed).

`redact(obj)` rewrites every string (dict keys too) before it reaches a file:
- the test account's ID, and any other 12-digit account ID except AWS's own public registries, becomes `<account-id>`;
- the admin principal's role name becomes `<admin-role>`, and every role session name becomes `<session>`;
- this machine's home directory (both spellings) becomes `<home>`, the projects tree `/workplace/<user>`, the login
  name `<user>`, the uid `<uid>`, the host name `<hostname>` and this host's own addresses `<host-address>`.

Account, region and profile names come from the environment, with tests/spike/sm.py's constants as the fallback.
"""

from __future__ import annotations

import getpass
import os
import re
import socket
from functools import cache
from pathlib import Path
from typing import Any

# AWS-owned public accounts that may stay (DLC and SageMaker image registries).
PUBLIC_ACCOUNTS = frozenset({"763104351884", "683313688378"})


def account() -> str:
    from tests.spike import sm

    return os.environ.get("GPUBOX_AWS_ACCOUNT") or sm.ACCOUNT


def region() -> str:
    from tests.spike import sm

    return os.environ.get("GPUBOX_AWS_REGION") or sm.REGION


_admin_role: list[str] = []


def set_admin_role(name: str) -> None:
    """The admin principal's role name, learned at runtime from GetCallerIdentity (never a literal in code)."""
    if name and name not in _admin_role:
        _admin_role.append(name)


def interface_addresses() -> list[str]:
    """This host's own addresses (gpubox ui's kernel read), loopback and link-local left out: those name no host."""
    import ipaddress

    from gpubox.ui.listen import kernel_addresses

    return [
        a
        for a in kernel_addresses() or []
        if not (ipaddress.ip_address(a).is_loopback or ipaddress.ip_address(a).is_link_local)
    ]


@cache
def _local() -> list[tuple[re.Pattern[str], str]]:
    home = os.path.realpath(Path.home())
    rules: list[tuple[re.Pattern[str], str]] = []
    for spelling in sorted({home, str(Path.home()), f"/home/{Path(home).name}"}, key=len, reverse=True):
        rules.append((re.compile(re.escape(spelling) + r"(?=/|\b|$)"), "<home>"))
    user = getpass.getuser()
    rules.append((re.compile(rf"/workplace/{re.escape(user)}(?=/|\b|$)"), "/workplace/<user>"))
    rules.append((re.compile(rf"\b{re.escape(user)}\b"), "<user>"))
    rules.append((re.compile(rf"(?<![\d.]){os.getuid()}(?![\d.])"), "<uid>"))
    host = socket.gethostname()
    if host:
        rules.append((re.compile(re.escape(host)), "<hostname>"))
        short = host.split(".", 1)[0]
        if len(short) >= 6:
            rules.append((re.compile(rf"\b{re.escape(short)}\b"), "<hostname>"))
    for addr in interface_addresses():
        rules.append((re.compile(rf"(?<![\d.:]){re.escape(addr)}(?![\d.])"), "<host-address>"))
    return rules


ACCOUNT_ID = re.compile(r"(?<![0-9A-Za-z])\d{12}(?![0-9A-Za-z])")  # ARN, bucket, text: never inside a hash
SESSION = re.compile(r"(assumed-role/[^/\s\"']+/)[^\s\"',;)]+")


def text(s: str) -> str:
    s = SESSION.sub(r"\1<session>", s)
    for name in _admin_role:
        s = s.replace(name, "<admin-role>")
    s = ACCOUNT_ID.sub(lambda m: m.group(0) if m.group(0) in PUBLIC_ACCOUNTS else "<account-id>", s)
    for pat, rep in _local():
        s = pat.sub(rep, s)
    return s


def redact(obj: Any) -> Any:
    if isinstance(obj, str):
        return text(obj)
    if isinstance(obj, dict):
        return {redact(k) if isinstance(k, str) else k: redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj


def leaks(blob: str) -> list[str]:
    """What a written file still holds that the rule forbids (a check, run on every file after it's written)."""
    found = []
    acct = account()
    if acct in blob:
        found.append("the test account ID")
    if ACCOUNT_ID.search(blob) and any(m not in PUBLIC_ACCOUNTS for m in ACCOUNT_ID.findall(blob)):
        found.append("a 12-digit account ID")
    home = os.path.realpath(Path.home())
    if home in blob or str(Path.home()) in blob:
        found.append("the home path")
    if re.search(rf"\b{re.escape(getpass.getuser())}\b", blob):
        found.append("the login name")
    for name in _admin_role:
        if name in blob:
            found.append("the admin role name")
    if re.search(r"assumed-role/[^/\s\"']+/(?!<session>)[^\s\"',;)]+", blob):
        found.append("a role session name")
    if re.search(r"\"(AccessKeyId|SecretAccessKey|SessionToken)\"\s*:", blob):
        found.append("credentials")
    return found


def write_redacted(path: Path, obj: Any) -> Path:
    """Write JSON with redact() applied, and refuse if anything the human's rule forbids is still in it."""
    import json

    blob = json.dumps(redact(obj), indent=2, default=str) + "\n"
    blob = text(blob)  # values json.dumps rendered from non-strings (default=str)
    if found := leaks(blob):
        raise RuntimeError(f"refusing to write {path.name}: it still holds {', '.join(sorted(set(found)))}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(blob, encoding="utf-8")
    return path

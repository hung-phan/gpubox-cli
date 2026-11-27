"""Real wheels and sdists for vendoring tests: uv resolves and installs them from a local --find-links folder, offline.
A wheel is a zip with its dist-info (PEP 427); nothing here imitates uv."""

from __future__ import annotations

import base64
import hashlib
import io
import tarfile
import zipfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

EPOCH = (1980, 1, 1, 0, 0, 0)


def _digest(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def make_wheel(
    where: Path,
    name: str,
    version: str,
    *,
    tag: str = "py3-none-any",
    files: dict[str, bytes] | None = None,
    requires: tuple[str, ...] = (),
) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    mod = name.replace("-", "_")
    info = f"{mod}-{version}.dist-info"
    entries = dict(files or {f"{mod}/__init__.py": f"VERSION = {version!r}\n".encode()})
    meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n" + "".join(
        f"Requires-Dist: {r}\n" for r in requires
    )
    entries[f"{info}/METADATA"] = meta.encode()
    entries[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: gpubox-tests\nRoot-Is-Purelib: true\nTag: {tag}\n".encode()
    )
    record = [f"{p},sha256={_digest(d)},{len(d)}" for p, d in entries.items()] + [f"{info}/RECORD,,"]
    entries[f"{info}/RECORD"] = ("\n".join(record) + "\n").encode()
    path = where / f"{mod}-{version}-{tag}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p, d in sorted(entries.items()):
            z.writestr(zipfile.ZipInfo(p, EPOCH), d)
    return path


def make_sdist(where: Path, name: str, version: str) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    base = f"{name.replace('-', '_')}-{version}"
    path = where / f"{base}.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for rel, data in {
            f"{base}/PKG-INFO": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
            f"{base}/setup.py": b"raise SystemExit('a test sdist: never built')\n",
        }.items():
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def offline_index(where: Path) -> tuple[str, ...]:
    """uv's flags for a local, offline index of `where`."""
    return ("--offline", "--no-index", "--find-links", str(where))

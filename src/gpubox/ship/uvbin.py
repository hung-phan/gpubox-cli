"""The pinned uv's executable (pyproject: uv==0.12.13). Pure: it finds a path and runs nothing, so gpubox doctor may
import it (tests/unit/test_doctor.py ALLOWED_IMPORTS)."""

from __future__ import annotations

from pathlib import Path

# gpubox isn't on PyPI yet (README: a PyPI name comes at publish time): a pip install of the name could fetch another's
UV_FIX = "reinstall gpubox from your clone: uv tool install --reinstall <path-to-clone>"


def binary() -> Path | None:
    try:
        from uv import find_uv_bin
    except ImportError:  # pragma: no cover  uv is a declared dependency; a broken install is doctor's to report
        return None
    try:
        return Path(find_uv_bin())
    except FileNotFoundError:  # pragma: no cover  the wheel ships the binary; a broken install is doctor's to report
        return None

"""The `sglang.srt.plugins` entry point `gpubox` (the bundle's entry_points.txt): the DLC's `python3 -m
sglang.launch_server` calls load_plugins() before it parses a flag (launch_server.py:79), so the adapter runs in that
process and its SystemExit ends it; load_plugins() catches Exception only (srt/plugins/__init__.py:129-136), and the LLM
server never parses its flags. In `sglang serve`, the adapter's child (GPUBOX_SGLANG_CHILD), it does nothing."""

from __future__ import annotations

import os

from . import adapter


def main() -> None:
    if os.environ.get("GPUBOX_SGLANG_CHILD"):
        return
    try:
        code = adapter.main()
    except Exception as e:  # load_plugins would swallow it, and the LLM server parse the flags: end here instead
        code = adapter.exited(2, f"{type(e).__name__}: {e}")
    raise SystemExit(code)

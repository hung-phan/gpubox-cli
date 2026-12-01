"""gpubox's SGLang adapter's HTTP half on 127.0.0.1 for the tests that need a real adapter and no SGLang (the local and
aws tiers of serve_runtime/sglang_jobs.py): a node-rank adapter answers ping (its rank serves no SGLang HTTP), a rank-0
one stays loading. Nothing listens on SGLang's own port."""

import socket
import threading

import pytest

from gpubox.sglang_adapter import adapter


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def nothing_on_sglangs_port() -> None:
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", int(adapter.SGLANG.rsplit(":", 1)[1]))) != 0, "something listens on 30010"


@pytest.fixture
def adapter_at(tmp_path):
    """Starts the adapter's HTTP half for `rank` on a free 127.0.0.1 port; its base URL."""
    nothing_on_sglangs_port()
    servers = []

    def start(rank: int) -> str:
        jobs = adapter.Jobs("video", out=tmp_path / "out", inp=tmp_path / "in", rank=rank)
        httpd = adapter.serve("127.0.0.1", 0, jobs)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()

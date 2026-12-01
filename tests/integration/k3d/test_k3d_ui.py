"""gpubox ui's calls to an EKS deployment on the real KubeRay operator (M4b Task 6): /r/ and the page's invoke go
through one kept `kubectl port-forward` on 127.0.0.1 (portforward.Forwards), reused between calls, reopened when it
dies, never opened for a context moved to another cluster, and gone with the UI."""

from __future__ import annotations

import re
import socket
import subprocess
import time

import pytest

from gpubox import state
from gpubox.ledger import Ledger
from gpubox.targets.eks import portforward
from gpubox.targets.eks.kube import Kube
from gpubox.ui.server import UiServer
from tests.harness.ui_client import client, post as page_post
from tests.integration.k3d.conftest import kubeconfig_copy
from tests.integration.k3d.test_k3d_deploy import deploy, full_plan
from tests.integration.local.test_proxy_surface import code, post

pytestmark = pytest.mark.network
ECHO = {"payload": {"x": 1}}


def listening(pid: int) -> list[str]:
    """The local addresses `pid` listens on (ss -ltnp, filtered to that pid)."""
    out = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True, check=True).stdout  # noqa: S607
    return [line.split()[3] for line in out.splitlines() if re.search(rf"\bpid={pid},", line)]


def gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as fh:  # noqa: PTH123
            return fh.read().split()[2] == "Z"  # a zombie: exited, not yet reaped
    except FileNotFoundError:
        return True


@pytest.fixture
def ui(echo, approve_plan):
    """A deployed echo app and gpubox ui in-process on 127.0.0.1, port 0. At its stop no kubectl it ran is left, and
    nothing it ran listens."""
    cluster, _home, d, dep = echo
    deploy(full_plan(d), approve_plan)  # its ready waits for the ready worker
    srv = UiServer(0).start_in_thread()
    pids: list[int] = []
    try:
        yield srv, dep, pids, cluster
    finally:
        srv.stop()
        pool = srv.forwards._pool
        pids += [o.child.pid for o in (pool._open.values() if pool else [])]
        assert all(gone(p) and listening(p) == [] for p in pids), pids


def only(srv) -> portforward._Open:
    (opened,) = srv.forwards.pool()._open.values()
    return opened


def answers(srv, dep) -> None:
    r = post(srv, "/predict", b'{"x": 1}', dep=dep)
    assert r.status_code == 200 and r.json() == ECHO, r.text


def test_the_proxy_reaches_an_eks_deployment(ui):
    srv, dep, pids, _cluster = ui
    answers(srv, dep)
    first = only(srv)
    pids.append(first.child.pid)
    answers(srv, dep)
    asked = post(
        srv, "/predict", b'{"x": 1, "stream": true}', dep=dep
    )  # a stream asked: the app's JSON comes back whole
    assert asked.status_code == 200 and asked.json() == {"payload": {"x": 1, "stream": True}}, asked.text
    page = page_post(client(srv), srv, f"/api/d/{dep}/invoke", {"x": 1})
    assert page.status_code == 200 and page.json() == ECHO, page.text
    assert only(srv) is first  # one kubectl for all three calls
    assert listening(first.child.pid) == [f"127.0.0.1:{first.port}"]  # one listener, on loopback only
    pool = srv.forwards.pool()
    release = pool.hold(*_key(dep))
    pool.idle(now=time.monotonic() + portforward.IDLE_S)  # held: the sweep leaves it
    pool.drop(*_key(dep), unheld=True)  # as a refused connect does: held, so it stays
    assert only(srv) is first
    release()
    pool.idle(now=time.monotonic() + portforward.IDLE_S)
    assert pool._open == {} and pool._gates == {} and gone(first.child.pid) and listening(first.child.pid) == []


def _key(dep: str) -> tuple[Kube, str]:
    h = Ledger(state.ledger_path(dep)).replay().header or {}
    return Kube(h["context"], h["namespace"]), f"gpubox-{dep}-serve-svc"


def test_a_dead_forward_is_reopened(ui):
    srv, dep, pids, _cluster = ui
    answers(srv, dep)
    first = only(srv)
    srv.forwards.pool().drop(*_key(dep))
    assert gone(first.child.pid)
    answers(srv, dep)
    second = only(srv)
    second.child.terminate()  # its kubectl dies under the pool
    second.child.wait()
    answers(srv, dep)
    third = only(srv)
    with socket.socket() as s:  # a forward that refuses the connect: dropped, and the call tried again
        s.bind(("127.0.0.1", 0))
        third.port = s.getsockname()[1]
    answers(srv, dep)
    fourth = only(srv)
    pids += [o.child.pid for o in (first, second, third, fourth)]
    assert len({o.child.pid for o in (first, second, third, fourth)}) == 4 and gone(third.child.pid)


def test_a_moved_context_is_refused(ui, tmp_path, monkeypatch):
    """The context now sits on a cluster entry named otherwise (the same server), as in
    test_apply_refuses_a_context_moved_to_another_cluster: 409 identity-mismatch, and no forward opens."""
    srv, dep, _pids, cluster = ui

    def renamed(cfg: dict) -> None:
        cfg["clusters"][0]["name"] = "k3d-renamed"
        for c in cfg["contexts"]:
            c["context"]["cluster"] = "k3d-renamed"

    monkeypatch.setenv("KUBECONFIG", kubeconfig_copy(cluster, tmp_path / "moved", renamed))
    r = post(srv, "/predict", b'{"x": 1}', dep=dep)
    assert code(r) == (409, "identity-mismatch") and "name" in r.json()["error"], r.text
    assert srv.forwards._pool is None or srv.forwards.pool()._open == {}  # no forward opened

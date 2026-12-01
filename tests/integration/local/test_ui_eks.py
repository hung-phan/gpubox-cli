"""gpubox ui's calls to an EKS deployment (M4b Task 6), offline: the real kubectl and a temp kubeconfig whose cluster
nothing listens on, the UI's in-process server on 127.0.0.1. What reaches a real cluster is
tests/integration/k3d/test_k3d_ui.py."""

from __future__ import annotations

import http.server
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

from gpubox import state
from gpubox.config import TargetName
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.invoke import eks
from gpubox.ledger import Ledger
from gpubox.targets.eks import portforward
from gpubox.targets.eks.kube import Kube, cluster_of
from gpubox.ui.server import UiServer
from tests.harness.helpers import NO_AWS
from tests.harness.ui_client import client, post as page_post
from tests.integration.local.test_cli_eks import CTX, NS, kubeconfig
from tests.integration.local.test_proxy_surface import code, post

DEP = "echo-a1b2c3"
needs_kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")


def our_forwards() -> list[int]:
    """Every kubectl on this machine running gpubox's port-forward of this file's deployment, found through
    /proc/<pid>/cmdline (orphans included; never pgrep -f). Its Service name is this file's own and its KUBECONFIG
    this test's, so the parallel workers' other tests (this file's too, on the same deployment ID) don't count."""
    want, mine = f"svc/gpubox-{DEP}-serve-svc".encode(), os.environ["KUBECONFIG"].encode()
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            env = (proc / "environ").read_bytes().split(b"\0")
        except OSError:  # gone meanwhile, or not ours to read
            continue
        theirs = any(e.startswith(b"KUBECONFIG=") and mine in e for e in env)
        if argv[0].endswith(b"kubectl") and b"port-forward" in argv and want in argv and theirs:
            found.append(int(proc.name))
    return found


@pytest.fixture
def server(gpubox_home, tmp_path, monkeypatch):
    """An EKS deployment as a deploy leaves it (the ledger header pinned to the kubeconfig's cluster, plan.json with
    the contract and wake = "traffic", so no RayService read comes first) and gpubox ui on 127.0.0.1."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KUBECONFIG", kubeconfig(tmp_path, CTX))
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    state.put_deployment(DEP, {"target": "eks", "state": "serving", "app_dir": str(app_dir)})
    pinned = cluster_of(CTX) if shutil.which("kubectl") else {}
    Ledger(state.ledger_path(DEP)).append(
        "header",
        deployment=DEP,
        target="eks",
        plan_hash="1" * 64,
        command="deploy",
        context=CTX,
        namespace=NS,
        **pinned,
    )
    contract = catalog.load().contract("custom", "ray", deployment=DEP).to_dict()
    state.atomic_write_json(
        state.plan_path(DEP), {"command": "deploy", "contract": contract, "wake": "traffic", "warm_s": 14400}
    )
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def _error(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


def test_every_forward_binds_127_0_0_1_and_the_serve_port_only():
    args = portforward.argv(Kube("ctx", "ns"), "gpubox-x-serve-svc")
    assert args[args.index("--address") + 1] == "127.0.0.1" and args.count("--address") == 1
    assert args[-1] == ":8000" and "0.0.0.0" not in args
    with pytest.raises(ValueError, match="only the Serve port"):
        portforward.argv(Kube("ctx", "ns"), "gpubox-x-serve-svc", 8265)


@needs_kubectl
def test_an_unreachable_cluster_is_502_port_forward_failed_and_leaves_no_listener(server):
    r = post(server, "/predict", b'{"x": 1}', dep=DEP)
    assert code(r) == (502, "port-forward-failed") and "refused" in r.json()["error"]
    page = page_post(client(server), server, f"/api/d/{DEP}/invoke", {"x": 1})
    assert _error(page) == (502, "port-forward-failed")
    assert our_forwards() == []  # no kubectl left, so none listens
    assert server.forwards.pool()._open == {}  # a failed start keeps nothing


@needs_kubectl
def test_a_job_on_an_unreachable_cluster_is_502_port_forward_failed_through_the_kept_forwards(server):
    """The page's job on an EKS deployment goes through the UI's kept forwards (JobInvoker.connect's `pool`): the real
    kubectl, a cluster nothing listens on, so the submit is the forward's failure, no job is started, and no kubectl
    is left. A deployment that serves no jobs is refused first."""
    c = client(server)
    r = page_post(c, server, f"/api/d/{DEP}/job", {"prompt": "a fox"})
    assert _error(r) == (400, "no-jobs")  # the fixture's Ray app
    plan = json.loads(state.plan_path(DEP).read_text())
    video = catalog.load().contract("image-to-video", "sglang", deployment=DEP).to_dict()
    state.atomic_write_json(state.plan_path(DEP), {**plan, "contract": video})
    r = page_post(c, server, f"/api/d/{DEP}/job", {"prompt": "a fox"})
    assert _error(r) == (502, "port-forward-failed") and "refused" in r.json()["error"]["cause"]
    assert server.jobs.runs == {}  # it never had an ID
    assert our_forwards() == [] and server.forwards.pool()._open == {}


@pytest.mark.parametrize(("indexed", "want"), [("deleted", (404, "not-deployed")), ("stopped", (409, "zero-copies"))])
def test_a_deleted_or_stopped_deployment_is_refused_with_no_kubectl_call(server, monkeypatch, tmp_path, indexed, want):
    """No kubectl on PATH: a kubectl call would be kubectl-missing."""
    monkeypatch.setenv("PATH", str(tmp_path))
    state.update_deployment(DEP, state=indexed)
    r = post(server, "/predict", b"{}", dep=DEP)
    assert code(r) == want
    if indexed == "stopped":
        assert "gpubox start" in r.json()["error"] and r.headers["x-should-retry"] == "false"
    assert _error(page_post(client(server), server, f"/api/d/{DEP}/invoke", {})) == want


def test_the_page_routes_serve_an_eks_deployment_with_its_kubectl_snippets(server):
    c = client(server)
    assert c.get(f"/api/d/{DEP}/playground").status_code == 200
    r = page_post(c, server, f"/api/d/{DEP}/snippets", {"body": '{"x": 1}'})
    assert r.status_code == 200, r.text
    code = {s["id"]: s["code"] for s in r.json()["snippets"]}
    assert f"gpubox invoke -d {DEP} --data" in code["gpubox"]
    line = f"kubectl --context {CTX} -n {NS} port-forward --address 127.0.0.1 svc/gpubox-{DEP}-serve-svc :8000"
    assert line in code["kubectl"] and f"/r/{DEP}/" in code["http"]


def test_a_big_body_goes_in_a_file_in_the_eks_snippets():
    from gpubox.snippets import INLINE_MAX, snippets

    doc = {"kind": "eks", "deployment": DEP, "context": CTX, "namespace": NS, "service": f"gpubox-{DEP}-serve-svc"}
    out = snippets(doc, "x" * (INLINE_MAX + 1), "text/plain", custom_attributes="route=/predict", accept="text/plain")
    assert "--file request.json --route /predict" in out["gpubox"]
    assert "--data-binary @request.json" in out["kubectl"] and "-H 'Accept: text/plain'" in out["kubectl"]


class _Events(http.server.BaseHTTPRequestHandler):
    """A loopback app answering with server-sent events: whole (ending data: [DONE]) on /whole, cut on /cut; and
    one reply over REPLY_MAX on /big."""

    def do_GET(self):
        if self.path == "/big":  # one byte over gpubox ui's read of a reply
            self.send_response(200)
            self.send_header("content-length", str(eks.REPLY_MAX + 1))
            self.end_headers()
            self.wfile.write(b"x" * (eks.REPLY_MAX + 1))
            return
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"a": 1}\n\ndata: {"b"')
        self.wfile.flush()
        self.wfile.write(b": 2}\n\n" + (b"data: [DONE]\n\n" if self.path == "/whole" else b""))

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002  the stdlib's name
        pass


@pytest.fixture
def events():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Events)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("path", ["/whole", "/cut"])
def test_an_eks_answers_events_come_back_whole_and_a_cut_stream_says_so(events, path):
    ended = []
    with httpx.Client(trust_env=False) as c:
        r = c.send(c.build_request("GET", events + path), stream=True)
        up = eks.Upstream(r, lambda: ended.append(1), "openai", "gbx-0")
        got = list(up)
    assert got[:2] == [b'data: {"a": 1}\n\n', b'data: {"b": 2}\n\n'] and ended == [1]
    if path == "/whole":
        assert got[2:] == [b"data: [DONE]\n\n"] and up.failed is None
    else:
        assert up.failed == "stream-broken" and json.loads(got[2][6:])["error"]["code"] == "stream-broken"
    up.close()
    assert ended == [1]  # ended once


@needs_kubectl
def test_a_wake_start_deployment_reads_its_rayservice_first_and_an_unreachable_cluster_is_502(server):
    state.atomic_write_json(state.plan_path(DEP), {**(state.last_plan(DEP) or {}), "wake": "start"})
    assert code(post(server, "/predict", b"{}", dep=DEP)) == (502, "cluster-unreachable")


@needs_kubectl
def test_a_closed_pool_opens_nothing(server):
    """After gpubox ui's exit (context.Forwards.close) a late call opens no forward, and a pool made then is closed."""
    from gpubox.errors import GpuboxError
    from gpubox.ui.context import Forwards

    header = Ledger(state.ledger_path(DEP)).replay().header or {}
    forwards = Forwards()
    pool = forwards.pool()
    forwards.close()
    with pytest.raises(GpuboxError) as e:
        pool.port(Kube(CTX, NS), f"gpubox-{DEP}-serve-svc", header)
    assert e.value.code == "unreachable" and pool._open == {}
    late = Forwards()
    late.close()
    assert late.pool()._closed.is_set()


def test_an_empty_pools_hold_drop_and_sweep_do_nothing(monkeypatch):
    """No forward open: a hold counts nothing (its release, twice, is harmless), a drop ends nothing, and the sweep
    loop steps until close() stops it."""
    pool = portforward.Forwards()
    release = pool.hold(Kube("ctx", "ns"), "svc")
    release()
    release()
    pool.drop(Kube("ctx", "ns"), "svc")
    monkeypatch.setattr(portforward, "SWEEP_S", 0.01)
    sweeper = threading.Thread(target=pool._sweep)
    sweeper.start()
    time.sleep(0.1)  # a few steps
    pool.close()
    sweeper.join(5)
    assert not sweeper.is_alive() and pool._open == {}


def test_a_reply_over_the_cap_is_reply_too_large_and_the_call_ends(events):
    ended = []
    with httpx.Client(trust_env=False) as c:
        r = c.send(c.build_request("GET", events + "/big"), stream=True)
        with pytest.raises(GpuboxError) as e:
            eks.read_whole(r, lambda: ended.append(1))
    assert e.value.code == "reply-too-large" and str(eks.REPLY_MAX) in e.value.cause and ended == [1]


def _ran(script: str, cwd) -> list[list[str]]:
    """The snippet run by a real sh, with gpubox, kubectl and curl as functions that print their argv (kubectl its
    forwarding line too): what each command would have been given."""
    sh = shutil.which("sh")
    assert sh is not None
    stubs = (
        'gpubox() { printf "%s\\0" gpubox "$@"; printf "\\n"; }\n'
        'kubectl() { echo "Forwarding from 127.0.0.1:4321 -> 8000"; sleep 2; }\n'
        'curl() { printf "%s\\0" curl "$@"; printf "\\n"; }\n'
    )
    out = subprocess.run([sh, "-c", stubs + script], capture_output=True, check=True, timeout=20, cwd=cwd).stdout
    return [line.split("\0")[:-1] for line in out.decode().splitlines() if line]


@pytest.mark.parametrize("route", ["/x$(id)", "/x`id`", '/x"y', "/x'y"])
def test_the_eks_snippets_quote_a_route_the_app_files_set(tmp_path, route):
    """Review I1: the route comes from the app's playground.json or [invoke]; no shell runs any of it."""
    from gpubox.snippets import snippets

    doc = {"kind": "eks", "deployment": DEP, "context": CTX, "namespace": NS, "service": f"gpubox-{DEP}-serve-svc"}
    out = snippets(doc, '{"x": 1}', custom_attributes=f"route={route}")
    (gpubox,) = _ran(out["gpubox"], tmp_path)
    assert gpubox[gpubox.index("--route") + 1] == route
    (curl,) = _ran(out["kubectl"], tmp_path)
    assert curl[-1] == f"http://127.0.0.1:4321{route}" and curl[curl.index("--data-binary") + 1] == '{"x": 1}'


def test_a_route_outside_the_grammar_writes_no_eks_snippet():
    from gpubox.snippets import snippets

    doc = {"kind": "eks", "deployment": DEP, "context": CTX, "namespace": NS, "service": f"gpubox-{DEP}-serve-svc"}
    with pytest.raises(GpuboxError) as e:
        snippets(doc, "{}", custom_attributes="route=/a/../b")
    assert e.value.code == "bad-request"


def test_an_arn_context_reaches_the_snippets_as_arn_never_its_account(gpubox_home):
    """Review I2 (spec 6): the context `aws eks update-kubeconfig` writes is the cluster ARN, with the account ID."""
    from gpubox.config import AppConfig, EksConfig
    from gpubox.snippets import invocation, snippets

    arn = "arn:aws:eks:us-east-1:" + "1" * 12 + ":cluster/c"
    cfg = AppConfig(
        deployment=DEP, app=DEP, model="", revision="", template="", target=TargetName.EKS, eks=EksConfig(arn, NS)
    )
    doc = invocation(cfg)
    assert doc["context"] == "<arn>"
    text = "".join(snippets(doc, "{}").values())
    assert "1" * 12 not in text and "arn:aws" not in text and "--context '<arn>'" in text

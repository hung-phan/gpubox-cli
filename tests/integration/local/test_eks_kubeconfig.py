"""The cluster pin and the runner's errors against the real kubectl and a kubeconfig file, with no cluster."""

from __future__ import annotations

import base64
import json
import shutil

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.eks import kube, portforward

pytestmark = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
ARN = f"arn:aws:eks:us-west-2:{'0' * 12}:cluster/c"


def write(path, *, arn=ARN, server="https://a.example:443", ca=b"ca-one"):
    clusters = [
        {"name": arn, "cluster": {"server": server, "certificate-authority-data": base64.b64encode(ca).decode()}},
        {"name": "k3d-x", "cluster": {"server": "https://127.0.0.1:6443", "certificate-authority-data": "Y2E="}},
    ]
    users = [{"name": "u", "user": {"token": "never-read"}}]
    contexts = [
        {"name": n, "context": {"cluster": c["name"], "user": "u"}}
        for n, c in (("eks", clusters[0]), ("k3d", clusters[1]))
    ]
    path.write_text(
        json.dumps({"apiVersion": "v1", "kind": "Config", "clusters": clusters, "users": users, "contexts": contexts})
    )


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    path = tmp_path / "kubeconfig"
    write(path)
    monkeypatch.setenv("KUBECONFIG", str(path))
    return path


def test_cluster_of_gives_name_server_and_ca_hash(cfg):
    got = kube.cluster_of("eks")
    assert got["cluster_arn"] == ARN and got["cluster_server"] == "https://a.example:443"
    assert len(got["cluster_ca_sha256"]) == 64 and "never-read" not in json.dumps(got)
    assert kube.cluster_of("k3d")["cluster_server"] == "https://127.0.0.1:6443"
    assert kube.region_of(got["cluster_arn"]) == "us-west-2"


@pytest.mark.parametrize("edit", [{"arn": ARN + "2"}, {"server": "https://b.example:443"}, {"ca": b"ca-two"}])
def test_pin_compares_name_server_and_ca(cfg, edit):
    want = kube.cluster_of("eks")
    kube.pin("eks", want)
    write(cfg, **edit)
    with pytest.raises(GpuboxError) as e:
        kube.pin("eks", want)
    assert (e.value.cls, e.value.code) == ("preflight", "identity-mismatch")
    assert ARN not in e.value.cause and "ca-" not in e.value.cause


def test_an_unknown_context_is_context_missing(cfg):
    with pytest.raises(GpuboxError) as e:
        kube.cluster_of("nope")
    assert e.value.code == "context-missing"


def test_a_missing_kubectl_is_kubectl_missing(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GpuboxError) as e:
        kube.cluster_of("eks")
    assert e.value.code == "kubectl-missing"


def test_an_unreachable_cluster_is_cluster_unreachable_for_every_call(cfg, monkeypatch):
    monkeypatch.setenv("KUBECONFIG", str(cfg))
    write(cfg, server="https://127.0.0.1:1")
    doc = json.loads(cfg.read_text())
    doc["clusters"][0]["cluster"] = {
        "server": "https://127.0.0.1:1",
        "insecure-skip-tls-verify": True,
    }  # the fake CA blob is not PEM, so skip the TLS check to reach the refused connection
    cfg.write_text(json.dumps(doc))
    k = kube.Kube("eks", "ns")
    for call in (lambda: k.get("pod", "x"), lambda: k.diff([{"kind": "ConfigMap"}]), lambda: k.can_i("get", "pods")):
        with pytest.raises(GpuboxError) as e:
            call()
        assert e.value.code == "cluster-unreachable", e.value.cause


def test_a_call_past_its_timeout_is_cluster_unreachable(cfg):
    with pytest.raises(GpuboxError) as e:
        kube.Kube("eks", "ns").run("get", "pod", timeout=0.001)
    assert e.value.code == "cluster-unreachable"


def test_a_ca_file_is_hashed_like_its_data(cfg, tmp_path):
    (tmp_path / "ca.pem").write_bytes(b"ca-one")
    doc = json.loads(cfg.read_text())
    cluster = doc["clusters"][0]["cluster"]
    cluster["certificate-authority"] = str(tmp_path / "ca.pem")
    del cluster["certificate-authority-data"]
    expect = kube.cluster_of("eks")["cluster_ca_sha256"]
    cfg.write_text(json.dumps(doc))
    assert kube.cluster_of("eks")["cluster_ca_sha256"] == kube.hashlib.sha256(b"ca-one").hexdigest() != ""
    del cluster["certificate-authority"]
    cfg.write_text(json.dumps(doc))
    assert kube.cluster_of("eks")["cluster_ca_sha256"] == kube.hashlib.sha256(b"").hexdigest() != expect


def test_insecure_tls_is_refused_before_a_pin_can_run(cfg):
    doc = json.loads(cfg.read_text())
    doc["clusters"][0]["cluster"]["insecure-skip-tls-verify"] = True
    cfg.write_text(json.dumps(doc))
    with pytest.raises(GpuboxError) as e:
        kube.cluster_of("eks")
    assert e.value.code == "insecure-cluster" and "certificate-authority-data" in e.value.cause


def test_an_unreadable_ca_file_and_a_missing_cluster_entry_are_classified(cfg, tmp_path):
    doc = json.loads(cfg.read_text())
    cluster = doc["clusters"][0]["cluster"]
    del cluster["certificate-authority-data"]
    cluster["certificate-authority"] = str(tmp_path / "gone.pem")
    cfg.write_text(json.dumps(doc))
    with pytest.raises(GpuboxError) as e:
        kube.cluster_of("eks")
    assert e.value.code == "kubeconfig-unreadable"


def test_the_tls_server_name_is_part_of_the_pinned_server(cfg):
    want = kube.cluster_of("eks")
    doc = json.loads(cfg.read_text())
    doc["clusters"][0]["cluster"]["tls-server-name"] = "api.internal"
    cfg.write_text(json.dumps(doc))
    assert "tls-server-name api.internal" in kube.cluster_of("eks")["cluster_server"]
    with pytest.raises(GpuboxError) as e:
        kube.pin("eks", want)
    assert e.value.code == "identity-mismatch"


def test_an_arn_named_context_never_reaches_an_error_text(cfg):
    doc = json.loads(cfg.read_text())
    doc["contexts"][0]["name"] = ARN
    cfg.write_text(json.dumps(doc))
    want = kube.cluster_of(ARN)
    write(cfg, server="https://b.example:443")
    doc = json.loads(cfg.read_text())
    doc["contexts"][0]["name"] = ARN
    cfg.write_text(json.dumps(doc))
    with pytest.raises(GpuboxError) as e:
        kube.pin(ARN, want)
    assert "0" * 12 not in e.value.cause + e.value.fix
    with pytest.raises(GpuboxError) as e:
        kube.Kube(ARN, "ns").run("get", "pod", timeout=0.001)
    assert "0" * 12 not in e.value.cause + e.value.fix


def _unreachable(cfg) -> None:
    doc = json.loads(cfg.read_text())
    doc["clusters"][0]["cluster"] = {"server": "https://127.0.0.1:1", "insecure-skip-tls-verify": True}  # as above
    cfg.write_text(json.dumps(doc))


@pytest.mark.parametrize(("timeout_s", "said"), [(30, "exited first"), (0.001, "printed no forwarding port")])
def test_a_port_forward_that_never_forwards_fails_with_kubectls_words(cfg, timeout_s, said):
    """portforward.forward: kubectl exits before its forwarding line (its own words are the cause), or prints none in
    time; either way it is stopped and nothing listens."""
    _unreachable(cfg)
    with (
        pytest.raises(GpuboxError) as e,
        portforward.forward(kube.Kube("eks", "ns"), "gpubox-x-serve-svc", timeout_s=timeout_s),
    ):
        pass
    assert e.value.code == "port-forward-failed" and said in e.value.cause
    assert "get svc gpubox-x-serve-svc -n ns" in e.value.fix
    if timeout_s == 30:
        assert "refused" in e.value.cause


def test_a_port_forward_without_kubectl_is_kubectl_missing(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GpuboxError) as e, portforward.forward(kube.Kube("eks", "ns"), "gpubox-x-serve-svc"):
        pass
    assert e.value.code == "kubectl-missing"


def test_a_gpubox_made_clusters_dropped_tunnel_is_opened_again_once(tmp_path, monkeypatch):
    """Trial 16: a tunnel that answered at the command's start and then closed made the call fail. The real kubectl
    meets a port nothing listens on (connection refused): the cluster's own tunnel is opened again (here a real
    listener on the port that answers with no TLS), and the call goes once more, to that listener; its error stands."""
    import socket
    import threading

    from gpubox.targets.cluster import tunnel

    port, opened, accepted = tunnel.free_port(), [], []

    class Own(tunnel.Route):
        def reopen(self) -> None:
            opened.append(self.port)
            s = socket.socket()
            s.bind(("127.0.0.1", port))
            s.listen()

            def loop():
                while True:
                    try:
                        conn, _ = s.accept()
                    except OSError:
                        return
                    accepted.append(1)
                    conn.sendall(b"not tls\n")  # kubectl ends at once: a closed connection makes it retry for a minute
                    conn.close()

            threading.Thread(target=loop, daemon=True).start()
            self.closer = s

        def ensure(self) -> None:  # kube.reach: the tunnel answered at the start
            pass

    path = tmp_path / "kubeconfig"
    write(path, server=f"https://127.0.0.1:{port}")
    doc = json.loads(path.read_text())
    doc["clusters"][0]["cluster"] = {"server": f"https://127.0.0.1:{port}", "insecure-skip-tls-verify": True}
    path.write_text(json.dumps(doc))  # kubectl alone reads this (no cluster_of): no CA to parse
    monkeypatch.setenv("KUBECONFIG", str(path))
    own = Own("dep", port, "api", "i-1", "us-east-1")
    monkeypatch.setitem(kube._ROUTES, "eks", own)
    other = kube.Kube("k3d", "ns")  # not a gpubox-made cluster: no route, no second call
    with pytest.raises(GpuboxError) as e:
        kube.Kube("eks", "ns").get("namespace", "x")
    assert e.value.code == "cluster-unreachable" and opened == [port] and accepted, (e.value.code, opened, accepted)
    monkeypatch.setitem(kube._ROUTES, "k3d", None)
    before = len(opened)
    with pytest.raises(GpuboxError):
        other.get("namespace", "x")
    assert len(opened) == before
    own.closer.close()

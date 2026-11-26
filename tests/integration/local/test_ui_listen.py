"""`gpubox ui` on both loopbacks (human, 2026-10-13: "i test the gpubox ui, can you support localhost and 127.0.0.1 or
just allow it to bind to 0.0.0.0 if user wants"): a real server, real HTTP over 127.0.0.1 and ::1, with every Host
the default answers (127.0.0.1, localhost, [::1], each with the port) and some it refuses; the token link signs in on
each; the CLI prints both links and its --json document; and its classified refusals of --host and --allow-host.
Nothing here listens anywhere but loopback: the opt-in binds are in test_ui_exposed.py, inside a network namespace."""

import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.ui.context import TOKEN_COOKIE
from gpubox.ui.listen import LOOPBACK, LOOPBACK6, listen_on
from gpubox.ui.server import CSRF_HEADER, UiServer
from tests.harness.helpers import DEP

REPO = Path(__file__).resolve().parents[3]
ANSI = re.compile(rb"\x1b\[[0-9;]*m")


def has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind((LOOPBACK6, 0))
    except OSError:
        return False
    return True


IPV6 = has_ipv6_loopback()
# (the address the client connects to, the Host header it sends): each way a browser on this machine reaches the UI
ROUTES = [(LOOPBACK, "127.0.0.1"), (LOOPBACK, "localhost")]
ROUTES += [(LOOPBACK6, "[::1]"), (LOOPBACK6, "localhost")] if IPV6 else []


@pytest.fixture
def server(gpubox_home):
    srv = UiServer(0).start_in_thread()
    yield srv
    srv.stop()


def via(address: str, name: str, port: int, host_port: int | None = None) -> httpx.Client:
    """A client that connects to address:port and sends Host name:port (or name:host_port)."""
    connect = f"[{address}]" if ":" in address else address
    host = f"{name}:{host_port or port}"
    return httpx.Client(base_url=f"http://{connect}:{port}", headers={"host": host}, timeout=10)


def test_the_default_listens_on_both_loopbacks_on_one_port(server):
    bound = [(s.family, s.getsockname()[0], s.getsockname()[1]) for s in server.socks]
    port = server.launch.port
    want = [(socket.AF_INET, LOOPBACK, port)] + ([(socket.AF_INET6, LOOPBACK6, port)] if IPV6 else [])
    assert bound == want
    assert server.bound() == [f"127.0.0.1:{port}"] + ([f"[::1]:{port}"] if IPV6 else [])


@pytest.mark.parametrize(("address", "name"), ROUTES)
def test_the_token_link_signs_in_on_each_loopback_and_name(server, address, name):
    """Whichever of the printed links the person opens (127.0.0.1 or localhost, which may go to ::1), its token
    signs that host in; the session cookie then opens the API, and a POST from that origin passes the Guard."""
    port, token = server.launch.port, server.launch.token
    with via(address, name, port) as c:
        assert c.get("/api/consent").json()["error"]["code"] == "no-session"
        r = c.get(f"/?token={token}")
        assert r.status_code == 200 and any(x.startswith(TOKEN_COOKIE) for x in r.headers.get_list("set-cookie"))
        empty = {"v": 1, "pending": [], "damaged": [], "damaged_more": 0}  # Task 17 review M-11's damaged; fix 4's cap
        assert c.get("/api/consent").json() == empty
        h = {"origin": f"http://{name}:{port}", CSRF_HEADER: server.launch.csrf, "sec-fetch-site": "same-origin"}
        r = c.post(f"/api/consent/{DEP}/{'0' * 64}", json={"approve": False, "nonce": "n"}, headers=h)
        assert r.status_code == 404 and r.json()["error"]["code"] == "no-pending-plan"  # past the Guard


@pytest.mark.skipif(not IPV6, reason="this machine has no IPv6 loopback (::1)")
def test_a_browser_that_tries_ipv6_first_reaches_the_ui_at_localhost(server):
    """The failure the human hit: http://localhost:<port> going to ::1, where nothing listened."""
    port = server.launch.port
    with socket.create_connection((LOOPBACK6, port), timeout=5):
        pass
    with via(LOOPBACK6, "localhost", port) as c:
        assert c.get(f"/?token={server.launch.token}").status_code == 200


@pytest.mark.parametrize(("address", "_name"), ROUTES[::2])
def test_any_other_host_is_refused_on_each_loopback(server, address, _name):
    """No arbitrary Host (DNS rebinding): another name, a wildcard or a missing Host header is 403 bad-host before
    the token is looked at; a name in other case is the same name. The port is not compared (human 2026-11-17), so a
    name it answers on another port passes: that is a local port forward, and only the NAME can be rebound."""
    port, token = server.launch.port, server.launch.token
    for bad in ("evil.example", "127.0.0.1.evil.example", "0.0.0.0", "[::]", "localhost.", "127.0.0.2"):
        with via(address, bad, port) as c:
            r = c.get(f"/?token={token}")
            assert r.status_code == 403 and r.json()["error"]["code"] == "bad-host", bad
            assert (
                r.json()["error"]["fix"] == "open a link that gpubox ui printed, or start it with --allow-host <name>"
            )
        with via(address, bad, port, 54840) as c:  # another port doesn't rescue a name it never printed
            assert c.get(f"/?token={token}").json()["error"]["code"] == "bad-host", bad
    forward = port + 1 if port < 65535 else port - 1
    with via(address, "localhost", port, forward) as c:  # an agent panel, VS Code and ssh -L send the forward's port
        assert c.get(f"/?token={token}").status_code == 200
    with via(address, "LocalHost", port) as c:
        assert c.get(f"/?token={token}").status_code == 200
    connect = f"[{address}]" if ":" in address else address
    with socket.create_connection((address, port), timeout=5) as s:  # HTTP/1.0 with no Host header at all
        s.sendall(b"GET /?token=" + token.encode() + b" HTTP/1.0\r\n\r\n")
        reply = b""
        while chunk := s.recv(65536):
            reply += chunk
    assert reply.startswith(b"HTTP/1.1 403") and b"bad-host" in reply, connect


@pytest.mark.parametrize(("address", "name"), ROUTES)
def test_a_foreign_origin_is_refused_on_each_loopback(server, address, name):
    port = server.launch.port
    with via(address, name, port) as c:
        assert c.get(f"/?token={server.launch.token}").status_code == 200
        # `null` is a sandboxed frame's; https is not what this server speaks, whatever the name
        for origin in ("http://evil.example", f"https://{name}:{port}", "null", f"http://evil.{name}:{port}"):
            h = {"origin": origin, CSRF_HEADER: server.launch.csrf}
            r = c.post(f"/api/consent/{DEP}/{'0' * 64}", json={"approve": False, "nonce": "n"}, headers=h)
            assert r.status_code == 403 and r.json()["error"]["code"] == "bad-origin", origin
        # the forwarded page's own Origin carries the forward's port, as its Host does (human 2026-11-17)
        h = {"origin": f"http://{name}:54840", CSRF_HEADER: server.launch.csrf}
        r = c.post(f"/api/consent/{DEP}/{'0' * 64}", json={"approve": False, "nonce": "n"}, headers=h)
        assert r.json()["error"]["code"] != "bad-origin"


def test_allow_host_adds_a_name_on_the_loopback_default(gpubox_home):
    """--allow-host on the default: a name such as an /etc/hosts alias of 127.0.0.1 is answered; the bind stays on
    loopback, and the token is still needed."""
    srv = UiServer(0, listen_on(None, ["gpubox.test"])).start_in_thread()
    try:
        port = srv.launch.port
        assert srv.bound()[0] == f"127.0.0.1:{port}" and not srv.launch.listen.exposed
        with via(LOOPBACK, "gpubox.test", port) as c:
            assert c.get("/api/consent").json()["error"]["code"] == "no-session"
            assert c.get("/?token=wrong").json()["error"]["code"] == "bad-token"
            assert c.get(f"/?token={srv.launch.token}").status_code == 200
            assert c.get("/api/consent").status_code == 200
        with via(LOOPBACK, "other.test", port) as c:
            assert c.get(f"/?token={srv.launch.token}").json()["error"]["code"] == "bad-host"
    finally:
        srv.stop()


# ---- the CLI ------------------------------------------------------------------------------------------------------


def _ui_on_a_pty(home: Path, *args: str) -> tuple[subprocess.Popen, int]:
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", *args],
        cwd=REPO,
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=slave,
        env={**os.environ, "HOME": str(home), "BROWSER": "true"},
        close_fds=True,
    )
    os.close(slave)
    return p, master


def _read(master: int, pattern: bytes, timeout_s: float = 30) -> tuple[re.Match | None, bytes]:
    buf, deadline = b"", time.time() + timeout_s
    while time.time() < deadline:
        found = re.search(pattern, ANSI.sub(b"", buf))
        if found:
            return found, ANSI.sub(b"", buf)
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
    return None, ANSI.sub(b"", buf)


def test_cli_ui_prints_both_links_and_its_json_document(gpubox_home):
    """`gpubox ui --json` on a TTY: stderr says where it listens and prints the 127.0.0.1 and localhost links, each
    with the token; stdout's one document has the bound addresses, the allowlist and the links, without the token.
    The localhost link signs in over ::1 too."""
    p, master = _ui_on_a_pty(gpubox_home, "--port", "0", "--json")
    try:
        links = rb"(http://127\.0\.0\.1:(\d+))/\?token=([A-Za-z0-9_-]+)\r?\n(http://localhost:\d+)/\?token=([A-Za-z0-9_-]+)\r?\n"
        found, out = _read(master, links)
        assert found, out.decode(errors="replace")
        port, token = int(found[2]), found[3].decode()
        assert found[4].decode() == f"http://localhost:{port}" and found[5].decode() == token
        bound = f"127.0.0.1:{port} and [::1]:{port} (this machine only)" if IPV6 else f"127.0.0.1:{port} (this"
        assert f"gpubox ui is listening on {bound}".encode() in out, out
        assert b"WARNING" not in out
        assert p.stdout is not None
        doc = json.loads(p.stdout.readline())
        hosts = ["127.0.0.1", "[::1]", "localhost"]  # names, no port (human 2026-11-17)
        assert doc == {
            "v": 1,
            "port": port,
            "listening": [f"127.0.0.1:{port}"] + ([f"[::1]:{port}"] if IPV6 else []),
            "exposed": False,
            "allowed_hosts": hosts,
            "links": [f"http://127.0.0.1:{port}/", f"http://localhost:{port}/"],
        }
        for address, name in ROUTES:
            with via(address, name, port) as c:
                assert c.get(f"/?token={token}").status_code == 200
                assert c.get("/api/consent").json() == {
                    "v": 1,
                    "pending": [],
                    "damaged": [],  # Task 17 review M-11: records whose plan can't be viewed
                    "damaged_more": 0,  # fix 4, Nit 1: the damaged listing is capped
                }
    finally:
        p.send_signal(signal.SIGINT)
        assert p.wait(15) == 0
        os.close(master)


@pytest.mark.skipif(not IPV6, reason="this machine has no IPv6 loopback (::1)")
def test_cli_ui_on_a_port_another_server_holds_on_ipv6_loopback_is_port_in_use(gpubox_home):
    """127.0.0.1:<port> is free but [::1]:<port> isn't: localhost could reach that other server, so gpubox ui stops
    with port-in-use (exit 10) before any link, rather than listening on 127.0.0.1 alone."""
    other = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    other.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    other.bind((LOOPBACK6, 0))
    other.listen()
    port = other.getsockname()[1]
    try:
        p, master = _ui_on_a_pty(gpubox_home, "--port", str(port), "--json")
        try:
            assert p.stdout is not None
            err = json.loads(p.stdout.read())["error"]
            assert p.wait(30) == 10
        finally:
            os.close(master)
    finally:
        other.close()
    assert (err["class"], err["code"], err["cause"]) == ("preflight", "port-in-use", f"port {port} is in use")
    assert not (gpubox_home / ".gpubox" / f"ui-{port}.html").exists()


runner = CliRunner()


@pytest.mark.parametrize(
    ("args", "code", "cause"),
    [
        (
            ["--host", "devbox.example.com"],
            "bad-address",
            "--host 'devbox.example.com' is not an IP address or localhost",
        ),
        (["--host", "0.0.0.0:8000"], "bad-address", "--host '0.0.0.0:8000' is not an IP address or localhost"),
        (
            ["--host", "fe80::1"],
            "bad-address",
            "--host 'fe80::1' is an IPv6 link-local address, which a browser can't open",
        ),
        (
            ["--allow-host", "devbox:8000"],
            "bad-allow-host",
            "--allow-host 'devbox:8000' is not a host name or an IP address",
        ),
        (
            ["--allow-host", "ok.test", "--allow-host", "*.test"],
            "bad-allow-host",
            "--allow-host '*.test' is not a host name or an IP address",
        ),
    ],
)
def test_cli_ui_refuses_a_bad_host_or_allow_host_first(gpubox_home, args, code, cause):
    """Refused before the TTY check and before anything is bound: preflight (exit 10), {class, code, cause, fix}."""
    r = runner.invoke(app, ["ui", "--port", "0", *args, "--json"], env={"HOME": str(gpubox_home)})
    assert r.exit_code == 10, r.output
    err = json.loads(r.stdout)["error"]
    assert (err["class"], err["code"], err["cause"]) == ("preflight", code, cause)
    assert err["fix"]
    text = runner.invoke(app, ["ui", *args], env={"HOME": str(gpubox_home)})
    assert text.exit_code == 10 and f"preflight/{code}: {cause}" in " ".join(text.stderr.split())


def test_cli_ui_help_names_host_and_allow_host():
    r = runner.invoke(app, ["ui", "--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
    assert r.exit_code == 0, r.output
    out = " ".join(r.output.split())
    assert "--host" in out and "--allow-host" in out and "127.0.0.1 and ::1" in out and "0 picks a free one" in out

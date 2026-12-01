"""gpubox ui's opt-in binds, inside a network namespace that has no interface but lo, so that nothing they bind can be
reached from outside this machine: `unshare -rnmu python -m tests.integration.local.netns_child <scenario> [args]`.

It refuses to run in the network or mount namespace it was started from (NETNS_OUTSIDE, NETNS_OUTSIDE_MNT) or in a
network namespace with any interface but lo. Then it brings lo up with documentation addresses on it (192.0.2.10,
2001:db8::10 and the link-local fe80::10, which stand in for a machine's interfaces), names the UTS namespace
gpubox-test-host, and, given NETNS_HOSTS, bind-mounts a file of that text over /etc/hosts in its own mount namespace
(what a hostile or stale resolver would answer for the machine's names). Then it runs the scenario and prints one JSON
report on stdout:

- `cli <gpubox ui args>`: `gpubox ui --json` on a pty, the link its redirect page (what its browser opens) forwards
  to, then real HTTP to every address with every allowed Host, the hostname and some foreign ones (`probes`), then
  Ctrl-C;
- `cli-no-ipv6 <args>`: the same with IPv6 off on lo, so there's no ::1;
- `bind-retry`: the loopback default's --port 0 when ::1 already has the free ports 127.0.0.1 gets;
- `machine`: what this_machine() and resolve() read here;
- `forwarded`: requests that spoof X-Forwarded-For and -Proto, with FORWARDED_ALLOW_IPS=*, to an exposed bind."""

from __future__ import annotations

import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

HOSTNAME = "gpubox-test-host"
V4, V6, LINK_LOCAL = "192.0.2.10", "2001:db8::10", "fe80::10"
ADDRESSES = ("127.0.0.1", V4, "::1", V6)
FOREIGN = ("evil.example", f"{HOSTNAME}.evil.example", "0.0.0.0", "[::]")  # Host names the Guard refuses
PORT_RANGE = (40000, 40003)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
REPO = Path(__file__).resolve().parents[3]


def _ip(*args: str) -> None:
    subprocess.run(["ip", *args], check=True)  # noqa: S607  iproute2 from PATH, in this namespace only


def isolate(ipv6: bool = True) -> None:
    outside = (os.environ.get("NETNS_OUTSIDE"), os.environ.get("NETNS_OUTSIDE_MNT"))
    here = (str(Path("/proc/self/ns/net").readlink()), str(Path("/proc/self/ns/mnt").readlink()))
    interfaces = [name for _, name in socket.if_nameindex()]
    if not all(outside) or here[0] == outside[0] or here[1] == outside[1] or interfaces != ["lo"]:
        sys.exit(f"refusing: not an isolated namespace (interfaces {interfaces}); run it under unshare -rnmu")
    if not ipv6:
        Path("/proc/sys/net/ipv6/conf/lo/disable_ipv6").write_text("1\n", encoding="ascii")
    _ip("link", "set", "lo", "up")
    _ip("addr", "add", f"{V4}/32", "dev", "lo")
    if ipv6:
        _ip("-6", "addr", "add", f"{V6}/128", "dev", "lo", "nodad")
        _ip("-6", "addr", "add", f"{LINK_LOCAL}/64", "dev", "lo", "nodad")
    socket.sethostname(HOSTNAME)
    hosts = os.environ.get("NETNS_HOSTS")
    if hosts is not None:  # this mount namespace's /etc/hosts only: unshare -m makes its mounts private
        with tempfile.NamedTemporaryFile("w", suffix=".hosts", delete=False, encoding="ascii") as fh:
            fh.write(hosts)
        try:
            subprocess.run(["mount", "--bind", fh.name, "/etc/hosts"], check=True)  # noqa: S607  util-linux from PATH
        finally:
            Path(fh.name).unlink()  # the mount keeps the file it shows


def _read(master: int, buf: bytearray, done, p: subprocess.Popen, timeout_s: float = 30) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline and not done(ANSI.sub("", buf.decode(errors="replace"))):
        if select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
        elif p.poll() is not None:
            break
    return ANSI.sub("", buf.decode(errors="replace"))


def _client(address: str, port: int, host: str) -> httpx.Client:
    connect = f"[{address}]" if ":" in address else address
    return httpx.Client(base_url=f"http://{connect}:{port}", headers={"host": host}, timeout=10)


def _code(r: httpx.Response) -> str:
    try:
        return f"{r.status_code} {r.json()['error']['code']}"
    except (ValueError, KeyError, TypeError):
        return str(r.status_code)


def probe(port: int, token: str, hosts: list[str], key: str) -> dict:
    """For each address: does TCP connect, and for each Host, what the Guard answers to a request with no session,
    a wrong token, the token, then the session cookie, a foreign Origin, a POST without the CSRF token, one without
    Sec-Fetch-Site (Task 17), and one with both (404 no-pending-plan: past the Guard), and to /r/ with the proxy key
    (`r`: only a loopback peer gets past it, to 404 unknown-deployment), also with an X-Forwarded-For naming a
    loopback (`r-spoof`) or another machine (`r-relay`), which must change nothing."""
    out: dict = {}
    path, body = f"/api/consent/gliner2-base-v1-3fa9c2/{'0' * 64}", {"approve": False, "nonce": "n"}
    for address in ADDRESSES:
        try:
            socket.create_connection((address, port), timeout=2).close()
        except OSError:
            out[address] = "refused"
            continue
        out[address] = {}
        for host in hosts:
            with _client(address, port, host) as c:
                row = {"no-session": _code(c.get("/api/consent")), "wrong-token": _code(c.get("/?token=wrong"))}
                row["token"] = _code(c.get(f"/?token={token}"))
                row["session"] = _code(c.get("/api/consent"))
                csrf = c.cookies.get(f"gpubox_csrf_{port}") or ""
                site = {"sec-fetch-site": "same-origin"}
                foreign = {"origin": "http://evil.example", "x-gpubox-csrf": csrf, **site}
                row["foreign-origin"] = _code(c.post(path, json=body, headers=foreign))
                row["no-csrf"] = _code(c.post(path, json=body, headers={"origin": f"http://{host}", **site}))
                same = {"origin": f"http://{host}", "x-gpubox-csrf": csrf}
                row["no-site"] = _code(c.post(path, json=body, headers=same))
                row["csrf"] = _code(c.post(path, json=body, headers={**same, **site}))
                bearer, models = {"authorization": f"Bearer {key}"}, "/r/gliner2-base-v1-3fa9c2/v1/models"
                row["r"] = _code(c.get(models, headers=bearer))
                # X-Forwarded-For never moves the peer (I1): not to a loopback, and not away from one
                row["r-spoof"] = _code(c.get(models, headers={**bearer, "x-forwarded-for": "127.0.0.1"}))
                row["r-relay"] = _code(c.get(models, headers={**bearer, "x-forwarded-for": "203.0.113.9"}))
            out[address][host] = row
    return out


def cli(*args: str) -> dict:
    """`gpubox ui <args> --json` on a pty (stdin and stderr; stdout carries the JSON), probed, then Ctrl-C. A run that
    stops by itself (a refused --host) reports its exit code and output only."""
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", *args, "--json"],
        cwd=REPO,
        stdin=slave,
        stdout=subprocess.PIPE,
        stderr=slave,
        env={**os.environ, "BROWSER": "true"},
        close_fds=True,
    )
    os.close(slave)
    assert p.stdout is not None
    buf, report = bytearray(), {}
    pages = Path(os.environ["HOME"]) / ".gpubox"
    try:
        listening = _read(master, buf, lambda t: re.search(r"/\?token=[A-Za-z0-9_-]+\r?\n(?!http)", t), p)
        if "?token=" in listening and p.poll() is None:
            doc = json.loads(p.stdout.readline())
            token = re.findall(r"\?token=([A-Za-z0-9_-]+)", listening)[0]
            page = pages / f"ui-{doc['port']}.html"
            report.update(doc=doc, token=token, page=page.exists())
            report["redirect"] = re.findall(r'content="0;url=([^"]+)"', page.read_text())[0].replace("&amp;", "&")
            port = doc["port"]
            hosts = list(
                dict.fromkeys(
                    [
                        *doc["allowed_hosts"],
                        f"{HOSTNAME}:{port}",
                        # a port that is not this server's: what a local port forward sends (human 2026-11-17). The
                        # name decides, so this one passes and the foreign ones below still don't.
                        f"{HOSTNAME}:{port + 1}",
                        *(f"{n}:{port}" for n in FOREIGN),
                        *(f"{n}:{port + 1}" for n in FOREIGN),
                    ]
                )
            )
            key = (pages / "proxy-key").read_text(encoding="ascii").strip()  # gpubox ui made it before it bound
            report["probes"] = probe(doc["port"], token, hosts, key)
            p.send_signal(signal.SIGINT)
        report["exit"] = p.wait(30)
        report["stdout"] = p.stdout.read().decode()
        report["output"] = _read(master, buf, lambda _: False, p, timeout_s=1)
        report["pages_left"] = sorted(x.name for x in pages.glob("ui-*.html")) if pages.exists() else []
    finally:
        if p.poll() is None:
            p.kill()
        os.close(master)
    return report


def bind_retry() -> dict:
    """With 4 free ports, ::1 already holding 3 of them, --port 0 lands on the 4th for both loopbacks; with ::1 holding
    all 4 it is EADDRINUSE, from the kernel or after `attempts` tries."""
    from gpubox.ui.listen import Listen, bind

    Path("/proc/sys/net/ipv4/ip_local_port_range").write_text(f"{PORT_RANGE[0]} {PORT_RANGE[1]}\n", encoding="ascii")
    holders = []
    for port in range(PORT_RANGE[0], PORT_RANGE[1]):
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        s.bind(("::1", port))
        s.listen()
        holders.append(s)
    report: dict = {}
    socks = bind(Listen(), 0)
    report["ports"] = [s.getsockname()[1] for s in socks]
    report["families"] = [s.getsockname()[0] for s in socks]
    for s in socks:
        s.close()
    last = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    last.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    last.bind(("::1", PORT_RANGE[1]))
    last.listen()
    holders.append(last)
    for attempts in (2, 32):
        try:
            bind(Listen(), 0, attempts=attempts)
            report[f"attempts-{attempts}"] = "bound"
        except OSError as e:
            report[f"attempts-{attempts}"] = [e.errno, e.strerror]
    for s in holders:
        s.close()
    return report


class Seen:
    """An ASGI app wrapped so each HTTP request's peer and scheme, as the app is handed them, is kept: inside the
    server's own middleware, so a ProxyHeadersMiddleware there would already have rewritten them."""

    def __init__(self, app) -> None:
        self.app, self.calls = app, []

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            self.calls.append([(scope.get("client") or ["?"])[0], scope.get("scheme")])
        await self.app(scope, receive, send)


async def _ok(scope, receive, send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


SPOOF = {"x-forwarded-for": "127.0.0.1", "x-forwarded-proto": "https"}


def forwarded() -> dict:
    """te Task 8 review I1: with FORWARDED_ALLOW_IPS=* (uvicorn trusts X-Forwarded-For and -Proto from those peers),
    gpubox ui bound on the namespace's 192.0.2.10 gets requests from 192.0.2.10 that claim, by those headers, to be
    127.0.0.1 over https. What its app is handed (Seen), and what the Guard answers. The control: a plain uvicorn
    server with uvicorn's defaults, given the same request, takes the spoofed peer (the detector works)."""
    import threading

    import uvicorn

    from gpubox.ui.listen import listen_on
    from gpubox.ui.server import UiServer

    os.environ["FORWARDED_ALLOW_IPS"] = "*"
    report: dict = {}
    srv = UiServer(0, listen_on(V4))
    seen = Seen(srv.server.config.app)
    srv.server.config.app = seen
    srv.start_in_thread()
    try:
        port = srv.launch.port
        with _client(V4, port, f"{V4}:{port}") as c:
            codes = {"no-session": _code(c.get("/api/consent", headers=SPOOF))}
            codes["foreign-host"] = _code(c.get("/api/consent", headers={**SPOOF, "host": f"evil.example:{port}"}))
            codes["token"] = _code(c.get(f"/?token={srv.launch.token}", headers=SPOOF))
            path = f"/api/consent/gliner2-base-v1-3fa9c2/{'0' * 64}"
            no_site = {**SPOOF, "origin": f"http://{V4}:{port}", "x-gpubox-csrf": srv.launch.csrf}
            codes["no-site"] = _code(c.post(path, json={"approve": False, "nonce": "n"}, headers=no_site))
        report["gpubox"] = {"seen": seen.calls, "codes": codes, "proxy_headers": srv.server.config.proxy_headers}
    finally:
        srv.stop()
    control = Seen(_ok)
    sock = socket.socket()
    sock.bind((V4, 0))
    sock.listen()
    server = uvicorn.Server(uvicorn.Config(control, log_level="warning", lifespan="off", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        with _client(V4, sock.getsockname()[1], "control") as c:
            report["control"] = {"code": c.get("/", headers=SPOOF).status_code, "seen": control.calls}
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
    return report


def machine() -> dict:
    from gpubox.ui.listen import kernel_addresses, resolve, this_machine

    m = this_machine()
    return {
        "names": list(m.names),
        "addresses": list(m.addresses),
        "kernel": kernel_addresses(),
        "resolves": {n: sorted(a) for n, a in m.resolves.items()},
        "unresolvable": sorted(resolve("no-such-host.invalid")),
    }


def main() -> None:
    scenario, args = sys.argv[1], sys.argv[2:]
    isolate(ipv6=scenario != "cli-no-ipv6")
    run = {
        "cli": cli,
        "cli-no-ipv6": cli,
        "bind-retry": bind_retry,
        "machine": machine,
        "forwarded": forwarded,
    }[scenario]
    print(json.dumps(run(*args)), flush=True)


if __name__ == "__main__":
    main()

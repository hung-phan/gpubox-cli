"""`gpubox ui --host`, the opt-in bind (human, 2026-10-13: "or just allow it to bind to 0.0.0.0 if user wants"),
tested where nothing it binds can be reached from outside this machine: every run is in a fresh user, network, mount
and UTS namespace (`unshare -rnmu`) whose only interface is lo, carrying documentation addresses that stand in for a
machine's interfaces (tests/integration/local/netns_child.py). The tests skip, with the reason, where user namespaces
are unavailable; they never bind 0.0.0.0 or :: anywhere else.

They check the warning, the expanded Host allowlist (the machine's name, its interfaces' addresses, --allow-host),
that a foreign Host is refused and that the token, cookie, Origin and CSRF checks stay as strict, that a machine name
resolving to another machine is neither linked nor answered and that gpubox ui's own browser opens a loopback or the
bound address (a private /etc/hosts stands in for a hostile resolver), the classified refusal of an address this
machine doesn't have, the IPv4-only fallback without ::1, and --port 0's retry."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from gpubox.ui.web import host_part
from tests.integration.local.netns_child import FOREIGN, HOSTNAME, LINK_LOCAL, PORT_RANGE, V4, V6

REPO = Path(__file__).resolve().parents[3]
UNSHARE = shutil.which("unshare")


def _namespaces_or_skip() -> str:
    if UNSHARE is None or shutil.which("ip") is None or shutil.which("mount") is None:
        pytest.skip("needs unshare and mount (util-linux) and ip (iproute2) to bind inside an isolated namespace")
    probe = subprocess.run([UNSHARE, "-rnmu", "true"], capture_output=True, timeout=30)
    if probe.returncode != 0:
        why = probe.stderr.decode(errors="replace").strip()
        pytest.skip(f"user and network namespaces are unavailable here ({why}): the opt-in binds run only inside one")
    return UNSHARE


def netns(home: Path, scenario: str, *args: str, hosts: str | None = None, env_more: dict | None = None) -> dict:
    """The scenario in a fresh namespace; `hosts` is its private /etc/hosts, `env_more` more of gpubox ui's env."""
    unshare = _namespaces_or_skip()
    env = {
        **os.environ,
        **(env_more or {}),
        "HOME": str(home),
        "NETNS_OUTSIDE": str(Path("/proc/self/ns/net").readlink()),
        "NETNS_OUTSIDE_MNT": str(Path("/proc/self/ns/mnt").readlink()),
    }
    if hosts is not None:
        env["NETNS_HOSTS"] = hosts
    p = subprocess.run(
        [unshare, "-rnmu", sys.executable, "-m", "tests.integration.local.netns_child", scenario, *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    return json.loads(p.stdout)


def warning(port: int, bound: str, this_host: str = HOSTNAME) -> list[str]:
    return [
        f"WARNING: gpubox ui will listen on {bound}:{port}, where other machines can reach it.",
        "  The UI and its SigV4 proxy act with your AWS credentials: anyone who can reach this port and gets the",
        "  token link can approve plans and invoke your endpoints.",
        "  Traffic is plain HTTP, so the token and the session cookie can be read on the network.",
        "  /r/ (for scripts and SDKs) still answers this machine only; from another one, tunnel to it with ssh -L.",
        f"  Prefer loopback: run `gpubox ui --port {port}` here and, from your laptop,",
        f"    ssh -L {port}:127.0.0.1:{port} {this_host}",
        f"  then open the http://127.0.0.1:{port}/?token=... link it prints.",
    ]


ALLOWED = {
    "no-session": "401 no-session",
    "wrong-token": "401 bad-token",
    "token": "200",
    "session": "200",
    "foreign-origin": "403 bad-origin",
    "no-csrf": "403 csrf",
    "no-site": "403 sec-fetch-site-required",  # Task 17: a POST says it came from the page
    "csrf": "404 no-pending-plan",  # past the Guard
}
REFUSED = dict.fromkeys(ALLOWED, "403 bad-host")
LOOPBACKS = {"127.0.0.1", "::1"}


def check_guard(report: dict, reachable: set[str]) -> None:
    """Every allowed Host is answered with the token and session rules intact; every other one (the foreign ones
    always among them) is bad-host. /r/ (R31) answers a loopback peer only, --host or not: from any other address it
    is proxy-loopback-only whatever the Host; from a loopback, an allowed Host gets past it (to unknown-deployment).
    An X-Forwarded-For header, naming a loopback or another machine, changes none of it (I1). A Host is judged by its
    NAME, whatever port it carries (human 2026-11-17: a local port forward sends its own), so the probe list holds
    each allowed name on another port too, and every foreign name on both."""
    port, names = report["doc"]["port"], set(report["doc"]["allowed_hosts"])
    foreign = {f"{n}:{p}" for n in FOREIGN for p in (port, port + 1)}
    assert not {host_part(h) for h in foreign} & names
    for address, rows in report["probes"].items():
        if address not in reachable:
            assert rows == "refused", address
            continue
        assert rows != "refused", address
        assert names | foreign | {f"{HOSTNAME}:{port + 1}"} <= rows.keys()
        for host, row in rows.items():
            allowed = host_part(host) in names
            if address not in LOOPBACKS:
                r = "403 proxy-loopback-only"
            else:
                r = "404 unknown-deployment" if allowed else "403 bad-host"
            want = {**(ALLOWED if allowed else REFUSED), "r": r, "r-spoof": r, "r-relay": r}
            assert row == want, (address, host, row)


def check_output(report: dict, bound: str, links: list[str], this_host: str = HOSTNAME) -> None:
    """The warning comes first and in full, then where it listens, then the links, each with the token."""
    port, token = report["doc"]["port"], report["token"]
    lines = [x.rstrip("\r") for x in report["output"].splitlines()]
    w = warning(port, bound, this_host)
    assert lines[: len(w)] == w, report["output"]
    assert lines[len(w)].startswith(f"gpubox ui is listening on {bound}:{port} (where other machines can reach it).")
    assert lines[len(w) + 1 : len(w) + 1 + len(links)] == [f"{x}?token={token}" for x in links], report["output"]
    assert report["exit"] == 0 and report["page"] and report["pages_left"] == []


def test_every_ipv4_interface_with_the_warning_and_a_strict_guard(gpubox_home):
    report = netns(gpubox_home, "cli", "--host", "0.0.0.0", "--port", "0", "--allow-host", "GPUBOX.test")
    port = report["doc"]["port"]
    links = [f"http://{HOSTNAME}:{port}/", f"http://{V4}:{port}/"]
    assert report["doc"] == {
        "v": 1,
        "port": port,
        "listening": [f"0.0.0.0:{port}"],
        "exposed": True,
        "allowed_hosts": sorted(
            (HOSTNAME, "127.0.0.1", V4, "localhost", "gpubox.test")
        ),  # no IPv6 address: 0.0.0.0 is IPv4 only; no port: any that reaches it is answered
        "links": links,
    }
    check_output(report, "0.0.0.0", links)
    assert report["redirect"] == f"http://127.0.0.1:{port}/?token={report['token']}"  # its own browser stays here
    check_guard(report, reachable={"127.0.0.1", V4})
    assert f"Scripts and SDKs: http://127.0.0.1:{port}/r/<deployment>/<route> (OpenAI" in report["output"]


def test_the_dual_stack_wildcard_answers_both_families(gpubox_home):
    report = netns(gpubox_home, "cli", "--host", "::", "--port", "0")
    port = report["doc"]["port"]
    links = [f"http://{HOSTNAME}:{port}/", f"http://{V4}:{port}/", f"http://[{V6}]:{port}/"]
    assert report["doc"]["listening"] == [f"[::]:{port}"] and report["doc"]["links"] == links
    assert set(report["doc"]["allowed_hosts"]) == {HOSTNAME, "127.0.0.1", V4, "[::1]", f"[{V6}]", "localhost"}
    # the link-local fe80::10 isn't there: a URL can't name it
    assert not any(LINK_LOCAL in h for h in report["doc"]["allowed_hosts"])
    check_output(report, "[::]", links)
    assert report["redirect"] == f"http://127.0.0.1:{port}/?token={report['token']}"
    check_guard(report, reachable={"127.0.0.1", V4, "::1", V6})


@pytest.mark.parametrize(("ip", "name"), [(V4, V4), (V6, f"[{V6}]")])
def test_a_given_address_answers_there_only(gpubox_home, ip, name):
    report = netns(gpubox_home, "cli", "--host", ip, "--port", "0")
    port = report["doc"]["port"]
    assert report["doc"]["listening"] == [f"{name}:{port}"]
    assert report["doc"]["allowed_hosts"] == sorted([HOSTNAME, name])  # no loopback name
    assert report["doc"]["links"][-1] == f"http://{name}:{port}/"
    assert set(report["doc"]["links"]) <= {f"http://{HOSTNAME}:{port}/", f"http://{name}:{port}/"}
    check_output(report, name, report["doc"]["links"])
    assert report["redirect"] == f"http://{name}:{port}/?token={report['token']}"  # the bound address: never a name
    check_guard(report, reachable={ip})
    # no loopback here, so no /r/ (R31): the line says so instead of printing a base URL that can't answer
    assert (
        f"Scripts and SDKs: /r/ answers this machine's loopback only, which --host {name} doesn't" in report["output"]
    )


EVIL_HOSTS = f"203.0.113.9 evil.example {HOSTNAME}\n"  # the machine's name, and so its FQDN, lead to another machine


@pytest.mark.parametrize(("host", "bound"), [("0.0.0.0", "0.0.0.0"), (V4, V4)])
def test_a_machine_name_that_resolves_elsewhere_is_never_linked_or_answered(gpubox_home, host, bound):
    """The review's finding: getfqdn named evil.example (from /etc/hosts here; a hostile resolver, PTR record or mDNS
    elsewhere), and the first link, which gpubox ui's browser opened with the token, sent it to 203.0.113.9. Now the
    links, the allowlist and the ssh -L hint hold only the addresses, and its browser opens one of this machine's."""
    report = netns(gpubox_home, "cli", "--host", host, "--port", "0", hosts=EVIL_HOSTS)
    port, token = report["doc"]["port"], report["token"]
    assert report["doc"]["links"] == [f"http://{V4}:{port}/"]
    expected = ("127.0.0.1", V4, "localhost") if host == "0.0.0.0" else (V4,)
    assert report["doc"]["allowed_hosts"] == sorted(expected)
    check_output(report, bound, [f"http://{V4}:{port}/"], this_host=V4)
    assert "evil.example" not in report["output"] and HOSTNAME not in report["output"]
    local = "127.0.0.1" if host == "0.0.0.0" else V4
    assert report["redirect"] == f"http://{local}:{port}/?token={token}"
    check_guard(report, reachable={"127.0.0.1", V4} if host == "0.0.0.0" else {V4})
    off = "403 proxy-loopback-only"
    assert report["probes"][V4][f"{HOSTNAME}:{port}"] == {**REFUSED, "r": off, "r-spoof": off, "r-relay": off}


def test_a_forwarded_for_header_never_makes_another_machine_a_loopback(gpubox_home):
    """I1: gpubox ui is never behind a proxy, so it reads no X-Forwarded-For, whatever FORWARDED_ALLOW_IPS says (here
    it trusts every peer, as container setups often set it): 192.0.2.10 sending `X-Forwarded-For: 127.0.0.1` still
    gets 403 proxy-loopback-only from /r/, and a loopback peer naming another machine there still gets past it."""
    report = netns(gpubox_home, "cli", "--host", "0.0.0.0", "--port", "0", env_more={"FORWARDED_ALLOW_IPS": "*"})
    check_guard(report, reachable={"127.0.0.1", V4})
    assert report["probes"][V4][V4]["r-spoof"] == "403 proxy-loopback-only"  # keyed by the name: allowed_hosts
    assert report["probes"]["127.0.0.1"]["127.0.0.1"]["r-relay"] == "404 unknown-deployment"


def test_a_machine_fqdn_that_resolves_here_is_linked_first(gpubox_home):
    fqdn = f"{HOSTNAME}.example"
    report = netns(gpubox_home, "cli", "--host", "0.0.0.0", "--port", "0", hosts=f"{V4} {fqdn} {HOSTNAME}\n")
    port = report["doc"]["port"]
    links = [f"http://{fqdn}:{port}/", f"http://{V4}:{port}/"]
    assert report["doc"]["links"] == links
    assert set(report["doc"]["allowed_hosts"]) == {fqdn, HOSTNAME, "127.0.0.1", V4, "localhost"}
    check_output(report, "0.0.0.0", links, this_host=fqdn)
    assert report["redirect"] == f"http://127.0.0.1:{port}/?token={report['token']}"
    check_guard(report, reachable={"127.0.0.1", V4})


def test_an_address_this_machine_does_not_have_is_refused_before_any_warning(gpubox_home):
    report = netns(gpubox_home, "cli", "--host", "192.0.2.99", "--port", "0")
    err = json.loads(report["stdout"])["error"]
    assert report["exit"] == 10
    assert (err["class"], err["code"], err["cause"]) == (
        "preflight",
        "address-not-local",
        "192.0.2.99 is not an address of this machine",
    )
    assert err["fix"] == (
        "pass an address this machine has (ip addr lists them), 0.0.0.0 for every interface, or omit --host"
    )
    assert "WARNING" not in report["output"] and "token=" not in report["output"] + report["stdout"]
    assert report["pages_left"] == []


def test_a_machine_with_no_ipv6_loopback_listens_on_127_0_0_1_alone(gpubox_home):
    report = netns(gpubox_home, "cli-no-ipv6", "--port", "0")
    port = report["doc"]["port"]
    assert report["doc"]["listening"] == [f"127.0.0.1:{port}"] and not report["doc"]["exposed"]
    assert report["doc"]["links"] == [f"http://127.0.0.1:{port}/", f"http://localhost:{port}/"]
    lines = report["output"].splitlines()
    head = f"gpubox ui is listening on 127.0.0.1:{port} (this machine only; it has no IPv6 loopback)."
    assert lines[0].startswith(head) and "WARNING" not in report["output"], report["output"]
    check_guard(report, reachable={"127.0.0.1"})


def test_port_0_retries_until_both_loopbacks_have_one_port(gpubox_home):
    """::1 holds three of the four free ports: the loopback default lands on the fourth, on both; with all four held
    it is EADDRINUSE, from the kernel, or after the given number of tries."""
    report = netns(gpubox_home, "bind-retry")
    assert report["ports"] == [PORT_RANGE[1], PORT_RANGE[1]] and report["families"] == ["127.0.0.1", "::1"]
    assert report["attempts-2"] == [98, "no free port for both 127.0.0.1 and ::1"]
    assert report["attempts-32"][0] == 98


def test_this_machine_is_its_name_and_its_interfaces_addresses(gpubox_home):
    report = netns(gpubox_home, "machine")
    assert report["names"] == [HOSTNAME]  # never a localhost name, though ::1's reverse name is localhost6
    assert report["addresses"] == report["kernel"]
    # fe80::10 too, which nss-myhostname answers for the name: the allowlist leaves it out, a URL can't name it
    assert set(report["addresses"]) == {"127.0.0.1", V4, "::1", V6, LINK_LOCAL}
    assert report["resolves"] == {HOSTNAME: sorted([V4, V6, LINK_LOCAL])}
    assert report["unresolvable"] == []


def test_a_spoofed_forwarded_peer_is_never_taken(gpubox_home):
    """te Task 8 review I1, in the namespace: FORWARDED_ALLOW_IPS=* tells uvicorn to trust X-Forwarded-For and
    X-Forwarded-Proto from any peer. gpubox ui, bound where other machines could reach it, still sees each request's
    socket peer (192.0.2.10) over http, and refuses what it refuses (no session, a foreign Host, a POST without
    Sec-Fetch-Site). The control, uvicorn with its own defaults, takes the spoofed 127.0.0.1 over https."""
    report = netns(gpubox_home, "forwarded")
    g = report["gpubox"]
    assert g["proxy_headers"] is False
    assert g["seen"] and all(s == [V4, "http"] for s in g["seen"]), g["seen"]
    assert g["codes"] == {
        "no-session": "401 no-session",
        "foreign-host": "403 bad-host",
        "token": "200",
        "no-site": "403 sec-fetch-site-required",
    }
    assert report["control"] == {"code": 200, "seen": [["127.0.0.1", "https"]]}  # the spoof works where trusted

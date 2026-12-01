"""Where `gpubox ui` listens and which Host names it answers (gpubox/ui/listen.py, human 2026-10-13: "can you support
localhost and 127.0.0.1 or just allow it to bind to 0.0.0.0 if user wants"): --host and --allow-host parsing, the
allowlist for the loopback default and for an opt-in bind, the printed links, the --json document, the warning, the
classified bind errors, and the loopback sockets themselves (real sockets on 127.0.0.1 and ::1 only). The opt-in
binds run only inside an isolated network namespace (tests/integration/local/test_ui_exposed.py)."""

import errno
import socket

import pytest

from gpubox.cli.ui import _bind_error, exposed_warning
from gpubox.errors import GpuboxError
from gpubox.events import SchemaError, validate_doc
from gpubox.ui.context import Launch
from gpubox.ui.listen import (
    LOOPBACK,
    LOOPBACK6,
    LOOPBACK_NAMES,
    Listen,
    Machine,
    bind,
    host_name,
    is_local,
    listen_on,
    parse_allow_host,
    parse_host,
)


def has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind((LOOPBACK6, 0))
    except OSError:
        return False
    return True


IPV6 = pytest.mark.skipif(not has_ipv6_loopback(), reason="this machine has no IPv6 loopback (::1)")

DEVBOX = Machine(
    names=("devbox.example.com", "devbox"),
    addresses=("127.0.0.1", "192.0.2.10", "169.254.1.1", "::1", "2001:db8::10", "fe80::10"),
    resolves={
        "devbox.example.com": frozenset({"192.0.2.10", "2001:db8::10"}),
        "devbox": frozenset({"192.0.2.10", "fe80::10"}),  # nss-myhostname's answer: every address, link-local too
    },
)
EVIL = Machine(  # the review's case: a hostile resolver, PTR or mDNS answer points the FQDN at another machine
    names=("evil.example",),
    addresses=("127.0.0.1", "192.0.2.10"),
    resolves={"evil.example": frozenset({"203.0.113.9"})},
)


# ---- --host and --allow-host --------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "localhost", "LocalHost", " localhost ", "127.0.0.1", "127.0.0.2", "::1"])
def test_loopback_values_are_the_default(value):
    assert parse_host(value) is None


@pytest.mark.parametrize(
    ("value", "ip"),
    [
        ("0.0.0.0", "0.0.0.0"),
        ("::", "::"),
        ("[::]", "::"),
        ("192.0.2.10", "192.0.2.10"),
        ("2001:DB8::10", "2001:db8::10"),
        ("[2001:db8::10]", "2001:db8::10"),
        ("::ffff:192.0.2.10", "192.0.2.10"),  # an IPv4-mapped address is the IPv4 one
        ("::ffff:127.0.0.1", None),
    ],
)
def test_other_addresses_are_an_opt_in_bind(value, ip):
    assert parse_host(value) == ip


@pytest.mark.parametrize("value", ["devbox.example.com", "devbox", "300.1.1.1", "192.0.2.10:8000", "", "*", "[::1"])
def test_a_host_that_is_not_an_ip_or_localhost_is_refused(value):
    with pytest.raises(GpuboxError) as e:
        parse_host(value)
    assert (e.value.cls, e.value.code) == ("preflight", "bad-address")
    assert e.value.cause == f"--host {value!r} is not an IP address or localhost"
    assert e.value.fix == (
        "pass an IP address of this machine, 0.0.0.0 for every interface, or omit --host to stay on this machine"
    )


def test_an_ipv6_link_local_host_is_refused():
    with pytest.raises(GpuboxError) as e:
        parse_host("fe80::1")
    assert (e.value.code, e.value.cause) == (
        "bad-address",
        "--host 'fe80::1' is an IPv6 link-local address, which a browser can't open",
    )


@pytest.mark.parametrize(
    ("value", "name"),
    [
        ("devbox.example.com", "devbox.example.com"),
        ("DevBox.Example.COM", "devbox.example.com"),
        ("devbox.example.com.", "devbox.example.com."),
        ("devbox", "devbox"),
        ("192.0.2.10", "192.0.2.10"),
        ("2001:db8::10", "[2001:db8::10]"),
        ("[2001:DB8::10]", "[2001:db8::10]"),
    ],
)
def test_allow_host_takes_a_name_or_an_address(value, name):
    assert parse_allow_host(value) == name


@pytest.mark.parametrize(
    "value",
    ["devbox:8000", "http://devbox", "*.example.com", "devbox/x", "", "-devbox", "a" * 64, "[devbox]", "a." * 127],
)
def test_allow_host_refuses_ports_schemes_and_wildcards(value):
    with pytest.raises(GpuboxError) as e:
        parse_allow_host(value)
    assert (e.value.cls, e.value.code) == ("preflight", "bad-allow-host")
    assert e.value.cause == f"--allow-host {value!r} is not a host name or an IP address"


def test_host_name_brackets_ipv6():
    assert (host_name("192.0.2.10"), host_name("::1"), host_name("devbox")) == ("192.0.2.10", "[::1]", "devbox")


def test_the_name_is_taken_from_a_host_header_whatever_port_it_carries():
    """web.host_part, what the Host and Origin checks compare (human 2026-11-17: not the port). An IPv6 address is
    bracketed in a Host header, so the brackets end the name and the colon after them is the port's."""
    from gpubox.ui.web import host_part, origin_allowed

    cases = {
        "127.0.0.1:54840": "127.0.0.1",  # what an agent's browser panel sends through its forward
        "127.0.0.1": "127.0.0.1",
        "[::1]:8000": "[::1]",
        "[::1]": "[::1]",
        "[2001:db8::10]:443": "[2001:db8::10]",
        "LocalHost:8000": "localhost",  # a name is case-insensitive
        " devbox.example.com:1 ": "devbox.example.com",
        "": "",
        "[::1": "[::1",  # unterminated: taken whole, so it matches no printed name
    }
    assert {k: host_part(k) for k in cases} == cases
    assert host_part(None) == ""
    hosts = frozenset({"127.0.0.1", "localhost"})
    for good in ("http://127.0.0.1:54840", "http://localhost", "HTTP://LocalHost:9"):
        assert origin_allowed(good, hosts), good
    for bad in ("https://127.0.0.1:54840", "null", "", "127.0.0.1:54840", "http://evil.example", "http://"):
        assert not origin_allowed(bad, hosts), bad


# ---- the allowlist and the links ----------------------------------------------------------------------------------


def test_the_loopback_default_answers_both_loopbacks_and_localhost_and_links_two():
    """No machine lookup on the default: a unit test's name lookup off loopback would raise."""
    for host in (None, "localhost", "127.0.0.1", "::1", "[::1]"):
        listen = listen_on(host)
        assert listen == Listen()
        assert listen.addresses == (LOOPBACK, LOOPBACK6) and not listen.exposed
        assert listen.names == ("127.0.0.1", "localhost", "[::1]")
        assert listen.links == ("127.0.0.1", "localhost")


def test_allow_host_on_the_default_adds_a_name_but_no_link():
    listen = listen_on(None, ["gpubox.test", "LOCALHOST", "2001:db8::10"])
    assert listen.names == (*LOOPBACK_NAMES, "gpubox.test", "[2001:db8::10]")
    assert listen.links == ("127.0.0.1", "localhost") and not listen.exposed


def test_every_ipv4_interface_answers_on_0_0_0_0():
    listen = listen_on("0.0.0.0", ["gpubox.test"], machine=DEVBOX)
    assert listen.exposed and listen.addresses == ("0.0.0.0",)
    assert listen.names == (
        "devbox.example.com",
        "devbox",
        "127.0.0.1",
        "192.0.2.10",
        "169.254.1.1",
        "localhost",
        "gpubox.test",
    )
    assert listen.links == ("devbox.example.com", "192.0.2.10")  # no loopback or link-local link


def test_both_families_answer_on_the_dual_stack_wildcard():
    listen = listen_on("::", machine=DEVBOX)
    assert listen.addresses == ("::",)
    assert listen.names == (
        "devbox.example.com",
        "devbox",
        "127.0.0.1",
        "192.0.2.10",
        "169.254.1.1",
        "[::1]",
        "[2001:db8::10]",
        "localhost",
    )
    assert listen.links == ("devbox.example.com", "192.0.2.10", "[2001:db8::10]")


def test_a_wildcard_on_a_machine_with_no_name_or_address_links_its_loopback():
    listen = listen_on("0.0.0.0", machine=Machine(addresses=("127.0.0.1",)))
    assert listen.names == ("127.0.0.1", "localhost") and listen.links == ("127.0.0.1",)


def test_a_given_ip_answers_itself_and_the_machine_names_only():
    listen = listen_on("192.0.2.10", ["gpubox.test"], machine=DEVBOX)
    assert listen.addresses == ("192.0.2.10",)
    assert listen.names == ("devbox.example.com", "devbox", "192.0.2.10", "gpubox.test")  # no loopback name
    assert listen.links == ("devbox.example.com", "192.0.2.10")  # the FQDN resolves to it


def test_a_given_ip_links_and_answers_a_name_only_where_it_leads_to_that_ip():
    listen = listen_on("198.51.100.7", machine=DEVBOX)
    assert listen.names == ("198.51.100.7",) and listen.links == ("198.51.100.7",)
    v6 = listen_on("2001:db8::10", machine=DEVBOX)
    assert v6.names == ("devbox.example.com", "[2001:db8::10]")  # devbox doesn't resolve to 2001:db8::10
    assert v6.links == ("devbox.example.com", "[2001:db8::10]")


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10"])
def test_a_name_that_resolves_to_another_machine_is_never_linked_or_answered(host):
    """The review's finding: the first link is the one gpubox ui's browser opens with the token and the playground
    links' base, and the ssh -L hint's host. A name that resolves elsewhere would send the token there."""
    listen = listen_on(host, machine=EVIL)
    assert "evil.example" not in listen.names and "evil.example" not in listen.links
    assert listen.links == ("192.0.2.10",)


V4_ONLY = ("127.0.0.1", "192.0.2.10", "::1", "2001:db8::10", "fe80::10")


@pytest.mark.parametrize(
    ("resolves", "host", "here"),
    [
        (set(), "0.0.0.0", False),  # unresolvable: it leads nowhere
        ({"203.0.113.9"}, "0.0.0.0", False),
        ({"192.0.2.10", "203.0.113.9"}, "0.0.0.0", False),  # a browser may take the foreign one
        ({"127.0.0.1"}, "0.0.0.0", False),  # loopback only: another machine can't open it
        ({"2001:db8::10"}, "0.0.0.0", False),  # 0.0.0.0 doesn't listen there
        ({"2001:db8::10"}, "::", True),
        ({"192.0.2.10"}, "0.0.0.0", True),
        ({"192.0.2.10", "127.0.0.1"}, "0.0.0.0", True),
        ({"192.0.2.10", "fe80::10"}, "0.0.0.0", True),
        ({"192.0.2.10", "fe80::99"}, "0.0.0.0", False),  # a link-local address this machine doesn't have
        ({"192.0.2.10"}, "2001:db8::10", False),  # not the bound address
    ],
)
def test_a_machine_name_is_used_only_where_every_address_it_resolves_to_is_here(resolves, host, here):
    m = Machine(names=("devbox.example.com",), addresses=V4_ONLY, resolves={"devbox.example.com": frozenset(resolves)})
    listen = listen_on(host, machine=m)
    assert ("devbox.example.com" in listen.names) is here
    assert (listen.links[0] == "devbox.example.com") is here


def test_this_machines_browser_opens_a_loopback_or_the_bound_address_never_a_name():
    """gpubox ui's own browser opens Launch.url() (the redirect page): 127.0.0.1 on the default and on a wildcard,
    which listens there too, and the bound address otherwise, which this machine has (its bind succeeded)."""
    assert Listen().local == "127.0.0.1"
    assert [listen_on(h, machine=DEVBOX).local for h in ("0.0.0.0", "::", "192.0.2.10", "2001:db8::10")] == [
        "127.0.0.1",
        "127.0.0.1",
        "192.0.2.10",
        "[2001:db8::10]",
    ]
    for host in ("0.0.0.0", "::", "192.0.2.10"):
        listen = listen_on(host, machine=DEVBOX)
        assert listen.local in listen.names  # the Guard answers it


def test_is_local_says_whether_this_machine_has_an_address():
    """Off Linux, an address a name resolves to is this machine's only if a socket can be bound to it (a loopback
    one here, or none: the bind of an address this machine lacks fails, so nothing listens anywhere)."""
    assert is_local("127.0.0.1")
    assert not is_local("203.0.113.9") and not is_local("2001:db8::99") and not is_local("fe80::99")


def test_a_launch_answers_its_names_on_any_port_that_reaches_it():
    """Its names carry no port (human 2026-11-17): a browser behind a local port forward sends the forward's port,
    not this server's. Its links still name its own port, which is what a person without a forward opens."""
    launch = Launch(port=8123)
    assert launch.hosts == {"127.0.0.1", "localhost", "[::1]"}
    assert launch.links() == [
        f"http://127.0.0.1:8123/?token={launch.token}",
        f"http://localhost:8123/?token={launch.token}",
    ]
    assert launch.url() == launch.links()[0] and launch.base() == "http://127.0.0.1:8123"
    exposed = Launch(port=8123, listen=listen_on("::", machine=DEVBOX))
    assert "[2001:db8::10]" in exposed.hosts and "evil.example" not in exposed.hosts
    assert exposed.links()[0] == f"http://devbox.example.com:8123/?token={exposed.token}"
    assert exposed.url() == f"http://127.0.0.1:8123/?token={exposed.token}"  # this machine's browser stays on it
    assert exposed.base() == "http://devbox.example.com:8123"
    assert exposed.base("[2001:db8::10]") == "http://[2001:db8::10]:8123"


# ---- the --json document, the warning and the bind errors -----------------------------------------------------------


def test_the_ui_document_carries_no_token():
    doc = {
        "v": 1,
        "port": 8000,
        "listening": ["127.0.0.1:8000", "[::1]:8000"],
        "exposed": False,
        "allowed_hosts": ["127.0.0.1:8000", "[::1]:8000", "localhost:8000"],
        "links": ["http://127.0.0.1:8000/", "http://localhost:8000/"],
    }
    validate_doc("ui", doc)
    with pytest.raises(SchemaError, match="links"):
        validate_doc("ui", {**doc, "links": ["http://127.0.0.1:8000/?token=abc"]})


def test_the_warning_says_what_is_exposed_and_what_to_do_instead():
    """Main's words: what is exposed, and what to do instead (P6 salvage: no broker to attach to)."""
    assert exposed_warning("0.0.0.0:9000", 9000, "devbox.example.com") == [
        "WARNING: gpubox ui will listen on 0.0.0.0:9000, where other machines can reach it.",
        "  The UI and its SigV4 proxy act with your AWS credentials: anyone who can reach this port and gets the",
        "  token link can approve plans and invoke your endpoints.",
        "  Traffic is plain HTTP, so the token and the session cookie can be read on the network.",
        "  /r/ (for scripts and SDKs) still answers this machine only; from another one, tunnel to it with ssh -L.",
        "  Prefer loopback: run `gpubox ui --port 9000` here and, from your laptop,",
        "    ssh -L 9000:127.0.0.1:9000 devbox.example.com",
        "  then open the http://127.0.0.1:9000/?token=... link it prints.",
    ]


@pytest.mark.parametrize(
    ("err", "listen", "code", "cause"),
    [
        (errno.EACCES, Listen(), "port-not-allowed", "this user may not bind port 80 (permission denied)"),
        (errno.EADDRINUSE, Listen(), "port-in-use", "port 80 is in use"),
        (errno.EADDRINUSE, listen_on("0.0.0.0", machine=DEVBOX), "port-in-use", "port 80 is in use on 0.0.0.0"),
        (
            errno.EADDRNOTAVAIL,
            listen_on("198.51.100.7", machine=DEVBOX),
            "address-not-local",
            "198.51.100.7 is not an address of this machine",
        ),
        (
            errno.EAFNOSUPPORT,
            listen_on("::", machine=DEVBOX),
            "address-not-local",
            ":: is not an address of this machine",
        ),
    ],
)
def test_bind_errors_are_classified(err, listen, code, cause):
    e = _bind_error(OSError(err, "x"), 80, listen)
    assert e is not None
    assert (e.cls, e.code, e.cause) == ("preflight", code, cause)


def test_other_bind_errors_are_left_to_the_bug_path():
    assert _bind_error(OSError(errno.EINVAL, "x"), 80, Listen()) is None


# ---- the loopback sockets ---------------------------------------------------------------------------------------------


def _connects(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except ConnectionRefusedError:
        return False


@IPV6
def test_the_default_binds_both_loopbacks_on_one_port_and_accepts_once_listening():
    """gpubox ui prints its links before uvicorn serves: once each socket listens, a first connection waits in the
    backlog. Before that (an opt-in bind's warning comes first), nothing connects."""
    socks = bind(Listen(), 0)
    try:
        assert [(s.getsockname()[0], s.family) for s in socks] == [
            (LOOPBACK, socket.AF_INET),
            (LOOPBACK6, socket.AF_INET6),
        ]
        port = socks[0].getsockname()[1]
        assert socks[1].getsockname()[1] == port and port > 0
        # TCP named, so asyncio sets TCP_NODELAY on each accepted connection (with proto 0 every keep-alive reply
        # waited about 40 ms on Nagle and the client's delayed ACK)
        assert [s.proto for s in socks] == [socket.IPPROTO_TCP, socket.IPPROTO_TCP]
        assert not _connects(LOOPBACK, port) and not _connects(LOOPBACK6, port)
        for s in socks:
            s.listen()
        assert _connects(LOOPBACK, port) and _connects(LOOPBACK6, port)
    finally:
        for s in socks:
            s.close()


def _held_on_ipv6_only() -> tuple[socket.socket, socket.socket, int]:
    """(a 127.0.0.1 probe, a ::1 socket bound on the probe's port, the port). The kernel gives the probe a port that
    nothing holds on 127.0.0.1, a TIME_WAIT included (Task 16 review M5: a port picked on ::1 alone may be another
    test's on 127.0.0.1, which failed once under make test); a ::1 already taken on it is tried again."""
    for _ in range(5):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind((LOOPBACK, 0))
        port = probe.getsockname()[1]
        other = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        other.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            other.bind((LOOPBACK6, port))
        except OSError as e:
            other.close()
            probe.close()
            if e.errno != errno.EADDRINUSE:
                raise
            continue
        return probe, other, port
    raise AssertionError("no port was free on both loopbacks in 5 tries")


@IPV6
def test_a_port_another_server_holds_on_ipv6_loopback_is_in_use():
    """localhost may resolve to ::1 first, so 127.0.0.1 alone would send it to the other server: port-in-use, and the
    127.0.0.1 socket is let go. The probe holding 127.0.0.1 closes just before gpubox binds, so the in-use can only
    come from ::1, as this test means."""
    probe, other, port = _held_on_ipv6_only()
    other.listen()
    try:
        probe.close()
        with pytest.raises(OSError) as e:
            bind(Listen(), port)
        assert e.value.errno == errno.EADDRINUSE
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free:
            free.bind((LOOPBACK, port))  # nothing of ours holds 127.0.0.1:<port>
    finally:
        other.close()


def test_a_port_another_server_holds_on_127_0_0_1_is_in_use():
    other = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    other.bind((LOOPBACK, 0))
    other.listen()
    try:
        with pytest.raises(OSError) as e:
            bind(Listen(), other.getsockname()[1])
        assert e.value.errno == errno.EADDRINUSE
    finally:
        other.close()

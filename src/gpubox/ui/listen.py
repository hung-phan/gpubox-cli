"""Where `gpubox ui` listens, and the Host names it answers (interfaces doc section 1, `gpubox ui`).

By default it listens on both loopbacks, 127.0.0.1 and ::1, on one port, so http://localhost:<port> connects whichever
of them `localhost` resolves to first. Without an IPv6 loopback it listens on 127.0.0.1 alone. `--host` is the opt-in
(human, 2026-10-13): a loopback value (127.0.0.1, ::1, localhost) is the default, and anything else (0.0.0.0, ::, an
interface IP) binds there, where other machines can reach it, once the CLI has warned. The Guard (server.py) answers
only the Host names listed here, and never an arbitrary one: that is what stops DNS rebinding. The port in the Host
header is not compared, so a local port forward reaches it (web.host_allowed).
"""

from __future__ import annotations

import array
import errno
import ipaddress
import re
import socket
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

LOOPBACK, LOOPBACK6 = "127.0.0.1", "::1"
LOOPBACK_NAMES = (LOOPBACK, "localhost", f"[{LOOPBACK6}]")  # the Host names the loopback default answers
WILDCARDS = ("0.0.0.0", "::")  # noqa: S104  --host's every-interface values, bound only when the person asks
NO_IPV6 = (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT)  # ::1 can't be bound: this machine has no IPv6 loopback
BIND_ATTEMPTS = 32  # --port 0: free ports tried until ::1 can have the one 127.0.0.1 got
SIOCGIFCONF, IFCONF_ENTRIES = 0x8912, 1024  # Linux: every IPv4 address of every interface, up to 1024 of them
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
NAME = re.compile(rf"{_LABEL}(?:\.{_LABEL})*\.?")  # a DNS name, lowercase: no port, scheme, path or wildcard


def host_name(ip: str) -> str:
    """An IP address as a Host header names it: IPv6 in brackets."""
    return f"[{ip}]" if ":" in ip else ip


def _is_name(text: str) -> bool:
    return len(text) <= 253 and NAME.fullmatch(text) is not None


def parse_host(value: str | None) -> str | None:
    """--host as the address to bind: None for the loopback default (no value, localhost or any loopback address),
    else the IP address, normalized (an IPv4-mapped IPv6 address as IPv4). Anything else is preflight/bad-address:
    a name (it could resolve anywhere), or an IPv6 link-local address, which a browser can't open."""
    if value is None or value.strip().lower() == "localhost":
        return None
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        raise GpuboxError(
            "preflight",
            "bad-address",
            f"--host {value!r} is not an IP address or localhost",
            "pass an IP address of this machine, 0.0.0.0 for every interface, or omit --host to stay on this machine",
        ) from None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_link_local:
        raise GpuboxError(
            "preflight",
            "bad-address",
            f"--host {value!r} is an IPv6 link-local address, which a browser can't open",
            "pass another IP address of this machine, or :: for every interface",
        )
    return None if ip.is_loopback else str(ip)


def parse_allow_host(value: str) -> str:
    """--allow-host as a Host header names it, without the port: a DNS name (lowercase) or an IP address (IPv6 in
    brackets). A port, scheme, path or wildcard is preflight/bad-allow-host: the name is answered on any port that
    reaches this server, so a port here would say something the check never reads (web.host_allowed)."""
    text = value.strip().lower()
    inner = text[1:-1] if text.startswith("[") and text.endswith("]") else text
    try:
        return host_name(str(ipaddress.ip_address(inner)))
    except ValueError:
        pass
    if _is_name(text):
        return text
    raise GpuboxError(
        "preflight",
        "bad-allow-host",
        f"--allow-host {value!r} is not a host name or an IP address",
        "pass a name such as devbox.example.com, with no scheme, port or wildcard (any port reaching it is answered)",
    )


@dataclass(frozen=True)
class Machine:
    """This machine as an opt-in bind exposes it: its names (the FQDN first), its interfaces' addresses (IPv6
    link-local ones too), and what each name resolves to here. A name is used only where it leads back here
    (listen_on): resolution can point it anywhere, and the first link carries the token."""

    names: tuple[str, ...] = ()
    addresses: tuple[str, ...] = ()
    resolves: Mapping[str, frozenset[str]] = field(default_factory=dict)


def _linux_ipv4() -> list[str]:
    """Every IPv4 address of every interface, secondary ones included (SIOCGIFCONF, one struct ifreq each)."""
    import fcntl

    size = 40 if struct.calcsize("P") == 8 else 32  # struct ifreq: the name, then a struct sockaddr_in at 16
    buf = array.array("B", bytes(size * IFCONF_ENTRIES))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        req = struct.pack("iL", len(buf), buf.buffer_info()[0])
        used = struct.unpack("iL", fcntl.ioctl(s.fileno(), SIOCGIFCONF, req))[0]
    raw = buf.tobytes()
    return [socket.inet_ntoa(raw[i + 20 : i + 24]) for i in range(0, used, size)]


def _linux_ipv6() -> list[str]:
    """Every IPv6 address of every interface, link-local ones included (none on a kernel without IPv6)."""
    path = Path("/proc/net/if_inet6")
    rows = [line.split() for line in path.read_text(encoding="ascii").splitlines()] if path.exists() else []
    return [str(ipaddress.IPv6Address(bytes.fromhex(r[0]))) for r in rows]


def kernel_addresses() -> list[str] | None:
    """This machine's interface addresses as the kernel lists them (Linux), or None where gpubox can't read them."""
    if not sys.platform.startswith("linux"):
        return None
    return _linux_ipv4() + _linux_ipv6()


def resolve(name: str) -> set[str]:
    """The addresses a name resolves to here, or none."""
    try:
        infos = socket.getaddrinfo(name, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return set()
    return {str(info[4][0]).split("%", 1)[0] for info in infos}


def is_local(ip: str) -> bool:
    """Whether this machine has the address: a socket can't be bound to one it doesn't have (EADDRNOTAVAIL). The
    socket (UDP, port 0) is closed at once."""
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as s:
            s.bind((ip, 0))
    except OSError:
        return False
    return True


def this_machine() -> Machine:
    """This machine's names (its FQDN and hostname; never a localhost name), its addresses, and what each name
    resolves to. Off Linux, the addresses its names resolve to that it can bind stand in for its interfaces'."""
    hostname = socket.gethostname().lower()
    candidates = dict.fromkeys([socket.getfqdn(hostname).lower(), hostname])
    names = tuple(n for n in candidates if _is_name(n) and not n.startswith("localhost"))
    resolves = {n: frozenset(resolve(n)) for n in names}
    kernel = kernel_addresses()
    addresses = kernel if kernel is not None else [a for a in sorted(set().union(*resolves.values())) if is_local(a)]
    return Machine(names, tuple(dict.fromkeys(addresses)), resolves)


@dataclass(frozen=True)
class Listen:
    """Where gpubox ui listens: its bind addresses, the Host names it answers (without the port), the names its
    printed links use (in order), the one this machine's browser opens (never a name, which resolution could send
    elsewhere), and whether other machines can reach it."""

    addresses: tuple[str, ...] = (LOOPBACK, LOOPBACK6)
    names: tuple[str, ...] = LOOPBACK_NAMES
    links: tuple[str, ...] = (LOOPBACK, "localhost")
    local: str = LOOPBACK
    exposed: bool = False


def _openable(ip: str) -> bool:
    """An address a person on another machine can put in a URL: not loopback, not link-local."""
    a = ipaddress.ip_address(ip)
    return not (a.is_loopback or a.is_link_local)


def _nameable(ip: str) -> bool:
    """An address a Host header can name: not IPv6 link-local, which needs its zone."""
    a = ipaddress.ip_address(ip)
    return not (isinstance(a, ipaddress.IPv6Address) and a.is_link_local)


def _leads_here(m: Machine, name: str, served: set[str]) -> bool:
    """Whether a name of this machine leads back to it: every address it resolves to is this machine's, and one of
    them is an address another machine can open that the bind serves. Otherwise a hostile resolver, PTR record or
    mDNS answer, or a stale one, would send the token link, and the browser that opens it, to another machine."""
    addresses = m.resolves.get(name, frozenset())
    return bool(addresses) and addresses <= set(m.addresses) and any(_openable(a) for a in addresses & served)


def listen_on(host: str | None = None, allow: Iterable[str] = (), machine: Machine | None = None) -> Listen:
    """The loopback default, or --host's opt-in bind, plus each --allow-host name.

    An opt-in bind answers this machine's names that lead back to it and the bound address: for 0.0.0.0 every IPv4
    address of its interfaces and the IPv4 loopback names, and for :: (dual-stack) every address of both families.
    Its links name the first of those names, then each address another machine can open. This machine's browser
    opens 127.0.0.1 on a wildcard and the bound address otherwise. `machine` defaults to this one (this_machine)."""
    extra = tuple(parse_allow_host(a) for a in allow)
    ip = parse_host(host)
    if ip is None:
        return Listen(names=tuple(dict.fromkeys(LOOPBACK_NAMES + extra)))
    m = machine if machine is not None else this_machine()
    if ip in WILDCARDS:
        both = ip == "::"
        served = {a for a in m.addresses if both or ":" not in a}
        here = tuple(n for n in m.names if _leads_here(m, n, served))
        addrs = tuple(host_name(a) for a in m.addresses if a in served and _nameable(a))
        loopback = LOOPBACK_NAMES if both else LOOPBACK_NAMES[:2]
        names = (*here, *addrs, *loopback, *extra)
        links = (*here[:1], *(a for a in addrs if _openable(a.strip("[]")))) or (LOOPBACK,)
        local = LOOPBACK
    else:
        here = tuple(n for n in m.names if _leads_here(m, n, {ip}))
        names = (*here, host_name(ip), *extra)
        links = (*here[:1], host_name(ip))
        local = host_name(ip)
    return Listen((ip,), tuple(dict.fromkeys(names)), tuple(dict.fromkeys(links)), local, exposed=True)


def _socket(address: str, port: int) -> socket.socket:
    """One TCP socket bound to address:port, not listening yet. :: is dual-stack (IPv4 too); other IPv6 addresses
    are IPv6 only. Its protocol is named (IPPROTO_TCP), so asyncio sets TCP_NODELAY on each connection it accepts: with
    0 there, every keep-alive reply waited about 40 ms on Nagle and the client's delayed ACK."""
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, int(address != "::"))
        sock.bind((address, port))
    except OSError:
        sock.close()
        raise
    return sock


def bind(listen: Listen, port: int, attempts: int = BIND_ATTEMPTS) -> list[socket.socket]:
    """The sockets for `listen`, bound and not listening (nothing can connect until each one's listen()).

    An opt-in bind is its one address. The loopback default is 127.0.0.1 then ::1, on one port: ::1 is left out when
    this machine has no IPv6 loopback, and a port ::1 already has is port-in-use (EADDRINUSE), since localhost would
    reach the other server there. With port 0, ::1 takes the free port 127.0.0.1 got; when ::1 has it already, that
    socket is held, so the next try gets another port, up to `attempts` tries."""
    if listen.exposed:
        return [_socket(listen.addresses[0], port)]
    held: list[socket.socket] = []
    try:
        for _ in range(attempts):
            v4 = _socket(LOOPBACK, port)
            try:
                return [v4, _socket(LOOPBACK6, v4.getsockname()[1])]
            except OSError as e:
                if e.errno in NO_IPV6:
                    return [v4]
                held.append(v4)
                if port != 0 or e.errno != errno.EADDRINUSE:
                    raise
        raise OSError(errno.EADDRINUSE, f"no free port for both {LOOPBACK} and {LOOPBACK6}")
    finally:
        for s in held:
            s.close()

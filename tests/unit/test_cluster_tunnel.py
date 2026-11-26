"""The SSM forward's loopback check (M4d Task 4): real sockets, the real ss or lsof, no AWS."""

import shutil
import socket
import subprocess
import sys
import time

import pytest

from gpubox.errors import GpuboxError
from gpubox.targets.cluster import tunnel

SS = "State Recv-Q Send-Q Local Address:Port Peer Address:Port\nLISTEN 0 4096 127.0.0.1:41000 0.0.0.0:*\n"
LSOF = (
    "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
    "session-m 1 u 3u IPv4 0 0t0 TCP 127.0.0.1:41000 (LISTEN)\n"
    "session-m 1 u 4u IPv6 0 0t0 TCP [::1]:41000 (LISTEN)\n"
)


def test_parses_ss_and_lsof():
    assert tunnel.listeners(SS, 41000, "ss") == ["127.0.0.1"]
    assert tunnel.listeners(LSOF, 41000, "lsof") == ["127.0.0.1", "::1"]
    assert tunnel.listeners(LSOF.replace("127.0.0.1:41000", "*:41000"), 41000, "lsof") == ["*", "::1"]
    assert tunnel.listeners(SS, 41001, "ss") == []


def test_listeners_on_the_port_must_be_loopback():
    ss = (
        "State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process\n"
        'LISTEN 0      4096       127.0.0.1:40443      0.0.0.0:*     users:(("session-manager",pid=9,fd=7))\n'
        "LISTEN 0      4096       0.0.0.0:22           0.0.0.0:*\n"
        "LISTEN 0      4096          [::1]:40443         [::]:*\n"
    )
    assert tunnel.listeners(ss, 40443, "ss") == ["127.0.0.1", "::1"]
    assert tunnel.loopback(tunnel.listeners(ss, 40443, "ss")) and not tunnel.loopback([])
    assert not tunnel.loopback(["0.0.0.0"])
    assert not tunnel.loopback(tunnel.listeners(ss.replace("127.0.0.1:40443", "*:40443"), 40443, "ss"))


def _seen(port: int) -> list[str]:
    tool, argv = tunnel.require_checker()
    return tunnel.listeners(tunnel.run_checker(argv, port), port, tool)


def test_real_loopback_listener_passes():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert tunnel.loopback(_seen(port))
        assert tunnel.up(port)
    assert not tunnel.up(port)


def _can_unshare() -> bool:
    """Whether this machine lets an unprivileged process make a user and network namespace. A GitHub runner's
    AppArmor refuses it, and these three tests need a real 0.0.0.0 listener that reaches nothing."""
    if sys.platform != "linux":
        return False
    tool = shutil.which("unshare") or "/usr/bin/unshare"
    return subprocess.run([tool, "-rnmu", "true"], check=False, capture_output=True).returncode == 0


NAMESPACES = _can_unshare()


@pytest.mark.skipif(not NAMESPACES, reason="this machine refuses an unprivileged namespace")
def test_wildcard_listener_refused():
    # a real 0.0.0.0 listener, only inside an isolated network namespace (working-rules: unshare -rnmu)
    code = (
        "import socket,sys;from gpubox.targets.cluster import tunnel as t;"
        "s=socket.socket();s.bind(('0.0.0.0',0));s.listen();p=s.getsockname()[1];tool,a=t.require_checker();"
        "seen=t.listeners(t.run_checker(a,p),p,tool);sys.exit(0 if seen and not t.loopback(seen) else 1)"
    )
    assert (
        subprocess.run(
            [shutil.which("unshare") or "/usr/bin/unshare", "-rnmu", sys.executable, "-c", code], check=False
        ).returncode
        == 0
    )


def test_both_checkers_see_the_same_listener():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        for tool, argv in tunnel.checkers():
            assert tunnel.listeners(tunnel.run_checker(argv, port), port, tool) == ["127.0.0.1"], tool


def test_no_checker_refused(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert tunnel.checker() is None
    with pytest.raises(GpuboxError, match="tunnel-unchecked"):
        tunnel.require_checker()


def test_the_forward_is_the_ssm_port_forward_document():
    argv = tunnel.forward_argv(instance="i-0abc", host="x.eks.amazonaws.com", port=41000, region="us-east-1")
    assert argv[1:5] == ["ssm", "start-session", "--target", "i-0abc"]
    assert "AWS-StartPortForwardingSessionToRemoteHost" in argv and argv[-2:] == ["--region", "us-east-1"]
    assert '"localPortNumber": ["41000"]' in argv[argv.index("--parameters") + 1]


def test_a_taken_port_is_refused_before_any_session(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(GpuboxError, match="port-in-use"):
            tunnel.start(instance="i-0", host="h", port=port, region="us-east-1", env={}, log=tmp_path / "t.log")


def _spawn(code: str, log) -> subprocess.Popen:
    with log.open("ab") as out:
        return subprocess.Popen(
            [sys.executable, "-c", code], stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )


def test_a_process_that_exits_is_tunnel_down(tmp_path):
    """watch() on a real process that dies before it listens: its log's last line, scrubbed of an account ID."""
    log = tmp_path / "t.log"
    p = _spawn("print('An error occurred (TargetNotConnected) for 123456789012')", log)
    with pytest.raises(GpuboxError, match="tunnel-down") as e:
        tunnel.watch(p, tunnel.free_port(), log, wait_s=20)
    assert "<account>" in e.value.cause and "123456789012" not in e.value.cause


def test_a_loopback_listener_is_watched_up_then_stopped(tmp_path):
    port, log = tunnel.free_port(), tmp_path / "t.log"
    p = _spawn(f"import socket,time;s=socket.socket();s.bind(('127.0.0.1',{port}));s.listen();time.sleep(60)", log)
    tunnel.watch(p, port, log, wait_s=20)
    assert tunnel.up(port)
    tunnel.stop(p)
    assert p.returncode is not None and not tunnel.up(port)
    tunnel.stop(p)  # an ended forward: nothing to do


@pytest.mark.skipif(not NAMESPACES, reason="this machine refuses an unprivileged namespace")
def test_a_wildcard_forward_is_stopped_and_refused(tmp_path):
    """watch() on a real process listening on 0.0.0.0, in an isolated network namespace: refused, and stopped."""
    code = (
        "import subprocess,sys,pathlib;from gpubox.targets.cluster import tunnel as t;from gpubox.errors import "
        "GpuboxError;port=t.free_port();log=pathlib.Path(sys.argv[1]);"
        "p=subprocess.Popen([sys.executable,'-c',f\"import socket,time;s=socket.socket();s.bind(('0.0.0.0',{port}));"
        's.listen();time.sleep(60)"],start_new_session=True)\n'
        "try:\n t.watch(p,port,log,wait_s=20)\nexcept GpuboxError as e:\n "
        "sys.exit(0 if e.code=='tunnel-not-loopback' and p.poll() is not None else 2)\nsys.exit(1)"
    )
    r = subprocess.run(
        [shutil.which("unshare") or "/usr/bin/unshare", "-rnmu", sys.executable, "-c", code, str(tmp_path / "t.log")],
        check=False,
    )
    assert r.returncode == 0


def test_a_running_loopback_forward_is_reusable():
    """Review item 8: a resumed create reuses a loopback-only listener on the recorded port (kubectl's TLS check then
    proves the cluster); nothing listening is not reusable."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert tunnel.reusable(port)
    assert not tunnel.reusable(port)


def _cert(tmp_path):
    """A self-signed localhost certificate and key, as files (the cryptography package botocore already brings)."""
    import datetime as dt

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + dt.timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )
    (crt := tmp_path / "c.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    (pem := tmp_path / "k.pem").write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return crt, pem


def _serve(handle):
    """A real loopback listener answering each connection with `handle(conn)`, on its own thread; its port."""
    import threading

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()

    def loop():
        while True:
            try:
                conn, _ = s.accept()
            except OSError:
                return
            with conn:
                handle(conn)

    threading.Thread(target=loop, daemon=True).start()
    return s, s.getsockname()[1]


def test_answers_is_a_tls_handshake_through_the_port(tmp_path):
    import ssl

    crt, pem = _cert(tmp_path)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(crt, pem)

    def tls(conn):
        try:
            with ctx.wrap_socket(conn, server_side=True) as t:
                t.recv(1)
        except (OSError, ssl.SSLError):
            pass

    live, port = _serve(tls)
    assert tunnel.answers(port, "localhost")
    live.close()
    dead, port = _serve(lambda _conn: None)  # what a dead SSM session does: accept, then end the connection
    assert not tunnel.answers(port, "localhost")
    dead.close()
    assert not tunnel.answers(port, "localhost")  # nothing listens


def test_hold_starts_the_tunnel_again_when_it_stops_carrying_calls():
    started, said = [], []

    def forward():
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        started.append(p)
        return p

    answers = iter([True, False, False, False, True])  # 3 misses in a row: a new forward

    def probe(port, host):
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt from None  # Ctrl-C

    with pytest.raises(KeyboardInterrupt):
        tunnel.hold(forward, 41000, "api", say=said.append, every_s=0, probe=probe)
    assert len(started) == 2 and len(said) == 1 and "starting it again" in said[0]
    assert all(p.poll() is not None for p in started)  # both stopped: the dead one, and the last at Ctrl-C


def _gone(pgid: int) -> bool:
    import os

    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def test_stop_ends_a_child_that_outlives_aws_and_ignores_sigterm():
    """Trial 15: the session-manager-plugin child can outlive `aws` and keep the port; stop() ends the whole group,
    SIGKILL after the wait."""
    child = "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)"
    leader = f"import subprocess,sys,time;subprocess.Popen([sys.executable,'-c',{child!r}]);time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", leader], start_new_session=True)
    import time

    time.sleep(1)  # the child is up
    tunnel._end_group(p.pid, wait_s=1, reap=p.poll)
    p.wait(timeout=10)
    end = time.monotonic() + 10
    while not _gone(p.pid) and time.monotonic() < end:
        time.sleep(0.1)
    assert _gone(p.pid)


def _command_of(pid: int) -> str:
    """That process's command line, as tunnel.stop_recorded reads it."""
    ps = ["ps", "-ww", "-o", "command=", "-p", str(pid)]
    return subprocess.run(ps, capture_output=True, text=True, check=False).stdout


def test_stop_recorded_ends_only_gpubox_s_own_forward(tmp_path):
    """A recorded forward is ended only while its command line is still `aws ssm start-session` to that instance."""
    pids = tunnel.pid_file(tmp_path / "tunnel.log")
    assert pids.name == "tunnel.pid" and not tunnel.stop_recorded(pids, "i-0abc")  # nothing recorded
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "start-session", "--target", "i-0abc"],
        start_new_session=True,
    )
    import threading

    threading.Thread(target=p.wait, daemon=True).start()  # reaped at its exit, as init reaps an orphaned forward
    pids.write_text(str(p.pid), encoding="utf-8")
    # Popen returns before the child execs, so ps shows the new argv a moment later. On a busy runner that moment
    # is long enough for stop_recorded to read the old one and leave the forward alone (CI, 2026-11-26).
    end = time.monotonic() + 10
    while "start-session" not in _command_of(p.pid):
        assert time.monotonic() < end, "the stand-in forward never showed its argv"
        time.sleep(0.1)
    assert not tunnel.stop_recorded(pids, "i-0other")  # another instance's: left alone
    assert p.poll() is None
    assert tunnel.stop_recorded(pids, "i-0abc")
    assert p.wait(timeout=15) is not None
    pids.write_text("not a pid", encoding="utf-8")
    assert not tunnel.stop_recorded(pids, "i-0abc")


def _sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)


def test_ensure_uses_a_tunnel_that_answers():
    tunnel._SEEN.clear()

    def forward():
        raise AssertionError("no forward when the port answers")

    tunnel.ensure(tunnel.free_port(), "api", forward=forward, probe=lambda *_: True)


def test_ensure_starts_its_own_forward_and_ends_its_stale_one():
    tunnel._SEEN.clear()
    port, started = tunnel.free_port(), []
    answers = iter([False, True])  # nothing answers, then the new forward does

    def forward():
        started.append(_sleeper())
        return started[-1]

    tunnel.ensure(port, "api", forward=forward, probe=lambda *_: next(answers))
    assert tunnel._OWN[port] is started[0]
    tunnel.ensure(port, "api", forward=forward, probe=lambda *_: False)  # seen just now: not probed again
    assert len(started) == 1
    tunnel._SEEN.clear()
    answers = iter([False, True])  # its own forward went stale: ended, and a new one
    tunnel.ensure(port, "api", forward=forward, probe=lambda *_: next(answers))
    assert len(started) == 2 and started[0].poll() is not None and tunnel._OWN[port] is started[1]
    tunnel._stop_own()  # what atexit runs
    assert started[1].poll() is not None and not tunnel._OWN


def test_ensure_refuses_a_listener_that_carries_nothing(tmp_path):
    tunnel._SEEN.clear()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        with pytest.raises(GpuboxError, match="tunnel-stale") as e:
            tunnel.ensure(
                port, "api", forward=_sleeper, pids=tmp_path / "tunnel.pid", instance="i-0", probe=lambda *_: False
            )
        assert "gpubox cluster tunnel" in e.value.fix


def test_ensure_stops_a_forward_that_never_answers():
    tunnel._SEEN.clear()
    started = []

    def forward():
        started.append(_sleeper())
        return started[-1]

    with pytest.raises(GpuboxError, match="tunnel-down") as e:
        tunnel.ensure(tunnel.free_port(), "api", forward=forward, dep="c-1", probe=lambda *_: False, wait_s=1)
    assert started[0].poll() is not None and "gpubox status -d c-1" in e.value.fix


def test_ensure_waits_for_another_command_s_forward():
    tunnel._SEEN.clear()
    answers = iter([False, False, True])

    def forward():
        raise GpuboxError("preflight", "port-in-use", "taken", "x")

    tunnel.ensure(tunnel.free_port(), "api", forward=forward, probe=lambda *_: next(answers), wait_s=10)

    def broken():
        raise GpuboxError("preflight", "tunnel-down", "no", "x")

    tunnel._SEEN.clear()
    with pytest.raises(GpuboxError, match="tunnel-down"):
        tunnel.ensure(tunnel.free_port(), "api", forward=broken, probe=lambda *_: False)


def test_hold_waits_while_another_command_holds_the_port():
    started, said, calls = [], [], iter(["ok", "taken", "ok"])

    def forward():
        if next(calls) == "taken":
            raise GpuboxError("preflight", "port-in-use", "taken", "x")
        started.append(_sleeper())
        return started[-1]

    answers = iter([False, False, False, True])

    def probe(port, host):
        try:
            return next(answers)
        except StopIteration:
            raise KeyboardInterrupt from None

    with pytest.raises(KeyboardInterrupt):
        tunnel.hold(forward, 41000, "api", say=said.append, every_s=0, probe=probe)
    assert len(started) == 2 and len(said) == 1 and all(p.poll() is not None for p in started)

    first = _sleeper()
    restarts = iter([first])

    def restart():  # the first forward, then a restart that fails another way: hold ends with that error
        try:
            return next(restarts)
        except StopIteration:
            raise GpuboxError("preflight", "tunnel-down", "no", "x") from None

    with pytest.raises(GpuboxError, match="tunnel-down"):
        tunnel.hold(restart, 41000, "api", say=said.append, every_s=0, misses=1, probe=lambda *_: False)
    assert first.poll() is not None


@pytest.mark.parametrize(
    ("stderr", "dropped"),
    [
        ("Unable to connect to the server: dial tcp 127.0.0.1:41000: connect: connection refused", True),
        ("Unable to connect to the server: EOF", True),
        ("Unable to connect to the server: unexpected EOF", True),
        ("read tcp 127.0.0.1:5->127.0.0.1:41000: read: connection reset by peer", True),
        ("Error from server (Forbidden): denied", False),
        ("Unable to connect to the server: dial tcp 10.0.0.1:443: i/o timeout", False),
        ("error: EOF", False),  # kubectl's login prompt for a user with no credentials, not the tunnel
    ],
)
def test_a_dropped_tunnel_is_what_the_port_refused_or_ended(stderr, dropped):
    assert tunnel.Route.dropped(stderr) is dropped


def test_reopen_probes_the_port_again_before_its_ensure():
    seen = []

    class Own(tunnel.Route):
        def ensure(self) -> None:
            seen.append(self.port in tunnel._SEEN)  # ensure sees no "answered a moment ago" entry

    tunnel._SEEN[41001] = time.monotonic()
    Own("dep", 41001, "api", "i-1", "us-east-1").reopen()
    assert seen == [False]

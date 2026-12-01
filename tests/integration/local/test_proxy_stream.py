"""streamed(), the /r/ proxy's stream out (Task 11), on real uvicorn: spike V's recorded InvokeEndpointWithResponseStream
bytes go through botocore's own parser (Stream), then out as text/event-stream to the OpenAI SDK, to httpx and to a
socket that hangs up. The app here serves gpubox's own streamed() and nothing else, on loopback; the AWS half is the
recording (no AWS response is written here). The proxy's route takes its stream branch up to the session step in
test_proxy_surface.py; the SageMaker half runs in T2 (tests/integration/aws/test_t2_vllm.py)."""

import contextlib
import json
import select
import socket
import ssl
import threading
import time
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
import uvicorn
from openai.types.chat import ChatCompletionMessageParam
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from gpubox.invoke.sse import data_of
from gpubox.invoke.stream import Stream
from gpubox.ui.limits import Limits
from gpubox.ui.proxy import streamed
from gpubox.ui.web import PROXIED_CSP
from tests.harness.helpers import Replay, event_stream, stream_chunks

CHUNKS = stream_chunks()
RID = "gbx-0123456789abcdef"
MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hi"}]


@contextlib.contextmanager
def serving(make):
    """streamed() on real uvicorn, on loopback: `make()` gives each request's (stream, slot). Yields the base URL and
    what streamed() reported as each stream ended: (the bytes it sent, the code of the error it ended with)."""
    ends: list[tuple[int, str | None]] = []

    def route(request):  # Starlette runs it in a worker thread; the response streams on the loop
        stream, slot = make()
        return streamed(stream, RID, slot, on_end=lambda sent, error: ends.append((sent, error)))

    def ping(request):  # an unrelated request: the loop dispatches it, so a frozen loop would delay it
        return PlainTextResponse("pong")

    app = Starlette(routes=[Route("/v1/chat/completions", route, methods=["POST"]), Route("/ping", ping)])
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn didn't start"
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", ends
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()


STALL_S = 5.0  # how long the stalling upstream sends nothing: a blocked close would wait this out


@contextlib.contextmanager
def stalling_upstream(tls: ssl.SSLContext | None = None):
    """A real HTTP/1.1 server on loopback that answers one request with plain chunked bytes, then sends nothing for
    STALL_S (a model still thinking), then the rest. It records when it sees the client close its side (EOF or a
    reset). Socket mechanics only: no event-stream framing and nothing in AWS's shape, so the gpubox code under test
    is the close of a real urllib3 response, whatever the bytes. With `tls` (a server context) it speaks HTTPS."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    seen: dict[str, Any] = {"stalled": threading.Event(), "eof": None}

    def closed_at(conn: socket.socket, wait_s: float) -> float | None:
        """When the client closed its side within `wait_s` (bytes it still sends, its body's, are read past)."""
        deadline = time.monotonic() + wait_s
        while (left := deadline - time.monotonic()) > 0:
            conn.settimeout(left)
            try:
                if conn.recv(4096) == b"":
                    return time.monotonic()
            except TimeoutError:
                return None
            except OSError:  # a reset is a close too
                return time.monotonic()
        return None

    def serve() -> None:
        conn, _ = listener.accept()
        if tls is not None:
            conn = tls.wrap_socket(conn, server_side=True)
        with conn:
            got = b""
            while b"\r\n\r\n" not in got:
                got += conn.recv(4096)
            head = b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
            conn.sendall(head + b"5\r\nhello\r\n")
            seen["stalled"].set()
            seen["eof"] = closed_at(conn, STALL_S)
            if seen["eof"] is None:  # nobody closed during the stall: the rest, then wait for the close
                with contextlib.suppress(OSError):
                    conn.sendall(b"5\r\nworld\r\n0\r\n\r\n")
                seen["late_eof"] = closed_at(conn, 10)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1], seen
    finally:
        thread.join(STALL_S + 15)
        listener.close()


def upstream_response(port: int, tls: ssl.SSLContext | None = None):
    """A real urllib3 response, as botocore keeps one under an event stream: its body unread (preload_content off).
    With `tls` (a client context) it is HTTPS over a direct ssl.SSLSocket, the socket gpubox reads SageMaker's
    streams from."""
    import urllib3

    timeout = urllib3.Timeout(connect=5, read=60)
    if tls is None:
        pool = urllib3.HTTPConnectionPool("127.0.0.1", port, retries=False, timeout=timeout)
    else:
        pool = urllib3.HTTPSConnectionPool("127.0.0.1", port, retries=False, timeout=timeout, ssl_context=tls)
    raw = pool.urlopen("POST", "/invocations-response-stream", body=b"{}", preload_content=False)
    assert tls is None or isinstance(getattr(raw.connection, "sock", None), ssl.SSLSocket)
    return raw


@pytest.fixture(params=["plain", "tls"])
def sockets(request, tmp_path) -> tuple[ssl.SSLContext | None, ssl.SSLContext | None]:
    """The (server, client) TLS contexts of the upstream a C1 test closes over: none, a plain socket (fix round 1);
    or direct TLS, an ssl.SSLSocket, the type of gpubox's sockets to SageMaker, whose shutdown() also drops its TLS
    object before it shuts the read side (fix round 3, M1)."""
    return (None, None) if request.param == "plain" else tls_contexts(tmp_path)


def test_closing_a_stream_shuts_its_read_side_at_once_while_another_thread_is_blocked_reading_it(sockets):
    """Fix round 1, C1: the read in a worker thread holds the response's reader lock while it waits for the upstream,
    so a plain close() would wait for that read (up to STREAM_S on SageMaker) and send no FIN meanwhile. close()
    shuts the read side first: the blocked read returns at once, close() returns at once, and the upstream sees the
    connection close then, not after its stall. Over a plain socket and over direct TLS (`sockets`)."""
    server, client = sockets
    with stalling_upstream(server) as (port, seen):
        stream = Stream(event_stream(upstream_response(port, client)), "openai", RID)
        it, rest = iter(stream), []
        reader = threading.Thread(target=lambda: rest.extend(it), daemon=True)
        reader.start()
        assert seen["stalled"].wait(10)
        time.sleep(0.3)  # the reader is in its blocking read now
        t0 = time.monotonic()
        stream.close()
        took = time.monotonic() - t0
        reader.join(STALL_S + 5)
        ended = time.monotonic() - t0
    assert took < 1.0, f"close() waited {took:.2f} s for the blocked read"
    assert ended < 1.0 and not reader.is_alive() and rest == [] and stream.failed is None, rest
    assert seen["eof"] is not None and seen["eof"] - t0 < 1.0, "the upstream saw no close during its stall"


def test_a_hang_up_with_the_upstream_read_blocked_never_stalls_gpubox_uis_other_requests(sockets):
    """Fix round 1, C1, through streamed() on real uvicorn: a client hangs up while the stream's upstream read is
    blocked. The close runs on the event loop, so a close that waited for the read would freeze every request gpubox
    ui serves until the upstream sent again. An unrelated request made right after the hang-up is answered at once,
    the upstream sees the close at once, and the stream's slot is free again. Over a plain socket and over direct TLS
    (`sockets`: T2's hang-up on SageMaker's socket type, here on loopback)."""
    limits = Limits(calls=1, streams=1)
    server, client = sockets
    with stalling_upstream(server) as (port, seen):

        def make():
            slot = limits.enter("dep", "stream")
            slot.__enter__()
            return Stream(event_stream(upstream_response(port, client)), "openai", RID), slot

        with serving(make) as (base, ends):
            app_port = int(base.rsplit(":", 1)[1])
            request = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
            with socket.create_connection(("127.0.0.1", app_port), timeout=10) as s:
                s.sendall(request)
                assert seen["stalled"].wait(10)
                time.sleep(0.3)  # the stream's worker thread is in its blocking read now
            t0 = time.monotonic()  # hung up
            pong = httpx.get(base + "/ping", timeout=STALL_S + 10)
            answered = time.monotonic() - t0
            deadline = time.monotonic() + 5
            while not (ends and limits.held.get(("dep", "stream")) == 0) and time.monotonic() < deadline:
                time.sleep(0.02)
    assert pong.text == "pong" and answered < 1.0, f"an unrelated request waited {answered:.2f} s"
    assert seen["eof"] is not None and seen["eof"] - t0 < 1.0, "the upstream saw no close during its stall"
    assert ends and limits.held["dep", "stream"] == 0


def tls_contexts(tmp_path: Path) -> tuple[ssl.SSLContext, ssl.SSLContext]:
    """A server and a client TLS context for 127.0.0.1: a CA and a server certificate made here, for this test alone
    (nothing else trusts them; they last an hour)."""
    import ipaddress
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = datetime.now(timezone.utc)

    def made(subject: x509.Name, issuer: x509.Name, key, signer, *extensions) -> x509.Certificate:
        built = x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(key.public_key())
        built = built.serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
        built = built.not_valid_after(now + timedelta(hours=1))
        for extension, critical in extensions:
            built = built.add_extension(extension, critical=critical)
        return built.sign(signer, hashes.SHA256())

    def usage(*on: str) -> x509.KeyUsage:
        names = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment", "key_agreement")
        names += ("key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
        return x509.KeyUsage(**{name: name in on for name in names})

    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gpubox test CA")])
    ca = made(
        ca_name,
        ca_name,
        ca_key,
        ca_key,
        (x509.BasicConstraints(ca=True, path_length=0), True),
        (usage("key_cert_sign", "crl_sign"), True),
        (x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False),
    )
    leaf = made(
        x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]),
        ca_name,
        key,
        ca_key,
        (x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False),
        (x509.BasicConstraints(ca=False, path_length=None), True),
        (usage("digital_signature"), True),
        (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False),
        (x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False),
    )
    pem = serialization.Encoding.PEM
    secret = key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    (tmp_path / "server.pem").write_bytes(leaf.public_bytes(pem) + secret)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(tmp_path / "server.pem")
    return server, ssl.create_default_context(cadata=ca.public_bytes(pem).decode())


@contextlib.contextmanager
def https_proxy(tls: ssl.SSLContext):
    """A real https:// forward proxy on loopback, for one CONNECT tunnel: TLS from the client to it, then the tunnel's
    bytes relayed to the origin and back, as a corporate HTTPS proxy does (urllib3 then speaks TLS to the origin inside
    this TLS: TLS in TLS). It records when the client closes its side of the tunnel."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    seen: dict[str, Any] = {"eof": None}

    def relay(client: ssl.SSLSocket, origin: socket.socket) -> None:
        """Both ways on this one thread (a TLS socket isn't read and written from two), until the client goes."""
        deadline = time.monotonic() + STALL_S + 10
        while time.monotonic() < deadline:
            ready = [client] if client.pending() else select.select([client, origin], [], [], 0.5)[0]
            if client in ready:
                try:
                    data = client.recv(65536)
                except OSError:  # a reset is a close too
                    data = b""
                if not data:
                    seen["eof"] = time.monotonic()
                    return
                origin.sendall(data)
            if origin in ready:
                data = origin.recv(65536)
                if not data:
                    return
                client.sendall(data)

    def serve() -> None:
        conn, _ = listener.accept()
        with tls.wrap_socket(conn, server_side=True) as client:
            client.settimeout(10)
            head = b""
            while b"\r\n\r\n" not in head:
                head += client.recv(4096)
            host, port = head.split()[1].decode().rsplit(":", 1)  # CONNECT host:port HTTP/1.1
            with socket.create_connection((host, int(port)), timeout=10) as origin:
                client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                relay(client, origin)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1], seen
    finally:
        thread.join(STALL_S + 15)
        listener.close()


def test_behind_an_https_proxy_close_shuts_the_tls_socket_under_urllib3s_ssltransport(tmp_path):
    """Fix round 2, N2: through an https:// proxy urllib3 speaks TLS to the origin inside its TLS to the proxy (TLS in
    TLS) over its SSLTransport, which has no shutdown(): urllib3 saves none and its HTTPResponse.shutdown() raises, so
    C1's close would block again, and silently. close() then shuts the socket under the SSLTransport, the TLS one to
    the proxy (SHUT_RD): the blocked read returns at once, close() too, and the proxy sees the tunnel close then. All
    of it real, on loopback: urllib3's ProxyManager, a TLS proxy, a TLS origin, a certificate made here."""
    import urllib3
    from urllib3.util.ssltransport import SSLTransport

    server, client = tls_contexts(tmp_path)
    with stalling_upstream(server) as (port, seen), https_proxy(server) as (proxy_port, tunnel):
        pool = urllib3.ProxyManager(
            f"https://127.0.0.1:{proxy_port}",
            proxy_ssl_context=client,
            ssl_context=client,
            retries=False,
            timeout=urllib3.Timeout(connect=5, read=60),
        )
        try:
            url = f"https://127.0.0.1:{port}/invocations-response-stream"
            raw = pool.urlopen("POST", url, body=b"{}", preload_content=False)
            assert isinstance(getattr(raw.connection, "sock", None), SSLTransport)  # TLS in TLS
            with pytest.raises(ValueError, match="sock_shutdown is not set"):
                raw.shutdown()  # urllib3's own has nothing to shut here: all that C1's close called
            stream = Stream(event_stream(raw), "openai", RID)
            it, rest = iter(stream), []
            reader = threading.Thread(target=lambda: rest.extend(it), daemon=True)
            reader.start()
            assert seen["stalled"].wait(10)
            time.sleep(0.3)  # the reader is in its blocking read now
            t0 = time.monotonic()
            stream.close()
            took = time.monotonic() - t0
            reader.join(STALL_S + 5)
            ended = time.monotonic() - t0
        finally:
            pool.clear()
    assert took < 1.0, f"close() waited {took:.2f} s for the blocked read"
    assert ended < 1.0 and not reader.is_alive() and rest == [] and stream.failed is None, rest
    assert tunnel["eof"] is not None and tunnel["eof"] - t0 < 1.0, "the proxy saw no close during the stall"


def recorded(chunks: list[bytes] = CHUNKS, held: int | None = None, sink: list | None = None):
    def make():
        body = Replay(chunks, held)
        if sink is not None:
            sink.append(body)
        return Stream(event_stream(body), "openai", RID), None

    return make


def sdk(base: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=base + "/v1", api_key="k", max_retries=0)


def test_a_recorded_stream_reaches_the_openai_sdk_and_httpx_as_it_came():
    with serving(recorded()) as (base, ends):
        r = httpx.post(base + "/v1/chat/completions", json={}, timeout=30)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-request-id"] == RID and r.headers["content-security-policy"] == PROXIED_CSP
        events = r.content.split(b"\n\n")[:-1]
        assert len(events) > 1 and data_of(events[-1] + b"\n\n") == b"[DONE]"
        chunks = list(sdk(base).chat.completions.create(model="m", messages=MESSAGES, stream=True))
        text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        assert len(chunks) == len(events) - 1 and text.strip()
    assert ends == [(len(r.content), None)] * 2  # each stream reported its bytes as it ended, and no error


def test_the_sdk_raises_the_error_event_a_cut_stream_ends_with():
    """R62: the recording cut short of [DONE] ends with one error event in OpenAI's envelope, which the SDK raises
    (APIError, its code and message ours), after every whole event before it."""
    with serving(recorded(CHUNKS[:-3])) as (base, ends):
        seen = []
        with pytest.raises(openai.APIError) as e:
            for chunk in sdk(base).chat.completions.create(model="m", messages=MESSAGES, stream=True):
                seen.append(chunk)
        assert e.value.code == "stream-broken" and "before it finished" in e.value.message and seen
    assert [error for _, error in ends] == ["stream-broken"]  # fix round 1, M8: the end it reports is a failure


def test_a_client_that_hangs_up_closes_the_upstream_stream_at_once_and_frees_its_slot():
    """Review Focus 2: the upstream read is blocked (the model hasn't sent its next part) when the client goes away.
    Starlette sees the disconnect and cancels the stream; the read in its worker thread is abandoned, not waited for,
    so the upstream body closes at once (which ends that read), the stream's slot is free again and its end reported,
    well before the blocked read would have returned (60 s)."""
    limits, bodies = Limits(calls=1, streams=1), []

    def make():
        body = Replay(CHUNKS, held=4)
        bodies.append(body)
        slot = limits.enter("dep", "stream")
        slot.__enter__()
        return Stream(event_stream(body), "openai", RID), slot

    with serving(make) as (base, ends):
        port = int(base.rsplit(":", 1)[1])
        request = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(request)
            got = b""
            while got.count(b"data: ") < 2:
                got += s.recv(65536)
            assert bodies[0].blocked.wait(10), "the stream's next read never blocked"
        t0 = time.monotonic()  # hung up, with the next read blocked
        while not (bodies and bodies[0].closed and limits.held.get(("dep", "stream")) == 0 and ends):
            assert time.monotonic() - t0 < 5, "the upstream stream stayed open after its client hung up"
            time.sleep(0.02)
    assert bodies[0].sent == 4 < len(CHUNKS)


@pytest.mark.parametrize("gone", ["at once", "while sending"])
def test_a_client_gone_however_it_goes_closes_the_stream_and_frees_its_slot_before_the_answer_returns(gone):
    """Driven as uvicorn drives an answer (ASGI 2.3: Starlette listens for the disconnect). The client is gone at
    once, or while a send is blocked (it stopped reading, then left): then the cancel lands in the send, and the event
    generator, suspended at its yield, would run its finally only when it is garbage-collected. Either way the answer
    itself closes the upstream stream, frees the slot and reports its end, once, before it returns."""
    import asyncio

    limits, body, ends = Limits(calls=1, streams=1), Replay(CHUNKS), []
    slot = limits.enter("dep", "stream")
    slot.__enter__()
    response = streamed(Stream(event_stream(body), "openai", RID), RID, slot, on_end=lambda n, _error: ends.append(n))
    seen: dict = {}

    async def drive() -> None:
        sending = asyncio.Event()

        async def receive() -> MutableMapping[str, Any]:
            if gone == "while sending":
                await sending.wait()
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, Any]) -> None:
            if message.get("body"):
                sending.set()
                await asyncio.sleep(3600)  # a full socket: the client stopped reading

        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)
        seen.update(closed=body.closed, held=limits.held["dep", "stream"], ends=list(ends))  # before any cleanup

    asyncio.run(drive())
    assert (seen["closed"], seen["held"], len(seen["ends"])) == (True, 0, 1) and len(ends) == 1  # once
    assert ends[0] == 0 if gone == "at once" else ends[0] > 0  # while sending: the first event, handed to the send


def test_a_stream_logs_its_access_line_when_it_ends_not_when_its_answer_starts():
    """`gpubox logs --request-id` reads a call's window from its access-log line, which for a stream must cover the
    whole stream: the route's answer (a StreamingResponse) writes none; streamed()'s end writes it (log_call), with the
    bytes it sent."""
    import logging

    from gpubox.ui import access_log

    lines: list[dict] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(json.loads(record.getMessage()))

    keep, t0 = Keep(), time.monotonic()
    access_log.ACCESS_LOG.addHandler(keep)
    try:
        stream = Stream(event_stream(Replay(CHUNKS)), "openai", RID)
        response = streamed(stream, RID, None, on_end=lambda _sent, _error: None)
        assert access_log.logged("dep", "/v1/chat/completions", RID, t0, 2, response) is response and lines == []
        stream.close()  # never served
        access_log.log_call("dep", "/v1/chat/completions", RID, t0, 2, 200, 1234)
        access_log.log_call("dep", "/v1/chat/completions", RID, t0, 2, 200, 99, error="stream-broken")
    finally:
        access_log.ACCESS_LOG.removeHandler(keep)
    assert [(x["request_id"], x["status"], x["bytes_in"], x["bytes_out"]) for x in lines] == [
        (RID, 200, 2, 1234),
        (RID, 200, 2, 99),
    ]
    assert lines[0]["ms"] >= 0 and "error" not in lines[0]
    assert lines[1]["error"] == "stream-broken"  # fix round 1, M8: a stream that ended in error says so
    call = access_log.CallRecord.from_line(json.dumps(lines[1]).encode())  # and AccessLog.find still reads it
    assert call is not None and (call.bytes_out, call.error) == (99, "stream-broken")


def test_a_bug_mid_stream_ends_with_one_internal_error_event_and_its_traceback_on_the_terminal(capfd):
    class Buggy:
        family, closed, failed = "openai", False, None

        def __iter__(self):
            yield b'data: {"choices": []}\n\n'
            raise TypeError("a bug in gpubox's own code")

        def close(self):
            self.closed = True

    buggy = Buggy()
    with serving(lambda: (buggy, None)) as (base, ends):
        r = httpx.post(base + "/v1/chat/completions", json={}, timeout=30)
    events = r.content.split(b"\n\n")[:-1]
    err = json.loads(data_of(events[-1]) or b"")["error"]
    assert len(events) == 2 and (err["code"], err["request_id"]) == ("internal-error", RID)
    assert "traceback" in err["message"] and "TypeError" not in err["message"] and buggy.closed
    assert ends == [(len(r.content), "internal-error")]  # M8: reported as the failure it ended with
    assert "internal error" in capfd.readouterr().err

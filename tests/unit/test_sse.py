"""SSE reassembly across PayloadParts (study 4.2) and the stream wrapper's close and error paths. The parts are the
first 40 that spike V recorded from a real vLLM stream through InvokeEndpointWithResponseStream, re-split as SageMaker
splits a buffered reply (spike R: parts of at most 8 KiB, R69). The raw event-stream bytes spike V recorded (a whole
stream) go through botocore's own EventStream parser: no AWS response shape is written here. There is no recorded cut
stream (deleting the IC drained it to [DONE]: R62), so a cut is the recorded bytes truncated at a frame and at a byte."""

import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from botocore.eventstream import EventStream
from botocore.exceptions import EventStreamError

from gpubox.invoke import MAX_BODY
from gpubox.invoke.sse import EventTooLargeError, Joiner, data_of
from gpubox.invoke.stream import Stream, broken, error_event
from tests.harness.helpers import Replay, event_stream as parsed

if TYPE_CHECKING:
    from collections.abc import Generator

SPIKES = Path(__file__).resolve().parents[2] / "docs/spikes/te"
PARTS = [base64.b64decode(p) for p in json.loads((SPIKES / "v-stream-parts.json").read_text())["parts_base64"]]
SPLITS = json.loads((SPIKES / "r.json").read_text())["r2"]["one_part"]["part_bytes"]  # a buffered reply's parts


@pytest.fixture(scope="module")
def raw() -> dict:
    """Spike V's raw event-stream recording, read here rather than at import, so the joiner's tests run without it
    (R19)."""
    path = SPIKES / "v-stream-raw.json"
    if not path.exists():
        pytest.skip("spike V's v-stream-raw.json isn't recorded (Task 3)")
    return json.loads(path.read_text())


def joined(chunks, joiner: Joiner | None = None) -> list[bytes]:
    j, out = joiner or Joiner(), []
    for c in chunks:
        out += j.feed(c)
    tail = j.flush()
    return out + ([tail] if tail else [])


def split(data: bytes, sizes: list[int]) -> list[bytes]:
    """`data` cut into parts of `sizes`, the last size repeating."""
    out, at, i = [], 0, 0
    while at < len(data):
        n = sizes[min(i, len(sizes) - 1)]
        out.append(data[at : at + n])
        at, i = at + n, i + 1
    return out


def test_the_recorded_parts_join_into_whole_events_whatever_the_split():
    """Spike V saw 1 part in 97 (56 in 7,035 on a long stream) not end on an event; these 40 all happen to, so they
    are re-split here: one byte at a time, and whole."""
    events = joined(PARTS)
    assert events and all(e.endswith(b"\n\n") and e.startswith(b"data: ") for e in events)
    raw = b"".join(PARTS)
    assert b"".join(events) == raw  # nothing lost, nothing added
    assert joined([raw[i : i + 1] for i in range(len(raw))]) == events  # one byte at a time
    assert joined([raw]) == events


def test_a_buffered_reply_in_8_kib_parts_is_held_whole_never_assumed_one_part():
    """R69: on the stream API a buffered reply arrives in parts of at most 8 KiB (spike R's recorded sizes), so one
    event can span parts. The recorded stream re-split at those sizes joins the same, and one event made of all its
    data, over one part, comes out whole."""
    raw, events = b"".join(PARTS), joined(PARTS)
    assert len(raw) > SPLITS["max"]  # the fixture really spans parts (the recorded size itself is no expectation)
    assert joined(split(raw, SPLITS["first"])) == events
    assert joined(split(raw, [SPLITS["max"]])) == events
    one = b"data: " + b"".join(data_of(e) or b"" for e in events) + b"\n\n"
    parts = split(one, [SPLITS["max"]])
    assert len(parts) > 1 and joined(parts) == [one]


def test_crlf_separators_the_size_limit_and_a_tail_without_its_blank_line():
    assert joined([b"data: a\r", b"\n\r\ndata: b\r\n\r\n"]) == [b"data: a\n\n", b"data: b\n\n"]
    assert joined([b"data: a\n\r", b"\n"]) == [b"data: a\n\n"]  # the blank line's CRLF split across parts
    assert joined([b"data: tail"]) == [b"data: tail\n\n"]
    assert joined([b"data: tail\r\n"]) == [b"data: tail\n\n"]
    assert joined([b"\n\n"]) == [b"\n\n"] and joined([b"  \n"]) == []  # a blank event passes; a blank tail doesn't
    assert Joiner(limit=9).feed(b"data: 012") == []  # at the cap: held
    with pytest.raises(EventTooLargeError):
        Joiner(limit=8).feed(b"data: 012")  # cap + 1, unfinished
    with pytest.raises(ValueError):  # finished, but over the cap all the same
        Joiner(limit=8).feed(b"data: 012\n\n")
    assert Joiner().limit == MAX_BODY


def test_data_of_reads_the_data_field_as_sse_does():
    assert data_of(b'data: {"x": 1}\n\n') == b'{"x": 1}'
    assert data_of(b"data:x\n\n") == b"x" and data_of(b"data:  x\n\n") == b" x"  # one leading space only
    assert data_of(b"event: e\nid: 1\ndata: [DONE]\n\n") == b"[DONE]"
    assert data_of(b"data: a\ndata: b\n\n") == b"a\nb"  # its lines joined, as a browser's EventSource does
    assert data_of(b": keep-alive\n\n") is None and data_of(b"event: ping\n\n") is None


def chunks_of(raw: dict) -> list[bytes]:
    return [base64.b64decode(c) for c in raw["ok"]]


def event_stream(chunks: list[bytes]) -> tuple[EventStream, Replay]:
    body = Replay(chunks)
    return parsed(body), body


def error_of(event: bytes) -> dict:
    return json.loads(data_of(event) or b"")["error"]


def test_a_whole_recorded_stream_parses_into_events_that_end_with_done(raw):
    body, _ = event_stream(chunks_of(raw))
    stream = Stream(body, "openai")
    events = list(stream)
    assert len(events) > 1 and data_of(events[-1]) == b"[DONE]" and stream.failed is None
    assert all(e.startswith(b"data: ") and e.endswith(b"\n\n") for e in events)
    assert all(b'"error"' not in e for e in events)


def test_closing_the_event_iterator_closes_the_upstream_stream(raw):
    body, replay = event_stream(chunks_of(raw))
    it = cast("Generator[bytes, None, None]", iter(Stream(body, "openai")))  # a generator, as joined() makes it
    next(it), next(it)
    it.close()  # a consumer that stops part way
    assert replay.closed and replay.sent < len(replay.chunks)


def test_a_stream_closed_from_outside_ends_quietly(raw):
    """close() from another thread (the proxy's, when its client hangs up) ends the iteration with no error event:
    nobody is there to read one."""
    body, replay = event_stream(chunks_of(raw))
    stream = Stream(body, "openai")
    it = iter(stream)
    first = next(it)
    stream.close()
    assert first.startswith(b"data: ") and list(it) == [] and replay.closed and stream.failed is None
    stream.close()  # twice: nothing left to free


def mid_event(chunks: list[bytes]) -> int:
    """How many recorded frames end inside an event: the last frame whose payload doesn't end on a blank line (spike
    V's parts_not_ending_on_event), and every frame before it."""
    from botocore.eventstream import EventStreamBuffer

    def splits(chunk: bytes) -> bool:
        buf = EventStreamBuffer()
        buf.add_data(chunk)
        return any(not m.payload.endswith(b"\n\n") for m in buf)

    return max(i for i, c in enumerate(chunks) if splits(c)) + 1


@pytest.mark.parametrize("cut", ["frame", "byte", "event"])
def test_a_stream_cut_mid_way_ends_with_one_error_event_in_the_routes_envelope(raw, cut):
    """R62: the recorded bytes, cut at a frame boundary (the last frames, [DONE]'s among them, never arrive), inside a
    frame (botocore holds the partial frame and ends), or after a frame that ends inside an event (that half event is
    dropped: an SDK can't parse it). Each way the caller's last event is an error, never a silent truncation, and the
    upstream body is closed."""
    chunks = chunks_of(raw)
    kept = {
        "frame": chunks[:-3],
        "byte": [*chunks[:-3], chunks[-3][: len(chunks[-3]) // 2]],
        "event": chunks[: mid_event(chunks)],
    }[cut]
    assert len(kept) < len(chunks) - 1
    body, replay = event_stream(kept)
    stream = Stream(body, "openai", "gbx-0123456789abcdef")
    events = list(stream)
    assert [e for e in events if b'"error"' in e] == events[-1:]
    assert all(json.loads(data_of(e) or b"") for e in events[:-1])  # no half event before it: an SDK parses each
    err = error_of(events[-1])
    assert (err["code"], err["type"], err["request_id"]) == ("stream-broken", "server_error", "gbx-0123456789abcdef")
    assert "before it finished" in err["message"] and stream.failed == "stream-broken" and replay.closed


def test_a_corrupt_frame_and_an_event_over_the_cap_end_with_an_error_event(raw):
    """A frame whose bytes don't match its checksum (one recorded payload byte changed: botocore's parser refuses it)
    breaks the stream; an event over the joiner's cap (here lowered under one recorded event) is refused, never held."""
    chunks = chunks_of(raw)
    bad = bytearray(chunks[5])
    bad[-10] ^= 0xFF  # inside the payload: the message CRC no longer matches
    body, replay = event_stream([*chunks[:5], bytes(bad), *chunks[6:]])
    events = list(Stream(body, "openai"))
    assert error_of(events[-1])["code"] == "stream-broken" and "ChecksumMismatch" in error_of(events[-1])["message"]
    assert len(events) <= 6 and replay.closed
    body, replay = event_stream(chunks)
    small = Stream(body, "openai", limit=100)
    events = list(small)
    assert len(events) == 1 and error_of(events[0])["code"] == "event-too-large" and small.failed == "event-too-large"


def test_a_family_without_done_ends_when_its_bytes_do(raw):
    """Only the OpenAI families end a stream with data: [DONE]: another family's ends when its bytes do, its last
    bytes passed on as they came (they are all there is)."""
    chunks = chunks_of(raw)
    body, _ = event_stream(chunks[: mid_event(chunks)])
    events = list(Stream(body, "tei"))
    assert events and all(b'"error"' not in e for e in events)
    with pytest.raises(ValueError):
        json.loads(data_of(events[-1]) or b"")  # the half event the bytes ended in


def test_a_stream_closed_between_events_of_one_part_stops_there(raw):
    """Several events can come from one read (here the recorded frames, re-split three to a chunk): a stream closed
    after the first stops before the next, though botocore already holds it."""
    chunks = chunks_of(raw)
    body = Replay([b"".join(chunks[i : i + 3]) for i in range(0, len(chunks), 3)])
    stream = Stream(parsed(body), "openai")
    it = iter(stream)
    first = next(it)
    stream.close()
    assert first.startswith(b"data: ") and list(it) == [] and stream.failed is None


def test_nothing_is_yielded_after_close_even_from_the_part_already_joined():
    """Fix round 1, M2: one part can complete many events (a buffered reply's parts are up to 8 KiB: spike R, R69).
    A stream closed after the first event of such a part yields nothing more of it, nor an error event. The parts
    are spike V's recorded payload bytes, re-split at R69's size, through Stream's own join (no AWS shape here)."""
    parts = split(b"".join(PARTS), [SPLITS["max"]])
    assert len(Joiner().feed(parts[0])) > 2  # this part completes many events
    stream = Stream(None, "openai")
    it = stream.joined(parts)
    assert next(it).startswith(b"data: ")
    stream.close()
    assert list(it) == [] and stream.failed is None
    whole = list(Stream(None, "openai").joined(parts))  # unclosed, every event comes: these 40 hold no [DONE]
    assert whole[:-1] == joined(PARTS) and error_of(whole[-1])["code"] == "stream-broken"


def test_a_stream_that_breaks_at_sagemakers_8_minute_limit_says_so(raw):
    """Fix round 1, M4: SageMaker ends a stream at 8 minutes (STREAM_S), and botocore keeps only an error frame's Code
    (ModelStreamError) and Message, so a stream that breaks within LIMIT_MARGIN_S of STREAM_S ran into that limit: its
    own code and a message naming it, not "retry". One that breaks early is stream-broken, as before. (The clock is
    passed in: nothing waits 8 minutes.)"""
    from gpubox.invoke import STREAM_S
    from gpubox.invoke.stream import LIMIT_MARGIN_S, TIME_LIMIT_CODE

    def run_for(seconds: float) -> tuple[str | None, dict]:
        times = [0.0, seconds]
        body = Replay(chunks_of(raw), held=4, fail=ConnectionResetError("Connection reset by peer"))
        body.gate.set()
        stream = Stream(parsed(body), "openai", now=lambda: times.pop(0) if len(times) > 1 else times[0])
        events = list(stream)
        return stream.failed, error_of(events[-1])

    failed, last = run_for(STREAM_S - LIMIT_MARGIN_S + 1)
    assert failed == last["code"] == TIME_LIMIT_CODE == "stream-time-limit" and f"{STREAM_S} s" in last["message"]
    assert run_for(10)[0] == "stream-broken"


def test_the_8_minute_clock_starts_before_the_call_and_the_label_keeps_the_streams_own_message(raw):
    """Fix round 2, N1: SageMaker counts its 8 minutes from the call, so SageMakerCaller.stream starts the clock just
    before the call (`started`), not when the first part comes. Here the call was made at 0 and the stream broke at
    455 s: that is the limit, however late its parts began. The label comes first and the stream's own message stays
    after it."""
    from gpubox.invoke import STREAM_S
    from gpubox.invoke.stream import LIMIT_MARGIN_S, TIME_LIMIT_CODE

    body = Replay(chunks_of(raw), held=4, fail=ConnectionResetError("Connection reset by peer"))
    body.gate.set()
    stream = Stream(parsed(body), "openai", started=0.0, now=lambda: STREAM_S - LIMIT_MARGIN_S + 5.0)
    last = error_of(list(stream)[-1])
    assert stream.failed == last["code"] == TIME_LIMIT_CODE
    assert last["message"].startswith(f"SageMaker ends a stream at {STREAM_S} s, and this one ran 455 s: ")
    assert "ConnectionResetError" in last["message"]  # the stream's own message, after the label


def test_a_late_error_with_a_cause_of_its_own_is_never_labelled_the_8_minute_limit(raw):
    """Fix round 2, N1: only what the limit can end a stream with gets its label: SageMaker's ModelStreamError frame
    (botocore drops its ErrorCode, ModelInvocationTimeExceeded) or a cut (stream-broken). An event over the cap 460 s
    in is event-too-large with its own message, as at any age. So are a read timeout and SageMaker's other codes."""
    from gpubox.invoke import STREAM_S
    from gpubox.invoke.stream import LIMIT_MARGIN_S, TIME_LIMIT_CODE, limit_label

    def too_large(at: float) -> tuple[str | None, dict]:
        stream = Stream(parsed(Replay(chunks_of(raw))), "openai", limit=100, started=0.0, now=lambda: at)
        last = error_of(list(stream)[-1])
        return stream.failed, last

    (failed, late), (_, young) = too_large(460.0), too_large(10.0)
    assert failed == late["code"] == "event-too-large" and late["message"] == young["message"]
    edge = STREAM_S - LIMIT_MARGIN_S
    for code in ("ModelStreamError", "stream-broken"):
        label, text = limit_label(code, "SageMaker's own words", edge)
        assert label == TIME_LIMIT_CODE and text.endswith(": SageMaker's own words") and f"ran {edge} s" in text
        assert limit_label(code, "SageMaker's own words", edge - 1) == (code, "SageMaker's own words")
    for code in ("event-too-large", "timeout", "InternalStreamFailure", "ModelError"):
        assert limit_label(code, "its own", STREAM_S) == (code, "its own")


def test_a_socket_that_cant_be_shut_is_logged_once_and_the_close_goes_on(caplog):
    """Fix round 2, N2: a response over a socket that neither urllib3 nor gpubox can shut is logged, once per kind of
    socket, never passed over in silence, and the stream still closes. No such kind is known, so this is the decision
    alone: a real urllib3 response and connection over a stand-in for an unknown kind of socket. A response with no
    socket (released after its last byte) or that isn't urllib3's (a recording) has nothing to shut and says nothing.
    The real fallback, under urllib3's SSLTransport, is test_proxy_stream.py's https:// proxy test."""
    import io
    import logging
    import socket

    from urllib3 import HTTPResponse
    from urllib3.connection import HTTPConnection

    from gpubox.invoke import stream

    class Unknown:  # a socket of a kind nobody knows: it closes, but has no shutdown and nothing under it
        def close(self) -> None:
            pass

    conn = HTTPConnection("127.0.0.1", 9)  # never connected: the stand-in is its socket
    conn.sock = Unknown()
    raw = HTTPResponse(body=io.BytesIO(b""), preload_content=False, connection=conn)
    stream._cannot_shut.cache_clear()
    with caplog.at_level(logging.WARNING, logger="gpubox.invoke"):
        assert stream.shut_read(raw) is False and stream.shut_read(raw) is False
        assert stream.shut_read(HTTPResponse(body=io.BytesIO(b""), preload_content=False)) is False  # released
        assert stream.shut_read(Replay([])) is False
        Stream(parsed(raw), "openai").close()
    said = [r.getMessage() for r in caplog.records if r.name == "gpubox.invoke"]
    assert len(said) == 1 and "can't shut the read side of a stream's socket (Unknown)" in said[0], said
    assert raw.closed
    with socket.socket() as gone:  # a real socket never connected: its shutdown raises (ENOTCONN), no read is on it
        conn = HTTPConnection("127.0.0.1", 9)
        conn.sock = gone
        unread = HTTPResponse(body=io.BytesIO(b""), preload_content=False, connection=conn, sock_shutdown=gone.shutdown)
        assert stream.shut_read(unread) is False
        # Fix round 3 (re-review 2, nit N2): on the fallback (urllib3 saved no shutdown) the same gone socket is the
        # same answer, False: nothing was shut, whichever path found that out
        assert stream.shut_read(HTTPResponse(body=io.BytesIO(b""), preload_content=False, connection=conn)) is False


def test_a_connection_that_breaks_ends_with_an_error_event_and_one_closed_under_a_read_ends_quietly(raw):
    """The transport's own errors (a reset: OSError) end the stream with stream-broken, naming the error's type only;
    the same error from a read that close() cut short (the proxy's client went away) ends it with nothing more. An
    error that is gpubox's own bug isn't a broken stream: it propagates (streamed() reports it as internal-error)."""
    import threading

    chunks = chunks_of(raw)
    reset = Replay(chunks, held=4, fail=ConnectionResetError("Connection reset by peer"))
    reset.gate.set()  # the read fails at once
    events = list(Stream(parsed(reset), "openai"))
    err = error_of(events[-1])
    assert err["code"] == "stream-broken" and "ConnectionResetError" in err["message"] and "peer" not in err["message"]
    closed = Replay(chunks, held=4, fail=OSError("I/O on a closed socket"))
    stream = Stream(parsed(closed), "openai")
    it = iter(stream)
    next(it)
    closer = threading.Thread(target=lambda: closed.blocked.wait(10) and stream.close())
    closer.start()
    rest = list(it)  # blocks in the read until the other thread closes the stream
    closer.join(10)
    assert all(b'"error"' not in e for e in rest) and stream.failed is None
    bug = Replay(chunks, held=4, fail=RuntimeError("a bug"))
    bug.gate.set()
    with pytest.raises(RuntimeError):
        list(Stream(parsed(bug), "openai"))
    assert bug.closed


def test_a_stream_error_frame_keeps_sagemakers_code_and_is_scrubbed():
    """botocore raises an error frame (ModelStreamError, InternalStreamFailure) as EventStreamError, a ClientError.
    Built here from spike V's recorded stream error (its code and its container message) the way botocore builds it;
    a code that isn't one (empty) is stream-broken, and an ARN or a URL in the message never reaches the event."""
    rec = json.loads((SPIKES / "v.json").read_text())["a"]["stream_error"]
    message = rec["original_message"] + " see https://console.aws.amazon.com/x arn:aws:sagemaker:us-east-1:1:x"
    e = EventStreamError({"Error": {"Code": rec["code"], "Message": message}}, "InvokeEndpointWithResponseStream")
    code, text = broken(e)
    assert code == rec["code"] and "max_tokens" in text
    event = error_event("openai", code, text)
    assert "https://" not in event.decode() and "arn:" not in event.decode() and "<url>" in event.decode()
    assert broken(EventStreamError({"Error": {}}, "InvokeEndpointWithResponseStream"))[0] == "stream-broken"
    assert broken(EventStreamError({"Error": {"Code": "a b"}}, "x"))[0] == "stream-broken"  # not a code: fullmatch


def test_a_read_that_times_out_mid_stream_says_so():
    from botocore.exceptions import ReadTimeoutError
    from urllib3 import HTTPConnectionPool
    from urllib3.exceptions import ProtocolError, ReadTimeoutError as Urllib3Timeout

    from gpubox.invoke import STREAM_S

    pool = HTTPConnectionPool("127.0.0.1")  # what urllib3's error names; it connects nothing
    for e in (ReadTimeoutError(endpoint_url="https://runtime"), Urllib3Timeout(pool, "/x", "read timed out")):
        assert broken(e) == ("timeout", f"the stream sent nothing for {STREAM_S} s")
    code, text = broken(ProtocolError("Connection broken: IncompleteRead"))
    assert code == "stream-broken" and "ProtocolError" in text and "IncompleteRead" not in text
    assert error_event("tei", "x", "y" * 600) == b'data: {"error": "' + b"y" * 500 + b'", "error_type": "x"}\n\n'

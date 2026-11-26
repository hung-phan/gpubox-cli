"""A stream's parts as whole server-sent events (invoke.sse), ended with one error event when it breaks, for
SageMaker's InvokeEndpointWithResponseStream, Bedrock's ConverseStream and the EKS forward."""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import re
import socket
import time
from typing import TYPE_CHECKING, Any

from botocore.eventstream import ParserError
from botocore.exceptions import BotoCoreError, ClientError, ReadTimeoutError
from urllib3.exceptions import HTTPError as TransportError, ReadTimeoutError as TransportTimeout

from gpubox.invoke import MAX_BODY, STREAM_S
from gpubox.invoke.sse import EventTooLargeError, Joiner, data_of
from gpubox.serve_runtime.errors import OPENAI_FAMILIES, envelope
from gpubox.targets.aws_session import scrub

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator

LOG = logging.getLogger("gpubox.invoke")
ERROR_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")  # SageMaker's error code, as an error event carries it
DONE = b"[DONE]"  # the data of the OpenAI families' last event
# SageMaker ends a stream STREAM_S after its call (8 minutes; it can't be raised), and botocore keeps only its error
# frame's Code (ModelStreamError) and Message, not its ErrorCode (ModelInvocationTimeExceeded): a stream that ends
# that way, or is cut (stream-broken), this close to the limit ran into it (fix round 1, M4), and a retry would break
# the same way. An error with a cause of its own (an event over the cap, a read timeout, SageMaker's other codes) is
# never relabelled (fix round 2, N1). SageMakerCaller.stream starts the clock just before the call.
LIMIT_MARGIN_S = 30
LIMIT_CODES = frozenset({"ModelStreamError", "stream-broken"})
TIME_LIMIT_CODE = "stream-time-limit"
TIME_LIMIT_FIX = (
    "ask for less (a lower max_tokens) so the generation ends within SageMaker's 8 minutes; the limit can't be raised"
)
# What breaks a stream after it started: SageMaker's error frame (EventStreamError, a ClientError: ModelStreamError,
# InternalStreamFailure), a frame botocore can't parse (ParserError), an event over the cap (EventTooLargeError), or
# the connection itself (urllib3's errors: EventStream reads the raw HTTP response, so botocore doesn't wrap them).
BROKEN = (ClientError, BotoCoreError, EventTooLargeError, ParserError, TransportError, OSError)


def error_event(family: str, code: str, message: str, request_id: str | None = None) -> bytes:
    """A stream that fails after it started: one last event the route's clients read as an error (the OpenAI SDK
    raises APIError on a data event with an `error` key), in the route family's envelope, its message scrubbed."""
    body = envelope(family, 500, code, scrub(message)[:500], request_id=request_id)
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def shut_read(raw: Any) -> bool:
    """SHUT_RD on the socket the urllib3 response `raw` reads from (fix round 1, C1), so a read blocked on it in
    another thread returns at once. urllib3's shutdown() shuts the socket it saved when the response began. Behind an
    https:// proxy that socket is urllib3's SSLTransport (TLS in TLS), which has no shutdown, so urllib3 saved none:
    the socket under it, the TLS one to the proxy, is shut instead (fix round 2, N2).

    True: the read side was shut, so a read blocked on it returns. False: nothing was shut, because there was nothing
    to shut (the response was released after its last byte, isn't urllib3's, or its socket is already gone: OSError,
    on either path) or nothing that can shut it (logged, once per kind, never passed over in silence)."""
    sock = getattr(getattr(raw, "connection", None), "sock", None)  # urllib3's, until it is released to its pool
    if sock is None:
        return False
    try:
        raw.shutdown()
        return True
    except ValueError:  # urllib3 saved no shutdown: its socket has none
        pass
    except (RuntimeError, OSError):  # released under us (its last byte read), or its socket already gone
        return False
    for each in (sock, getattr(sock, "socket", None)):  # the socket, or the one an SSLTransport rides on
        shutdown = getattr(each, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown(socket.SHUT_RD)
            except OSError:  # its socket already gone (as on urllib3's path): no read left blocked on it
                return False
            return True
    _cannot_shut(type(sock).__name__)
    return False


@functools.cache
def _cannot_shut(kind: str) -> None:
    """Said once per kind of socket: a stream closed over one waits for its blocked read (up to STREAM_S)."""
    LOG.warning(
        "gpubox can't shut the read side of a stream's socket (%s): "
        "closing it waits for SageMaker's next part (<= %s s)",
        kind,
        STREAM_S,
    )


def limit_label(code: str, message: str, ran: float) -> tuple[str, str]:
    """The code and message of a broken stream's error event, `ran` seconds after its call: what the 8-minute limit
    ends a stream with (LIMIT_CODES), this late, is labelled the limit, the stream's own message kept after the label;
    any other error keeps its code and message at any age (fix round 2, N1)."""
    if code in LIMIT_CODES and ran >= STREAM_S - LIMIT_MARGIN_S:
        return TIME_LIMIT_CODE, f"SageMaker ends a stream at {STREAM_S} s, and this one ran {ran:.0f} s: {message}"
    return code, message


def broken(e: Exception) -> tuple[str, str]:
    """The code and message of the error event a broken stream ends with: SageMaker's own code for an error frame,
    event-too-large, timeout, or stream-broken (the connection or a frame; its type, never its text, which names
    the host)."""
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})  # pyrefly: ignore[missing-attribute]  botocore is untyped: no narrowing
        code, message = str(err.get("Code") or ""), str(err.get("Message") or "SageMaker ended it")
        return (code if ERROR_CODE.fullmatch(code) else "stream-broken"), message
    if isinstance(e, EventTooLargeError):
        return "event-too-large", str(e)
    if isinstance(e, (ReadTimeoutError, TransportTimeout)):
        return "timeout", f"the stream sent nothing for {STREAM_S} s"
    return "stream-broken", f"the stream from SageMaker broke mid-way ({type(e).__name__})"


class Stream:
    """InvokeEndpointWithResponseStream's events as whole SSE events (sse.Joiner). A stream error arrives as an
    exception while iterating and becomes one final error event (broken). An OpenAI-family stream that ends without
    `data: [DONE]` was cut (R62): its unfinished last event is dropped (an SDK can't parse half an event) and it ends
    with a stream-broken error event, never silently. `failed` is the code of the error event it ended with.

    close() closes the HTTP response, which also ends a read blocked in another thread, so an abandoned stream frees
    its thread; a stream closed that way ends quietly (nobody is there to read an error)."""

    def __init__(
        self,
        body,
        family: str,
        request_id: str | None = None,
        *,
        limit: int = MAX_BODY,
        started: float | None = None,
        now: Callable[[], float] = time.monotonic,
        parts: Iterable[bytes] | None = None,
        time_limit: bool = True,
    ):
        self._body, self.family, self._rid, self._limit, self._now = body, family, request_id, limit, now
        self._closed, self.started = False, now() if started is None else started
        self.failed: str | None = None
        # parts: the SSE bytes when `body` isn't SageMaker's (Bedrock's ConverseStream, bedrock.chunks); time_limit:
        # whether SageMaker's 8-minute end applies, which Bedrock's stream doesn't have
        self._sse, self._time_limit = parts, time_limit

    def _failed(self, code: str, message: str) -> bytes:
        """The error event a broken stream ends with; one that broke at SageMaker's 8-minute limit says so (M4)."""
        if self._time_limit:
            code, message = limit_label(code, message, self._now() - self.started)
        self.failed = code
        return error_event(self.family, code, message, self._rid)

    def __iter__(self) -> Iterator[bytes]:  # a generator: closing it closes the stream (joined's finally)
        if self._sse is not None:
            return self.joined(self._sse)
        return self.joined((event.get("PayloadPart") or {}).get("Bytes") or b"" for event in self._body)

    def joined(self, parts: Iterable[bytes]) -> Generator[bytes, None, None]:
        """The whole events in `parts` (the stream's payload bytes, split anywhere), ended as the class says."""
        joiner, done = Joiner(self._limit), False
        try:
            for part in parts:
                for whole in joiner.feed(part):
                    if self._closed:  # nothing after close(), not even the rest of a part already joined (M2)
                        return
                    done = done or data_of(whole) == DONE
                    yield whole
            tail = joiner.flush()
            if self._closed:
                return
            if data_of(tail) == DONE or (tail and self.family not in OPENAI_FAMILIES):
                done = done or data_of(tail) == DONE
                yield tail
            if not done and self.family in OPENAI_FAMILIES:
                yield self._failed("stream-broken", "the stream ended before it finished (no data: [DONE])")
        except Exception as e:
            if self._closed:  # closed from outside: its read was cut short on purpose
                return
            if not isinstance(e, BROKEN):
                raise
            yield self._failed(*broken(e))
        finally:
            self.close()

    def close(self) -> None:
        """Shut the read side, then close (fix round 1, C1). A read blocked in another thread holds the response's
        reader lock until the upstream sends again (up to STREAM_S), and a plain close waits for that lock, with no
        FIN sent meanwhile; on gpubox ui's event loop it would freeze every request. urllib3's shutdown() (SHUT_RD on
        the response's socket, or behind an https:// proxy the one under it: shut_read) makes that read return at
        once, so the close goes through and the upstream sees it."""
        if self._closed:
            return
        self._closed = True
        shut_read(getattr(self._body, "_raw_stream", None))  # the urllib3 response under botocore's EventStream
        with contextlib.suppress(Exception):  # an already-closed or half-read response: nothing left to free
            self._body.close()

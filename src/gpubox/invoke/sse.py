"""Server-sent events from byte chunks that split them anywhere: SageMaker's PayloadParts don't end on event
boundaries (spike V, a.stream.parts_not_ending_on_event), and a buffered reply comes in parts of at most 8 KiB (spike R,
R69), so one event can span many parts. An event ends at a blank line (\\n\\n, or \\r\\n\\r\\n, normalized here). Each
event is held whole before it goes on, and one larger than the response cap is an error, never held on.

The join is linear in the bytes fed: each part is normalized and searched where it lands, never the whole buffer
again (a 6 MiB event in 8 KiB parts would otherwise be rescanned 768 times)."""

from __future__ import annotations

from gpubox.invoke import MAX_BODY


class EventTooLargeError(ValueError):
    """An event over the joiner's cap: the stream is refused rather than held without bound."""


class Joiner:
    def __init__(self, limit: int = MAX_BODY):
        self.buf, self.limit = bytearray(), limit

    def feed(self, chunk: bytes) -> list[bytes]:
        """The whole events `chunk` completes, each ending b"\\n\\n"; the rest is held for the next part."""
        start = len(self.buf)
        self.buf += chunk
        # A CRLF split across parts: the held CR is the old buffer's last byte, so normalize from there on.
        frm = max(0, start - 1)
        if b"\r" in self.buf[frm:]:
            self.buf[frm:] = bytes(self.buf[frm:]).replace(b"\r\n", b"\n")
        out, at = [], max(0, start - 2)  # the old bytes held no blank line: one can only start in their last two
        while (i := self.buf.find(b"\n\n", at)) >= 0:
            if i + 2 > self.limit:
                raise EventTooLargeError(f"a server-sent event over {self.limit} bytes")
            out.append(bytes(self.buf[: i + 2]))
            del self.buf[: i + 2]
            at = 0
        if len(self.buf) > self.limit:
            raise EventTooLargeError(f"a server-sent event over {self.limit} bytes")
        return out

    def flush(self) -> bytes:
        """What is left when the bytes end, as an event (its blank line added), or b"" when nothing but blank lines
        is."""
        tail = bytes(self.buf).rstrip(b"\r\n")
        self.buf = bytearray()
        return tail + b"\n\n" if tail.strip() else b""


def data_of(event: bytes) -> bytes | None:
    """The event's data as SSE reads it: its `data:` lines, each without one leading space, joined by \\n; None for an
    event without one (a comment such as a keep-alive, or other fields only)."""
    lines = [line[5:] for line in event.split(b"\n") if line.startswith(b"data:")]
    if not lines:
        return None
    return b"\n".join(line[1:] if line.startswith(b" ") else line for line in lines)

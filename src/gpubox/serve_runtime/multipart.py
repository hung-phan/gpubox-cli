"""multipart/form-data for Ray routes (OpenAI transcription), with no parser of its own: python-multipart isn't in the
pinned Ray image. Spike R1 showed SageMaker passes the body and its boundary through unchanged (docs/spikes/te/r.json
r1: same bytes, same Content-Type).

The body is split on its delimiters (RFC 2046: CRLF, `--`, the boundary, then CRLF or the closing `--`), counting the
parts as it goes, so MAX_PARTS holds before any part is read. Each part's header block (at most HEAD_MAX bytes) is
read alone by the standard library's header parser, and its bytes up to the next delimiter are the data as sent: no
transfer decoding, no second parse. A part that holds parts of its own (multipart/*, message/*) is refused, so no
nesting is ever parsed, however deep. A form with no boundary, no opening delimiter or no closing one (a body cut
short) is refused, never read as far as it goes. Nothing here recurses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from email import policy
from email.parser import BytesHeaderParser

from .errors import ContractError

MAX_PARTS = 16
HEAD_MAX = 8192  # a part's header block, its blank line excluded
BOUNDARY_MAX = 70  # RFC 2046
NESTED = ("multipart", "message")
BAD_FORM = (
    "the body isn't multipart/form-data with the boundary its Content-Type names, opened and closed by delimiter lines "
    "that end in CRLF (RFC 2046)"
)


@dataclass(frozen=True)
class Part:
    name: str
    filename: str
    content_type: str
    data: bytes


def _bad(why: str = BAD_FORM) -> ContractError:
    return ContractError(400, "bad-multipart", why)


def _headers(block: bytes):
    """A header block as the standard library reads one (its parameters, RFC 2231 included), and nothing more."""
    return BytesHeaderParser(policy=policy.HTTP).parsebytes(block + b"\r\n\r\n")


def boundary_of(content_type: str) -> bytes:
    """The boundary the Content-Type names; ContractError 400 bad-multipart for none, one RFC 2046 refuses, or a
    Content-Type the standard library can't read (a parameter it can't decode is the caller's, never a 500)."""
    try:
        found = _headers(b"Content-Type: " + content_type.encode("latin-1", errors="replace")).get_boundary()
    except Exception as e:  # e.g. RFC 2231's `a*=utf-16''%00`: UnicodeDecodeError
        raise _bad(f"the Content-Type can't be read ({type(e).__name__})") from e
    if not found or len(found) > BOUNDARY_MAX:
        raise _bad()
    return found.encode("latin-1", errors="replace")


def spans(body: bytes, boundary: bytes) -> list[tuple[int, int]]:
    """Where each part's bytes sit between its delimiter line and the next delimiter, up to the closing one; the
    preamble before the first and the epilogue after the close are skipped. Refused past MAX_PARTS at once."""
    delimiter = re.compile(rb"(?:\A|\r\n)--" + re.escape(boundary) + rb"(--|[ \t]*\r\n)")
    found: list[tuple[int, int]] = []
    start = None
    for m in delimiter.finditer(body):
        if start is not None:
            found.append((start, m.start()))
            if len(found) > MAX_PARTS:
                raise ContractError(413, "too-many-parts", f"more than {MAX_PARTS} form parts; at most {MAX_PARTS}")
        if m.group(1) == b"--":
            break
        start = m.end()
    else:  # no closing delimiter: a form cut short
        raise _bad()
    if not found:
        raise _bad()
    return found


def parse(body: bytes, content_type: str) -> dict[str, Part]:
    """The form's named parts by name (a later part of the same name wins); ContractError 400 bad-multipart or 413
    too-many-parts."""
    out = {}
    for start, end in spans(body, boundary_of(content_type)):
        content = body[start:end]
        if content.startswith(b"\r\n"):  # a part with no headers: its blank line comes first
            block, data = b"", content[2:]
        else:
            block, blank, data = content.partition(b"\r\n\r\n")
            if not blank:
                raise _bad("a form part's headers aren't ended by a blank line")
        if len(block) > HEAD_MAX:
            raise _bad(f"a form part's headers are over {HEAD_MAX} bytes")
        try:
            head = _headers(block)
            kind = head.get_content_type()
            name = head.get_param("name", header="content-disposition")
            filename = head.get_filename()
        except Exception as e:  # the standard library's refusal of a header it can't read is the form's fault
            raise _bad(f"a form part's headers can't be read ({type(e).__name__})") from e
        if kind.split("/", 1)[0] in NESTED:
            raise _bad(f"a form part can't hold parts of its own ({kind})")
        if isinstance(name, str) and name:
            out[name] = Part(name, filename or "", kind, data)
    return out

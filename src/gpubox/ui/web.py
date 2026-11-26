"""The HTTP pieces every part of `gpubox ui` shares: the pages' CSP, the page API's error answers, a bug's traceback
on the terminal, and the capped body read (the page's routes and /r/ alike)."""

from __future__ import annotations

import json
import secrets
import sys
import traceback
from typing import TYPE_CHECKING

import anyio
from starlette.responses import HTMLResponse, JSONResponse

from gpubox import terminal
from gpubox.errors import GpuboxError, redact
from gpubox.escape import printable_lines
from gpubox.invoke import MAX_BODY, status_of

if TYPE_CHECKING:
    from starlette.requests import Request

SMALL_BODY = 65_536  # a consent decision or a snippets request beyond the request body itself
DRAIN_MAX = 4 * MAX_BODY  # a chunked body over its cap is read to its end (up to this), so the client gets its 413
PROXIED_CSP = "default-src 'none'; sandbox"  # a model's reply is data: opened by mistake, it runs nothing


def deny(status: int, code: str, cause: str, fix: str = "open the link that gpubox ui printed") -> JSONResponse:
    return JSONResponse(
        {"error": {"class": "preflight", "code": code, "cause": cause, "fix": fix, "logs_tail": ""}}, status_code=status
    )


def csp(nonce: str, media: bool = False) -> str:
    """The pages' CSP. `media`: the deployment page's, whose reply views show a raster image or audio from a blob: URL
    the page makes of the reply's bytes; it loads no media from anywhere else, a URL in a reply included. The consent
    page shows none (Task 17 review N5)."""
    img = "img-src 'self' data: blob:; media-src blob:" if media else "img-src 'self' data:"
    return (
        f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; {img}; connect-src 'self'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


def page(text: str, port: int, media: bool = False) -> HTMLResponse:
    """One page, with its script's CSP nonce and this server's own port filled in.

    `port` is gpubox ui's port, which the page cannot work out for itself: behind a local port forward the browser's
    `location.port` is the forward's, and the cookie names carry the server's (Launch.csrf_cookie, whose port keeps
    two launches on one host apart, audit ui.1). The page read `location.port`, so every POST from a forwarded page
    sent no CSRF token and was refused 403 csrf -- `gpubox approve` in an agent's browser panel, for one (human,
    2026-11-17)."""
    nonce = secrets.token_urlsafe(16)
    filled = text.replace("{{nonce}}", nonce).replace("{{port}}", str(port))
    return HTMLResponse(filled, headers={"content-security-policy": csp(nonce, media)})


def host_part(value: str | None) -> str:
    """The name in a Host header or an authority, lowercased, with its port dropped: `127.0.0.1:54840` is
    `127.0.0.1`, and `[::1]:8000` is `[::1]` (brackets kept, as listen.host_name writes an address). A Host header
    carries an IPv6 address bracketed, so the last colon is always the port's."""
    text = (value or "").strip().lower()
    if text.startswith("["):
        end = text.find("]")
        return text if end == -1 else text[: end + 1]
    return text.split(":", 1)[0]


def host_allowed(req: Request, hosts: frozenset[str] | set[str]) -> bool:
    """The Host check every request passes, the page's and /r/'s alike (R29): one of the launch's Host names,
    compared lowercased (a name is case-insensitive).

    The port in the header is not compared (human, 2026-11-17). A browser reaching gpubox ui through a local port
    forward sends the port it connected to, which is the forward's and not this server's: one agent's browser panel sends
    `Host: 127.0.0.1:<its own ephemeral port>`, and VS Code's forwarding and `ssh -L` with a different local port do
    the same, so every such request was refused. What the check defends against is DNS rebinding, and that turns on
    the NAME: a hostile page's resolver can point its own name at 127.0.0.1, but it cannot make the browser send a
    name this launch never printed. Dropping the port therefore keeps that defence, and the token, the CSRF header
    and the Sec-Fetch-Site rules are unchanged. The cost, accepted: a name allowed with --allow-host is answered on
    any port reaching this server, not only its own."""
    return host_part(req.headers.get("host")) in hosts


def origin_allowed(value: str, hosts: frozenset[str] | set[str]) -> bool:
    """An Origin this launch answers: http:// and one of its Host names, on any port, for the reason host_allowed
    gives (a forwarded page's Origin carries the forward's port). Anything else, `null` included, is refused."""
    scheme, sep, authority = value.strip().lower().partition("://")
    return bool(sep) and scheme == "http" and host_part(authority) in hosts


def log_internal(e: BaseException) -> str:
    """A bug's traceback, redacted, on gpubox ui's own stderr (the terminal, never the browser), under the
    traceback ID that its error and its `failed` event carry (terminal.internal makes it once per exception)."""
    tb_id, _ = terminal.internal(e)
    tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    sys.stderr.write(f"gpubox ui: internal error {tb_id}:\n{printable_lines(redact(tb))}\n")
    sys.stderr.flush()
    return tb_id


def browser_error(e: GpuboxError) -> dict:
    """The error object the browser gets: no names, ARNs, account IDs, URLs or hosts (aws_session.scrub; spec 6), and no
    log lines."""
    from gpubox.targets.aws_session import scrub

    d = e.to_dict()
    d["cause"], d["fix"], d["logs_tail"] = scrub(d["cause"]), scrub(d["fix"]), ""
    return d


def invoke_error(e: GpuboxError) -> JSONResponse:
    status, headers = status_of(e)
    return JSONResponse({"error": browser_error(e)}, status_code=status, headers=headers)


def internal(e: Exception) -> JSONResponse:
    """A bug: the browser gets the traceback ID only; the traceback goes to gpubox ui's terminal."""
    log_internal(e)
    return JSONResponse({"error": terminal.internal(e)[1]}, status_code=500)


def json_or_none(raw: bytes) -> object:
    """The body as JSON, or None when it isn't (run off the event loop: PU-4)."""
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        return None


def read_or_error(get, *args):
    """What `get(*args)` gives, or the exception it raised, for the caller to show as damaged."""
    try:
        return get(*args)
    except Exception as e:
        return e


def _too_large(cap: int) -> GpuboxError:
    return GpuboxError("invoke", "body-too-large", f"the request body is over the {cap}-byte cap", "send less")


async def read_capped(request: Request, cap: int, idle_s: float | None = None) -> bytes:
    """The request body, refused over `cap` with body-too-large. A declared Content-Length over the cap is refused
    before anything is read. A chunked body is counted as it streams in; over the cap it is still read to its end
    (up to DRAIN_MAX, discarded), so the client reads the 413 instead of a reset. A client that goes away raises
    Starlette's ClientDisconnect. `idle_s`: a body that sends nothing for that long raises TimeoutError (a stalled
    upload; a slow one that keeps sending goes on)."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > cap:
        raise _too_large(cap)
    chunks, size, parts = [], 0, request.stream().__aiter__()
    while True:
        try:
            with anyio.fail_after(idle_s):  # None: no limit
                chunk = await parts.__anext__()
        except StopAsyncIteration:
            break
        size += len(chunk)
        if size <= cap:
            chunks.append(chunk)
        elif size > DRAIN_MAX:
            break
    if size > cap:
        raise _too_large(cap)
    return b"".join(chunks)

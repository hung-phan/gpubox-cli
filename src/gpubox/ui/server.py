"""`gpubox ui`, on this machine's loopbacks unless `--host` opts in to more (spec section 6; where it listens is
listen.py): the security shell, the consent endpoint, the SigV4 invoke proxy, one playground page for any model (a
request editor, the raw response, and copy-paste code for a script of your own), and the /r/ surface for scripts and
SDKs (proxy.py), and the dashboard (the React app built into static/app, and its reads, GET only: the deployment list,
and a deployment's status, events and logs). Every request passes the Guard first: Host (with the port) against the
launch's allowlist, then for the page and its API Origin, Sec-Fetch-Site, the per-launch token cookie, and on POST an
Origin, Sec-Fetch-Site: same-origin (P6 Task 17) and double-submit CSRF; for /r/ a loopback peer and the bearer key
(proxy.refuse). build_app puts the routes together, in order: PageRoutes (here), ConsentRoutes (consent_routes.py),
DeploymentRoutes (deployment_routes.py), PlaygroundInvoke (playground.py) and /r/, all on one UiContext (context.py).
"""

from __future__ import annotations

import asyncio
import hmac
import html
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import anyio.to_thread
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, Response
from starlette.routing import Route

from gpubox import state
from gpubox.invoke import PROXY_CALLS, PROXY_STREAMS
from gpubox.ui import proxy
from gpubox.ui.access_log import ACCESS_LOG, AccessLog
from gpubox.ui.consent_routes import ConsentRoutes, Renders
from gpubox.ui.context import Forwards, Launch, Pages, Sessions, UiContext
from gpubox.ui.deployment_routes import DeploymentRoutes
from gpubox.ui.job_runs import JobRuns
from gpubox.ui.jobs import JobRoutes
from gpubox.ui.limits import Limits
from gpubox.ui.listen import Listen, bind, host_name
from gpubox.ui.playground import PlaygroundInvoke
from gpubox.ui.proxy_key import ProxyKey
from gpubox.ui.web import deny, host_allowed, origin_allowed, page

if TYPE_CHECKING:
    import socket
    from pathlib import Path


CSRF_HEADER = "x-gpubox-csrf"
SAFE_METHODS = {"GET", "HEAD"}
SECURITY_HEADERS = [
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
    (b"x-content-type-options", b"nosniff"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
]
# The invoke route's and /r/'s statuses are gpubox.invoke's (status_of: one rule, R42).
# AnyIO's worker threads (its default is 40), so /r/'s caps (calls and streams per deployment) and the UI's own
# handlers fit side by side (R28)
THREAD_TOKENS = 128
# The token exchange's answer: it sets the session cookies, then moves to / from this origin (a same-origin hop).
EXCHANGED = (
    '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=/"><a href="/">Open gpubox ui</a>\n'
)
EXCHANGED_CSP = "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"


def _same(a: str | None, b: str) -> bool:
    return a is not None and hmac.compare_digest(a.encode(), b.encode())


def _is_proxy(path: str) -> bool:
    return path == "/r" or path.startswith("/r/")


class Guard:
    """Pure ASGI middleware that runs before every route. /r/ is for scripts and SDKs: a bearer key, never the
    session cookie (proxy.refuse); with no key (`proxy_key=None`), /r/ is off."""

    def __init__(self, app, launch: Launch, proxy_key: str | None = None):
        self.app, self.launch, self.proxy_key = app, launch, proxy_key

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":  # no websockets in M1a
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message["headers"] = list(message.get("headers", [])) + SECURITY_HEADERS
            await send(message)

        denial = self.check(Request(scope))
        await (denial or self.app)(scope, receive, send_with_headers)

    def check(self, req: Request) -> Response | None:
        launch = self.launch
        if _is_proxy(req.url.path):
            if self.proxy_key is None:
                return deny(503, "proxy-off", "the /r/ surface is off in this server", "run gpubox ui")
            return proxy.refuse(req, launch.hosts, self.proxy_key)
        if not host_allowed(req, launch.hosts):
            return deny(
                403,
                "bad-host",
                "this server answers only the hosts it printed",
                "open a link that gpubox ui printed, or start it with --allow-host <name>",
            )
        origin = req.headers.get("origin")
        if origin is not None and not origin_allowed(origin, launch.hosts):
            return deny(403, "bad-origin", "cross-origin requests are refused")
        site = req.headers.get("sec-fetch-site")
        exchanging = req.url.path == "/" and "token" in req.query_params
        # The tab gpubox ui opens is a file:// page whose meta refresh carries the token, and browsers send that
        # navigation as cross-site. A top-level navigation that trades a token passes; index() still answers 401 to a
        # wrong token, so this opens no login CSRF.
        navigating = exchanging and req.method == "GET" and req.headers.get("sec-fetch-mode") == "navigate"
        if site is not None and site not in {"same-origin", "none"} and not navigating:
            return deny(403, "cross-site", "cross-site requests are refused")
        if not exchanging and not _same(req.cookies.get(launch.token_cookie), launch.token):
            return deny(401, "no-session", "no valid session cookie")
        if req.method not in SAFE_METHODS:
            if origin is None:
                return deny(403, "origin-required", "state-changing requests need an Origin header")
            if site != "same-origin":  # the page's own fetch says so; another page's script or form can't
                return deny(
                    403,
                    "sec-fetch-site-required",
                    "this request didn't say it came from the gpubox page (Sec-Fetch-Site: same-origin)",
                    "use a current browser (Chrome, Edge, Firefox, or Safari 16.4 or later): the gpubox page sends it; "
                    "other pages can't",
                )
            if not (
                _same(req.headers.get(CSRF_HEADER), launch.csrf)
                and _same(req.cookies.get(launch.csrf_cookie), launch.csrf)
            ):
                return deny(403, "csrf", "missing or wrong CSRF token")
        return None


def write_redirect(url: str, port: int) -> Path:
    """A 0600 page that forwards to the tokenized link, so the token never appears in a browser's argv."""
    path = state.ensure_root() / f"ui-{port}.html"
    u = html.escape(url, quote=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(
            f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={u}">'
            f'<a href="{u}">Open gpubox ui</a>\n'
        )
    return path


@dataclass(frozen=True)
class PageRoutes:
    """The dashboard's page (and the token exchange that signs a browser in), the consent page and the built assets."""

    ctx: UiContext

    def routes(self) -> list[Route]:
        return [
            Route("/", self.index, methods=["GET"]),
            Route("/approve", self.approve, methods=["GET"]),
            Route("/assets/{name}", self.asset, methods=["GET"]),
            Route("/mark.png", self.mark, methods=["GET"]),
        ]

    async def index(self, request: Request) -> Response:
        launch = self.ctx.launch
        token = request.query_params.get("token")
        if token is not None:
            if not _same(token, launch.token):
                return deny(401, "bad-token", "that link is from another gpubox ui launch")
            # A 200 page with a same-origin meta refresh, not a 303: a redirect stays in the cross-site chain of a
            # file:// page's navigation, so the SameSite=Strict cookie wouldn't go with it.
            r = HTMLResponse(EXCHANGED, headers={"content-security-policy": EXCHANGED_CSP})
            r.set_cookie(launch.token_cookie, launch.token, httponly=True, samesite="strict", path="/")
            r.set_cookie(launch.csrf_cookie, launch.csrf, httponly=False, samesite="strict", path="/")
            return r
        return page(self.ctx.pages.app, self.ctx.launch.port)

    async def approve(self, request: Request) -> Response:
        return page(self.ctx.pages.consent, self.ctx.launch.port)

    async def mark(self, _request: Request) -> Response:
        """GET /mark.png: the gpubox mark, which both pages show and set as their icon. Same-origin, so the pages'
        CSP img-src 'self' covers it."""
        return Response(self.ctx.pages.mark, media_type="image/png")

    async def asset(self, request: Request) -> Response:
        """GET /assets/<name>: one of the app's built files, from memory."""
        found = self.ctx.pages.assets.get(request.path_params["name"])
        if found is None:
            return deny(404, "not-found", "no such file", "")
        return Response(found[0], media_type=found[1])


def build_app(
    launch: Launch,
    sessions: Sessions | None = None,
    proxy_key: str | None = None,
    forwards: Forwards | None = None,
    jobs: JobRuns | None = None,
) -> Starlette:
    """The app: the dashboard (its page and assets), the consent page, the playground and its API, and /r/ (on when
    `proxy_key` is given). Every page and asset is read into memory here, so no request's path reaches the disk."""
    sessions, forwards = sessions or Sessions(), forwards or Forwards()
    ctx = UiContext(
        launch=launch,
        sessions=sessions,
        limits=Limits(PROXY_CALLS, PROXY_STREAMS),
        forwards=forwards,
        jobs=jobs or JobRuns(sessions, forwards),
        renders=Renders(),
        pages=Pages.load(),
    )
    r_endpoint = proxy.endpoint(ctx.sessions, ctx.limits, ctx.forwards)
    routes = [
        *PageRoutes(ctx).routes(),
        *ConsentRoutes(ctx).routes(),
        *DeploymentRoutes(ctx).routes(),
        *PlaygroundInvoke(ctx).routes(),
        *JobRoutes(ctx).routes(),
        Route("/r/{deployment}", r_endpoint, methods=["GET", "POST"]),
        Route("/r/{deployment}/{rest:path}", r_endpoint, methods=["GET", "POST"]),
    ]
    app = Starlette(routes=routes, middleware=[Middleware(Guard, launch=launch, proxy_key=proxy_key)])
    app.state.limits = ctx.limits  # the per-deployment caps: /r/'s calls and streams, and the page's streams
    return app


def _run(main, loop_factory) -> None:
    """asyncio.run on uvicorn's loop factory, as uvicorn's own run() does it, without its private uvicorn._compat
    (M11): asyncio.Runner takes a loop factory from Python 3.11 on."""
    if sys.version_info >= (3, 11):
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            runner.run(main)
        return
    asyncio.run(main)  # pragma: no cover  Python 3.10: asyncio's default loop (uvloop, if installed, goes unused)


class UiServer:
    """gpubox ui's server: bound on construction (127.0.0.1 and ::1 by default, on one port), listening from open()
    on, which `gpubox ui` calls once it has warned about an opt-in bind, and run() calls in any case. The /r/ key
    (`rotate_key`: a new one) and the access log are ready before it binds, so neither can fail once it listens."""

    def __init__(self, port: int = 0, listen: Listen | None = None, *, rotate_key: bool = False):
        listen = listen or Listen()
        key = ProxyKey.home().get(rotate_key)
        self.access = AccessLog(state.ensure_root()).handler()
        try:
            self.socks: list[socket.socket] = bind(listen, port)
        except BaseException:
            self.access.close()
            raise
        self.launch = Launch(port=self.socks[0].getsockname()[1], listen=listen)
        self.sessions, self.forwards = Sessions(), Forwards()
        self.jobs = JobRuns(self.sessions, self.forwards)
        self.server = uvicorn.Server(
            uvicorn.Config(
                build_app(self.launch, self.sessions, proxy_key=key, forwards=self.forwards, jobs=self.jobs),
                log_level="warning",
                lifespan="off",
                access_log=False,
                server_header=False,
                # te Task 8 review I1: never X-Forwarded-For or -Proto, whatever FORWARDED_ALLOW_IPS says (by default
                # the loopbacks, which every local process shares), so request.client is always the socket's peer
                # (/r/'s loopback check reads it)
                proxy_headers=False,
                forwarded_allow_ips=[],
            )
        )
        self.loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    @property
    def sock(self) -> socket.socket:
        return self.socks[0]

    def bound(self) -> list[str]:
        """Each socket's address and port, as a Host header names them: ["127.0.0.1:8000", "[::1]:8000"]."""
        return [f"{host_name(s.getsockname()[0])}:{s.getsockname()[1]}" for s in self.socks]

    def open(self) -> UiServer:
        """Listen. `gpubox ui` prints its links before uvicorn serves: a first connection waits in the backlog."""
        for s in self.socks:
            s.listen()
        return self

    async def _serve(self) -> None:
        """uvicorn's serve, in an event loop whose AnyIO thread pool is THREAD_TOKENS wide (the limiter is per loop,
        and with lifespan off there is no startup hook to set it in: R28)."""
        self.loop = asyncio.get_running_loop()
        anyio.to_thread.current_default_thread_limiter().total_tokens = THREAD_TOKENS
        await self.server.serve(sockets=self.socks)

    def run(self) -> None:
        """Listen and serve until stopped (Ctrl-C, stop()), writing /r/'s access log meanwhile. uvicorn's own run()
        is this with its serve() (the same loop factory)."""
        self.open()
        ACCESS_LOG.addHandler(self.access)
        try:
            _run(self._serve(), self.server.config.get_loop_factory())
        finally:
            self.forwards.close()  # no kubectl outlives gpubox ui
            ACCESS_LOG.removeHandler(self.access)
            self.access.close()

    def start_in_thread(self, timeout_s: float = 10) -> UiServer:
        self._thread = threading.Thread(target=self.run, name="gpubox-ui", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("gpubox ui didn't start")
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        if self._thread is not None:
            self._thread.join(10)

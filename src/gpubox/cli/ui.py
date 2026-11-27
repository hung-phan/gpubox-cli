"""gpubox ui: the local dashboard server."""

import contextlib
import errno
import sys
from typing import Annotated

import typer

from gpubox import (
    state,
    terminal,
)
from gpubox.cli.base import Globals, handle, print_json, with_globals
from gpubox.config import UI_PORT
from gpubox.errors import (
    GpuboxError,
)
from gpubox.escape import shown
from gpubox.events import (
    validate_doc,
)
from gpubox.targets import offers


def _bind_error(e: OSError, port: int, listen) -> GpuboxError | None:
    """A bind or listen that failed for a reason the person can fix, classified; None for anything else (a bug)."""
    where = f" on {listen.addresses[0]}" if listen.exposed else ""
    if e.errno == errno.EACCES:  # a port below the unprivileged start (1024), for a user who isn't root
        return GpuboxError(
            "preflight",
            "port-not-allowed",
            f"this user may not bind port {port} (permission denied)",
            "choose a port above 1023, or omit --port",
        )
    if e.errno in {errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT}:
        return GpuboxError(
            "preflight",
            "address-not-local",
            f"{listen.addresses[0]} is not an address of this machine",
            "pass an address this machine has (ip addr lists them), 0.0.0.0 for every interface, or omit --host",
        )
    if e.errno == errno.EADDRINUSE:
        return GpuboxError(
            "preflight",
            "port-in-use",
            f"port {port} is in use{where}",
            "pass --port <n> for another port, or --port 0 for a free one",
        )
    return None


def exposed_warning(bound: str, p: int, this_host: str) -> list[str]:
    """What gpubox ui says on stderr, once bound and before it listens, when --host puts it where other machines can
    reach it. `p` is the bound port."""
    return [
        f"WARNING: gpubox ui will listen on {bound}, where other machines can reach it.",
        "  The UI and its SigV4 proxy act with your AWS credentials: anyone who can reach this port and gets the",
        "  token link can approve plans and invoke your endpoints.",
        "  Traffic is plain HTTP, so the token and the session cookie can be read on the network.",
        "  /r/ (for scripts and SDKs) still answers this machine only; from another one, tunnel to it with ssh -L.",
        f"  Prefer loopback: run `gpubox ui --port {p}` here and, from your laptop,",
        f"    ssh -L {p}:127.0.0.1:{p} {this_host}",
        f"  then open the http://127.0.0.1:{p}/?token=... link it prints.",
    ]


@with_globals
def ui(
    port: Annotated[
        int, typer.Option("--port", help="Port, on 127.0.0.1 and ::1 unless --host says otherwise; 0 picks a free one.")
    ] = UI_PORT,
    host: Annotated[
        str | None,
        typer.Option(
            "--host",
            help="Listen on this address instead: 0.0.0.0, :: or an IP of this machine. Other machines can then reach "
            "the UI, which acts with your AWS credentials (it warns first). Loopback values (127.0.0.1, ::1, "
            "localhost) keep the default.",
        ),
    ] = None,
    allow_host: Annotated[
        list[str] | None,
        typer.Option(
            "--allow-host", help="Also answer this Host name (repeatable), such as a DNS alias of this machine."
        ),
    ] = None,
    rotate_key: Annotated[
        bool,
        typer.Option(
            "--rotate-key",
            help="Replace the /r/ proxy key in ~/.gpubox/proxy-key. A gpubox ui already running keeps its old key.",
        ),
    ] = False,
    *,
    g: Globals,
) -> None:
    """The local dashboard and consent page, and /r/ for scripts and SDKs, on this machine only.

    It listens on 127.0.0.1 and ::1 unless --host opts in; /r/ answers this machine only, always."""
    import webbrowser

    from gpubox.ui.consent_routes import APPLIES
    from gpubox.ui.listen import parse_allow_host, parse_host
    from gpubox.ui.server import write_redirect

    with handle(g, "ui"):
        parse_host(host)  # a bad --host or --allow-host is refused before anything else
        for name in allow_host or ():
            parse_allow_host(name)
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            which = "stdin" if not sys.stdin.isatty() else "stderr"
            raise GpuboxError(
                "preflight",
                "no-tty",
                f"gpubox ui needs an interactive terminal ({which} is not a TTY)",
                "run gpubox ui yourself in a terminal; an agent waits with gpubox events --follow",
            )
        srv = _ui_server(g, port, host, allow_host or (), rotate_key)
        launch, hung_up = srv.launch, []
        links = launch.links()
        # SIGHUP (a closed terminal) and SIGTERM stop gpubox ui like Ctrl-C, from before its page with the token is
        # written (uvicorn handles SIGTERM itself while it serves, then raises it again once it has shut down), and
        # they also end the running applies (below).
        with terminal.interrupt_on_hangup(on_signal=hung_up.append):
            redirect = None
            try:
                redirect = write_redirect(launch.url(), launch.port)  # this machine's browser: never a name
                _listening(g, srv, launch, links)
                webbrowser.open(redirect.as_uri())  # the token stays out of the browser's argv
                srv.run()
            except KeyboardInterrupt:
                pass
            finally:
                if redirect is not None:
                    redirect.unlink(missing_ok=True)
        running = [t for t in list(APPLIES) if t.is_alive()]
        if running:
            if hung_up:  # the process is going away: each apply ends as a CLI apply does, with its terminal event
                terminal.interrupt_threads(running)
            with contextlib.suppress(OSError):  # a hung-up terminal can't show it
                typer.echo(
                    f"waiting for {len(running)} running apply to finish (follow it with gpubox events --follow)",
                    err=True,
                )
            for t in running:
                t.join()


def _scripts_line(launch) -> str:
    """Where scripts and SDKs call: /r/ on the loopback this launch listens on (R30, R31), which an opt-in bind to
    one address of this machine doesn't."""
    import ipaddress

    from gpubox.ui.listen import LOOPBACK

    if not ipaddress.ip_address(launch.listen.local.strip("[]")).is_loopback:
        return (
            f"Scripts and SDKs: /r/ answers this machine's loopback only, which --host {launch.listen.local} doesn't "
            "listen on; run gpubox ui without --host (or with --host 0.0.0.0) to call deployments from a script."
        )
    return (
        f"Scripts and SDKs: {launch.base(LOOPBACK)}/r/<deployment>/<route> (OpenAI base_url: "
        ".../r/<deployment>/v1), with Authorization: Bearer <the key in ~/.gpubox/proxy-key>."
    )


def _listening(g: Globals, srv, launch, links: list[str]) -> None:
    """gpubox ui's lines once it is bound: where it listens, its tokenized links, the playground links and where
    scripts call (/r/) on stderr, and with --json its `ui` document (no token) on stdout."""
    bound = " and ".join(srv.bound())
    if launch.listen.exposed:
        where = "where other machines can reach it"
    elif len(srv.socks) > 1:
        where = "this machine only"
    else:
        where = "this machine only; it has no IPv6 loopback"
    typer.echo(
        f"gpubox ui is listening on {bound} ({where}). Open one of these links "
        "(each holds this launch's token; don't share it):",
        err=True,
    )
    for link in links:
        typer.echo(link, err=True)
    for line in _playground_links(state.load_index(), launch.base()):
        typer.echo(line, err=True)
    typer.echo(_scripts_line(launch), err=True)
    if g.json_out:
        doc = {
            "v": 1,
            "port": launch.port,
            "listening": srv.bound(),
            "exposed": launch.listen.exposed,
            "allowed_hosts": sorted(launch.hosts),
            "links": [f"{launch.base(n)}/" for n in launch.listen.links],  # the token stays on the TTY
        }
        validate_doc("ui", doc)
        print_json(doc)


def _ui_server(g: Globals, port: int, host: str | None, allow_host, rotate_key: bool = False):
    """gpubox ui's server, listening. An opt-in bind (--host) warns on stderr first: it is bound, and nothing can
    connect to it, until the warning is out."""
    from gpubox.ui.listen import listen_on
    from gpubox.ui.server import UiServer

    listen = listen_on(host, allow_host)
    try:
        srv = UiServer(port, listen, rotate_key=rotate_key)
        if listen.exposed:
            for line in exposed_warning(srv.bound()[0], srv.launch.port, _this_host(listen)):
                typer.secho(line, err=True, fg="red", bold=True, color=False if g.no_color else None)
        return srv.open()
    except OSError as e:
        err = _bind_error(e, port, listen)
        if err is None:
            raise
        raise err from e


def _this_host(listen) -> str:
    """The name or address of this machine that another one can open, for the exposed warning's ssh line."""
    from gpubox.ui.listen import LOOPBACK

    first = listen.links[0].strip("[]")
    return "<this-host>" if first == LOOPBACK else first


SERVABLE = ("deploying", "creating", "updating", "waking", "serving", "scaled-to-zero")  # states that serve, or will


def _playground_links(index: dict, base: str) -> list[str]:
    """A playground link for each deployment whose target has one (targets.offers) and that can serve: none for one that failed, never
    deployed, or that `down` took away in part or in full. `base` is the first printed link's origin, which its cookie
    is for. Each index key is printed escaped, as gpubox ls prints it (review S5): ~/.gpubox/index.json can be
    edited."""
    return [
        f"playground for {shown(dep)}: {base}/d/{shown(dep)}/playground"
        for dep, entry in sorted(index["deployments"].items())
        if offers.of(entry.get("target")).playground
        and entry.get("state") in SERVABLE  # a tuple: index values may be unhashable
    ]

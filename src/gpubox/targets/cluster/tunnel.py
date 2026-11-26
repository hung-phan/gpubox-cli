"""The SSM port-forward to a gpubox-made cluster's EKS API private endpoint, on 127.0.0.1 only (M4d Global Constraints): start
it, check with ss or lsof that every listener on its port is loopback, else stop it and refuse; hold it, starting it
again when it stops carrying calls; stop it. Route.ensure: a command's own tunnel when none answers (trial 15)."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess  # noqa: S404  ss, lsof and aws, argv only, never a shell
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.targets.aws_session import scrub

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

LOOPBACK = frozenset({"127.0.0.1", "::1"})


def listeners(out: str, port: int, tool: str) -> list[str]:
    """The addresses `ss -ltn` or `lsof -nP -iTCP:<port> -sTCP:LISTEN` shows listening on `port` (pure)."""
    col = 3 if tool == "ss" else 8  # ss's Local Address:Port; lsof's NAME
    found = []
    for line in out.splitlines()[1:]:
        cols = line.split()
        if len(cols) > col and cols[col].rsplit(":", 1)[-1] == str(port):
            found.append(cols[col].rsplit(":", 1)[0].strip("[]"))
    return found


def loopback(addresses: list[str]) -> bool:
    """Whether there is a listener and every one is on loopback (pure)."""
    return bool(addresses) and all(a in LOOPBACK for a in addresses)


def checkers() -> list[tuple[str, list[str]]]:
    """Each listener checker installed, ss first; lsof's argv holds `{port}`."""
    found = []
    if ss := shutil.which("ss"):
        found.append(("ss", [ss, "-ltn"]))
    if lsof := shutil.which("lsof"):
        found.append(("lsof", [lsof, "-nP", "-iTCP:{port}", "-sTCP:LISTEN"]))
    return found


def checker() -> tuple[str, list[str]] | None:
    return next(iter(checkers()), None)


def require_checker() -> tuple[str, list[str]]:
    if (c := checker()) is None:
        raise GpuboxError(
            "preflight",
            "tunnel-unchecked",
            "neither ss nor lsof is installed, so gpubox can't check the tunnel listens on 127.0.0.1 only",
            "install iproute2 (ss) or lsof",
        )
    return c


def run_checker(argv: list[str], port: int) -> str:
    out = subprocess.run([a.format(port=port) for a in argv], capture_output=True, text=True, check=False)  # noqa: S603
    return out.stdout


def up(port: int) -> bool:
    """Whether something answers a TCP connect on 127.0.0.1:<port>."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


def reusable(port: int) -> bool:
    """Whether something listens on `port` and every listener there is loopback (a forward already running)."""
    tool, argv = require_checker()
    return up(port) and loopback(listeners(run_checker(argv, port), port, tool))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def forward_argv(*, instance: str, host: str, port: int, region: str) -> list[str]:
    params = {"host": [host], "portNumber": ["443"], "localPortNumber": [str(port)]}
    return [
        "aws",
        "ssm",
        "start-session",
        "--target",
        instance,
        "--document-name",
        "AWS-StartPortForwardingSessionToRemoteHost",
        "--parameters",
        json.dumps(params),
        "--region",
        region,
    ]


def _end_group(pgid: int, wait_s: float = 10, reap: Callable[[], object] = lambda: None) -> None:
    """SIGTERM to process group `pgid` (a forward started in its own session), then SIGKILL to what is left after
    `wait_s`: the session-manager-plugin child can outlive `aws` and keep the port with a dead session (trial 15)."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        reap()  # the leader's exit, so a zombie leader doesn't read as alive
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def stop(p: subprocess.Popen) -> None:
    """End the forward's whole process group (it was started in its own session), even when `aws` itself has
    exited, then wait for it."""
    _end_group(p.pid, reap=p.poll)
    p.wait(timeout=30)


def pid_file(log: Path) -> Path:
    """Where start() records its forward's PID: beside its log."""
    return log.with_name("tunnel.pid")


def stop_recorded(pids: Path, instance: str) -> bool:
    """End the forward start() recorded in `pids` when it is still gpubox's `aws ssm start-session` to `instance` (its
    command line, read with ps): a forward whose gpubox process died and that keeps the port with a dead session.
    True when one was ended. Never a pattern kill: only that recorded PID's own process group."""
    try:
        pid = int(pids.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    # -ww: unlimited width. Without it ps cuts the line at the screen width, 80 columns where there is no terminal,
    # and `aws ssm start-session --target i-...` sits past that, so a forward of gpubox's own read as a stranger's
    # and was never ended (a GitHub runner's ps, 2026-11-26).
    argv = ["ps", "-ww", "-o", "command=", "-p", str(pid)]
    ps = subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603  ps, argv only
    if "start-session" not in ps.stdout or instance not in ps.stdout:
        return False
    _end_group(pid)
    return True


def watch(p: subprocess.Popen, port: int, log: Path, *, wait_s: float = 90) -> None:
    """Wait for `p` to listen on `port`, then check every listener there is loopback; else stop it and refuse."""
    tool, argv = require_checker()
    end, seen = time.monotonic() + wait_s, []
    while not seen and p.poll() is None and time.monotonic() < end:
        time.sleep(0.5)
        seen = listeners(run_checker(argv, port), port, tool)
    if not seen:
        stop(p)
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines() if log.exists() else []
        last = scrub(lines[-1][:300]) if lines else "no output"
        raise GpuboxError(
            "preflight",
            "tunnel-down",
            f"the SSM tunnel didn't start listening on 127.0.0.1:{port}: {last}",
            "check the cluster's SSM instance is Online and the Session Manager plugin is installed",
        )
    if not loopback(seen):
        stop(p)
        raise GpuboxError(
            "preflight",
            "tunnel-not-loopback",
            f"the SSM tunnel listened on {sorted(set(seen))}, not 127.0.0.1 only, so gpubox stopped it",
            "report this: gpubox never forwards beyond loopback",
        )


def start(
    *, instance: str, host: str, port: int, region: str, env: dict, log: Path, wait_s: float = 90
) -> subprocess.Popen:
    """The forward to the EKS API's private endpoint `host`, checked loopback-only before it is returned."""
    if up(port):
        raise GpuboxError(
            "preflight",
            "port-in-use",
            f"127.0.0.1:{port} is already in use",
            "stop what listens there (another gpubox cluster tunnel?)",
        )
    require_checker()
    with log.open("ab") as out:
        argv = forward_argv(instance=instance, host=host, port=port, region=region)
        p = subprocess.Popen(  # noqa: S603
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file(log).write_text(str(p.pid), encoding="utf-8")
    watch(p, port, log, wait_s=wait_s)
    return p


def answers(port: int, host: str, timeout: float = 5) -> bool:
    """Whether the forward carries bytes to the API: a TLS handshake through 127.0.0.1:<port> naming `host`. It sends
    no request and no credentials, so the certificate isn't checked here (kubectl checks it on every call). A dead SSM
    session still listens but ends each connection at once (spike 2026-10-30: every call EOF about 15 minutes in)."""
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE  # a liveness probe: nothing is sent past the handshake
    try:
        with (
            socket.create_connection(("127.0.0.1", port), timeout=timeout) as raw,
            ctx.wrap_socket(raw, server_hostname=host),
        ):
            return True
    except (OSError, ssl.SSLError):
        return False


def hold(
    forward: Callable[[], subprocess.Popen],
    port: int,
    host: str,
    *,
    say: Callable[[str], None],
    every_s: float = 30,
    misses: int = 3,
    probe: Callable[[int, str], bool] = answers,
) -> None:
    """Keep `forward()`'s tunnel up until Ctrl-C (KeyboardInterrupt): every `every_s` the probe; when the SSM process
    has exited, or `misses` probes in a row fail, stop its whole group and start a new one on the same port, saying
    so. While another gpubox command's own tunnel holds the port (port-in-use), it waits and tries again."""
    p: subprocess.Popen | None = forward()
    missed = 0
    try:
        while True:
            time.sleep(every_s)
            if p is not None:
                missed = 0 if p.poll() is None and probe(port, host) else missed + 1
                if p.poll() is None and missed < misses:
                    continue
                say(f"the tunnel on 127.0.0.1:{port} stopped carrying calls; starting it again")
                stop(p)
                p = None
            try:
                p, missed = forward(), 0
            except GpuboxError as e:
                if e.code != "port-in-use":
                    raise
    finally:
        if p is not None:
            stop(p)


_OWN: dict[int, subprocess.Popen] = {}  # this process's own forwards (ensure), by port; stopped at its exit
_SEEN: dict[int, float] = {}  # when each port last answered the probe
FRESH_S = 10  # a port that answered this recently isn't probed again
DROPPED = re.compile(r"connection refused|connection reset|Unable to connect to the server: (unexpected )?EOF")


@atexit.register
def _stop_own() -> None:
    while _OWN:
        stop(_OWN.popitem()[1])


def ensure(
    port: int,
    host: str,
    *,
    forward: Callable[[], subprocess.Popen],
    pids: Path | None = None,
    instance: str = "",
    dep: str = "<cluster>",
    probe: Callable[[int, str], bool] = answers,
    wait_s: float = 60,
) -> None:
    """The cluster's API answers on 127.0.0.1:<port> for this command (trial 15: commands own their tunnel). A tunnel
    that answers is used as it is (`gpubox cluster tunnel`'s, or another command's). Else this process's own stale
    forward, or a recorded forward whose gpubox process died (stop_recorded), is ended, and `forward()` starts one that
    lives until this process exits. Another listener that carries no call is refused: tunnel-stale."""
    if time.monotonic() - _SEEN.get(port, -FRESH_S) < FRESH_S or probe(port, host):
        _SEEN[port] = time.monotonic()
        return
    if (own := _OWN.pop(port, None)) is not None:
        stop(own)
    elif up(port) and not (pids and stop_recorded(pids, instance)):
        raise GpuboxError(
            "preflight",
            "tunnel-stale",
            f"something listens on 127.0.0.1:{port}, the cluster's tunnel port, but carries no call to its API",
            "end the `gpubox cluster tunnel` that holds it (Ctrl-C in its terminal), then retry: each gpubox command "
            "opens its own tunnel when none answers",
        )
    try:
        p = _OWN[port] = forward()
    except GpuboxError as e:  # another command's forward took the port first: wait for it to answer
        if e.code != "port-in-use":
            raise
        p = None
    end = time.monotonic() + wait_s
    while not probe(port, host):
        if (p is not None and p.poll() is not None) or time.monotonic() > end:
            if p is not None:
                stop(_OWN.pop(port))
            raise GpuboxError(
                "preflight",
                "tunnel-down",
                f"the SSM tunnel on 127.0.0.1:{port} listens but carries no call to the cluster's API",
                f"check the cluster's SSM instance is Online (gpubox status -d {dep} --json), then retry",
            )
        time.sleep(1)
    _SEEN[port] = time.monotonic()


@dataclass(frozen=True)
class Route:
    """A gpubox-made cluster's tunnel as its ledger records it: what ensure needs to open one for a command."""

    dep: str
    port: int
    host: str
    instance: str
    region: str

    @classmethod
    def of(cls, arn: str, server: str) -> Route | None:
        """The route of the kube cluster entry named `arn` at `server` (kube.cluster_of's), when it is a gpubox-made
        cluster's at its recorded tunnel port; else None (any other cluster: nothing to open)."""
        from gpubox import state
        from gpubox.ledger import Ledger
        from gpubox.targets.cluster import spec

        port = spec.tunnel_port_of(server)
        if port is None or (dep := spec.cluster_of_context(state.load_index(), arn)) is None:
            return None
        st = Ledger(state.ledger_path(dep)).replay()
        got = st.settings
        if got.get("tunnel_port") != port or not (got.get("ssm_instance") and got.get("eks_host") and st.header):
            return None
        return cls(dep, port, got["eks_host"], got["ssm_instance"], st.header["region"])

    @staticmethod
    def dropped(stderr: str) -> bool:
        """Whether a failed kubectl call's stderr says the tunnel's port refused or ended the connection (pure; trial
        16: a tunnel that answered at the command's start closed mid-command)."""
        return bool(DROPPED.search(stderr))

    def reopen(self) -> None:
        """A tunnel that answered once and then closed: probe it again now, and open this command's own when it is
        dead (ensure ends a stale forward of this process first)."""
        _SEEN.pop(self.port, None)
        self.ensure()

    def ensure(self) -> None:
        """ensure() for this cluster, its forward as `gpubox cluster tunnel` starts it: the [aws] profile, the log
        and PID file in the cluster's own folder."""
        from gpubox import state
        from gpubox.config import UserConfig

        log = state.dep_dir(self.dep) / "tunnel.log"
        profile = UserConfig.load().aws.profile
        env = {**os.environ, **({"AWS_PROFILE": profile} if profile else {})}
        ensure(
            self.port,
            self.host,
            forward=lambda: start(
                instance=self.instance, host=self.host, port=self.port, region=self.region, env=env, log=log
            ),
            pids=pid_file(log),
            instance=self.instance,
            dep=self.dep,
        )

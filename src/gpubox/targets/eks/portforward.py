"""`kubectl port-forward` of a RayService's Serve Service on 127.0.0.1 only (M4 plan Task 5; design 7: gpubox forwards
only the Serve port, never 8265 or 10001), with the person's own kube credentials. The local port is read from
kubectl's `Forwarding from 127.0.0.1:<port>` line (SkyPilot's pattern). `forward` is one call's forward (gpubox invoke,
the smoke); `Forwards` is gpubox ui's, kept open between calls (M4b ruling 33)."""

from __future__ import annotations

import collections
import contextlib
import queue
import re
import subprocess  # noqa: S404  kubectl, argv only, never a shell
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gpubox.errors import GpuboxError
from gpubox.escape import cut
from gpubox.targets.aws_session import scrub
from gpubox.targets.eks.kube import kube_env, pin, reach, shown_context
from gpubox.targets.eks.render import SERVE_PORT

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from gpubox.targets.eks.kube import Kube

LINE = re.compile(r"Forwarding from 127\.0\.0\.1:(\d+) -> \d+")
_TAIL = 20  # kubectl's last lines an error quotes
IDLE_S = 300  # gpubox ui closes a forward unused this long
SWEEP_S = 30  # and looks for one this often


def parse_port(line: str) -> int | None:
    """The local port of kubectl's `Forwarding from 127.0.0.1:<port> -> <port>` line; None for any other line."""
    m = LINE.fullmatch(line.strip())
    return int(m[1]) if m else None


def _read(out, found: queue.Queue, tail: collections.deque) -> None:
    """Every line kubectl writes, to its end: the first port goes to `found`, then None once kubectl has exited. It
    keeps reading, so its "Handling connection" lines never fill the pipe (review M6)."""
    for raw in iter(out.readline, b""):
        line = raw.decode(errors="replace")
        tail.append(line.strip())
        if (port := parse_port(line)) is not None:
            found.put(port)
    found.put(None)


def argv(kube: Kube, service: str, port: int = SERVE_PORT) -> list[str]:
    """kubectl's argv: the Serve port only, on 127.0.0.1 only, to a free local port. `service`: a Service's name, or
    an SGLang deployment's pod/<name>-0 (render.sglang_target), its pod 0, which alone serves HTTP."""
    if port != SERVE_PORT:
        raise ValueError(f"gpubox forwards only the Serve port {SERVE_PORT}")
    target = service if service.startswith("pod/") else f"svc/{service}"
    return kube.argv("port-forward", "--address", "127.0.0.1", "--pod-running-timeout", "30s", target, f":{port}")


@dataclass
class _Open:
    """One running `kubectl port-forward`: its child, the thread draining its output, its local port, when it was last
    used (time.monotonic), and how many calls hold it now (the idle sweep leaves a held one)."""

    child: subprocess.Popen
    reader: threading.Thread
    port: int = 0
    used: float = field(default_factory=time.monotonic)
    calls: int = 0


def _start(kube: Kube, service: str, port: int = SERVE_PORT, timeout_s: float = 45) -> _Open:
    """kubectl forwarding a free 127.0.0.1 port to `service`'s Serve port, once it has printed that port; stopped
    again when it doesn't (port-forward-failed, in kubectl's own words)."""
    args = argv(kube, service, port)
    reach(kube.context)
    try:  # stderr into stdout: one pipe, drained by one thread
        child = subprocess.Popen(  # noqa: S603  argv, never a shell
            args, env=kube_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
    except FileNotFoundError:
        raise GpuboxError(
            "preflight", "kubectl-missing", "kubectl is not on PATH", "install kubectl and put it on PATH"
        ) from None
    found, tail = queue.Queue(), collections.deque(maxlen=_TAIL)
    reader = threading.Thread(target=_read, args=(child.stdout, found, tail), daemon=True)
    reader.start()
    opened = _Open(child, reader)
    try:
        local, why = found.get(timeout=timeout_s), "exited first"
    except queue.Empty:
        local, why = None, f"printed no forwarding port in {timeout_s:g}s"
    if local is None:
        _end(opened)
        raise GpuboxError(
            "preflight",
            "port-forward-failed",
            f"kubectl port-forward of {service} {why}: {cut(scrub(' '.join(tail)), 300)}",
            f"check the Service: kubectl --context {shown_context(kube.context)} get svc {service} -n {kube.namespace}",
        )
    opened.port = local
    return opened


def _end(opened: _Open) -> None:
    opened.child.terminate()
    opened.child.wait()
    opened.reader.join(5)  # kubectl's end ends the pipe, so the reader's loop
    if opened.child.stdout is not None:
        opened.child.stdout.close()


@contextlib.contextmanager
def forward(kube: Kube, service: str, *, port: int = SERVE_PORT, timeout_s: float = 45) -> Generator[int, None, None]:
    """Forward a free 127.0.0.1 port to `service`'s Serve port and yield it; kubectl stops when the block ends.
    `timeout_s` outlasts kubectl's own --pod-running-timeout, so its clearer words win. A SIGKILLed gpubox leaves
    kubectl forwarding on 127.0.0.1 (no PR_SET_PDEATHSIG: preexec_fn isn't safe in gpubox ui's threads)."""
    opened = _start(kube, service, port, timeout_s)
    try:
        yield opened.port
    finally:
        _end(opened)


class Forwards:
    """gpubox ui's forwards (M4b ruling 33): one `kubectl port-forward` per (context, namespace, Serve Service),
    opened on first use and reused while its kubectl runs. Every use pins the context first (kube.pin). A forward
    unused for IDLE_S that no call holds is closed by a sweep; close() ends them all (gpubox ui's exit). One key opens
    at a time, and the others don't wait for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: dict[tuple[str, str, str], _Open] = {}
        self._gates: dict[tuple[str, str, str], threading.Lock] = {}
        self._closed = threading.Event()
        self._sweeper: threading.Thread | None = None

    def port(self, kube: Kube, service: str, header: dict) -> int:
        """The local port of a running forward to `service`, after the pin to the ledger `header`'s cluster
        (identity-mismatch: nothing opens)."""
        pin(kube.context, header)
        key = (kube.context, kube.namespace, service)
        while True:
            with self._lock:
                self._refuse_closed()
                gate = self._gates.setdefault(key, threading.Lock())
                if self._sweeper is None:
                    self._sweeper = threading.Thread(target=self._sweep, name="gpubox-forwards", daemon=True)
                    self._sweeper.start()
            with gate:
                if self._gates.get(key) is gate:  # else idle() pruned it before we took it: take the new one
                    return self._open_under(kube, service, key)

    def _open_under(self, kube: Kube, service: str, key: tuple[str, str, str]) -> int:
        """port()'s reuse or open, with the key's gate held."""
        with self._lock:
            old = self._open.pop(key, None)
            if old is not None and old.child.poll() is None:
                self._open[key], old.used = old, time.monotonic()
                return old.port
        if old is not None:
            _end(old)  # its kubectl exited: the pipe and the reader are still to free
        opened = _start(kube, service)
        with self._lock:
            if self._closed.is_set():  # close() ran while kubectl started
                _end(opened)
                self._refuse_closed()
            self._open[key] = opened
        return opened.port

    def hold(self, kube: Kube, service: str) -> Callable[[], None]:
        """Count a call in flight on the forward to `service`, so the sweep leaves it (a stream outlives IDLE_S); the
        function returned ends the hold, once the call's answer is over."""
        with self._lock:
            opened = self._open.get((kube.context, kube.namespace, service))
            if opened is not None:
                opened.calls += 1
        done = threading.Event()

        def release() -> None:
            if opened is not None and not done.is_set():
                done.set()
                with self._lock:
                    opened.calls -= 1
                    opened.used = time.monotonic()

        return release

    def drop(self, kube: Kube, service: str, *, unheld: bool = False) -> None:
        """End the forward to `service`, if one is open, so the next port() opens another. `unheld`: only when no call
        holds it (a refused connect must not cut another call's stream)."""
        key = (kube.context, kube.namespace, service)
        with self._lock:
            opened = self._open.get(key)
            if opened is None or (unheld and opened.calls):
                return
            del self._open[key]
        _end(opened)

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            opened, self._open = list(self._open.values()), {}
        for o in opened:
            _end(o)

    def idle(self, now: float | None = None) -> None:
        """End every forward unused for IDLE_S that no call holds (the sweep's step)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            gone = [k for k, o in self._open.items() if not o.calls and now - o.used >= IDLE_S]
            ended = [self._open.pop(k) for k in gone]
            for k in [k for k, g in self._gates.items() if k not in self._open and not g.locked()]:
                del self._gates[k]  # port() checks that its gate is still the key's
        for o in ended:
            _end(o)

    def _sweep(self) -> None:
        while not self._closed.wait(SWEEP_S):
            self.idle()

    def _refuse_closed(self) -> None:
        if self._closed.is_set():
            raise GpuboxError("invoke", "unreachable", "gpubox ui is shutting down", "start gpubox ui again")

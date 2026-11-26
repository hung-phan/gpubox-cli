"""`gpubox logs` of an EKS deployment (M4b ruling 32): the pods' container logs, read with the person's own `kubectl
logs` under the ledger's context, pinned to its cluster, as SageMaker's entries ({ts, source, message}, redacted), so
the CLI's printer, `--request-id` and the UI's logs view read them unchanged. Render sets RAY_LOG_TO_STDERR=1, so the
replicas' prints reach the streams, and Ray's own records with them: those carry a `(component)` after Ray's header,
and are dropped. No AWS call and no write."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone

from gpubox.errors import GpuboxError, redact
from gpubox.events import now_ts
from gpubox.targets.eks import render
from gpubox.targets.sagemaker.logs import advance

POLL_S = 5.0  # --follow's poll
OVERLAP_MS = 5_000  # kubectl's --since-time keeps whole seconds, so the next read starts a little before the last line
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # Ray colours the prints it forwards to the driver (the submitter)
STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?Z (.*)\Z", re.DOTALL)  # kubectl's --timestamps
# Ray's own records on the streams: the Python form (ray_constants.LOGGER_FORMAT_STDERR) and the C++ one (the raylet's)
COMPONENT = (
    re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}\t[A-Z]+ \(([\w.:-]{1,200})\) "),
    re.compile(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} [A-Z] \d+ \d+\] \(([\w.:-]{1,200})\) "),
)
# the containers gpubox logs reads; a training run's submitter prints the driver's log, its workers' prints too
SOURCES = {
    "ray-head": "head",
    "ray-worker": "worker",
    render.SUBMITTER: "driver",
    render.FETCHER: "weights",
    render.DATA_FETCHER: "data",
    render.RUN_FETCHER: "run",
}
# The cause is scrubbed (kube.classify), so a gpubox-* name reads <name>: any quoted name, not a DNS-1123 one
_Q = r'"[^"]{1,253}"'
# kubectl's own words for a pod deleted since the listing and a container not started yet: no lines, and nothing
# to say either, as fetch's own contract states. Saying "restarted" here would name a restart that never
# happened: the k3d doctor test reads a pod that does not exist and expects no entry (2026-11-23).
GONE = re.compile(rf"\(NotFound\): pods {_Q} not found|container {_Q} in pod {_Q} is waiting to start")
# The one case that earns gone_note: a dead run whose log the kubelet has already dropped.
DEAD_LOG_GONE = re.compile(rf"previous terminated container {_Q} in pod {_Q} not found")
STALE = (
    "this deployment's pods predate RAY_LOG_TO_STDERR, so the replicas' prints aren't on their streams: redeploy "
    "(gpubox deploy; it builds a new cluster) to see them here"
)


PREVIOUS_LINES = 200  # the end of a dead run, which is where it says why it died; unwindowed, so bounded by lines


def window_args(previous: bool, since_ms: int) -> list[str]:
    """How much of one container's log to ask for (pure): the time window for a running container, and for a dead
    one its last lines instead.

    A dead run ended before the window starts, by definition, so windowing it hides exactly what is being looked
    for. With the default `--since 1h` a person saw nothing of the run that died and read the live pod's retry noise
    instead, and the reason was gone by the time they looked (2026-11-17, about $70 of p4d time). `take` is given
    since_ms 0 for the same read, since it filters by time again."""
    return [f"--tail={PREVIOUS_LINES}"] if previous else [f"--since-time={since_arg(since_ms)}"]


def gone_note(pod: str, container: str, since_ms: int) -> dict:
    """The entry that stands in for a dead run whose log the kubelet already removed (pure). It is stamped at the
    window's start so it sorts first, and it names the one place the reason still lives: the container's status,
    which `gpubox status` reads (sglang.restarted carries it)."""
    return {
        "ts": now_ts(datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc)),
        "ms": since_ms,
        "source": SOURCES.get(container, container),
        "message": (
            f"gpubox: {pod} restarted, and the log of the run that died is already gone (the kubelet keeps one). "
            "gpubox status names how it ended"
        ),
        "component": None,
        "key": f"{pod}/{container}/gone",
    }


def parse(line: str, pod: str, container: str) -> dict | None:
    """One `kubectl logs --timestamps` line as an entry with its epoch `ms` and Ray's `component` (None for every line
    Ray's own headers don't start), or None for a line with no timestamp (pure). `pod` makes a line read twice (a
    follow's overlap) one key; a submitter's lines are keyed by their text alone.
    shortcut: a run that prints one exact line twice shows it once; key by position if that matters."""
    if not (m := STAMP.match(line.rstrip("\r\n"))):
        return None
    when = datetime.fromisoformat(m[1] + "." + (m[2] or "0").ljust(6, "0")[:6]).replace(tzinfo=timezone.utc)
    text = ANSI.sub("", m[3]).rstrip()
    found = next((c for p in COMPONENT if (c := p.match(text))), None)
    return {
        "ts": now_ts(when),
        "ms": int(when.timestamp() * 1000),
        "source": SOURCES.get(container, container),
        "message": redact(text),
        "component": found[1] if found else None,
        # a run's submitter prints the job's whole log again on each try (a restart, a retried pod): one key a text
        "key": f"{container}/{text}" if container == render.SUBMITTER else f"{pod}/{container}/{line}",
    }


def _started(status: dict) -> bool:
    return any(k in (status.get("state") or {}) for k in ("running", "terminated")) or "terminated" in (
        status.get("lastState") or {}
    )


def _failed(status: dict) -> bool:
    return any(((status.get(k) or {}).get("terminated") or {}).get("exitCode", 0) != 0 for k in ("state", "lastState"))


def reads(pod: dict) -> list[tuple[str, bool]]:
    """The (container, previous) reads of one pod (pure): its Ray container once it started, an SGLang deployment's
    sglang container (the adapter's and SGLang's own lines), and its previous run after a restart; the weights fetch
    only where it failed."""
    st = pod.get("status") or {}
    out = []
    for s in st.get("containerStatuses") or []:
        # audit 2026-11-17: an SGLang timeout's fix text sends the person here for the adapter's and SGLang's lines
        if s.get("name") in {"ray-head", "ray-worker", "sglang", render.SUBMITTER} and _started(s):
            out += [(s["name"], False), *([(s["name"], True)] if s.get("restartCount") else [])]
    for s in st.get("initContainerStatuses") or []:
        copies = s.get("name") in {render.FETCHER, render.DATA_FETCHER, render.RUN_FETCHER} or str(
            s.get("name")
        ).startswith(render.EXTRA_FETCHER)
        if copies and _failed(s):
            out += [(s["name"], False), *([(s["name"], True)] if s.get("restartCount") else [])]
    return out


def since_arg(ms: int) -> str:
    """kubectl's --since-time, in whole seconds, rounded down (pure)."""
    return datetime.fromtimestamp(ms // 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stale(pods: list[dict]) -> bool:
    """Whether a Ray container of `pods` lacks RAY_LOG_TO_STDERR: rendered before ruling 32 (pure)."""
    return any(
        c.get("name") in {"ray-head", "ray-worker"}
        and "RAY_LOG_TO_STDERR" not in {e.get("name") for e in c.get("env") or []}
        for p in pods
        for c in (p.get("spec") or {}).get("containers") or []
    )


def notes(pods: list[dict]) -> list[dict]:
    """gpubox's own line for pods that predate the log env (stale), else none (pure but for the clock)."""
    return [{"ts": now_ts(), "source": "gpubox", "message": STALE}] if stale(pods) else []


def fetch(kube, pods: list[dict], since_ms: int, seen: dict[str, int], until_ms: int | None = None) -> list[dict]:
    """The new entries of `pods` (the deployment's), from since_ms (to until_ms when given), oldest first, Ray's own
    dropped; `seen` (key -> ms) dedupes. A pod that went away or hasn't started a container has no lines.
    shortcut: each read is held in memory whole (kube.run), as SageMaker's fetch sorts its window; pass
    --limit-bytes if a chatty app's hour gets too big."""
    out: list[dict] = []
    for pod in pods:
        name = pod["metadata"]["name"]
        for container, previous in reads(pod):
            try:
                text = kube.run(
                    "logs",
                    "--timestamps",
                    *window_args(previous, since_ms),
                    f"--container={container}",
                    *(["--previous"] if previous else []),
                    f"pod/{name}",
                )
            except GpuboxError as e:
                if e.code == "kubectl-failed" and DEAD_LOG_GONE.search(e.cause):
                    # say so: kubelet keeps one dead container, so after a second restart this is all a person gets,
                    # and silence here reads as "nothing went wrong" (2026-11-17)
                    out.append(gone_note(name, container, since_ms))
                    continue
                if e.code == "kubectl-failed" and GONE.search(e.cause):
                    continue  # no pod, or no container yet: no lines and nothing happened
                raise
            out += take(text.decode(errors="replace"), name, container, 0 if previous else since_ms, seen, until_ms)
    return sorted(out, key=lambda e: e["ms"])


def take(
    text: str, pod: str, container: str, since_ms: int, seen: dict[str, int], until_ms: int | None = None
) -> list[dict]:
    """One read's new entries (pure): its timestamped lines in [since_ms, until_ms], but Ray's own (a `component`) and
    those already in `seen`, which the rest are added to."""
    out = []
    for line in text.splitlines():
        e = parse(line, pod, container)
        if e is None or e["component"] or e["key"] in seen or e["ms"] < since_ms:
            continue
        if until_ms is not None and e["ms"] > until_ms:
            continue
        seen[e["key"]] = e["ms"]
        out.append(e)
    return out


def entries(kube, dep: str, since_ms: int, *, follow: bool, until_ms: int | None = None, poll_s: float = POLL_S):
    """Yield the entries ({ts, source, message}); with follow, poll every poll_s from OVERLAP_MS before the last line.
    After the first read, a gpubox line says so when the pods predate RAY_LOG_TO_STDERR (stale)."""
    seen: dict[str, int] = {}
    cursor, told = since_ms, False
    while True:
        pods = kube.items("pods", f"gpubox/deployment={dep}")
        batch = fetch(kube, pods, cursor, seen, until_ms)
        yield from ({k: e[k] for k in ("ts", "source", "message")} for e in batch)
        if not told:
            yield from notes(pods)
        told = True
        if not follow:
            return
        cursor = advance(cursor, batch, seen, OVERLAP_MS)
        time.sleep(poll_s)


def read(dep: str, start_at, *, follow: bool, until=None, profile: str | None = None):
    """`gpubox logs` on EKS, with SageMaker's reader's signature (`profile` unused: no AWS call)."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.eks.kube import Kube, pin

    del profile
    header = Ledger(state.ledger_path(dep)).replay().header
    if header is None:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has nothing in the cluster yet", "run gpubox deploy")
    kube = Kube(header["context"], header["namespace"])
    pin(kube.context, header)
    until_ms = int(until.timestamp() * 1000) if until is not None else None
    yield from entries(kube, dep, int(start_at.timestamp() * 1000), follow=follow, until_ms=until_ms)

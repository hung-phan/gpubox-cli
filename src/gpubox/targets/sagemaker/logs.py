"""CloudWatch logs for one deployment: the endpoint's and the inference component's log groups (part 2 S6), or a
training run's job streams in the shared training group (M1c Task 9)."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING

from botocore.exceptions import BotoCoreError, ClientError

from gpubox.errors import redact
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.render import ResourceNames

if TYPE_CHECKING:
    from collections.abc import Callable

# Engine-fatal lines: a start that prints one won't succeed on a retry, and AWS's vLLM image restarts the server under
# standard-supervisor, which keeps the IC Creating until its startup timeout (M0 (f)). The messages are the pinned
# engines' own: vLLM 0.31.1 (v1/core/kv_cache_utils.py, config/model.py, config/vllm.py, v1/engine/utils.py; torch's
# CUDA allocator) and TEI v1.9.4 (router/src/lib.rs, printed by anyhow from main). A Ray app's load-failed isn't fatal:
# the copy serves 500 load-failed with the cause instead.
FATAL = (
    re.compile(r"CUDA out of memory|torch\.OutOfMemoryError"),
    re.compile(r"No available memory for the cache blocks"),
    re.compile(r"KV cache is needed, which is larger than the available KV cache memory"),
    re.compile(r"max_model_len \(\d+\) is greater than the derived max_model_len"),
    re.compile(r"is not supported for the current GPU|is not supported for quantization method"),
    re.compile(r"Engine core initialization failed"),
)  # TEI's start failures ("Error: ...") are ENGINE_FATAL["tei"]'s (S2: a TEI deployment always passes engine="tei")
TRACEBACK_END = re.compile(r"\w+(?:\.\w+)*(?:Error|Exception): ")  # a traceback's last line, from its start
# Fatal at their first line, per engine (Task 10 review I3, I5). TEI v1.9.4's main returns anyhow's error, printed
# once as "Error: <context>" before the container exits and restarts (router/src/lib.rs: "Could not download model
# artifacts", M0 (f)'s loop; "`default-prompt-name` is set to ..."; the pooling and config.json contexts). Ray Serve
# 2.59's controller logs an app it can't build once and keeps running, so it never repeats
# (python/ray/serve/_private/application_state.py:901, :909, :914, :919); the Ray image's entrypoint exits with "ERROR:
# serve run exited immediately" or "ERROR: No Ray Serve application found" (scripts/docker/ray/sagemaker_entrypoint.sh).
# A panic in TEI's main (Task 13 review I1: an expect in router/src/lib.rs, a repo without tokenizer.json say) prints
# raw to stderr, never as JSON, as "thread 'main' (<id>) panicked at <file>:<line>:<col>:" (the id since Rust 1.89),
# with its message on the next line, and the process exits (docs/spikes/te/tei-panic-cpu.log). Main only: a worker's
# panic reaches main as an `Error:` line, or is survived.
TEI_PANIC = re.compile(r"thread 'main' (?:\(\d{1,10}\) )?panicked at ")
NEXT_LINE = (TEI_PANIC,)  # the rules whose message is the next line the watch read
ENGINE_FATAL = {
    "tei": (re.compile(r"Error: "), TEI_PANIC),  # matched at the line's start: TEI prints them only when it exits
    "ray": (
        re.compile(
            r".{0,300}?((?:Deploying app '[^']{1,100}' failed with exception:|Runtime env setup for app "
            r"'[^']{1,100}' failed|Unexpected error occurred while deploying application).*)"
        ),
        re.compile(r"ERROR: (?:serve run exited immediately|No Ray Serve application found)"),
    ),
    "sglang": (
        re.compile(r"gpubox-sglang: sglang serve exited"),  # the adapter's, when sglang serve ends (M6)
        # NCCL's, when a process group's buffers don't fit the GPU: a later collective fails ("no transport for send
        # peer"), the VAE decode's 11 minutes into a job (the human's trial 2026-10-24); after NCCL's host:pid:tid [rank] file:line
        re.compile(r".{0,300}?(NCCL WARN Cuda failure 2 '?out of memory.*)"),
    ),
}
# Each container start prints one of these first (spike R's Ray entrypoint; spike V's vLLM supervisor, which
# gpubox's STANDARD_AUTO_INSTALL_REQ=false makes print it): a repeated traceback after a new one is a restart.
START_LINES = (
    "Starting Ray Serve for SageMaker...",
    "standard_supervisor.py:161: Automatic requirements installation disabled",
    "gpubox-sglang: starting sglang serve",  # gpubox's SGLang adapter (sglang_adapter/adapter.py)
)
COLOR = r"(?:#033|\x1b)\[[0-9;]{0,8}m"  # an ANSI color code; CloudWatch keeps ESC as "#033" (spike R's Ray lines)
# A process's own prefix on its lines, "(EngineCore pid=92) " (spike V) or "#033[36m(ServeReplica:app:Probe
# pid=425)#033[0m " (spike R): a restart has a new pid, so a crash loop's lines are counted per process, without it.
# Bounded, on a line of at most LINE_MAX characters.
PROCESS_PREFIX = re.compile(rf"(?:{COLOR})?\(([^()]{{1,200}}? pid=\d{{1,10}})[^()]{{0,100}}\)(?:{COLOR})? ")
REPEATS = 3  # the same traceback's last line in this many process starts: a crash loop
LINE_MAX = 500  # the characters of a line the watch reads: no pattern runs over a long one
KEEP = 2000  # the newest lines the watch holds while an IC starts
OVERLAP_MS = 30_000  # CloudWatch indexes late (lines' overlap_ms)
WATCH_S = 60  # how often apply's IC wait reads the new lines


def _bare(line: str) -> tuple[str, str]:
    """A line's process (its prefix's name and pid, or "") and the line without the prefix."""
    m = PROCESS_PREFIX.match(line)
    return (m.group(1), line[m.end() :]) if m else ("", line)


def fatal_line(lines: list[str], engine: str = "") -> str | None:
    """The first engine-fatal line (FATAL, then the engine's own ENGINE_FATAL), or a traceback's last line seen in
    REPEATS process starts (review M7: a new container's START_LINES, or a new pid; one process logging it again and
    again isn't a crash loop). Each line read up to LINE_MAX characters, and named without its process prefix."""
    split = [_bare(line.strip()[:LINE_MAX]) for line in lines]
    for _, line in split:
        if any(p.search(line) for p in FATAL):
            return line
    for i, (_, line) in enumerate(split):
        m = next((m for p in ENGINE_FATAL.get(engine, ()) if (m := p.match(line))), None)
        if m is not None:
            text = m.group(1) if m.re.groups else line  # Ray's message, without its logger's level and time
            if m.re in NEXT_LINE:  # a panic's location, then its message
                said = next((x for _, x in split[i + 1 :] if x), "")
                return f"{text} {said}" if said else text
            end = next((x for _, x in split[i + 1 :] if TRACEBACK_END.match(x)), "")
            return f"{text} {end}" if end and text.endswith(":") else text
    starts, seen = 0, {}
    for proc, line in split:
        if any(s in line for s in START_LINES):
            starts += 1
        elif TRACEBACK_END.match(line):
            seen.setdefault(line, set()).add((starts, proc))
            if len(seen[line]) >= REPEATS:
                return line
    return None


class StartWatch:
    """An IC's new log lines while it starts (preflight R10): apply reads them with its own session (fetch from
    `cursor`, deduped by `seen`) when `due`, and stops at the first fatal_line instead of billing a crash loop until
    the startup timeout. Pure but for the clock."""

    def __init__(
        self, since_ms: int, *, engine: str = "", every_s: float = WATCH_S, now: Callable[[], float] = time.monotonic
    ):
        self.cursor, self.seen, self.kept, self.every_s, self.now = since_ms, {}, [], every_s, now
        self.engine = engine  # the plan's engine family: its own fatal lines (ENGINE_FATAL)
        self.last = now()

    def due(self) -> bool:
        if self.now() - self.last < self.every_s:
            return False
        self.last = self.now()
        return True

    def add(self, batch: list[dict]) -> str | None:
        """Take fetch's new lines; the fatal line among the newest KEEP, if any."""
        self.kept = [*self.kept, *(str(x["message"])[:LINE_MAX] for x in batch)][-KEEP:]
        self.cursor = advance(self.cursor, batch, self.seen, OVERLAP_MS)
        return fatal_line(self.kept, self.engine)


def started_since(streams: list[dict], since_ms: int) -> bool:
    """Whether any stream was created at or after `since_ms` (pure, T0-tested). A redeployed IC keeps its name and
    its log group, so the old IC's streams mustn't count as this container starting."""
    return any(s.get("creationTime", 0) >= since_ms for s in streams)


def stream_started(aws, group: str, since_ms: int = 0) -> bool:
    """Whether the group has a log stream created at or after `since_ms` (epoch ms; 0: any stream)."""
    try:
        for page in aws.client("logs").get_paginator("describe_log_streams").paginate(logGroupName=group):
            if started_since(page["logStreams"], since_ms):
                return True
        return False
    except ClientError as e:
        if e.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            return False
        raise


STREAMS_PER_GROUP = 3  # the IC group has a stream per copy and instance; the newest few hold the failure


def newest(events: list[dict], lines: int) -> list[str]:
    """The newest `lines` messages across streams and groups, printed oldest first (pure, T0-tested)."""
    ordered = sorted(events, key=lambda e: (e["timestamp"], e.get("ingestionTime", 0)))
    return [e["message"].rstrip() for e in ordered[-lines:]] if lines > 0 else []


def tail_text(events: list[dict], lines: int) -> str:
    """The newest lines as one text, redacted (secrets) and scrubbed (ARNs, URLs, gpubox-* and bucket names, account
    IDs), since a logs_tail reaches `failed` events (spec 6). Pure, T0-tested."""
    return scrub(redact("\n".join(newest(events, lines))))


def tail(aws, dep: str, lines: int = 50) -> str:
    """The NEWEST lines for an error's logs_tail (tail_text). FilterLogEvents reads forward from the oldest event, so its
    `limit` returns a group's first lines, not its last; GetLogEvents with startFromHead=False returns each stream's
    last `lines` instead. Missing or unreadable groups are skipped: the tail never replaces the failure it explains."""
    logs, found = aws.client("logs"), []
    for _, group in groups_of(dep, made_of(dep)):
        try:
            streams = logs.describe_log_streams(
                logGroupName=group, orderBy="LastEventTime", descending=True, limit=STREAMS_PER_GROUP
            )["logStreams"]
            for s in streams:
                found += logs.get_log_events(
                    logGroupName=group, logStreamName=s["logStreamName"], limit=lines, startFromHead=False
                )["events"]
        except (ClientError, BotoCoreError):
            continue
    return tail_text(found, lines)


def new_lines(source: str, events: list[dict], seen: dict[str, int]) -> list[dict]:
    """FilterLogEvents' events (or stream_event's) as lines `{ms, source, message}`, each redacted, skipping any
    eventId already in `seen` (eventId -> timestamp), which they're added to (pure, T0-tested)."""
    out = []
    for e in events:
        if e["eventId"] not in seen:
            seen[e["eventId"]] = e["timestamp"]
            out.append({"ms": e["timestamp"], "source": source, "message": redact(e["message"].rstrip())})
    return out


def advance(cursor: int, batch: list[dict], seen: dict[str, int], overlap_ms: int) -> int:
    """The next startTime (pure, T0-tested): `overlap_ms` before the newest line, since CloudWatch indexes late, and
    never back past `cursor`. The eventIds behind it can't come back, so `seen` forgets them."""
    if batch:
        cursor = max(cursor, batch[-1]["ms"] - overlap_ms)
    for k in [k for k, ms in seen.items() if ms < cursor]:
        del seen[k]
    return cursor


def window(start_ms: int, end_ms: int | None = None) -> dict:
    """FilterLogEvents' time range (pure, T0-tested): from start_ms, and up to end_ms when given (both epoch ms,
    inclusive: `gpubox logs --request-id` reads one call's window)."""
    return {"startTime": start_ms, **({"endTime": end_ms} if end_ms is not None else {})}


def sources(dep: str) -> list[tuple[str, str, str | None]]:
    """What `gpubox logs` reads, as (source, log group, stream prefix): a training run's every live job's streams
    (`<job>/`) in the shared training group, else the endpoint's and the IC's groups, whole (prefix None)."""
    from gpubox import state
    from gpubox.config import TargetName
    from gpubox.ledger import Ledger

    st = Ledger(state.ledger_path(dep)).replay()
    if (st.header or {}).get("target") == TargetName.SAGEMAKER_TRAINING:
        from gpubox.targets.sagemaker.train import LOG_GROUP

        return [("train", LOG_GROUP, f"{r.name}/") for r in st.live() if r.resource_kind == "training-job"]
    return [(source, group, None) for source, group in groups_of(dep, {(r.resource_kind, r.name) for r in st.live()})]


def made_of(dep: str) -> set[tuple[str, str]]:
    """The (kind, name) pairs the deployment's ledger holds."""
    from gpubox import state
    from gpubox.ledger import Ledger

    return {(r.resource_kind, r.name) for r in Ledger(state.ledger_path(dep)).replay().live()}


def groups_of(dep: str, made: set[tuple[str, str]]) -> list[tuple[str, str]]:
    """(source, log group): the endpoint's, then the IC's (pure). Part D: a [models] deployment's endpoint and each
    slot's IC, `ic` for the main model's and `ic-m<slot>` for the others'."""
    slots = render.live_slots(dep, made)
    endpoint, ic = ResourceNames.of(dep, slots[0]).log_groups
    return [
        ("endpoint", endpoint),
        ("ic", ic),
        *((f"ic-m{s}", ResourceNames.of(dep, s).log_groups[1]) for s in slots[1:]),
    ]


def stream_event(stream: str, e: dict) -> dict:
    """A GetLogEvents event with the eventId it lacks, for new_lines (pure): its stream, times and message, so one
    event read twice (a follow's overlap) is one line.
    shortcut: two identical lines one stream logs in the same millisecond and ingests together merge into one
    (GetLogEvents has no eventId); key on the event's place in its page if a job's output needs every repeat."""
    return {**e, "eventId": f"{stream}:{e['timestamp']}:{e.get('ingestionTime')}:{e['message']}"}


def _filtered(logs, group: str, w: dict):
    """FilterLogEvents' pages of a whole group (an endpoint's own)."""
    kw = {"logGroupName": group, **w}
    while True:
        page = logs.filter_log_events(**kw)
        yield page["events"]
        if not page.get("nextToken"):
            return
        kw["nextToken"] = page["nextToken"]


def _streamed(logs, group: str, prefix: str, w: dict):
    """GetLogEvents' pages of each stream under `prefix`, oldest first, until nextForwardToken repeats. In the shared
    training group gpubox reads only its own gpubox-* streams: there is no FilterLogEvents on it (R18)."""
    for listed in logs.get_paginator("describe_log_streams").paginate(logGroupName=group, logStreamNamePrefix=prefix):
        for s in listed["logStreams"]:
            kw = {"logGroupName": group, "logStreamName": s["logStreamName"], "startFromHead": True, **w}
            try:  # each stream on its own: one deleted since the listing (a down) leaves the others to read
                while True:
                    page = logs.get_log_events(**kw)
                    yield [stream_event(s["logStreamName"], e) for e in page["events"]]
                    if page.get("nextForwardToken") in {None, kw.get("nextToken")}:
                        break
                    kw["nextToken"] = page["nextForwardToken"]
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
                    raise


def fetch(aws, dep: str, start_ms: int, seen: dict[str, int], end_ms: int | None = None) -> list[dict]:
    """New lines from the deployment's sources since start_ms (up to end_ms when given), oldest first, each redacted.
    `seen` dedupes by eventId. A group that doesn't exist yet (no container has started) has no lines."""
    logs, out = aws.client("logs"), []
    for source, group, prefix in sources(dep):
        w = window(start_ms, end_ms)
        try:
            for events in _filtered(logs, group, w) if prefix is None else _streamed(logs, group, prefix, w):
                out += new_lines(source, events, seen)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "ResourceNotFoundException":
                raise
    return sorted(out, key=lambda x: x["ms"])


def lines(
    aws,
    dep: str,
    since_ms: int,
    *,
    follow: bool,
    poll_s: float = 5.0,
    overlap_ms: int = 30_000,
    until_ms: int | None = None,
):
    """Yield log lines; with follow, keep polling (with a cursor overlap, since CloudWatch indexes late). `until_ms`
    (no follow): stop at that time."""
    seen: dict[str, int] = {}
    cursor = since_ms
    while True:
        batch = fetch(aws, dep, cursor, seen, until_ms)
        yield from batch
        if not follow:
            return
        cursor = advance(cursor, batch, seen, overlap_ms)
        time.sleep(poll_s)


def read(dep: str, since, *, follow: bool, profile: str | None = None, until=None):
    """`gpubox logs`, from the ledger's account and region (read-only): `entries` for this deployment's session.
    `until` (a datetime, with follow off) ends the window, as `gpubox logs --request-id` reads one call's."""
    from gpubox import state
    from gpubox.config import UserConfig
    from gpubox.errors import GpuboxError
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.aws import connect, pin

    header = Ledger(state.ledger_path(dep)).replay().header
    if header is None:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has nothing in the cloud yet", "run gpubox deploy")
    aws = connect(UserConfig.load(), region=header["region"], deployment=dep, write=False, profile=profile)
    pin(aws, header["account"], header["region"])
    until_ms = int(until.timestamp() * 1000) if until is not None else None
    yield from entries(aws, dep, int(since.timestamp() * 1000), follow=follow, until_ms=until_ms)


def entries(aws, dep: str, since_ms: int, *, follow: bool, until_ms: int | None = None):
    """What `gpubox logs` prints: the lines as {ts, source, message}."""
    from datetime import datetime, timezone

    from gpubox.events import now_ts
    from gpubox.targets.aws_session import reads

    with reads("read this deployment's CloudWatch logs"):  # a denied read is preflight, not a bug
        for line in lines(aws, dep, since_ms, follow=follow, until_ms=until_ms):
            yield {
                "ts": now_ts(datetime.fromtimestamp(line["ms"] / 1000, tz=timezone.utc)),
                "source": line["source"],
                "message": line["message"],
            }

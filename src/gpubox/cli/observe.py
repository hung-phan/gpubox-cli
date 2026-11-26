"""The read-only commands: ls, events, status and logs."""

from datetime import datetime, timezone
from typing import Annotated

import typer
from rich.table import Table
from rich.text import Text

from gpubox import (
    consent,
    ids,
    state,
    targets,
)
from gpubox.cli.base import Globals, Run, handle, print_json, with_globals
from gpubox.config import (
    TargetName,
)
from gpubox.errors import (
    GpuboxError,
    UsageError,
)
from gpubox.escape import printable, shown
from gpubox.events import (
    follow,
    now_ts,
    parse_since,
    read_events,
    render,
    until_terminal,
    validate_doc,
)
from gpubox.views import log_line, log_reader, ls_doc, no_lines_note, status_lines

# ---- wired in Part A ---------------------------------------------------------------------------------------


@with_globals
def ls_cmd(
    every: Annotated[
        bool,
        typer.Option("--all", help="Also list the deployments you took down (they stay for their receipt)."),
    ] = False,
    *,
    g: Globals,
) -> None:
    """List deployments (read-only); the ones you took down are counted, not listed, unless --all."""
    with handle(g, "ls"):
        doc = ls_doc(every=every)
        validate_doc("ls", doc)
        if g.json_out:
            print_json(doc)
            return
        # The ID is what every other command takes as -d, so it is the one column that must survive a narrow
        # terminal: min_width holds its full width and the rest ellipsise around it. At 80 columns the old table cut
        # the IDs themselves (measured 2026-11-22), leaving nothing to copy into the next command.
        rows = doc["deployments"]
        wide = max((len(d["id"]) for d in rows), default=2)
        state = max((len(d["state"]) for d in rows), default=5)  # the plain word, never the awaiting-approval tail
        table = Table(box=None)
        table.add_column("ID", no_wrap=True, min_width=wide)
        table.add_column("TARGET", overflow="ellipsis")
        table.add_column("APP", overflow="ellipsis")
        table.add_column("STATE", min_width=state, overflow="ellipsis")
        table.add_column("DIR", overflow="ellipsis")
        for d in doc["deployments"]:
            # Text cells, never markup (merge re-review N4): an app_dir is wherever the project was put (a cloned repo's
            # name included). Each escaped with shown() (merge re-review 2, nit b): two app dirs never print alike, a
            # typed \\u{XXXX} included
            waits = ", ".join(w["command"] for w in d.get("awaiting_approval", []))
            st = f"{d['state']} (waiting for approval: {waits})" if waits else d["state"]
            cells = (d["id"], d["target"], d.get("app", ""), st, d.get("app_dir", ""))
            table.add_row(*(Text(shown(str(c))) for c in cells))
        g.console().print(table)
        if n := doc.get("deleted_hidden"):
            g.console().print(f"{n} deployment{'' if n == 1 else 's'} you took down: gpubox ls --all lists them")


@with_globals
def events(
    follow_: Annotated[bool, typer.Option("--follow", help="Keep printing until a terminal phase.")] = False,
    since: Annotated[str | None, typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
    *,
    g: Globals,
) -> None:
    """Print the deployment's events (read-only)."""
    with handle(g, "events") as run:
        res = run.resolve(gated=False)
        start_at = parse_since(since) if since else None
        path = state.events_path(res.deployment)
        out = g.console()

        def idle() -> None:
            consent.expire_due(res.deployment)  # an expired plan ends the wait (spec 7.4, R7)
            consent.end_dead_apply(res.deployment)  # so does an apply killed outright (SIGKILL): one failed event

        stream = (
            follow(path, start_at, until=until_terminal(), on_idle=idle) if follow_ else read_events(path, start_at)
        )
        for e in stream:
            if g.json_out:
                print_json(e)
            else:
                out.print(render(e), markup=False)


@with_globals
def status(
    serving: Annotated[
        bool,
        typer.Option(
            "--serving",
            help="Also read vLLM's serving metrics (time to first token, inter-token latency, queue, KV cache) with "
            "one InvokeEndpoint request to a copy. The read is skipped unless a copy is serving (state serving, no "
            "apply running, its copy count steady when described again just before), but a release that races the "
            "read can still wake one. The request is traffic: polling with it keeps the copy from scaling to zero.",
        ),
    ] = False,
    *,
    g: Globals,
) -> None:
    """Deployment state (read-only; --serving also sends one request to a serving copy, which is traffic)."""
    with handle(g, "status") as run:
        res = run.resolve(gated=False)
        entry = state.get_deployment(res.deployment) or {}
        doc = targets.get(entry.get("target", TargetName.SAGEMAKER)).status(
            res.deployment, profile=g.profile, serving=serving
        )
        validate_doc("status", doc)
        if g.json_out:
            print_json(doc)
            return
        _print_status(g, doc)


def _print_status(g: Globals, doc: dict) -> None:
    """Plain `gpubox status`: status_lines, each one line of gpubox's own, escaped by Globals.say."""
    g.say(*status_lines(doc))


@with_globals
def logs(
    follow_: Annotated[bool, typer.Option("--follow", help="Keep printing new lines.")] = False,
    since: Annotated[str | None, typer.Option("--since", help="RFC 3339 time or a duration like 10m.")] = None,
    request_id: Annotated[
        str | None,
        typer.Option(
            "--request-id",
            help="The lines around one gpubox ui /r/ call: its x-request-id (gbx-...), from the reply or the error.",
        ),
    ] = None,
    *,
    g: Globals,
) -> None:
    """Container logs (read-only). The last hour unless --since says otherwise.

    On EKS, the pods' lines without Ray's own records, which stay in kubectl logs."""
    with handle(g, "logs") as run:
        if request_id is not None:
            _logs_of_call(run, request_id, follow=follow_, since=since)
            return
        res = run.resolve(gated=False)
        read = log_reader(res.deployment)
        start_at = parse_since(since or "1h")
        seen = 0
        for entry in read(res.deployment, start_at, follow=follow_, profile=g.profile):
            _print_log_entry(g, entry)
            seen += 1
        # An empty read printed nothing at all, so a person could not tell "no lines" from "the command did nothing"
        # (read by hand 2026-11-22, on a deployment taken down: its log groups went with the down). The note goes to
        # stderr, never stdout, so piping the lines to a file still gets only lines; --json stays a bare stream, as
        # gpubox events is.
        if not seen and not g.json_out:
            was = str((state.get_deployment(res.deployment) or {}).get("state") or "")
            g.console(stderr=True).print(no_lines_note(was), markup=False)


def _logs_of_call(run: Run, request_id: str, *, follow: bool, since: str | None) -> None:
    """`gpubox logs --request-id`: the call's line in gpubox ui's access log (its deployment and time), then that
    deployment's container lines (log_reader) from 5 s before the call to 5 s after it ended. A line that holds the ID
    itself is marked (a Ray app can log the InferenceId it receives); vLLM and TEI log IDs of their own, so their
    lines are matched by time."""
    from gpubox.ui.access_log import ACCESS_LOG_FILE, REQUEST_ID_RE, AccessLog

    g = run.g
    if follow or since:
        raise UsageError("--request-id reads the call's own time window: it takes neither --follow nor --since")
    if not REQUEST_ID_RE.fullmatch(request_id):
        raise UsageError(f"--request-id takes an ID like gbx-0123456789abcdef (x-request-id), not {shown(request_id)}")
    call = AccessLog(state.root()).find(request_id)
    if call is None or not ids.is_id(call.deployment):
        raise GpuboxError(
            "preflight",
            "unknown-request-id",
            f"gpubox ui's access log (~/.gpubox/{ACCESS_LOG_FILE}) has no call to a deployment with ID {request_id}",
            "check the ID (the reply's x-request-id header, or request_id in its error); the log keeps about 40 MB",
        )
    dep = call.deployment
    if g.deployment and g.deployment != dep:
        raise UsageError(f"request ID {request_id} is a call to {dep}, not to {shown(g.deployment)}")
    run.deployment = dep
    read = log_reader(dep)
    start, end = call.window()
    at = now_ts(datetime.fromtimestamp(float(call.t), tz=timezone.utc))
    doc = {
        "v": 1,
        "request_id": request_id,
        "deployment": dep,
        "route": call.route,
        "status": call.status,
        "ms": call.ms,
        "at": at,
        "from": now_ts(start),
        "to": now_ts(end),
    }
    if g.json_out:
        print_json(doc)
    else:
        g.say(
            f"{request_id}: {shown(call.route)} on {dep} answered {call.status} in {call.ms} ms at {at}; "
            f"{dep}'s lines from {doc['from']} to {doc['to']} follow, * marks a line that holds the ID (vLLM and TEI "
            "log IDs of their own: match theirs by time)",
            stderr=True,
        )
    for entry in read(dep, start, follow=False, profile=g.profile, until=end):
        _print_log_entry(g, entry, marked=request_id in entry["message"])


def _print_log_entry(g: Globals, entry: dict, marked: bool | None = None) -> None:
    """One `gpubox logs` line (logs.entries): to stdout as logged, with no markup or wrap; with --json, a {v, ...}
    line. `marked` (--request-id): whether the line holds the call's ID, as a leading `*` or `carries_request_id`."""
    if g.json_out:
        print_json({"v": 1, **entry, **({"carries_request_id": marked} if marked is not None else {})})
    else:  # the app's own output (the project's code): escaped, one line (merge re-review N3, R3)
        mark = "" if marked is None else ("* " if marked else "  ")
        typer.echo(printable(mark + log_line(entry)))


@with_globals
def forget(*, g: Globals) -> None:
    """Remove the records of deployments that are already gone (local only; it deletes nothing in your cloud).

    With -d, that one record; without it, every record already gone."""
    with handle(g, "forget"):
        # -d is the global option (base.GLOBAL_PARAMS), not one of this command's own: a second -d declared here is
        # the one Click drops, so the command read "" for every -d a person passed and swept the lot.
        dep = g.deployment or ""
        rows = state.load_index()["deployments"]
        held: list[str] = []  # records a sweep left alone because a plan of theirs is still filed
        if dep:
            row = rows.get(dep)
            if row is None:
                raise GpuboxError(
                    "preflight",
                    "forget-unknown",
                    f"no deployment {shown(dep)} is in the index, so there is no record to forget",
                    "run gpubox ls --all to see every record, taken-down ones included",
                )
            if bad := state.forgettable(dep, row):
                raise bad
            want = [dep]
        else:
            # the folders no record names go too: the human's complaint named the folder as well as the index
            # A record whose plan is still filed is not "already gone": forgetting it drops the plan the person is
            # about to approve, and the folder holds that filing. `gpubox ls` never hides such a deployment either
            # (views.ls keeps it whatever its state). Found in use: a sweep took an app that was `initialized` with
            # a deploy awaiting approval, and `plan` on its folder then failed bad-config. `-d <id>` still takes it.
            filed = {r.get("deployment") for r in consent.list_pending()}
            want = [d for d in state.to_forget(rows) if d not in filed] + state.orphan_dirs(rows)
            held = sorted(d for d in state.to_forget(rows) if d in filed)
        gone = state.forget(want)
        kept = len(rows) - len([d for d in gone if d in rows])
        doc = {"v": 1, "command": "forget", "forgotten": gone, "kept": kept}
        if held:
            doc["kept_awaiting_approval"] = held
        if g.json_out:
            print_json(doc)
            return
        waiting = (
            f" Kept {len(held)} record(s) whose plan is waiting for your approval: "
            f"{', '.join(shown(d) for d in held)} (approve one with gpubox approve -d <id>, or forget it with "
            "gpubox forget -d <id>)."
            if held
            else ""
        )
        if not gone:
            g.console().print(f"Nothing to forget: every record names a deployment that may still be running.{waiting}")
            return
        g.console().print(
            f"Forgot {len(gone)} record(s): {', '.join(shown(d) for d in gone)}. "
            f"{kept} left. Nothing in your cloud was touched.{waiting}"
        )

"""The CLI's own printing on whatever terminal it gets, with what a deployed app can return or log (merge re-review
N3): python -m tests.integration.local.sinks_child <case> [output file]. Each case prints through the real function
gpubox's command uses, with no AWS call (the reply and the error are built as SageMakerCaller.call and classify make
them): `report` (gpubox invoke's error), `status` (a failed deployment's fix), `logs` (a log line), and `reply-text`,
`reply-json`, `reply-binary`, `reply-long`, `reply-deep` and `reply-output` (gpubox invoke's reply, the last one with --output, or
--output and --force: `reply-output-force`). Merge re-review R2
and R3: `*-json` (the --json printers: invoke's error, status, logs, the event stream) and `*-forged` (status and
logs, with app text that carries line breaks). Task 11: `stream-planted` (gpubox invoke --stream's events, with the
app's text in them as it may send it, raw) and `stream-recorded` and `stream-cut` (spike V's recorded stream through
botocore's parser, whole and cut short of [DONE])."""

import json
import sys
from pathlib import Path

import typer

from gpubox.cli.base import Globals, handle, print_json
from gpubox.cli.invoke import _print_reply, _print_stream
from gpubox.cli.observe import _print_log_entry, _print_status
from gpubox.events import Emitter
from gpubox.invoke.errors import classify
from gpubox.invoke.reply import Reply
from gpubox.invoke.stream import Stream
from tests.harness.helpers import (
    APP_PLANT,
    APP_PNG as PNG,
    DEP,
    FORGED,
    LOAD_FAILED_BODY,
    MODEL_ERROR_MESSAGE,
    Replay,
    event_stream,
    stream_chunks,
)


class Planted:
    """Events as a deployed app may stream them: its own bytes, control characters and all (no AWS here)."""

    failed = None
    started = 0.0  # the timing line goes to stderr, which these cases don't check

    def __init__(self):
        self.events = [b"data: " + f"text {APP_PLANT}".encode() + b"\n\n", b"data: [DONE]\n\n"]

    def __iter__(self):
        yield from self.events

    def close(self) -> None:
        pass


JSON_CASES = {"report-json", "status-json", "logs-json", "emit-json"}  # with --json


def _deep(g: Globals) -> None:
    """_print_reply on a 4,000-level (8 KB) JSON reply, in a thread with a 256 KiB stack, where json.loads stops at
    about 2,000 levels with RecursionError: a small input reaches the parser's limit (on the main thread it takes
    about 100,000). The thread's exit code is the command's."""
    import threading

    codes: list[int] = []

    def deep() -> None:
        try:
            with handle(g, "invoke"):
                _print_reply(g, DEP, Reply(200, b"[" * 4000 + b"]" * 4000, "application/json"))
        except typer.Exit as e:
            codes.append(e.exit_code)

    threading.stack_size(256 * 1024)
    try:
        t = threading.Thread(target=deep)
        t.start()
        t.join()
    finally:
        threading.stack_size(0)
    if codes and codes[0]:
        sys.exit(codes[0])


def run(case: str, g: Globals) -> None:
    if case in {"report", "report-json"}:
        raise classify(424, "ModelError", LOAD_FAILED_BODY)
    if case == "report-model-error":
        raise classify(424, "ModelError", MODEL_ERROR_MESSAGE)
    if case == "status":  # main's status has no last-apply line: the app's words reach it in the fix
        _print_status(g, {"deployment": DEP, "state": "failed", "fix": f"boom {APP_PLANT}"})
    elif case == "logs":
        _print_log_entry(g, {"ts": "2026-10-14T00:00:00.000Z", "source": "app", "message": f"line {APP_PLANT}"})
    elif case == "reply-text":
        _print_reply(g, DEP, Reply(200, f"text {APP_PLANT}\nsecond line".encode(), "text/plain"))
    elif case == "reply-json":
        body = json.dumps({"t": APP_PLANT}, ensure_ascii=False).encode()
        _print_reply(g, DEP, Reply(200, body, "application/json"))
    elif case == "reply-long":  # main-sec review M4: one character over a (lowered) cap of what a terminal is shown
        _print_reply(g, DEP, Reply(200, b"a" * 100 + b"b", "text/plain"), show_cap=100)
    elif case == "reply-deep":  # main-sec review I3: a JSON reply nested past what json.loads takes here
        _deep(g)
    elif case == "reply-binary":
        _print_reply(g, DEP, Reply(200, PNG, "image/png"))
    elif case == "stream-planted":
        _print_stream(Planted())
    elif case == "stream-long":  # fix round 1, M3: an event one character over a (lowered) terminal cap
        long = Planted()
        long.events = [b"data: " + b"a" * 94 + b"b" * 10 + b"\n\n", b"data: [DONE]\n\n"]
        _print_stream(long, show_cap=100)
    elif case in {"stream-recorded", "stream-cut"}:
        chunks = stream_chunks()
        _print_stream(Stream(event_stream(Replay(chunks if case == "stream-recorded" else chunks[:-3])), "openai"))
    elif case in {"reply-output", "reply-output-force"}:
        from gpubox.invoke.output import open_output  # merge re-review R1's

        out = open_output(Path(sys.argv[2]), force=case.endswith("force"))
        try:
            _print_reply(g, DEP, Reply(200, PNG, "image/png"), output=out)
        finally:
            out.close()
    elif case == "status-forged":
        _print_status(g, {"deployment": DEP, "state": "failed", "fix": FORGED})
    elif case == "logs-forged":
        _print_log_entry(g, {"ts": "2026-10-14T00:00:00.000Z", "source": "app", "message": f"a{FORGED}"})
    elif case == "status-json":
        print_json({"v": 1, "deployment": DEP, "state": "failed", "fix": f"boom {APP_PLANT}"})
    elif case == "logs-json":
        _print_log_entry(g, {"ts": "2026-10-14T00:00:00.000Z", "source": "app", "message": f"line {APP_PLANT}"})
    elif case == "emit-json":
        em = Emitter(DEP, path=None, json_out=True)
        em.emit("smoke", "failed", error=classify(424, "ModelError", LOAD_FAILED_BODY))
        em.result({"command": "deploy"}, status="failed", error=classify(424, "ModelError", MODEL_ERROR_MESSAGE))


if __name__ == "__main__":
    g = Globals(no_color=True, json_out=sys.argv[1] in JSON_CASES)
    try:
        with handle(g, "invoke"):
            run(sys.argv[1], g)
    except typer.Exit as e:  # what the CLI's command exits with
        sys.exit(e.exit_code)
    print("DONE", flush=True)

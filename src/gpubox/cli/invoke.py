"""gpubox invoke: call a deployment, or run a batch job against it."""

import base64
import contextlib
import json
import os
import secrets
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from gpubox import (
    state,
    targets,
)
from gpubox.card.lines import warning_line
from gpubox.cli.base import Globals, Run, handle, print_json, with_globals
from gpubox.config import SERVING_TARGETS, TargetName, UserConfig
from gpubox.errors import (
    GpuboxError,
    UsageError,
)
from gpubox.escape import on_terminal, printable, printable_lines, shown
from gpubox.events import (
    validate_doc,
)
from gpubox.invoke.deployed import InvokeTarget
from gpubox.invoke.output import Output, open_output, read_in_project
from gpubox.invoke.reply import summary
from gpubox.targets.deployed import DeployedRecord


def _read_body(data: str | None, file: Path | None, app_dir: Path | None = None) -> bytes:
    """--data, or at most MAX_BODY + 1 bytes of --file: an endless file (/dev/zero) stops at once, and a regular file
    over the cap is refused from its size, unread. A --file in the project (`app_dir`, the one the command resolved,
    the git work tree around it, or a recorded one) is read as the [invoke] example is (invoke.output.read_in_project):
    through no link, a regular file with one link, never waiting on a FIFO (main-sec review M3); anywhere else it is
    the person's own path, read as it is."""
    from gpubox.invoke import MAX_BODY

    if data is not None:
        return data.encode()
    if file is None:
        raise UsageError("invoke takes exactly one of --data <body> or --file <path>")
    body = read_in_project(file, app_dir, cap=MAX_BODY)
    try:
        if body is None:
            with file.open("rb") as fh:
                st = os.fstat(fh.fileno())  # a regular file over the cap stays unread (None): refused from its size
                body = None if stat.S_ISREG(st.st_mode) and st.st_size > MAX_BODY else fh.read(MAX_BODY + 1)
    except OSError as e:
        raise UsageError(f"can't read --file {file}: {e.strerror}") from e
    if body is None or len(body) > MAX_BODY:
        raise GpuboxError(
            "invoke", "body-too-large", f"--file {file} is over the {MAX_BODY}-byte cap", "send a smaller body"
        )
    return body


def _stream_family(g: Globals, dep: str, attrs: str, body: bytes, output: Path | None, contract=None) -> str:
    """--stream's checks, before any AWS call: the events go to stdout as they come, so no --json and no --output; the
    route (CustomAttributes' route=, else the primary) streams on the deployed engine (vLLM's); the body asks for a
    stream. Returns the route's error family, which a broken stream's last event is in."""
    from gpubox.serve_runtime.routes import normalize, route_of

    if g.json_out:
        raise UsageError("--stream writes server-sent events as they come: drop --json")
    if output is not None:
        raise UsageError("--stream writes the events to stdout as they come: drop --output (pipe them to a file)")
    contract = contract or DeployedRecord(dep).contract()
    path = normalize(route_of(attrs) or contract.primary.path)  # DeployedRecord.route has read it already
    spec = contract.route(path)
    if spec is None or (contract.engine != "bedrock" and (not spec.stream or contract.engine != "vllm")):
        raise GpuboxError(
            "invoke", "no-stream", f"{path} on {dep} doesn't stream", "drop --stream: the reply comes whole"
        )
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        doc = None
    if not (isinstance(doc, dict) and doc.get("stream") is True):
        raise UsageError('--stream needs "stream": true in the request body')
    return spec.family


@with_globals
def invoke(
    data: Annotated[str | None, typer.Option("--data", help="The request body, as text (JSON by default).")] = None,
    file: Annotated[
        Path | None, typer.Option("--file", exists=True, dir_okay=False, help="Read the request body from a file.")
    ] = None,
    route: Annotated[
        str | None, typer.Option("--route", help="Send route=<path> in CustomAttributes instead of \\[invoke]'s.")
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", dir_okay=False, help="Write the reply's bytes to a new file (an image, audio...)."),
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="With --output: replace the file if it exists.")] = False,
    stream: Annotated[
        bool,
        typer.Option(
            "--stream",
            help='Print the reply as it streams (a vLLM route or Bedrock, with "stream": true in the body); stderr '
            "then says when its first event and its end came.",
        ),
    ] = False,
    job: Annotated[
        bool,
        typer.Option(
            "--job",
            help="Run the body as a job (video or image generation): submit, wait, fetch the "
            "result into --output, then delete it. A body of just the job's id resumes one.",
        ),
    ] = False,
    image: Annotated[
        list[Path] | None,
        typer.Option(
            "--image",
            exists=True,
            dir_okay=False,
            help="With --job: add a JPEG or PNG to the body's images; the first is SGLang's input_reference unless "
            "extra names it as gpubox:image:0 (repeat for more).",
        ),
    ] = None,
    video: Annotated[
        list[Path] | None,
        typer.Option(
            "--video",
            exists=True,
            dir_okay=False,
            help="With --job: add an MP4 or WebM to the body's videos, for extra to name as gpubox:video:N.",
        ),
    ] = None,
    audio: Annotated[
        list[Path] | None,
        typer.Option(
            "--audio",
            exists=True,
            dir_okay=False,
            help="With --job: add a WAV, MP3, FLAC, OGG or M4A to the body's audios, for extra to name as "
            "gpubox:audio:N.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="A \\[models] deployment's model, by its name (default: the main model)."),
    ] = None,
    *,
    g: Globals,
) -> None:
    """A private, signed call to the deployment, with the app's \\[invoke] defaults.

    At 0 copies it wakes nothing on a wake = start deployment; on a wake = traffic one it wakes one billed instance
    and its copies."""
    from gpubox.invoke import MAX_BODY, is_json
    from gpubox.invoke.defaults import Defaults
    from gpubox.invoke.jobs import require_jobs
    from gpubox.invoke.request import InvokeRequest, check_body, check_headers
    from gpubox.invoke.sagemaker import SageMakerCaller
    from gpubox.serve_runtime.routes import RouteError, with_route
    from gpubox.targets.sagemaker.wake import Wake

    t0 = time.monotonic()  # --stream says how long gpubox's own setup took
    with handle(g, "invoke") as run:
        res = run.resolve(gated=False)
        if (data is None) == (file is None):
            raise UsageError("invoke takes exactly one of --data <body> or --file <path>")
        if force and output is None:
            raise UsageError("--force replaces --output's file: pass --output <path> too")
        if (image or video or audio) and not job:
            raise UsageError("--image, --video and --audio add a file to a job's body: pass --job too")
        if job and (output is None or stream or route):
            raise UsageError(
                "--job writes the result to --output <file>, and sends its own calls: pass --output, and "
                "drop --stream and --route"
            )
        # What is deployed, as stop and start plan it: never deployed or taken down stops here, with no AWS call.
        cfg = targets.config_for("invoke", res.deployment)
        t = InvokeTarget(
            res.deployment, cfg, (state.get_deployment(res.deployment) or {}).get("account") or "", res.app_dir
        )
        if model is not None and (job or cfg.target != TargetName.SAGEMAKER):
            raise UsageError("--model picks a model of a SageMaker [models] deployment: drop it here")
        if job:
            require_jobs(
                cfg.deployment,
                DeployedRecord(cfg.deployment).contract().engine if cfg.target in SERVING_TARGETS else None,
            )
        if job and output is not None and cfg.target == TargetName.EKS:  # its context pins it: no account
            _job_invoke(
                g,
                t,
                data=data,
                file=file,
                app_dir=res.app_dir,
                output=output,
                force=force,
                files={"image": image or [], "video": video or [], "audio": audio or []},
            )
            return
        # before the account check: an EKS deployment is pinned by its context, not an account
        if cfg.target == TargetName.EKS:
            _eks_invoke(
                run,
                t,
                data=data,
                file=file,
                route=route,
                output=output,
                force=force,
                stream=stream,
            )
            return
        t.pinned(
            f"the index has no account for {res.deployment}, so invoke can't pin the call to it",
            "run gpubox deploy again (it records the account), then invoke",
        )
        if cfg.target == TargetName.BEDROCK:
            _bedrock_invoke(run, t, data=data, file=file, route=route, output=output, stream=stream)
            return
        if job and output is not None:  # --job without --output was refused above
            _job_invoke(
                g,
                t,
                data=data,
                file=file,
                app_dir=res.app_dir,
                output=output,
                force=force,
                files={"image": image or [], "video": video or [], "audio": audio or []},
            )
            return
        # [invoke] (no cloud effect), then the app's own playground.json; a broken gpubox.toml (the next version,
        # mid-edit) doesn't block a call to what is deployed (M5)
        t = t.at(model)
        chosen = t.chosen
        if chosen:  # an extra model's own call, as its smoke sends it: [invoke] is the main model's
            smoke = chosen["smoke"]
            defaults = Defaults(
                content_type=smoke["content_type"],
                accept=smoke.get("accept"),
                custom_attributes=smoke.get("custom_attributes"),
            )
        else:
            defaults = t.defaults()
        warnings = [{"code": "invoke-defaults", "message": defaults.warning}] if defaults.warning else []
        if not g.json_out:
            for w in warnings:
                g.say(warning_line(w), stderr=True)
        body = _read_body(data, file, res.app_dir)
        if is_json(defaults.content_type):
            check_body(body)  # gpubox's own limits only: the app checks its input (merge re-review N1, N2)
        elif len(body) > MAX_BODY:
            raise GpuboxError(
                "invoke", "body-too-large", f"the request body is over the {MAX_BODY}-byte cap", "send less"
            )
        try:
            attrs = with_route(route, defaults.custom_attributes) if route else (defaults.custom_attributes or "")
        except RouteError as e:
            raise GpuboxError("invoke", "bad-request", e.detail, "pass a route like /predict to --route") from e
        check_headers(defaults.content_type, attrs, defaults.accept)
        contract = t.contract()
        # what is deployed decides the route, never [invoke] (Task 8)
        DeployedRecord(cfg.deployment).route(attrs, contract)
        engine = contract.engine  # what a 60 s timeout says (StillStartingError)
        family = _stream_family(g, cfg.deployment, attrs, body, output, contract) if stream else None
        # --output's file is checked before the call, and its folder held (merge re-review R1)
        out = open_output(output, force=force, app_dir=res.app_dir) if output is not None else None
        try:
            caller = SageMakerCaller.connect(
                cfg.deployment,
                user=UserConfig.load(),
                region=cfg.region,  # the ledger's
                account=t.account,
                profile=g.profile,
                engine=engine,
                wake=Wake.of(cfg.deployment, t.slot),
                slot=t.slot,
            )
            request = InvokeRequest(
                body, content_type=defaults.content_type, custom_attributes=attrs, accept=defaults.accept
            )
            if family is not None:
                from gpubox.invoke.errors import classify
                from gpubox.invoke.reply import Reply

                opened = caller.stream(request, family)
                if isinstance(opened, Reply):  # AWS-only: the container refused it before the first event
                    text = opened.body.decode("utf-8", errors="replace")
                    raise classify(opened.status, "ModelError", text, engine=engine)
                _print_stream(opened, since=t0)  # AWS-only here: a stream needs a real endpoint (T2: test_t2_vllm.py)
                return
            reply = caller.call(request)
            _print_reply(g, cfg.deployment, reply, warnings, output=out)
        finally:
            if out is not None:
                out.close()


JOB_IMAGES_BYTES = 44 * 2**20 // 10  # 4.4 MiB raw: base64 grows it by a third, and the body stays under MAX_BODY (M15)
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")  # JPEG, PNG


def _job_files(files: dict[str, list[Path]], app_dir: Path | None) -> dict[str, list[str]]:
    """--image's, --video's and --audio's files as base64 by kind, checked before any AWS call: at most the adapter's
    MAX_INPUTS together, each of its kind by its first bytes (an image a JPEG or a PNG; a video and an audio as the
    adapter's MAGIC), together at most JOB_IMAGES_BYTES. One in the project is read as --file is (read_in_project)."""
    from gpubox.sglang_adapter.adapter import MAGIC, MAX_INPUTS

    if (n := sum(map(len, files.values()))) > MAX_INPUTS:
        raise UsageError(f"--image, --video and --audio take at most {MAX_INPUTS} files together; {n} are given")
    out, total = {}, 0
    for kind, paths in files.items():
        out[kind] = []
        for path in paths:
            data = read_in_project(path, app_dir, cap=JOB_IMAGES_BYTES, flag=f"--{kind}")
            if data is None:
                with path.open("rb") as fh:
                    data = fh.read(JOB_IMAGES_BYTES + 1)
            known = data.startswith(IMAGE_MAGIC) if kind == "image" else any(t(data) for t, _ in MAGIC[kind])
            if not known:
                kinds = (
                    "a JPEG or a PNG"
                    if kind == "image"
                    else ", ".join(dict.fromkeys(x.lstrip(".") for _, x in MAGIC[kind]))
                )
                raise GpuboxError("invoke", "bad-body", f"--{kind} {shown(str(path))} isn't {kinds}", f"pass {kinds}")
            total += len(data)
            if total > JOB_IMAGES_BYTES:
                raise GpuboxError(
                    "invoke",
                    "body-too-large",
                    f"the --image, --video and --audio files are over "
                    f"{JOB_IMAGES_BYTES} bytes together (4.4 MiB), and base64 makes them too large for "
                    "one call",
                    "send smaller or shorter files",
                )
            out[kind].append(base64.b64encode(data).decode())
    return out


def _job_invoke(
    g: Globals,
    t: InvokeTarget,
    *,
    data,
    file,
    app_dir,
    output: Path,
    force: bool,
    files: dict[str, list[Path]],
) -> None:
    """gpubox invoke --job on an sglang deployment: the body (a JSON object) with --image's files added to its
    `images`, and --output, checked before any AWS call; then the job's ops on its own call path (JobInvoker), and
    its result (_print_job)."""
    from gpubox.invoke.jobs import JobInvoker, job_doc
    from gpubox.invoke.request import check_body

    doc = job_doc(_read_body(data, file, app_dir))
    given = {k: v for k, v in files.items() if v}
    if given and set(doc) == {"id"}:  # run_job's resume: the job already has its files
        raise UsageError(
            "--image, --video and --audio add a file to a new job's body; a body of just the job's id resumes that "
            "job, which keeps the files it was submitted with: drop them"
        )
    if given:
        for kind, b64 in _job_files(given, app_dir).items():
            doc[f"{kind}s"] = [*doc.get(f"{kind}s", []), *b64]
        check_body(json.dumps(doc).encode())  # the whole body under the cap
    out = open_output(output, force=force, app_dir=app_dir)
    try:
        with JobInvoker.connect(t, profile=g.profile) as jobs:
            result = jobs.run(doc, out)
    finally:
        out.close()
    _print_job(g, t.deployment, result)


def _print_job(g: Globals, dep: str, result: dict) -> None:
    """--job's result: what was written where, and any warning (a delete that failed), on stderr; with --json, the
    invoke document with `job` and `warnings`."""
    job, warnings = {k: v for k, v in result.items() if k != "warnings"}, result.get("warnings", [])
    typer.echo(
        f"wrote {job['bytes']} bytes ({printable(job['media_type'])}) to "
        f"{printable(job['output'])} in {job['job_s']} s (job {printable(job['id'])})",
        err=True,
    )
    if not g.json_out:
        for w in warnings:
            g.say(warning_line(w), stderr=True)
        return
    doc = {"v": 1, "deployment": dep, "content_type": job["media_type"], "job": job}
    if warnings:
        doc["warnings"] = warnings
    validate_doc("invoke", doc)
    print_json(doc)


def _eks_invoke(run: Run, t: InvokeTarget, *, data, file, route, output, force, stream) -> None:
    """gpubox invoke of an EKS deployment: [invoke]'s body, headers and route, one POST through a loopback
    port-forward of its own (EksCaller), ended with the call. The runtime answers an unknown route itself (404,
    listing its routes); --stream lands in M4b."""
    from gpubox.invoke import MAX_BODY, is_json
    from gpubox.invoke.eks import EksCaller
    from gpubox.invoke.request import InvokeRequest, check_body, check_headers
    from gpubox.serve_runtime.routes import RouteError, route_of, with_route
    from gpubox.targets.eks import portforward
    from gpubox.targets.eks.target import not_built

    g, app_dir = run.g, t.app_dir
    if stream:
        raise not_built("invoke --stream")
    defaults = t.defaults()
    body = _read_body(data, file, app_dir)
    if is_json(defaults.content_type):
        check_body(body)
    elif len(body) > MAX_BODY:
        raise GpuboxError("invoke", "body-too-large", f"the request body is over the {MAX_BODY}-byte cap", "send less")
    try:
        attrs = with_route(route, defaults.custom_attributes) if route else (defaults.custom_attributes or "")
    except RouteError as e:
        raise GpuboxError("invoke", "bad-request", e.detail, "pass a route like /predict to --route") from e
    check_headers(defaults.content_type, attrs, defaults.accept)
    out = open_output(output, force=force, app_dir=app_dir) if output is not None else None
    try:
        sglang = DeployedRecord(t.deployment).contract().engine == "sglang"  # the adapter's one route
        req = InvokeRequest(
            body,
            content_type=defaults.content_type,
            accept=defaults.accept,
            route=route_of(attrs) or ("/invocations" if sglang else "/"),
        )
        forwards = portforward.Forwards()
        try:
            reply = EksCaller(forwards, t.deployment).call(req)
        finally:
            forwards.close()
        _print_reply(g, t.deployment, reply, [], output=out)
    finally:
        if out is not None:
            out.close()


def _bedrock_invoke(run: Run, t: InvokeTarget, *, data, file, route, output, stream) -> None:
    """gpubox invoke of a Bedrock deployment (B5, W4): the OpenAI chat body through Converse on its profile, the
    chat.completion printed; with --stream, ConverseStream's reply as OpenAI chunk events, as a vLLM route streams.
    --route and --output are SageMaker's."""
    from gpubox.invoke import bedrock
    from gpubox.invoke.request import InvokeRequest, check_body
    from gpubox.targets.sagemaker.aws import connect, pin

    g, cfg = run.g, t.cfg
    if route or output is not None:
        raise UsageError("a Bedrock deployment takes --data or --file (an OpenAI chat body) only")
    body = _read_body(data, file, t.app_dir)  # a --file in the project is read through no link
    doc = check_body(body)
    if stream:
        _stream_family(g, cfg.deployment, "", body, None, bedrock.contract_for(cfg.model))
    bedrock.BedrockCaller.check(doc)  # refused before any credential or call
    aws = connect(UserConfig.load(), region=cfg.region, deployment=cfg.deployment, write=True, profile=g.profile)
    pin(aws, t.account, aws.region)
    caller = bedrock.BedrockCaller(bedrock.runtime_client(aws, stream), cfg.deployment, cfg.model)
    req = InvokeRequest(body, inference_id=secrets.token_hex(8))
    if stream:  # AWS-only from here: T2 test_t2_bedrock_stream.py
        _print_stream(caller.stream(req), since=None, broken_fix=bedrock.RETRY_FIX)
        return
    _print_reply(g, cfg.deployment, caller.call(req), [], output=None)


SHOW_CAP = 1 << 20  # the most of a text reply a terminal is shown (merge re-review 2, nit a); --output keeps it all
# A JSON reply is pretty-printed (indent 2) only while it is this small and this shallow, else compact: indent's
# output grows with its size times its depth, 2 x depth**2 for nested brackets (main-sec review I3)
PRETTY_MAX_BYTES = 1 << 16
PRETTY_MAX_DEPTH = 32


def _json_depth(value, limit: int) -> int:
    """How deeply `value` nests lists and objects, walked without recursion, stopping once past `limit`."""
    deepest, todo = 0, [(value, 1)]
    while todo:
        v, d = todo.pop()
        if isinstance(v, (list, dict)):
            deepest = max(deepest, d)
            if deepest > limit:
                break
            todo.extend((x, d + 1) for x in (v.values() if isinstance(v, dict) else v))
    return deepest


def _print_reply(
    g: Globals,
    dep: str,
    reply,
    warnings: list[dict] | None = None,
    *,
    output: Output | None = None,
    show_cap: int = SHOW_CAP,
    pretty_max_bytes: int = PRETTY_MAX_BYTES,
    pretty_max_depth: int = PRETTY_MAX_DEPTH,
) -> None:
    """A JSON reply prints as it is (in the `invoke` document with --json). Any other reply goes out as its bytes,
    or, with --json, into the document as base64 with its content type: --json output is always one JSON line.
    `output` (--output, checked before the call): the reply's bytes go to that file instead (invoke.output.Output:
    through no link, never into a FIFO), and stdout gets none of them: the --json document has `bytes` and `output`
    in place of the body.

    The reply is the deployed app's (the project's code), so on a terminal (merge re-review N3) JSON prints with
    ensure_ascii, text is escaped line by line (escape.printable_lines), its first `show_cap` characters only, and a
    reply that isn't text is refused, as curl does, saying how to get it: --output, or a pipe. Piped, stdout gets the
    reply as it came. A JSON reply nested deeper than json reads is bytes like any other, and one past
    `pretty_max_bytes` or `pretty_max_depth` prints compact (main-sec review I3). (Tests lower the three bounds.) The
    reply's CustomAttributes (a Ray app's gpubox-cut=max_time: final re-review RT4-A) go into the --json document,
    else on stderr, escaped (shown)."""
    attrs = shown(reply.custom_attributes) if reply.custom_attributes else ""
    if attrs and not g.json_out:
        typer.echo(f"custom attributes: {attrs}", err=True)
    if output is not None:
        output.write(reply.body)
        typer.echo(
            f"wrote {len(reply.body)} bytes ({printable(reply.content_type)}) to {printable(str(output.path))}",
            err=True,
        )
        if not g.json_out:
            return
    parsed = None
    if reply.content_type.startswith("application/json"):
        with contextlib.suppress(ValueError, RecursionError):  # a mislabelled or too deep body is bytes like any other
            parsed = (json.loads(reply.body),)
    tty = on_terminal(sys.stdout)
    if g.json_out:
        doc = {"v": 1, "deployment": dep, "content_type": reply.content_type}
        if reply.ms is not None:  # the call and its read (Reply.ms), never the CLI's start-up
            doc["ms"] = reply.ms
        if attrs:
            doc["custom_attributes"] = attrs
        if warnings:
            doc["warnings"] = warnings
        if output is not None:  # the bytes are in the file: the document says where, and never repeats them
            doc["bytes"], doc["output"] = len(reply.body), str(output.path)
        elif parsed is None:
            doc["body_base64"] = base64.b64encode(reply.body).decode("ascii")
        else:
            doc["body"], doc["summary"] = parsed[0], summary(parsed[0], len(reply.body))
        validate_doc("invoke", doc)
        print_json(doc)
    elif parsed is None and tty:
        try:
            text = reply.body.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None or "\x00" in text:
            raise GpuboxError(
                "invoke",
                "binary-reply",
                f"the reply is {len(reply.body)} bytes of {printable(reply.content_type)}, which a terminal can't show",
                "send it again with --output <file> to save it, or pipe gpubox invoke's output to a file",
            )
        typer.echo(printable_lines(text[:show_cap]))
        if len(text) > show_cap:
            typer.echo(
                f"(the first {show_cap} of {len(text)} characters; --output <file> saves all of it, or pipe it)",
                err=True,
            )
    elif parsed is None:  # piped: an image, audio or text reply goes out as it came
        sys.stdout.buffer.write(reply.body)
        sys.stdout.flush()
    else:
        small = len(reply.body) <= pretty_max_bytes and _json_depth(parsed[0], pretty_max_depth) <= pretty_max_depth
        if small:
            typer.echo(json.dumps(parsed[0], indent=2, ensure_ascii=tty))
        else:
            typer.echo(json.dumps(parsed[0], separators=(",", ":"), ensure_ascii=tty))


def _print_stream(
    stream,
    *,
    show_cap: int = SHOW_CAP,
    since: float | None = None,
    now: Callable[[], float] = time.monotonic,
    broken_fix: str = "retry; gpubox logs shows the engine's side",
) -> None:
    """`gpubox invoke --stream`: each server-sent event as it comes (invoke.stream.Stream). Piped, its bytes. On a
    terminal, the events are the deployed app's text, so each line goes through shown() (printable ASCII only, every
    other character escaped), each event ends with its blank line, and an event over `show_cap` characters shows
    only its start (fix round 1, M3: SHOW_CAP, as a reply has), saying how to get it all. The stream is closed however
    printing ends (a reader gone, Ctrl-C). A stream that broke after it started has printed its error event: then the
    command fails with its code, and SageMaker's 8-minute limit with its own fix (M4). A stream that ended well says
    on stderr how long its first event and its end took from the call, and gpubox's setup before it (`since`: when
    the command began), so stdout's events stay as they came (trial 3)."""
    from gpubox.invoke.stream import TIME_LIMIT_CODE, TIME_LIMIT_FIX

    tty, first = on_terminal(sys.stdout), None
    try:
        for event in stream:
            first = first or now()
            if not tty:
                sys.stdout.buffer.write(event)
                sys.stdout.buffer.flush()
                continue
            text = event.decode("utf-8", errors="replace").rstrip("\n")
            lines = text[:show_cap].split("\n")
            typer.echo("\n".join(shown(line) for line in lines) + "\n")
            if len(text) > show_cap:
                typer.echo(
                    f"(the first {show_cap} of {len(text)} characters of this event; pipe gpubox invoke's output "
                    "to a file for all of it)",
                    err=True,
                )
    finally:
        stream.close()
    if stream.failed:
        timed_out = stream.failed == TIME_LIMIT_CODE
        raise GpuboxError(
            "invoke",
            stream.failed,
            "the stream ran into SageMaker's 8-minute limit on a stream"
            if timed_out
            else "the stream broke after it started; its last event says why",
            TIME_LIMIT_FIX if timed_out else broken_fix,
        )
    done, started = now(), stream.started
    setup = f" (gpubox's setup before it: {started - since:.2f} s)" if since is not None else ""
    shown_first = f"first event {first - started:.2f} s, " if first is not None else ""
    typer.echo(f"{shown_first}done {done - started:.2f} s after the call{setup}", err=True)

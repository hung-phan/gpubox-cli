"""How to call an app: the defaults for `gpubox invoke`, the deployment page's request editor, its script panel and
the deploy's smoke request (deployment spec 2.2, 2.7 and 6.4).

They come from `[invoke]` in gpubox.toml, read where the index says the app dir is. An app's own playground.json
fills what `[invoke]` leaves out: `route=<route>` for CustomAttributes, its first example, and the input_schema the
page may build its form from. Without either (or without the app dir), the defaults are generic: JSON, no
CustomAttributes, no example. Nothing here depends on a model. `[invoke]` has no cloud effect, so nothing is applied
when it changes; only the smoke request a deploy sends goes into its plan.

The project (and so the agent, or a cloned repo) writes every file here (gpubox.toml, playground.json, the example),
so each is read through safe reads (P6 salvage R6): walked no-follow from the app dir's trusted root
(safe_read.split), opened O_NONBLOCK (a FIFO is refused, never waited on), a regular file with one link, under a cap.
Nothing here resolves a path. What they say is untrusted input too (merge review C1, I1): the smoke request's headers
are checked as gpubox invoke checks them before any plan holds them (they reach the consent card), and the project's
input_schema is carried to the page, never evaluated in gpubox (merge re-review N1).
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from gpubox import safe_read
from gpubox.config import APP_FILE, InvokeConfig, load_app_if_present
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.invoke import MAX_BODY, is_json
from gpubox.serve_runtime.routes import with_route
from gpubox.templates.playground import PLAYGROUND, read_playground, validate_playground

JSON = "application/json"


@dataclass(frozen=True)
class Defaults:
    content_type: str = JSON
    accept: str | None = None
    custom_attributes: str | None = None  # None: none set; "" sends none either
    example: bytes | None = None  # the default request body
    input_schema: dict | None = None  # from the app's playground.json, for the page's form: never evaluated here
    output: str | None = None  # the reply type the app's playground.json names
    task: str = ""  # gpubox.toml's task kind: a hint the page shows
    warning: str | None = None  # a lenient read (invoke, the page) that couldn't use gpubox.toml's [invoke]: why


GENERIC = Defaults()


def _bad(path: Path, cause: str, fix: str) -> GpuboxError:
    return GpuboxError("preflight", "bad-config", f"{shown(str(path))}: {cause}", fix)


def _example(app_dir: Path, rel: str) -> bytes:
    """The example's bytes: a regular file of the app's own, at most the InvokeEndpoint cap, read through safe_read
    from the app dir's trusted root (no symlink on the way or at the file, no second hard link, as bundles require;
    a FIFO or a device is refused at once, never waited on). config.py already refused absolute paths and `..`. A
    missing file is bad-config; what safe_read refuses keeps its own code, cause and fix."""
    path, fix = app_dir / rel, f"fix [invoke] example in {shown(str(app_dir / APP_FILE))}"
    root, below = safe_read.split(app_dir)
    body = safe_read.read_file(root, below / PurePosixPath(rel), shown=f"[invoke] example {rel}", cap=MAX_BODY)
    if body is None:
        raise _bad(path, "[invoke] example isn't a file", fix)
    return body


def _check_headers(where: Path, content_type: str, attrs: str | None, accept: str | None) -> None:
    """C1: the headers the deploy's smoke request sends, as InvokeEndpoint takes them (check_headers: at most 1024
    printable ASCII characters each), before any plan holds them. gpubox.toml's [invoke] values are checked as it is
    read, and playground.json's route by the route grammar (serve_runtime.routes: at most PATH_MAX characters, so
    `route=<route>` fits the cap); this is the last check on what they make together. `where` names the file."""
    from gpubox.invoke.request import check_headers  # lazy: it loads botocore

    try:
        check_headers(content_type, attrs, accept)
    except GpuboxError as e:
        raise _bad(where, shown(e.cause), f"fix {shown(str(where))}") from e


def _view(app_dir: Path) -> dict:
    pg = read_playground(app_dir)
    if pg is None:
        return {}
    try:
        validate_playground(pg)
    except ValueError as e:
        where = app_dir / PLAYGROUND
        raise _bad(where, shown(str(e)), f"fix {shown(str(where))}, or delete it") from e
    return pg


def for_app(app_dir: Path | None, *, lenient: bool = False) -> Defaults:
    """The app's invoke defaults: `[invoke]`, then its playground.json, then the generic ones. `lenient` is for
    `gpubox invoke` and the deployment page, which call what is deployed (M5): a gpubox.toml that is mid-edit for the
    next version, or an example it names that isn't usable, doesn't block them; they use what is left and say why in
    `warning`. Plan reads strictly: its smoke request is hashed. A missing app dir (or file) reads as absent; a link
    at the app dir is refused (safe_read.APP_DIR_FIX), never followed."""
    if app_dir is None:
        return GENERIC
    warning = None
    try:
        cfg = load_app_if_present(app_dir / APP_FILE)  # a safe read; None when it (or the app dir) isn't there
    except GpuboxError as e:
        if not lenient:
            raise
        cfg, warning = None, f"{e.cause}, so its [invoke] defaults aren't used until it is fixed"
    inv = (cfg.invoke if cfg else None) or InvokeConfig()
    pg = _view(app_dir)
    route, examples = pg.get("route"), pg.get("examples") or []
    # the route was checked by _view (the route grammar, serve_runtime.routes), and with_route is its one writer
    attrs = inv.custom_attributes if inv.custom_attributes is not None else (with_route(route) if route else None)
    if not lenient:  # the smoke request's headers; invoke and the page check what they send, which may override them
        where = app_dir / (APP_FILE if inv.custom_attributes is not None else PLAYGROUND)
        _check_headers(where, inv.content_type or JSON, attrs, inv.accept)
    from_view = json_bytes(examples[0]) if examples else None
    try:
        example = _example(app_dir, inv.example) if inv.example else from_view
    except GpuboxError as e:
        if not lenient:
            raise
        example, warning = from_view, f"{e.cause}, so the default request body isn't it until it is fixed"
    return Defaults(
        content_type=inv.content_type or JSON,
        accept=inv.accept,
        custom_attributes=attrs,
        example=example,
        input_schema=pg.get("input_schema"),
        output=(pg.get("output") or {}).get("type"),
        task=cfg.task if cfg else "",
        warning=warning,
    )


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode()


def smoke_request(d: Defaults) -> dict:
    """The one real request a deploy (and a start) sends before it reports success (spec 4 step 7): the default call.
    Without an example it sends `{}` for JSON and an empty body otherwise. It goes into the plan, so consent covers
    exactly what is sent."""
    body = d.example if d.example is not None else (b"{}" if is_json(d.content_type) else b"")
    out = {"content_type": d.content_type}
    if d.accept:
        out["accept"] = d.accept
    if d.custom_attributes:
        out["custom_attributes"] = d.custom_attributes
    out["body_base64"] = base64.b64encode(body).decode("ascii")
    return out


GENERIC_SMOKE = smoke_request(GENERIC)

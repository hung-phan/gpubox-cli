"""playground.json v1: an optional view an app may bring beside its gpubox.toml (interfaces doc 6.1). `gpubox init`
writes none, since every model gets the same generic app; a test fixture keeps its own (human, 2026-10-12:
"Model-specific views are fine only as test fixtures").

It gives `gpubox invoke`, the deployment page and the deploy's smoke request a route (sent as `route=<route>` in
CustomAttributes), an input_schema the page may build its form from, examples and the reply type. `[invoke]` in
gpubox.toml wins where both say something (invoke/defaults.py).

The project (and so the agent, or a cloned repo) writes it, so gpubox reads it as untrusted input: through safe reads,
against gpubox's own fixed schema and the route grammar only (serve_runtime.routes). Its route is printable ASCII with
no space (it reaches the consent card as the smoke request's CustomAttributes, merge review C1 and main-sec review M2),
and its input_schema is never evaluated here: a project's JSON Schema can stall the process that runs it (a
backtracking `pattern` holds the GIL in Python's re; `uniqueItems` is quadratic on objects; merge review I1), and the
smoke needs only the example's bytes. Nor are bodies checked against it (merge re-review N1, N2): the app checks its
own input.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from jsonschema import Draft202012Validator

from gpubox import safe_read
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.serve_runtime.routes import RouteError, normalize

if TYPE_CHECKING:
    from pathlib import Path

PLAYGROUND = "playground.json"
PLAYGROUND_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["v"],
    "properties": {
        "v": {"const": 1},
        "template": {"type": "string"},  # provenance, as in gpubox.toml
        "view": {"type": "string"},  # kept for later task views; nothing reads it
        # a string here; what it may hold is the route grammar's (serve_runtime.routes.normalize, validate_playground),
        # the one check playground.json, [invoke] and --route share: printable ASCII only, so no control character (ESC,
        # CR, DEL), C1 control or bidi override reaches the card through CustomAttributes, and no space, which a path
        # doesn't hold (a run of them can lay out lines that read as the card's own: main-sec review M2)
        "route": {"type": "string"},
        "input_schema": {"type": "object"},
        "output": {
            "type": "object",
            "required": ["type"],
            "properties": {"type": {"enum": ["json", "image/png", "audio/wav", "sse"]}, "schema": {"type": "object"}},
        },
        "examples": {"type": "array"},
    },
}
_VALIDATOR = Draft202012Validator(PLAYGROUND_SCHEMA)


def read_playground(app_dir: Path | None) -> dict | None:
    """The app's own playground.json, or None when the app dir or the file is missing. The project writes it, so it is
    read through safe reads (R6, N21): walked no-follow from the app dir's trusted root, opened O_NONBLOCK (a FIFO is
    refused, never waited on), under the small cap. A parse error names a line and column, never the content, and the
    path is shown escaped (the project may have named a folder on it)."""
    if app_dir is None:
        return None
    data = safe_read.app_file(app_dir, PLAYGROUND)
    if data is None:
        return None
    path = shown(str(app_dir / PLAYGROUND))
    try:
        pg = json.loads(data)
    except ValueError as e:  # json's message is a line and column, never the content
        raise GpuboxError(
            "preflight", "bad-config", f"{path} is not valid JSON ({shown(str(e))})", f"fix {path}, or delete it"
        ) from e
    except RecursionError as e:  # the project writes it: nesting alone must not crash gpubox
        raise GpuboxError(
            "preflight", "bad-config", f"{path} nests deeper than gpubox reads", f"fix {path}, or delete it"
        ) from e
    if not isinstance(pg, dict):
        raise GpuboxError("preflight", "bad-config", f"{path} is not a JSON object", f"fix {path}")
    return pg


def validate_playground(doc: dict) -> None:
    """The view's own shape, against gpubox's fixed PLAYGROUND_SCHEMA, and its route against the route grammar
    (normalize). Nothing of the project's is evaluated: not its input_schema (nor the metaschema check of it), and not
    its examples against it (merge review I1)."""
    errors = list(_VALIDATOR.iter_errors(doc))
    if errors:
        raise ValueError("playground.json: " + "; ".join(e.message for e in errors))
    if "route" in doc:  # the route grammar's, gpubox's own (never the project's)
        try:
            normalize(doc["route"])
        except RouteError as e:
            raise ValueError(f"playground.json: `route` {e.detail}") from e  # as the schema's refusals start

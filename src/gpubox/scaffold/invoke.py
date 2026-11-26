"""The [invoke] and example request init writes, and the routes of the contract it chose."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpubox import fsops
from gpubox.config import InvokeConfig

if TYPE_CHECKING:
    from pathlib import Path

# The [invoke] defaults init writes for every app (deployment spec 2.2): the generic skeleton takes JSON, answers
# JSON and routes on route= (its handler is /predict). The example is a placeholder the agent rewrites for the model.
INVOKE_DEFAULTS = InvokeConfig(
    content_type="application/json",
    accept="application/json",
    custom_attributes="route=/predict",
    example="examples/request.json",
)
EXAMPLE = b'{"inputs": "Hello, world"}\n'
MASK_MAX = 64  # the longest mask token init writes into an example: a repo's longer one isn't a mask token


def _contract(task: str, engine: str, dep: str):
    from gpubox.contracts import catalog

    spec = catalog.load().task(task)
    if spec is None or engine not in spec.engines:
        return None
    return catalog.load().contract(task, engine, deployment=dep)


def init_routes(task: str, engine: str, dep: str) -> list[str]:
    """The routes InvokeEndpoint serves of the task's contract on the engine init chose, or none (a refused task, or a
    target's skeleton with no catalog row for it)."""
    c = _contract(task, engine, dep)
    return [r.path for r in c.routes if not r.proxy_only] if c else []


def init_ui_routes(task: str, engine: str, dep: str) -> list[str]:
    """The contract's routes only gpubox ui's /r/ serves, translated to the primary (D1; Task 10 review M9)."""
    c = _contract(task, engine, dep)
    return [r.path for r in c.routes if r.proxy_only] if c else []


def init_invoke(task: str, engine: str, dep: str, mask: object) -> tuple[InvokeConfig, bytes]:
    """[invoke] and the example request init writes for an engine preset: the contract's primary route (route= for
    vLLM; TEI takes none, and SGLang's adapter reads only the body's op), its Content-Type and its catalog example,
    filled (the tokenizer's mask token)."""
    from gpubox.contracts import catalog
    from gpubox.serve_runtime.routes import with_route

    cat = catalog.load()
    primary = cat.contract(task, engine, deployment=dep).primary
    invoke = InvokeConfig(
        content_type=cat.example_type(primary.example),
        accept=primary.accept,
        custom_attributes=None if engine in {"tei", "sglang"} else with_route(primary.path),
        example=f"examples/{primary.example}",
    )
    return invoke, cat.filled(primary.example, mask_token(mask))


def mask_token(mask: object) -> str:
    """The tokenizer's mask token as an example takes it: tokenizer_config.json's string (or its AddedToken table's
    content) when it is a usable one, else the catalog's [MASK]."""
    from gpubox.contracts import catalog

    token = mask.get("content") if isinstance(mask, dict) else mask  # tokenizers write an AddedToken table too
    return token if isinstance(token, str) and 0 < len(token) <= MASK_MAX else catalog.MASK


def write_example(app_dir: Path, invoke: InvokeConfig, body: bytes) -> list[str]:
    """The [invoke] example under app_dir, unless a file is already there (init keeps the user's own), through fsops
    (R2): the app dir made no-follow and the file created O_EXCL|O_NOFOLLOW, so a link planted at examples/ or at the
    example is refused, never written through. Returns what it made."""
    fsops.make_app_dir(app_dir)
    return fsops.create_tree(app_dir, {invoke.example: body}) if invoke.example else []


def write_invoke(app_dir: Path, *, task: str, engine: str, dep: str, mask_token: object) -> InvokeConfig:
    """An engine preset's [invoke] and its example, written under app_dir/examples/ as init writes them (init_invoke,
    then write_example): what a gpubox.toml pointed at another model needs, so its smoke request fits the contract
    plan checks. `mask_token`: the tokenizer's mask_token as tokenizer_config.json has it (a string, a table or
    None)."""
    invoke, body = init_invoke(task, engine, dep, mask_token)
    write_example(app_dir, invoke, body)
    return invoke

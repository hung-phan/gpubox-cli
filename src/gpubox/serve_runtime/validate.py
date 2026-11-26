"""Request validation against vendored, self-contained JSON Schema 2020-12 documents (study 6.2). The schemas are
built at bump time (scripts/bump_schemas.py) with gpubox's overlays already applied, so nothing is patched at run time.
Unknown fields pass as extras unless the upstream schema itself closes the object.

The store trusts nothing it reads (Task 7 review I1, I2):
- It reads only the package's own schemas folder, never a caller's, and checks each file's sha256 against
  SOURCES.json before parsing it.
- A schema whose $ref leaves the document, or that names an $id, $anchor, $dynamicRef or $dynamicAnchor, is
  refused. Validators sit on an empty registry with no retrieval, so no $ref ever reaches the network.
- A body nested deeper than MAX_DEPTH, or holding more than MAX_VALUES values, is refused before validation, and a
  RecursionError inside it is the same 400."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from referencing import Registry

from .errors import ContractError

HERE = Path(__file__).resolve().parent
# The package's own schemas: gpubox's src/gpubox/contracts/schemas/, or, in a Ray app, the copy beside the runtime
# (app/gpubox_serve/schemas/). Decided by where this module lives, never by a caller.
ROOT = HERE.parent / "contracts" / "schemas" if __name__ == "gpubox.serve_runtime.validate" else HERE / "schemas"
# A vendored schema's id, matched whole: hf/fill-mask.input, oip/inference-request; never a path out of the store.
SCHEMA_ID = re.compile(r"[a-z0-9-]+/[a-z0-9-]+(?:\.[a-z0-9-]+)*")
SCHEMA_MAX = 256 * 2**10  # the largest schema or SOURCES.json read (the biggest is about 10 KB)
MESSAGE_MAX = 300  # a refusal quotes the bad value; a long input isn't echoed back whole
MAX_DEPTH = 64  # nesting levels of objects and arrays: an OIP tensor of rank 60 still fits
# Values (every object, array and scalar) in one body: above what InvokeEndpoint's 6 MB can carry (about 3.1M at two
# bytes each), so it binds only a runtime fed a larger body. Counting stops at the first value past it.
MAX_VALUES = 1 << 22
ERRORS_MAX = 64  # the schema errors a refusal ranks (best_match): the walk stops at the 64th
IDENTIFIERS = ("$id", "$anchor", "$dynamicRef", "$dynamicAnchor")


def pointer(path) -> str:
    """A JSON pointer (RFC 6901) to the failing value; "/" is the whole document."""
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in path) if path else "/"


def read_capped(path: Path, cap: int = SCHEMA_MAX) -> bytes:
    """A file's bytes, refused past `cap` before anything parses them."""
    with path.open("rb") as fh:
        data = fh.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"{path.name} is over {cap} bytes: not a vendored schema")
    return data


def self_contained(doc) -> None:
    """Refuse a schema any of whose $refs leaves the document, or that names an identifier a $ref could resolve to
    outside it. Every key counts, property names included: the check fails closed."""
    stack = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            ref = node.get("$ref", "#")
            named = [k for k in IDENTIFIERS if k in node]
            if not isinstance(ref, str) or not ref.startswith("#") or named:
                raise ValueError(f"not a self-contained schema: {'$ref ' + repr(ref) if not named else named[0]}")
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def read_schema(path: Path, sha256: str) -> dict:
    """A vendored schema, only when its bytes are the ones SOURCES.json hashed, and only when self-contained."""
    raw = read_capped(path)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{path.name} differs from the sha256 SOURCES.json records for it")
    doc = json.loads(raw)
    self_contained(doc)
    return doc


def validator_for(doc: dict) -> Draft202012Validator:
    """A validator on an empty registry: internal $refs resolve in the document, nothing is ever retrieved."""
    return Draft202012Validator(doc, registry=Registry())


def bounded(doc, max_depth: int = MAX_DEPTH, max_values: int = MAX_VALUES) -> None:
    """Refuse a body nested deeper than `max_depth` objects and arrays, or holding more than `max_values` values,
    without recursion: the walk keeps only containers on its stack."""
    values, stack = 1, [(doc, 1)] if isinstance(doc, (dict, list)) else []
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            raise ContractError(400, "invalid-request", f"/: the body nests deeper than {max_depth} levels", param="/")
        for child in node.values() if isinstance(node, dict) else node:
            values += 1
            if values > max_values:
                raise ContractError(400, "invalid-request", f"/: the body has more than {max_values} values", param="/")
            if isinstance(child, (dict, list)):
                stack.append((child, depth + 1))


def refusal(validator: Draft202012Validator, doc) -> ContractError | None:
    """The 400 for a document the schema refuses (its `param` the JSON pointer to the most relevant of its first
    ERRORS_MAX failures: a body of millions of bad values is refused after a bounded walk), or None for a valid one. A
    RecursionError while validating is a 400 too, never a crash."""
    try:
        error = best_match(itertools.islice(validator.iter_errors(doc), ERRORS_MAX))
    except RecursionError:
        return ContractError(400, "invalid-request", "/: the body nests too deep to validate", param="/")
    if error is None:
        return None
    where = pointer(error.absolute_path)
    message = error.message if len(error.message) <= MESSAGE_MAX else error.message[:MESSAGE_MAX] + "..."
    return ContractError(400, "invalid-request", f"{where}: {message}", param=where)


class SchemaStore:
    """The package's vendored schemas (one store per app: its validators live as long as the replica)."""

    def __init__(self):
        self._sources: dict | None = None
        self._validators: dict[str, Draft202012Validator] = {}

    def validator(self, schema_id: str) -> Draft202012Validator:
        if schema_id not in self._validators:
            if self._sources is None:
                self._sources = json.loads(read_capped(ROOT / "SOURCES.json"))["schemas"]
            entry = self._sources.get(schema_id) if SCHEMA_ID.fullmatch(schema_id) else None
            if not isinstance(entry, dict):
                raise ValueError(f"not a vendored schema id: {schema_id!r}")
            self._validators[schema_id] = validator_for(read_schema(ROOT / f"{schema_id}.json", entry["sha256"]))
        return self._validators[schema_id]

    def check(self, schema_id: str, doc) -> None:
        """Nothing for a valid request (or a route with no schema); else ContractError 400 `invalid-request`."""
        if not schema_id:
            return
        validator = self.validator(schema_id)
        bounded(doc)
        error = refusal(validator, doc)
        if error is not None:
            raise error

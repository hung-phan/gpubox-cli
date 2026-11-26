"""Vendor the request schemas the Ray contract runtime validates (task-endpoints study 6.2) from their published
sources at pinned commits, as self-contained JSON Schema 2020-12 documents, then apply gpubox's overlays (RFC 6902
patches in src/gpubox/contracts/overlays/, the only schema bytes gpubox writes). Writes src/gpubox/contracts/schemas/
and SOURCES.json, and copies each source's licence. TEI and vLLM validate their own requests, so only Ray routes are
here.

  uv run --group dev --group spike python scripts/bump_schemas.py write <huggingface.js> <openai-python> <open-inference-protocol>
  uv run --group dev --group spike python scripts/bump_schemas.py check [--offline]

`check --offline` fetches nothing: it checks the vendored files against SOURCES.json, the bump's own transforms and
the overlays (verify). Each argument is a commit sha. Every file is small (SOURCE_MAX): the script never reads a big file.
- huggingface.js: each task's spec/input.json (JSON Schema draft-06) and the common-definitions.json it refers to.
  It has no text2text-generation spec any more (transformers 5 removed that pipeline); catalog.json gives that route
  summarization's request, which is the same one.
- open-inference-protocol: open_inference_rest.yaml (OpenAPI 3.0), its inference_request component.
- openai-python: the speech request type OpenAI's SDK generator writes from OpenAI's OpenAPI document. That document
  is 4.8 MB; the type is 2 KB. It is read as Python syntax (ast, never imported or run) and written as JSON Schema.
  The bounds the type states only in its docstrings are in the overlay, with `model` made optional.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import sys
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src/gpubox/contracts/schemas"
OVERLAYS = REPO / "src/gpubox/contracts/overlays"
SCHEMA_2020 = "https://json-schema.org/draft/2020-12/schema"
SOURCE_MAX = 256 * 2**10  # the largest source file read (the biggest is about 11 KB)
HF_TASKS = (
    "feature-extraction",
    "text-classification",
    "token-classification",
    "zero-shot-classification",
    "fill-mask",
    "question-answering",
    "summarization",
    "image-classification",
    "zero-shot-image-classification",
    "object-detection",
    "image-segmentation",
    "zero-shot-object-detection",
    "image-to-text",
    "automatic-speech-recognition",
    "audio-classification",
    "text-to-speech",
)
HF = "https://raw.githubusercontent.com/huggingface/huggingface.js/{c}/packages/tasks/src/tasks/{p}"
HF_IDS = "/inference/schemas/"  # the specs' own $id and $ref prefix for packages/tasks/src/tasks/
OPENAI = "https://raw.githubusercontent.com/openai/openai-python/{c}/src/openai/types/{p}"
SPEECH = ("audio", "speech_create_params", "SpeechCreateParams")  # package, module, TypedDict
OIP = "https://raw.githubusercontent.com/kserve/open-inference-protocol/{c}/specification/protocol/open_inference_rest.yaml"
LICENSES = {
    "huggingface.js": "https://raw.githubusercontent.com/huggingface/huggingface.js/{c}/LICENSE",
    "openai-python": "https://raw.githubusercontent.com/openai/openai-python/{c}/LICENSE",
    "open-inference-protocol": "https://raw.githubusercontent.com/kserve/open-inference-protocol/{c}/LICENSE",
}
EXPECTED_LICENSE = {"huggingface.js": "MIT", "openai-python": "Apache-2.0", "open-inference-protocol": "Apache-2.0"}
DROPPED = {"$defs", "definitions", "$schema", "$id"}  # bundling rebuilds $defs from what is referenced
# Where a schema's keys aren't keywords (Task 7 review M6): these keywords map names (fields, patterns, defs) to
# schemas, and these hold instance data (as do OpenAPI's x- extensions), kept as they are.
NAME_MAPS = {"properties", "patternProperties", "dependentSchemas", "$defs", "definitions"}
DATA = {"enum", "const", "default", "examples", "example"}


def is_data(keyword: str) -> bool:
    return keyword in DATA or keyword.startswith("x-")


def capped(data: bytes, url: str) -> bytes:
    if len(data) > SOURCE_MAX:
        raise ValueError(f"{url} is over {SOURCE_MAX} bytes: not a source this script reads")
    return data


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310  fixed https URLs
        return capped(r.read(SOURCE_MAX + 1), url)


def read_local(path: Path) -> bytes:
    """A vendored file's bytes, refused past SOURCE_MAX before anything parses them."""
    with path.open("rb") as fh:
        return capped(fh.read(SOURCE_MAX + 1), str(path))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nullable(node):
    """OpenAPI's `nullable: true` as JSON Schema's `type: [..., "null"]`, and string defaults of "null" dropped, so
    `"x": null` validates where the source says it may (study 6.2). Only where a schema is: a field named `nullable`
    and example data are left alone."""
    if isinstance(node, list):
        return [nullable(v) for v in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k in NAME_MAPS and isinstance(v, dict):
            out[k] = {name: nullable(schema) for name, schema in v.items()}
        else:
            out[k] = copy.deepcopy(v) if is_data(k) else nullable(v)
    if out.pop("nullable", False) and "type" in out:
        t = out["type"]
        out["type"] = sorted({*(t if isinstance(t, list) else [t]), "null"})
    if out.get("default") == "null":
        out.pop("default")
    return out


def bundle(root: dict, resolve: Callable[[str], dict] | None, *, base: dict | None = None) -> dict:
    """Inline every $ref into $defs (internal `#/...`, or another file's `<file>#/...` through `resolve(file)`), so the
    document stands alone. `base` is the document the root's internal refs point into (an OpenAPI document whose
    component is the root), else the root. A def is named by its last pointer part, prefixed with its file's stem
    when it comes from another file; two different targets with one name are refused."""
    defs: dict = {}
    origin: dict[str, tuple[str, str]] = {}

    def keywords(node: dict, here: dict, here_file: str) -> dict:
        """A schema's keywords walked, DROPPED ones gone; a name map's names and instance data kept as they are."""
        out = {}
        for k, v in node.items():
            if k in DROPPED or k == "$ref":
                continue
            if k in NAME_MAPS and isinstance(v, dict):
                out[k] = {name: walk(schema, here, here_file) for name, schema in v.items()}
            else:
                out[k] = copy.deepcopy(v) if is_data(k) else walk(v, here, here_file)
        return out

    def walk(node, here: dict, here_file: str):
        if isinstance(node, list):
            return [walk(v, here, here_file) for v in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if not isinstance(ref, str):
            return keywords(node, here, here_file)
        file, _, frag = ref.partition("#")
        if not file:
            doc, doc_file = here, here_file
        elif resolve is None:
            raise ValueError(f"{ref}: no resolver for another file")
        else:
            doc, doc_file = resolve(file), file
        parts = [p for p in frag.split("/") if p]
        target = doc
        for part in parts:
            target = target[part]
        stem = doc_file.rsplit("/", 1)[-1].removesuffix(".json").removesuffix(".yaml")
        name = (f"{stem}." if doc_file else "") + (parts[-1] if parts else "root")
        if origin.setdefault(name, (doc_file, frag)) != (doc_file, frag):
            raise ValueError(f"two $refs bundle as {name}: {origin[name]} and {(doc_file, frag)}")
        if name not in defs:
            defs[name] = {}  # a recursive ref finds it here and stops
            defs[name] = walk(copy.deepcopy(target), doc, doc_file)
        return {**keywords(node, here, here_file), "$ref": f"#/$defs/{name}"}

    body = walk(root, root if base is None else base, "")
    return {"$schema": SCHEMA_2020, **body, **({"$defs": defs} if defs else {})}


def hoist(bundled: dict, name: str) -> dict:
    """A bundle of `{"$ref": "#/$defs/<name>"}` with that def as the document itself."""
    doc, defs = {k: v for k, v in bundled.items() if k not in {"$defs", "$ref"}}, dict(bundled.get("$defs", {}))
    if bundled.get("$ref") != f"#/$defs/{name}" or name not in defs:
        raise ValueError(f"the bundle's root isn't {name}")
    top = defs.pop(name)
    if f'"#/$defs/{name}"' in json.dumps(defs) + json.dumps(top):
        raise ValueError(f"{name} can't be the document: a def still refers to it")
    return {**doc, **top, **({"$defs": defs} if defs else {})}


# Reading an SDK module's TypedDict request type as JSON Schema. Only the typing forms OpenAI's generated types use;
# anything else is refused, never guessed.
SCALARS = {
    "str": {"type": "string"},
    "float": {"type": "number"},
    "int": {"type": "integer"},
    "bool": {"type": "boolean"},
    "None": {"type": "null"},
    "object": {},
}
ARRAYS = {"List", "list", "Sequence", "SequenceNotStr", "Iterable"}
MAPS = {"Dict", "dict", "Mapping"}


class _Module:
    def __init__(self, source: str):
        tree = ast.parse(source)
        self.aliases: dict[str, ast.expr] = {}
        self.classes: dict[str, ast.ClassDef] = {}
        self.imports: dict[str, str] = {}  # name -> sibling module, from `from .module import name`
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                if isinstance(node.annotation, ast.Name) and node.annotation.id == "TypeAlias":
                    self.aliases[node.target.id] = node.value
            elif isinstance(node, ast.ClassDef) and any(
                isinstance(b, ast.Name) and b.id == "TypedDict" for b in node.bases
            ):
                self.classes[node.name] = node
            elif isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                self.imports.update({a.asname or a.name: node.module for a in node.names})


def typed_dict(source: str, cls: str, module: Callable[[str], str]) -> dict:
    """JSON Schema 2020-12 for the TypedDict `cls` in `source`. `module(name)` is the source of a sibling module named
    in a `from .name import X`."""
    defs: dict = {}
    loaded: dict[str, _Module] = {}

    def mod(name: str) -> _Module:
        if name not in loaded:
            loaded[name] = _Module(module(name))
        return loaded[name]

    def name_of(expr: ast.expr) -> str:
        return expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else ""

    def conv(expr: ast.expr, m: _Module, where: str) -> dict:
        if isinstance(expr, ast.Constant) and expr.value is None:
            return {"type": "null"}
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return {"anyOf": [conv(expr.left, m, where), conv(expr.right, m, where)]}
        if isinstance(expr, ast.Subscript):
            head, args = name_of(expr.value), expr.slice
            items = list(args.elts) if isinstance(args, ast.Tuple) else [args]
            if head in {"Required", "NotRequired"}:
                return conv(items[0], m, where)
            if head == "Literal" and all(isinstance(i, ast.Constant) for i in items):
                values = [i.value for i in items]  # pyrefly: ignore[missing-attribute]  all Constants, checked
                return (
                    {"type": "string", "enum": values} if all(isinstance(v, str) for v in values) else {"enum": values}
                )
            if head == "Union":
                return {"anyOf": [conv(i, m, where) for i in items]}
            if head == "Optional":
                return {"anyOf": [conv(items[0], m, where), {"type": "null"}]}
            if head in ARRAYS and len(items) == 1:
                return {"type": "array", "items": conv(items[0], m, where)}
            if head in MAPS and len(items) == 2:
                return {"type": "object", "additionalProperties": conv(items[1], m, where)}
        if isinstance(expr, ast.Name):
            if expr.id in SCALARS:
                return dict(SCALARS[expr.id])
            if expr.id in m.aliases:
                return conv(m.aliases[expr.id], m, where)
            if expr.id in m.classes:
                if expr.id not in defs:
                    defs[expr.id] = {}
                    defs[expr.id] = cls_schema(m.classes[expr.id], m)
                return {"$ref": f"#/$defs/{expr.id}"}
            if expr.id in m.imports:
                other = mod(m.imports[expr.id])
                return conv(ast.Name(id=expr.id, ctx=ast.Load()), other, where)
        raise ValueError(f"{where}: can't read {ast.unparse(expr)} as JSON Schema")

    def cls_schema(node: ast.ClassDef, m: _Module) -> dict:
        total = next(
            (k.value.value for k in node.keywords if k.arg == "total" and isinstance(k.value, ast.Constant)), True
        )
        props: dict = {}
        required: list[str] = []
        body = node.body
        for i, stmt in enumerate(body):
            if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
                continue
            field = stmt.target.id
            schema = conv(stmt.annotation, m, f"{node.name}.{field}")
            head = name_of(stmt.annotation.value) if isinstance(stmt.annotation, ast.Subscript) else ""
            if head == "Required" or (total and head != "NotRequired"):
                required.append(field)
            nxt = body[i + 1] if i + 1 < len(body) else None
            if isinstance(nxt, ast.Expr) and isinstance(nxt.value, ast.Constant) and isinstance(nxt.value.value, str):
                schema["description"] = inspect.cleandoc(nxt.value.value)
            props[field] = schema
        out = {"title": node.name, "type": "object", "properties": props, "required": required}
        doc = ast.get_docstring(node)
        return {**out, "description": doc} if doc else out

    top = _Module(source)
    if cls not in top.classes:
        raise ValueError(f"no TypedDict {cls}")
    root = cls_schema(top.classes[cls], top)
    return {"$schema": SCHEMA_2020, **root, **({"$defs": defs} if defs else {})}


def apply_patch(doc: dict, ops: list[dict]) -> dict:
    import jsonpatch  # dev only: overlays are applied here, never at run time

    return jsonpatch.apply_patch(doc, ops)


def hf_path(ref_file: str) -> str:
    """A spec's $id-style path as its file under packages/tasks/src/tasks/: <task>/input.json is <task>/spec/input.json."""
    if not ref_file.startswith(HF_IDS):
        raise ValueError(f"{ref_file} isn't a huggingface.js task spec")
    task, _, name = ref_file.removeprefix(HF_IDS).rpartition("/")
    return f"{task}/spec/{name}" if task else name


def licence_kind(text: str) -> str:
    if "Permission is hereby granted, free of charge" in text and "MIT" in text:
        return "MIT"
    if "Apache License" in text and "Version 2.0" in text:
        return "Apache-2.0"
    return ""


def build(hf_commit: str, oai_commit: str, oip_commit: str) -> dict[str, tuple[dict, dict]]:
    """Schema id -> (document, its SOURCES.json entry without the document's own sha256)."""
    out: dict[str, tuple[dict, dict]] = {}
    fetched: dict[str, bytes] = {}

    def fetch(url: str) -> bytes:
        if url not in fetched:
            fetched[url] = get(url)
        return fetched[url]

    def entry(url: str, licence: str, also: list[str] | None = None) -> dict:
        extra = [{"source": u, "sha256": sha256(fetch(u))} for u in sorted(set(also or ()))]
        return {
            "source": url,
            "upstream_sha256": sha256(fetch(url)),
            "license": licence,
            **({"also": extra} if extra else {}),
        }

    for task in HF_TASKS:
        url = HF.format(c=hf_commit, p=f"{task}/spec/input.json")
        used: set[str] = set()

        def hf_file(ref: str, used=used) -> dict:
            u = HF.format(c=hf_commit, p=hf_path(ref))
            used.add(u)
            return json.loads(fetch(u))

        doc = nullable(bundle(json.loads(fetch(url)), hf_file))
        out[f"hf/{task}.input"] = (doc, entry(url, "huggingface.js", sorted(used)))
    package, module, cls = SPEECH
    url = OPENAI.format(c=oai_commit, p=f"{package}/{module}.py")
    siblings: list[str] = []

    def sibling(name: str) -> str:
        siblings.append(OPENAI.format(c=oai_commit, p=f"{package}/{name}.py"))
        return fetch(siblings[-1]).decode("utf-8")

    speech = typed_dict(fetch(url).decode("utf-8"), cls, sibling)
    out["openai/create-speech"] = (speech, entry(url, "openai-python", siblings))
    import yaml  # PyYAML, in the spike group (cfn-lint depends on it)

    url = OIP.format(c=oip_commit)
    oip = yaml.safe_load(fetch(url))
    req = hoist(
        nullable(bundle({"$ref": "#/components/schemas/inference_request"}, None, base=oip)), "inference_request"
    )
    out["oip/inference-request"] = (req, entry(url, "open-inference-protocol"))
    for sid, (doc, meta) in list(out.items()):
        overlay = OVERLAYS / f"{sid.replace('/', '.')}.json"
        if overlay.exists():
            ops = json.loads(overlay.read_text(encoding="utf-8"))
            out[sid] = (apply_patch(doc, ops["patch"]), {**meta, "overlay": overlay.name, "overlay_version": ops["v"]})
    return out


def text_of(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write(hf_commit: str, oai_commit: str, oip_commit: str) -> None:
    commits = {"huggingface.js": hf_commit, "openai-python": oai_commit, "open-inference-protocol": oip_commit}
    licences = {}
    for name, url in LICENSES.items():
        raw = get(url.format(c=commits[name]))
        kind = licence_kind(raw.decode("utf-8", errors="replace"))
        if kind != EXPECTED_LICENSE[name]:
            raise SystemExit(f"{name}'s licence reads as {kind or 'unknown'}, not {EXPECTED_LICENSE[name]}: ask first")
        licences[name] = (raw, {"source": url.format(c=commits[name]), "sha256": sha256(raw), "spdx": kind})
    built = build(hf_commit, oai_commit, oip_commit)
    for old in OUT.glob("*/*.json"):
        old.unlink()  # a schema no longer built goes
    schemas = {}
    for sid, (doc, meta) in sorted(built.items()):
        path = OUT / f"{sid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        text = text_of(doc)
        path.write_text(text, encoding="utf-8")
        schemas[sid] = {**meta, "sha256": sha256(text.encode("utf-8"))}
    (OUT / "LICENSES").mkdir(exist_ok=True)
    for name, (raw, _meta) in licences.items():
        (OUT / "LICENSES" / f"{name}.txt").write_bytes(raw)
    sources = {
        "commits": commits,
        "licenses": {name: meta for name, (_raw, meta) in licences.items()},
        "schemas": schemas,
        "source": "scripts/bump_schemas.py",
        "sha256": sha256(json.dumps(schemas, sort_keys=True).encode("utf-8")),
    }
    (OUT / "SOURCES.json").write_text(json.dumps(sources, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(schemas)} schemas to {OUT.relative_to(REPO)}")


MISSING = object()


def at_pointer(doc, path: str):
    """The value at an RFC 6901 pointer, or MISSING."""
    node = doc
    for raw in path.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and key in node:
            node = node[key]
        elif isinstance(node, list) and key.isdigit() and int(key) < len(node):
            node = node[int(key)]
        else:
            return MISSING
    return node


def verify(out: Path = OUT) -> list[str]:
    """Offline (no source is fetched): what is wrong with the vendored folder `out`. Every file is a recorded schema, a
    recorded licence or SOURCES.json, with the sha256 SOURCES.json gives it; each schema is written as the bump writes
    it and is unchanged when the bump's own transforms run on it again (so a change to them that would rewrite a
    schema shows); and each overlay's version is recorded and its added or replaced values are in place."""
    problems: list[str] = []
    sources = json.loads(read_local(out / "SOURCES.json"))
    schemas, licences = sources["schemas"], sources["licenses"]
    if sources.get("sha256") != sha256(json.dumps(schemas, sort_keys=True).encode("utf-8")):
        problems.append("SOURCES.json: its sha256 isn't the hash of its schemas")
    recorded = {f"{sid}.json" for sid in schemas} | {f"LICENSES/{n}.txt" for n in licences} | {"SOURCES.json"}
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    problems += [f"{f.removesuffix('.json')}: on disk, not in SOURCES.json" for f in sorted(on_disk - recorded)]
    problems += [f"{f.removesuffix('.json')}: in SOURCES.json, not on disk" for f in sorted(recorded - on_disk)]
    for name, lic in sorted(licences.items()):
        path = out / "LICENSES" / f"{name}.txt"
        if path.is_file() and sha256(read_local(path)) != lic["sha256"]:
            problems.append(f"LICENSES/{name}.txt: its sha256 isn't SOURCES.json's")
    for sid, entry in sorted(schemas.items()):
        path = out / f"{sid}.json"
        if not path.is_file():
            continue
        raw = read_local(path)
        if sha256(raw) != entry["sha256"]:
            problems.append(f"{sid}: its sha256 isn't SOURCES.json's")
        try:
            doc = json.loads(raw)
        except ValueError:
            problems.append(f"{sid}: not JSON")
            continue
        if not isinstance(doc, dict) or text_of(doc) != raw.decode("utf-8"):
            problems.append(f"{sid}: not written as the bump writes it")
        elif text_of(nullable(bundle(doc, None))) != text_of(doc):
            problems.append(f"{sid}: the bump's transforms would change it")
        overlay = OVERLAYS / f"{sid.replace('/', '.')}.json"
        if not overlay.exists():
            if "overlay" in entry:
                problems.append(f"{sid}: SOURCES.json records {entry['overlay']}, which doesn't exist")
            continue
        ops = json.loads(read_local(overlay))
        if (entry.get("overlay"), entry.get("overlay_version")) != (overlay.name, ops["v"]):
            problems.append(f"{sid}: SOURCES.json doesn't record {overlay.name} v{ops['v']}")
        for op in ops["patch"]:
            if op["op"] in {"add", "replace"} and at_pointer(doc, op["path"]) != op["value"]:
                problems.append(f"{sid}: {op['path']} isn't the value {overlay.name} gives it")
    return problems


def check(offline: bool = False) -> int:
    """The offline checks (verify), then, unless `offline`, a rebuild from the recorded commits: drift is a vendored
    schema that differs from what its sources give now."""
    drift = verify(OUT)
    if not offline:
        sources = json.loads(read_local(OUT / "SOURCES.json"))
        c = sources["commits"]
        built = build(c["huggingface.js"], c["openai-python"], c["open-inference-protocol"])
        drift += [f"{sid}: built or recorded, not both" for sid in sorted(set(built) ^ set(sources["schemas"]))]
        drift += [
            f"{sid}: its sources give another schema"
            for sid, (doc, _) in built.items()
            if sid in sources["schemas"] and text_of(doc) != read_local(OUT / f"{sid}.json").decode("utf-8")
        ]
    print("drift: " + "; ".join(drift) if drift else "no drift" + (" (offline)" if offline else ""))
    return 1 if drift else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["write"] and len(sys.argv) == 5:
        write(*sys.argv[2:5])
    elif sys.argv[1:] in (["check"], ["check", "--offline"]):
        raise SystemExit(check(offline=sys.argv[2:] == ["--offline"]))
    else:
        raise SystemExit(__doc__)

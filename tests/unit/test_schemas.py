"""The vendored schemas (Task 7): self-contained 2020-12 documents, hashed in SOURCES.json, and every Ray route's
example is valid against its schema (study 6.2's unit test). The store reads only its own folder, checks each file
against SOURCES.json, never resolves a $ref outside the document, and bounds a body before validating it (Task 7
review I1, I2, M1). Every body here is tiny: nothing measures or reproduces a blow-up."""

import hashlib
import importlib
import importlib.util
import inspect
import json
import shutil
import sys
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from referencing.exceptions import Unresolvable

from gpubox.contracts import catalog
from gpubox.serve_runtime import validate
from gpubox.serve_runtime.errors import ContractError
from gpubox.serve_runtime.validate import MAX_DEPTH, SchemaStore, pointer

ROOT = Path(str(resources.files("gpubox.contracts").joinpath("schemas")))
OVERLAYS = ROOT.parent / "overlays"
SOURCES = json.loads((ROOT / "SOURCES.json").read_text(encoding="utf-8"))
CAT = catalog.load()
# Keywords no vendored schema or overlay may carry without a review: regexes (backtracking), format (checking is off,
# so it would only look like a check), and the identifiers and dynamic refs that let a $ref leave the document.
NEEDS_REVIEW = {"pattern", "patternProperties", "format", "$id", "$anchor", "$dynamicRef", "$dynamicAnchor"}


def filled(name: str) -> dict:
    """An example as init fills it (Task 10, Task 15): the mask token and the example image."""
    return json.loads(CAT.example(name).decode("utf-8").replace("{mask}", "[MASK]").replace("{image_base64}", "AAAA"))


def keys_in(node) -> set[str]:
    """Every dict key anywhere in a JSON document (property names too: the check fails closed)."""
    found, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, dict):
            found |= set(n)
            stack.extend(n.values())
        elif isinstance(n, list):
            stack.extend(n)
    return found


def refs_in(node) -> set[str]:
    found, stack = set(), [node]
    while stack:
        n = stack.pop()
        if isinstance(n, dict):
            if isinstance(n.get("$ref"), str):
                found.add(n["$ref"])
            stack.extend(n.values())
        elif isinstance(n, list):
            stack.extend(n)
    return found


def nested(depth: int, leaf: object = 0) -> list:
    """`depth` lists (at least one), one inside the other, around `leaf` (built without recursion)."""
    out: list = [leaf]
    for _ in range(depth - 1):
        out = [out]
    return out


@pytest.mark.parametrize("sid", sorted(SOURCES["schemas"]))
def test_each_schema_is_valid_self_contained_and_hashed(sid):
    text = (ROOT / f"{sid}.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    Draft202012Validator.check_schema(doc)
    assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert all(r.startswith("#/$defs/") for r in refs_in(doc))  # every $ref is internal
    assert "nullable" not in json.dumps(doc)  # OpenAPI's keyword, converted at bump time
    assert NEEDS_REVIEW.isdisjoint(keys_in(doc)), NEEDS_REVIEW & keys_in(doc)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == SOURCES["schemas"][sid]["sha256"]
    entry = SOURCES["schemas"][sid]
    assert entry["source"].startswith("https://raw.githubusercontent.com/") and len(entry["upstream_sha256"]) == 64
    assert entry["license"] in SOURCES["licenses"]


@pytest.mark.parametrize("overlay", sorted(p.name for p in OVERLAYS.glob("*.json")))
def test_no_overlay_adds_a_keyword_that_needs_review(overlay):
    ops = json.loads((OVERLAYS / overlay).read_text(encoding="utf-8"))["patch"]
    for op in ops:
        assert op["path"].rsplit("/", 1)[-1] not in NEEDS_REVIEW, (overlay, op)
        assert NEEDS_REVIEW.isdisjoint(keys_in(op.get("value"))), (overlay, op)


def test_the_review_check_sees_a_planted_keyword_at_any_depth():
    planted = {"properties": {"a": {"anyOf": [{"type": "string", "pattern": "(a+)+$"}]}}, "$defs": {"b": {"$id": "x"}}}
    assert NEEDS_REVIEW & keys_in(planted) == {"pattern", "$id"}


def test_the_schemas_folder_holds_only_recorded_files():
    """Nothing in schemas/ escapes the hash and the model-name guard's skip: every file is a recorded schema, a recorded
    licence or SOURCES.json."""
    on_disk = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()}
    recorded = {f"{sid}.json" for sid in SOURCES["schemas"]} | {f"LICENSES/{n}.txt" for n in SOURCES["licenses"]}
    assert on_disk == recorded | {"SOURCES.json"}


def test_the_sources_file_pins_commits_and_licences():
    assert set(SOURCES["commits"]) == set(SOURCES["licenses"]) and all(
        len(c) == 40 for c in SOURCES["commits"].values()
    )
    for name, lic in SOURCES["licenses"].items():
        text = (ROOT / "LICENSES" / f"{name}.txt").read_bytes()
        assert hashlib.sha256(text).hexdigest() == lic["sha256"] and lic["spdx"] in {"MIT", "Apache-2.0"}
    assert SOURCES["sha256"] == hashlib.sha256(json.dumps(SOURCES["schemas"], sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("sid", sorted(SOURCES["schemas"]))
def test_no_vendored_schema_refers_back_to_itself(sid):
    """I1: a recursive schema validates element by element and keeps every branch's errors. The OIP overlay makes
    tensor_data a plain array (the stub checks the elements against shape and datatype)."""
    doc = json.loads((ROOT / f"{sid}.json").read_text(encoding="utf-8"))
    defs = doc.get("$defs", {})
    edges = {name: {r.removeprefix("#/$defs/") for r in refs_in(body)} for name, body in defs.items()}
    for start in defs:
        seen, todo = set(), list(edges[start])
        while todo:
            name = todo.pop()
            assert name != start, (sid, start)
            if name not in seen:
                seen.add(name)
                todo.extend(edges.get(name, ()))
    assert json.loads((ROOT / "oip/inference-request.json").read_text())["$defs"]["tensor_data"] == {"type": "array"}
    assert SOURCES["schemas"]["oip/inference-request"]["overlay"] == "oip.inference-request.json"


def test_a_tiny_deeply_nested_body_is_a_400_not_a_crash():
    """I1: 200 levels of `data` is a body of about 500 bytes; before the fix it raised RecursionError (a 500)."""
    body = {"inputs": [{"name": "x", "shape": [1], "datatype": "FP32", "data": nested(200)}]}
    assert len(json.dumps(body)) < 600
    store = SchemaStore()
    for sid, doc in (
        ("oip/inference-request", body),
        ("hf/text-classification.input", {"inputs": "x", "extra": nested(200)}),
    ):
        with pytest.raises(ContractError) as e:
            store.check(sid, doc)
        assert (e.value.status, e.value.code, e.value.param) == (400, "invalid-request", "/")
        assert f"deeper than {MAX_DEPTH}" in e.value.message


def test_the_depth_and_size_bounds_refuse_one_past_the_cap():
    doc = {"inputs": "x", "extra": nested(MAX_DEPTH - 1)}  # the object is level 1, so this is MAX_DEPTH levels
    SchemaStore().check("hf/text-classification.input", doc)
    with pytest.raises(ContractError, match="deeper than"):
        SchemaStore().check("hf/text-classification.input", {"inputs": "x", "extra": nested(MAX_DEPTH)})
    validate.bounded([[1, 2], {"a": [3]}], max_depth=3, max_values=7)  # 3 levels, 7 values with the containers
    with pytest.raises(ContractError, match="deeper than 2"):
        validate.bounded([[1, 2], {"a": [3]}], max_depth=2, max_values=7)
    with pytest.raises(ContractError, match="more than 6 values"):
        validate.bounded([[1, 2], {"a": [3]}], max_depth=3, max_values=6)
    validate.bounded("a scalar", max_depth=1, max_values=1)


def test_a_recursion_error_inside_validation_is_the_400():
    """The catch behind the depth bound, on a recursive schema of the test's own (the store loads none) and a 3 KB
    list nest: whatever the recursion limit, the client sees the family's 400."""
    recursive = Draft202012Validator(
        {"$ref": "#/$defs/t", "$defs": {"t": {"type": "array", "items": {"$ref": "#/$defs/t"}}}}
    )
    refusal = validate.refusal(recursive, nested(1500, leaf=[]))
    assert refusal is not None and (refusal.status, refusal.code, refusal.param) == (400, "invalid-request", "/")
    assert validate.refusal(recursive, nested(3, leaf=[])) is None


def test_every_ray_json_example_validates_against_its_route_schema():
    store, checked = SchemaStore(), 0
    for spec in CAT.tasks.values():
        for r in spec.engines.get("ray", ()):
            if r.schema and r.example.endswith(".json"):
                store.check(r.schema, filled(r.example))
                checked += 1
    assert checked >= 10


def test_the_speech_overlay_made_model_optional_and_kept_the_bounds():
    doc = json.loads((ROOT / "openai/create-speech.json").read_text(encoding="utf-8"))
    assert "model" not in doc["required"] and {"input", "voice"} <= set(doc["required"])
    assert SOURCES["schemas"]["openai/create-speech"]["overlay"] == "openai.create-speech.json"
    store = SchemaStore()
    store.check("openai/create-speech", {"input": "hi", "voice": {"id": "voice_1"}})
    for bad, where in (
        ({"input": "x" * 4097, "voice": "a"}, "/input"),
        ({"input": "hi", "voice": "a", "speed": 5}, "/speed"),
        ({"voice": "a"}, "/"),
    ):
        with pytest.raises(ContractError) as e:
            store.check("openai/create-speech", bad)
        assert (e.value.status, e.value.code, e.value.param) == (400, "invalid-request", where)


def test_a_refusal_names_the_json_pointer_and_extras_pass():
    store = SchemaStore()
    with pytest.raises(ContractError) as e:
        store.check("hf/zero-shot-classification.input", {"inputs": "x", "parameters": {"candidate_labels": "sports"}})
    assert e.value.param == "/parameters/candidate_labels" and e.value.message.startswith(
        "/parameters/candidate_labels: "
    )
    assert e.value.body("hf")["error_type"] == "invalid-request"
    with pytest.raises(ContractError) as e:
        store.check("hf/text-classification.input", ["not", "an", "object"])
    assert e.value.param == "/"
    store.check("hf/text-classification.input", {"inputs": "x", "an_extra": 1})  # not closed upstream: extras pass
    store.check("", {"anything": True})  # a route with no schema checks nothing


def test_a_refusal_never_echoes_a_long_input_whole():
    with pytest.raises(ContractError) as e:
        SchemaStore().check("hf/text-classification.input", {"inputs": ["x" * 5000]})
    assert len(e.value.message) < 400 and e.value.message.endswith("...")


def test_oip_tensors_pass_as_arrays_and_an_unknown_schema_id_is_refused():
    store = SchemaStore()
    store.check(
        "oip/inference-request",
        {"inputs": [{"name": "x", "shape": [2, 2], "datatype": "FP32", "data": [[1, 2], [3, 4]]}]},
    )
    for bad in (
        {"name": "x", "shape": [1], "datatype": "FP32"},
        {"name": "x", "shape": [1], "datatype": "FP32", "data": 1},
    ):
        with pytest.raises(ContractError):
            store.check("oip/inference-request", {"inputs": [bad]})
    for sid in ("../catalog", "hf/../../x", "HF/x", "hf/not-vendored.input"):
        with pytest.raises(ValueError, match="not a vendored schema"):
            store.check(sid, {})
    assert store.validator("oip/inference-request") is store.validator("oip/inference-request")  # read once


def test_the_store_reads_only_the_packages_own_folder():
    """I2: no root argument, so no caller can point it at a project's (agent-writable) copy."""
    assert list(inspect.signature(SchemaStore).parameters) == []
    assert validate.ROOT == ROOT
    with pytest.raises(TypeError):
        SchemaStore(ROOT)  # pyrefly: ignore[bad-argument-count]


def test_a_copied_runtime_reads_the_schemas_beside_it(tmp_path):
    """In a Ray app the runtime is app/gpubox_serve/ (serve_runtime's __init__); its schemas are copied beside it, and
    that copy is the only folder it reads."""
    pkg = tmp_path / "gpubox_serve"
    pkg.mkdir()
    for src in Path(validate.__file__).parent.glob("*.py"):
        shutil.copy(src, pkg / src.name)
    shutil.copytree(ROOT, pkg / "schemas")
    spec = importlib.util.spec_from_file_location(
        "gpubox_serve", pkg / "__init__.py", submodule_search_locations=[str(pkg)]
    )
    assert spec is not None and spec.loader is not None
    sys.modules["gpubox_serve"] = module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        copied = importlib.import_module("gpubox_serve.validate")
        assert pkg / "schemas" == copied.ROOT
        copied.SchemaStore().check("hf/fill-mask.input", {"inputs": "Paris is the [MASK] of France"})
    finally:
        for name in [n for n in sys.modules if n == "gpubox_serve" or n.startswith("gpubox_serve.")]:
            del sys.modules[name]


def test_a_schema_whose_bytes_differ_from_sources_is_refused(tmp_path):
    good = (ROOT / "hf/fill-mask.input.json").read_bytes()
    path = tmp_path / "s.json"
    path.write_bytes(good)
    assert validate.read_schema(path, hashlib.sha256(good).hexdigest())["$schema"].endswith("2020-12/schema")
    path.write_bytes(good.replace(b'"inputs"', b'"inputz"'))
    with pytest.raises(ValueError, match=r"SOURCES\.json"):
        validate.read_schema(path, hashlib.sha256(good).hexdigest())


def test_a_schema_file_over_the_cap_is_refused_before_it_is_parsed(tmp_path):
    path = tmp_path / "s.json"
    path.write_bytes(b"{" * 11)  # not JSON: a parse would say so; the cap answers first
    with pytest.raises(ValueError, match="over 10 bytes"):
        validate.read_capped(path, cap=10)
    path.write_bytes(b"{" * 10)
    assert validate.read_capped(path, cap=10) == b"{" * 10
    largest = max(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    assert largest <= validate.SCHEMA_MAX


@pytest.mark.parametrize(
    "doc",
    [
        {"$ref": "http://169.254.169.254/latest/meta-data"},
        {"properties": {"a": {"$ref": "other.json#/$defs/x"}}},
        {"anyOf": [{"$ref": "urn:x"}]},
        {"$ref": 5},
        {"$id": "https://example.invalid/s"},
        {"$defs": {"a": {"$anchor": "a"}}},
        {"items": {"$dynamicRef": "#a"}},
        {"$dynamicAnchor": "a"},
    ],
)
def test_refs_out_of_the_document_and_identifiers_are_refused(doc):
    with pytest.raises(ValueError, match="self-contained"):
        validate.self_contained(doc)


def test_an_internal_ref_is_self_contained_and_validators_never_retrieve():
    validate.self_contained({"$ref": "#/$defs/a", "$defs": {"a": {"type": "string"}}})
    # Built past the self-contained check on purpose: the empty registry has no retrieval, so a remote $ref is
    # unresolvable at once. A retrieval would reach for the network, which the unit tier refuses (UnitNetworkError).
    with pytest.raises(Unresolvable):
        validate.validator_for({"$ref": "https://example.invalid/x.json"}).is_valid({})


def test_pointers_escape_slashes_and_tildes():
    assert pointer([]) == "/" and pointer(["a", 0]) == "/a/0" and pointer(["a/b", "c~d"]) == "/a~1b/c~0d"

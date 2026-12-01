"""scripts/bump_schemas.py's transforms, on small synthetic sources shaped like the real ones: $ref bundling across
files, OpenAPI's nullable, hoisting a component to the top, and the SDK request type read as Python syntax. And the
offline check of the vendored files against those transforms (no network)."""

import importlib.util
import json
import shutil
import textwrap
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("bump_schemas", REPO / "scripts" / "bump_schemas.py")
assert _SPEC is not None and _SPEC.loader is not None
bump = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bump)

COMMON = "/inference/schemas/common-definitions.json"
COMMON_DOC = {
    "$id": COMMON,
    "$schema": "http://json-schema.org/draft-06/schema#",
    "definitions": {
        "Gen": {
            "type": "object",
            "properties": {"temperature": {"type": "number"}, "mode": {"$ref": "#/definitions/Mode"}},
        },
        "Mode": {"type": "string", "enum": ["a", "b"]},
    },
}
SPEC_DOC = {
    "$id": "/inference/schemas/x/input.json",
    "$schema": "http://json-schema.org/draft-06/schema#",
    "type": "object",
    "properties": {
        "inputs": {"type": "string"},
        "parameters": {"description": "params", "$ref": "#/$defs/Params"},
    },
    "$defs": {
        "Params": {"type": "object", "properties": {"gen": {"$ref": f"{COMMON}#/definitions/Gen"}}},
        "Unused": {"$ref": f"{COMMON}#/definitions/Mode"},
        "Mode": {"type": "integer"},  # the same last name as common-definitions' Mode: no collision, it's never used
    },
    "required": ["inputs"],
}


def test_bundling_inlines_every_ref_so_the_document_stands_alone():
    read = []

    def resolve(file):
        read.append(file)
        return COMMON_DOC

    doc = bump.bundle(SPEC_DOC, resolve)
    Draft202012Validator.check_schema(doc)
    assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema" and "$id" not in doc
    assert set(doc["$defs"]) == {"Params", "common-definitions.Gen", "common-definitions.Mode"}  # only what's used
    assert doc["properties"]["parameters"] == {"description": "params", "$ref": "#/$defs/Params"}
    assert doc["$defs"]["common-definitions.Gen"]["properties"]["mode"] == {"$ref": "#/$defs/common-definitions.Mode"}
    assert set(read) == {COMMON}
    v = Draft202012Validator(doc)
    assert v.is_valid({"inputs": "x", "parameters": {"gen": {"temperature": 0.5, "mode": "a"}}})
    assert not v.is_valid({"inputs": "x", "parameters": {"gen": {"mode": "c"}}})


def test_a_recursive_ref_bundles_once_and_a_base_document_resolves_the_root():
    """OIP's tensor_data refers to itself; its request is a component of an OpenAPI document, not a schema file."""
    api = {
        "components": {
            "schemas": {
                "req": {
                    "type": "object",
                    "properties": {"data": {"$ref": "#/components/schemas/tensor"}},
                    "required": ["data"],
                },
                "tensor": {
                    "type": "array",
                    "items": {"anyOf": [{"$ref": "#/components/schemas/tensor"}, {"type": "number"}]},
                },
            }
        }
    }
    doc = bump.hoist(bump.bundle({"$ref": "#/components/schemas/req"}, None, base=api), "req")
    Draft202012Validator.check_schema(doc)
    assert doc["required"] == ["data"] and set(doc["$defs"]) == {"tensor"} and "$ref" not in doc
    v = Draft202012Validator(doc)
    assert v.is_valid({"data": [[1, 2], [3, [4]]]}) and not v.is_valid({"data": [["x"]]}) and not v.is_valid({})


def test_two_targets_with_one_name_fail_loudly():
    other = {"definitions": {"Mode": {"type": "boolean"}}}
    root = {"properties": {"a": {"$ref": "/a/x.json#/definitions/Mode"}, "b": {"$ref": "/b/x.json#/definitions/Mode"}}}
    with pytest.raises(ValueError, match=r"x\.Mode"):
        bump.bundle(root, lambda _: other)


def test_hoisting_refuses_a_component_something_still_refers_to():
    bundled = {"$ref": "#/$defs/a", "$defs": {"a": {"properties": {"self": {"$ref": "#/$defs/a"}}}}}
    with pytest.raises(ValueError, match="still refers"):
        bump.hoist(bundled, "a")


def test_openapi_nullable_becomes_a_null_type_and_a_null_string_default_goes():
    got = bump.nullable(
        {
            "properties": {
                "a": {"type": "string", "nullable": True, "default": "null"},
                "b": {"type": ["integer", "string"], "nullable": True},
                "c": {"nullable": False, "type": "number"},
            },
            "allOf": [{"nullable": True}],
        }
    )
    assert got["properties"]["a"] == {"type": ["null", "string"]}
    assert got["properties"]["b"] == {"type": ["integer", "null", "string"]}
    assert got["properties"]["c"] == {"type": "number"} and got["allOf"] == [{}]


# A request whose fields share names with the keywords bundling drops: names in a properties map are field names,
# and example data is data, so neither loses a key (Task 7 review M6).
FIELDS = {
    "$schema": "http://json-schema.org/draft-06/schema#",
    "$id": "/inference/schemas/x/input.json",
    "type": "object",
    "properties": {
        "definitions": {"type": "string"},
        "$defs": {"type": "integer"},
        "$id": {"type": "string", "nullable": True},
        "$schema": {"type": "boolean"},
        "nullable": {"type": "boolean"},
        "nested": {"type": "object", "properties": {"$id": {"$ref": "#/$defs/Id"}}},
    },
    "patternProperties": {"^x-": {"type": "string"}},
    "dependentSchemas": {"definitions": {"required": ["$id"]}},
    "default": {"$id": "kept", "nullable": True},
    "examples": [{"definitions": 1, "$ref": "not-a-ref"}],
    "x-examples": {"one": {"$schema": "kept", "default": "null"}},
    "$defs": {"Id": {"type": "string", "$id": "dropped"}},
}


def test_field_names_that_match_dropped_keywords_survive_bundling_and_nullable():
    doc = bump.nullable(bump.bundle(FIELDS, None))
    assert set(doc["properties"]) == {"definitions", "$defs", "$id", "$schema", "nullable", "nested"}
    assert doc["properties"]["$id"] == {"type": ["null", "string"]}
    assert doc["properties"]["nullable"] == {"type": "boolean"}
    assert doc["properties"]["nested"]["properties"]["$id"] == {"$ref": "#/$defs/Id"}
    assert doc["$defs"] == {"Id": {"type": "string"}}  # a keyword where a schema is: dropped, as before
    assert doc["dependentSchemas"] == {"definitions": {"required": ["$id"]}}
    assert doc["default"] == {"$id": "kept", "nullable": True} and doc["examples"] == FIELDS["examples"]
    assert doc["x-examples"] == FIELDS["x-examples"] and "$id" not in doc
    assert doc["patternProperties"] == FIELDS["patternProperties"]
    Draft202012Validator.check_schema(doc)
    assert Draft202012Validator(doc).is_valid({"definitions": "a", "$id": None, "nested": {"$id": "x"}})
    assert not Draft202012Validator(doc).is_valid({"$defs": "not an integer"})


def test_the_vendored_schemas_still_match_the_transforms_offline():
    """`check --offline`: no network. Each vendored file is canonical, hashed as SOURCES.json says, unchanged by the
    bump's own transforms run again, and carries its overlay's current version and values."""
    assert bump.verify(bump.OUT) == []
    assert bump.check(offline=True) == 0


def test_a_local_file_over_the_cap_is_refused_unparsed(tmp_path):
    path = tmp_path / "SOURCES.json"
    path.write_bytes(b"[" * (bump.SOURCE_MAX + 1))  # not JSON: a parse would say so; the cap answers first
    with pytest.raises(ValueError, match="over"):
        bump.read_local(path)
    path.write_bytes(b"[" * bump.SOURCE_MAX)
    assert len(bump.read_local(path)) == bump.SOURCE_MAX


def test_offline_verification_names_each_kind_of_drift(tmp_path):
    out = tmp_path / "schemas"
    shutil.copytree(bump.OUT, out)
    sid = "oip/inference-request"
    doc = json.loads((out / f"{sid}.json").read_text(encoding="utf-8"))
    doc["$defs"]["tensor_data"] = {"type": "object"}  # the overlay's value undone
    (out / f"{sid}.json").write_text(bump.text_of(doc), encoding="utf-8")
    (out / "hf/fill-mask.input.json").write_text("{}", encoding="utf-8")  # not what SOURCES.json hashed
    (out / "hf/unrecorded.input.json").write_text("{}\n", encoding="utf-8")
    problems = bump.verify(out)
    assert any(sid in p and "sha256" in p for p in problems)
    assert any(sid in p and "/$defs/tensor_data" in p for p in problems)
    assert any("hf/fill-mask.input" in p and "sha256" in p for p in problems)
    assert any("hf/unrecorded.input" in p for p in problems)


SDK = '''
from __future__ import annotations

from typing import Dict, List, Optional, Union
from typing_extensions import Literal, Required, TypeAlias, TypedDict

from .speech_model import SpeechModel

__all__ = ["Params", "Voice", "VoiceID"]


class Params(TypedDict, total=False):
    input: Required[str]
    """The text.  The maximum length is 4096 characters."""

    model: Required[Union[str, SpeechModel]]

    voice: Required[Voice]
    """The voice.

    Built-in or custom.
    """

    speed: float

    format: Literal["mp3", "wav"]

    tags: List[str]

    extra: Optional[Dict[str, int]]

    flag: bool | None


class VoiceID(TypedDict, total=False):
    """Custom voice reference."""

    id: Required[str]


Voice: TypeAlias = Union[str, Literal["alloy", "ash"], VoiceID]
'''
SDK_MODEL = 'from typing_extensions import Literal, TypeAlias\n\nSpeechModel: TypeAlias = Literal["m-1", "m-2"]\n'


def test_the_sdk_request_type_reads_as_json_schema():
    modules = {"speech_model": SDK_MODEL}
    doc = bump.typed_dict(SDK, "Params", modules.__getitem__)
    Draft202012Validator.check_schema(doc)
    assert doc["title"] == "Params" and doc["type"] == "object" and doc["required"] == ["input", "model", "voice"]
    p = doc["properties"]
    assert p["input"] == {"type": "string", "description": "The text.  The maximum length is 4096 characters."}
    assert p["model"] == {"anyOf": [{"type": "string"}, {"type": "string", "enum": ["m-1", "m-2"]}]}
    assert p["voice"]["description"] == "The voice.\n\nBuilt-in or custom."
    assert p["voice"]["anyOf"][2] == {"$ref": "#/$defs/VoiceID"} and doc["$defs"]["VoiceID"]["required"] == ["id"]
    assert doc["$defs"]["VoiceID"]["description"] == "Custom voice reference."
    assert p["speed"] == {"type": "number"} and p["format"] == {"type": "string", "enum": ["mp3", "wav"]}
    assert p["tags"] == {"type": "array", "items": {"type": "string"}}
    assert p["extra"] == {"anyOf": [{"type": "object", "additionalProperties": {"type": "integer"}}, {"type": "null"}]}
    assert p["flag"] == {"anyOf": [{"type": "boolean"}, {"type": "null"}]}
    v = Draft202012Validator(doc)
    assert v.is_valid({"input": "hi", "model": "anything", "voice": {"id": "v_1"}, "speed": 1})
    assert not v.is_valid({"input": "hi", "voice": "alloy"})  # model is required upstream; the overlay drops it
    assert not v.is_valid({"input": "hi", "model": "m", "voice": "alloy", "format": "ogg"})


def test_a_total_typed_dict_requires_all_but_not_required_fields():
    src = textwrap.dedent("""
        from typing_extensions import NotRequired, TypedDict

        class P(TypedDict):
            a: str
            b: NotRequired[int]
    """)
    assert bump.typed_dict(src, "P", lambda _: "")["required"] == ["a"]


@pytest.mark.parametrize("annotation", ["Callable[[int], str]", "Tuple[int, str]", "SomethingElse", "'quoted'"])
def test_a_type_it_cant_read_is_refused_not_guessed(annotation):
    src = f"from typing_extensions import TypedDict\n\n\nclass P(TypedDict):\n    a: {annotation}\n"
    with pytest.raises(ValueError, match=r"P\.a"):
        bump.typed_dict(src, "P", lambda _: "")


def test_licences_are_checked_against_the_expected_kind():
    assert bump.licence_kind("MIT License\n\nPermission is hereby granted, free of charge, to any person") == "MIT"
    assert bump.licence_kind("   Apache License\n   Version 2.0, January 2004\n") == "Apache-2.0"
    assert bump.licence_kind("All rights reserved.") == ""


def test_a_source_over_the_cap_is_refused_before_it_is_read_whole():
    with pytest.raises(ValueError, match="over"):
        bump.capped(b"x" * (bump.SOURCE_MAX + 1), "https://example.invalid/big.json")
    assert bump.capped(b"{}", "u") == b"{}"


def test_the_hub_spec_paths_map_to_the_repo():
    assert bump.hf_path("/inference/schemas/common-definitions.json") == "common-definitions.json"
    assert bump.hf_path("/inference/schemas/fill-mask/input.json") == "fill-mask/spec/input.json"
    with pytest.raises(ValueError):
        bump.hf_path("https://elsewhere.invalid/x.json")

"""Final review item 8: the GLiNER2 test fixture (tests/fixtures/apps/gliner2, the app the real-AWS hero tests deploy
as the user's own code; it was gpubox's GLiNER2 preset until 2026-10-13) passes the request's `threshold` to the
model, so a value under GLiNER2's own default of 0.5 widens what it finds (a post-filter could only narrow it). The
fixture's request logic is read from its source and run with a stand-in for its own `self.model` (no Ray, no Hub, no
weights). The T2 runs exercise the real model. Its playground.json is a valid view of that app."""

import ast
import json
from pathlib import Path
from typing import ClassVar

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/apps/gliner2"
TEMPLATE = FIXTURE / "deployment.py"


def _template_function(name: str):
    """One top-level function of the template, compiled on its own: the module imports Ray, which only the
    container has."""
    tree = ast.parse(TEMPLATE.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    shared: list = []
    namespace: dict = {}
    exec(compile(ast.Module(body=[*shared, fn], type_ignores=[]), str(TEMPLATE), "exec"), namespace)  # noqa: S102  the template's own code
    return namespace[name]


class StandIn:
    """Answers like GLiNER2's extract_entities: only spans scoring at or over the threshold it's given."""

    SPANS: ClassVar[dict] = {"person": [{"text": "Ada", "start": 0, "end": 3, "confidence": 0.31}]}

    def __init__(self):
        self.calls: list[dict] = []

    def extract_entities(self, text, labels, threshold=0.5, include_confidence=False, include_spans=False):
        self.calls.append({"text": text, "labels": labels, "threshold": threshold, "spans": include_spans})
        kept = {k: [e for e in v if e["confidence"] >= threshold] for k, v in self.SPANS.items() if k in labels}
        return {"entities": kept}


class CallStandIn:
    def __init__(self, doc):
        self.doc, self.body, self.content_type = doc, b"", "application/json"


def test_predict_passes_the_threshold_to_the_model():
    predict = _template_function("predict")
    out = predict(StandIn(), CallStandIn({"text": "Ada Lovelace", "labels": ["person"], "threshold": 0.3}))
    assert out["entities"] and out["entities"][0]["label"] == "person"


def test_the_threshold_reaches_the_model_so_a_low_one_finds_more():
    predict = _template_function("predict")
    model = StandIn()
    low = predict(model, CallStandIn({"text": "Ada joined Acme.", "labels": ["person"], "threshold": 0.3}))
    assert low == {"entities": [{"label": "person", "text": "Ada", "start": 0, "end": 3, "score": 0.31}]}
    assert predict(model, CallStandIn({"text": "Ada joined Acme.", "labels": ["person"]})) == {"entities": []}
    assert [c["threshold"] for c in model.calls] == [0.3, 0.5] and all(c["spans"] for c in model.calls)
    assert (
        predict(model, CallStandIn({"text": "x", "labels": ["person"], "threshold": "0.2"}))["entities"][0]["score"]
        == 0.31
    )


def test_predicts_reply_is_the_shape_the_playground_and_the_hero_t2s_read():
    """The hero T2s index ["entities"] on the reply and playground.json's output schema requires it: a bare list
    would pass every offline gate and fail only in Task 20's real-AWS run."""
    import jsonschema

    predict = _template_function("predict")
    out = predict(StandIn(), CallStandIn({"text": "Ada Lovelace", "labels": ["person"], "threshold": 0.3}))
    schema = json.loads((FIXTURE / "playground.json").read_text(encoding="utf-8"))["output"]["schema"]
    jsonschema.validate(out, schema)
    assert set(out["entities"][0]) == {"label", "text", "start", "end", "score"}


def test_the_fixture_runs_on_the_contract_runtime_with_ps4_defaults():
    src = TEMPLATE.read_text(encoding="utf-8")
    assert "from gpubox_serve.ingress import" in src and "Runtime.from_app(" in src
    assert "snapshot_download" not in src  # weights come from GPUBOX_WEIGHTS only: no Hub at load (isolated)
    assert "threading.Thread" not in src and "@serve.batch" not in src  # PS4 t2-b0-a0: no async offload, no batching
    assert (FIXTURE / "requirements.txt").read_text().strip() == "gliner2[local]==2.1.0"
    assert not (FIXTURE / "code").exists()


def test_the_fixture_brings_its_own_valid_playground_view():
    from gpubox.templates.playground import validate_playground

    doc = json.loads((FIXTURE / "playground.json").read_text(encoding="utf-8"))
    validate_playground(doc)
    assert (doc["route"], doc["input_schema"]["required"]) == ("/predict", ["text", "labels"])
    assert doc["examples"] == [{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}]


def test_a_non_json_call_fails_in_the_fixtures_own_predict():
    """The fixture reads JSON only (call.doc), which the runtime fills for a JSON type alone (test_serve_runtime's
    text-body test): a text/plain call reaches its predict with doc None and fails there, so the hero e2e T2 expects
    the app's own predict-failed for its text/plain request, never a reply (2026-10-17)."""
    import pytest

    call = CallStandIn(None)
    call.content_type, call.body = "text/plain", b'{"text": "Ada", "labels": ["person"]}'
    with pytest.raises(TypeError):
        _template_function("predict")(StandIn(), call)

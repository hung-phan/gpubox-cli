"""playground.json: a view an app may bring (a test fixture's, since 2026-10-13); gpubox writes none and keeps no
per-model or per-task views."""

import json

import pytest

from gpubox.templates.playground import read_playground, validate_playground
from tests.harness.helpers import SLOW_VIEW, gliner2_view


def test_an_app_without_its_own_view_has_none(tmp_path):
    assert read_playground(tmp_path) is None and read_playground(tmp_path / "gone") is None


def test_an_apps_own_view_is_read_as_it_is(tmp_path):
    (tmp_path / "playground.json").write_text(json.dumps(gliner2_view()))
    assert read_playground(tmp_path) == gliner2_view()


def test_any_valid_view_passes_and_template_is_only_provenance():
    validate_playground({"v": 1})
    validate_playground({"v": 1, "template": "anything", "view": "anything", "route": "/x", "examples": ["text"]})
    validate_playground(gliner2_view())


def test_the_project_written_input_schema_is_never_evaluated_here():
    """I1: the project writes the view, its input_schema and its examples, so validate_playground checks the view's own
    shape (gpubox's fixed schema) and runs nothing of the project's: an example its schema refuses passes here (the
    smoke needs only its bytes; gpubox invoke and the page's proxy check bodies with check_body), and so does a schema
    that isn't one, and so does an example its backtracking pattern would refuse (the pattern never ran)."""
    doc = gliner2_view()
    doc["examples"] = [{"text": "no labels"}]
    validate_playground(doc)
    validate_playground({"v": 1, "input_schema": {"type": 5, "minLength": "x"}, "examples": [1]})
    validate_playground(SLOW_VIEW)


@pytest.mark.parametrize("bad", [{"v": 2}, {"v": 1, "extra": 1}, {"v": 1, "output": {"type": "text/x"}}, {}])
def test_a_malformed_view_is_refused(bad):
    with pytest.raises(ValueError, match=r"^playground\.json: "):
        validate_playground(bad)

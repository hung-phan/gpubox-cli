"""A request's own checks before any call (invoke.request): the body's cap and JSON, and the headers."""

import subprocess
import sys

import pytest

from gpubox.errors import GpuboxError
from gpubox.invoke import MAX_BODY, is_json
from gpubox.invoke.request import check_body, check_headers
from tests.harness.helpers import DEEP_JSON_RAISES


def test_bodies_are_checked_before_any_call():
    """gpubox's own limits only: the cap and JSON's syntax. A body the app's input_schema would refuse goes on (merge
    re-review N1, N2: the app checks its own input)."""
    assert check_body(b'{"text": "Ada", "labels": ["person"]}') == {"text": "Ada", "labels": ["person"]}
    assert check_body(b'{"text": "Ada"}') == {"text": "Ada"}  # no labels, which the fixture's schema requires
    for body, code in ((b"{nope", "bad-body"), (b" " * (MAX_BODY + 1), "body-too-large")):  # over: never parsed
        with pytest.raises(GpuboxError) as e:
            check_body(body)
        assert e.value.code == code


@pytest.mark.skipif(not DEEP_JSON_RAISES, reason="this build parses 100k levels: no RecursionError to report")
def test_json_nested_100k_levels_is_a_bad_body_not_an_internal_error():
    deep = b"[" * 100_000 + b"]" * 100_000
    with pytest.raises(GpuboxError) as e:
        check_body(deep)
    assert (e.value.cls, e.value.code) == ("invoke", "bad-body") and "nested too deeply" in e.value.cause


def test_content_types_and_custom_attributes_are_checked_before_any_call():
    assert is_json("application/json") and is_json("application/vnd.api+json; charset=utf-8")
    assert not is_json("text/plain") and not is_json("application/jsonl")
    check_headers("text/plain; charset=utf-8", "route=/predict")
    for ct, attrs in (("x" * 1025, None), ("text/plain", "y" * 1025), ("text/plain\t", None), ("text/plain", "é")):
        with pytest.raises(GpuboxError) as e:
            check_headers(ct, attrs)
        assert e.value.code == "bad-request"


def test_the_neutral_invoke_module_and_the_ui_import_without_botocore():
    """Fix 8: the media-type rule, the cap and the request and reply checks live outside invoke.sagemaker, so the
    snippets and the UI server's import stay free of botocore (gpubox ui starts fast; the SageMaker parts load on
    first use)."""
    code = (
        "import sys, gpubox.invoke, gpubox.invoke.reply, gpubox.invoke.request, gpubox.invoke.bedrock, gpubox.snippets, "
        "gpubox.ui.server, gpubox.ui.proxy; from "
        "gpubox.ui.context import Launch; from gpubox.ui.server import build_app; build_app(Launch(port=1), proxy_key='k'); "
        "print('botocore' in sys.modules)"
    )  # /r/ too (Task 8): its app is built at start, its SageMaker calls load botocore on the first one; Bedrock's (P2)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "False"
    assert MAX_BODY == 6_291_456

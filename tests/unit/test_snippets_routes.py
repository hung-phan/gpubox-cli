"""Snippets per route (study 3, shapes O, H, M, S; B reads ModelError): code that compiles, names no credentials, and
calls the route the contract has, through gpubox ui at the base it serves /r/ on (R30), or with boto3."""

import ast
import json
import re

import pytest

from gpubox.contracts import catalog
from gpubox.snippets import LABELS, snippets

CAT = catalog.load()
DOC = {
    "kind": "sagemaker",
    "deployment": "dep-1a2b3c",
    "region": "us-east-1",
    "endpoint_name": "gpubox-dep-1a2b3c",
    "inference_component_name": "gpubox-dep-1a2b3c",
}
BASE = "http://127.0.0.1:8000"
CHAT = CAT.contract("chat", "vllm", deployment="dep-1a2b3c", models=("dep-1a2b3c", "org/m"))
EMB = CAT.contract("embeddings", "tei", deployment="dep-1a2b3c", models=("dep-1a2b3c",))
ASR = CAT.contract("automatic-speech-recognition", "ray", deployment="dep-1a2b3c")
SPEECH = CAT.contract("text-to-speech", "ray", deployment="dep-1a2b3c")
CHAT_BODY = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": True})


def code(contract, body, ct="application/json", attrs=None, base: str | None = BASE) -> dict[str, str]:
    out = snippets(DOC, body, ct, custom_attributes=attrs, contract=contract, base=base)
    for k, v in out.items():
        if k != "cli":
            compile(v, k, "exec")
    assert set(out) <= set(LABELS)
    return out


def assigned(text: str, name: str):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no {name} = ... in the snippet")


def test_a_streaming_chat_route_gets_the_openai_http_and_stream_shapes():
    out = code(CHAT, CHAT_BODY, attrs="route=/v1/chat/completions")
    assert list(out) == ["python", "cli", "sdk", "openai", "http", "stream"]
    o = out["openai"]
    assert 'base_url="http://127.0.0.1:8000/r/dep-1a2b3c/v1"' in o and "proxy-key" in o
    assert "client.chat.completions.create(**request)" in o and "delta.content" in o
    assert assigned(o, "request") == {"model": "dep-1a2b3c", **json.loads(CHAT_BODY)}  # the editor's body, as sent
    h = out["http"]
    assert 'httpx.stream("POST"' in h and '"http://127.0.0.1:8000/r/dep-1a2b3c/v1/chat/completions"' in h
    s = out["stream"]
    assert "invoke_endpoint_with_response_stream" in s and 'b"\\n\\n"' in s and "route=/v1/chat/completions" in s
    assert "OriginalStatusCode" in out["python"] and "except ClientError" in out["python"]


def _sdk_create(path: str):
    import openai

    client = openai.OpenAI(api_key="k", base_url="http://127.0.0.1:1/v1")  # never called: its signatures only
    return {
        "/v1/chat/completions": client.chat.completions.create,
        "/v1/completions": client.completions.create,
        "/v1/embeddings": client.embeddings.create,
        "/v1/audio/speech": client.audio.speech.create,
    }[path]


def test_engine_only_keys_go_in_extra_body_so_the_openai_sdk_takes_the_call():
    """Fix round 1, M5: the OpenAI SDK's create() takes no **kwargs, so a key it doesn't name (vLLM's top_k,
    chat_template_kwargs...) would raise TypeError on the snippet's first run. The snippet puts every key outside the
    route's vendored SDK parameters in extra_body, which the SDK merges into the same JSON body; the request binds to
    the installed SDK's own create()."""
    import inspect

    from gpubox.snippets import SDK_PARAMS

    extras = {"top_k": 5, "chat_template_kwargs": {"enable_thinking": False}}
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": True, **extras}
    request = assigned(code(CHAT, json.dumps(body), attrs="route=/v1/chat/completions")["openai"], "request")
    assert request["extra_body"] == extras and not set(extras) & set(request)
    inspect.signature(_sdk_create("/v1/chat/completions")).bind(**request)  # no TypeError: the SDK takes it
    plain = assigned(code(CHAT, CHAT_BODY, attrs="route=/v1/chat/completions")["openai"], "request")
    assert "extra_body" not in plain  # nothing engine-only: no extra_body
    for path, names in SDK_PARAMS.items():  # the vendored names are the SDK's, and every route's has `model`
        assert "model" in names and names <= set(inspect.signature(_sdk_create(path)).parameters), path


def test_a_chat_body_without_stream_gets_the_buffered_shapes_and_no_stream_snippet_for_a_route_that_has_none():
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
    out = code(CHAT, body, attrs="route=/v1/chat/completions")
    assert "print(response.model_dump_json(indent=2))" in out["openai"] and "httpx.post(" in out["http"]
    assert "stream" in out  # the route streams: the boto3 stream shape is there to copy
    completion = code(CHAT, json.dumps({"prompt": "x", "stream": True}), attrs="route=/v1/completions")
    assert "client.completions.create(**request)" in completion["openai"] and ".text" in completion["openai"]
    assert '.get("text")' in completion["stream"]


def test_a_tei_route_sends_no_route_and_gets_http_and_the_openai_embeddings_call():
    """R34 (D1): gpubox ui serves OpenAI's /v1/embeddings on a TEI deployment, translated, so a TEI embeddings
    deployment gets the OpenAI SDK snippet too: the editor's TEI-native inputs as OpenAI's input."""
    out = code(EMB, json.dumps({"inputs": ["x", "y"]}))
    assert "stream" not in out and "CustomAttributes" not in out["python"]
    assert '"http://127.0.0.1:8000/r/dep-1a2b3c/embed"' in out["http"]
    assert "client.embeddings.create(**request)" in out["openai"]
    assert assigned(out["openai"], "request") == {"model": "dep-1a2b3c", "input": ["x", "y"]}
    assert "openai" not in code(EMB, json.dumps({"inputs": 1}))  # no text to embed: no OpenAI call to write
    proxied = code(EMB, json.dumps({"input": ["x"]}), attrs="route=/v1/embeddings")  # the proxy-only route itself
    assert assigned(proxied["openai"], "request") == {"model": "dep-1a2b3c", "input": ["x"]}
    assert '"http://127.0.0.1:8000/r/dep-1a2b3c/v1/embeddings"' in proxied["http"]


def test_a_multipart_route_gets_a_form_upload():
    out = code(ASR, "", "multipart/form-data", attrs="route=/v1/audio/transcriptions")
    assert 'files={"file": open("audio.wav", "rb")}' in out["http"] and "openai" not in out
    assert '"http://127.0.0.1:8000/r/dep-1a2b3c/v1/audio/transcriptions"' in out["http"]
    assert "openai" not in code(ASR, "{}", attrs="route=/v1/audio/transcriptions")  # an OpenAI route with no SDK call


@pytest.mark.parametrize("attrs", ["route=/a/../b", "route=/v1/not-a-route,trace=1"])
def test_a_route_the_grammar_refuses_or_the_contract_lacks_gets_the_primary_routes_shapes_in_every_snippet(attrs):
    """Fix round 1, M6: one route rule for every proxy and stream shape: a route the grammar refuses, or one the
    contract doesn't have, falls back to the contract's primary route in H and S alike (S keeps the other
    attributes)."""
    out = code(CHAT, CHAT_BODY, attrs=attrs)
    assert '"http://127.0.0.1:8000/r/dep-1a2b3c/v1/chat/completions"' in out["http"]
    want = "route=/v1/chat/completions" + (",trace=1" if "trace" in attrs else "")
    assert kwarg(out["stream"], "invoke_endpoint_with_response_stream", "CustomAttributes") == want


def test_attributes_that_wont_fit_beside_the_primary_route_leave_the_stream_snippet_the_route_alone():
    attrs = "route=/a," + "x=" + "a" * (1024 - 11)  # 1024 characters: the longer primary route won't fit with them
    assert len(attrs) == 1024
    snippet = code(CHAT, CHAT_BODY, attrs=attrs)["stream"]
    assert kwarg(snippet, "invoke_endpoint_with_response_stream", "CustomAttributes") == "route=/v1/chat/completions"


def kwarg(text: str, method: str, name: str):
    """A keyword argument's literal value in the snippet's call of `method`."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method:
            return next(ast.literal_eval(k.value) for k in node.keywords if k.arg == name)
    raise AssertionError(f"no .{method}(...) in the snippet")


def test_speech_writes_its_audio_to_a_file():
    out = code(
        SPEECH,
        json.dumps({"input": "hi", "voice": "default", "response_format": "wav"}),
        attrs="route=/v1/audio/speech",
    )
    assert 'response.write_to_file("speech.wav")' in out["openai"]
    # docs M2: the route answers WAV, its one reply type: a body without response_format is saved as WAV too
    out = code(SPEECH, json.dumps({"input": "hi", "voice": "default"}), attrs="route=/v1/audio/speech")
    assert 'response.write_to_file("speech.wav")' in out["openai"]


def test_without_a_proxy_base_only_the_direct_shapes_are_written():
    """gpubox ui bound to one address of this machine serves no /r/ on a loopback (R31): no proxy snippet whose URL
    wouldn't connect; the boto3 stream shape needs no proxy."""
    out = code(CHAT, CHAT_BODY, attrs="route=/v1/chat/completions", base=None)
    assert list(out) == ["python", "cli", "sdk", "stream"]
    assert list(code(CHAT, CHAT_BODY, base=None)) == ["python", "cli", "sdk", "stream"]  # the primary route's


def test_a_body_that_isnt_a_json_object_gets_no_openai_call_but_its_http_shape():
    out = code(CHAT, "not json", attrs="route=/v1/chat/completions")
    assert "openai" not in out and "content=body" in out["http"]
    assert "openai" not in code(CHAT, "[1, 2]", attrs="route=/v1/chat/completions")


@pytest.mark.parametrize("contract", [CHAT, EMB, ASR])
def test_no_snippet_holds_a_key_an_account_or_an_arn(contract):
    for text in code(contract, "{}").values():
        assert not re.search(r"\b\d{12}\b|arn:aws|AKIA|ASIA", text)
        assert "proxy-key" in text or "boto3" in text or "aws " in text

"""/r/'s D1 translations (ruling R34), pure: OpenAI embeddings and Cohere rerank on TEI's /embed and /rerank, and
the engine's reply (or its error) back in the caller's terms. The embedding values are spike V's real vectors (v.json
b2), sent back in the shape TEI's /embed answers."""

import base64
import json
import struct
from pathlib import Path

import pytest

from gpubox.contracts import catalog
from gpubox.invoke import MAX_BODY
from gpubox.invoke.reply import Reply
from gpubox.ui.answers import ProxyError
from gpubox.ui.translate import (
    ENGINE_ERROR_MAX,
    ENGINE_TEXT_MAX,
    TRANSLATIONS,
    embed_request,
    embeddings_reply,
    engine_body,
    rerank_reply,
    rerank_request,
    translated,
)

DEP = "dep-1a2b3c"
CAT = catalog.load()
TEI = CAT.contract("embeddings", "tei", deployment=DEP)
TEI_NAMED = CAT.contract("embeddings", "tei", deployment=DEP, models=(DEP, "org/e"))
TEI_RANK = CAT.contract("text-ranking", "tei", deployment=DEP)
SPIKES = Path(__file__).resolve().parents[2] / "docs/spikes/te"


def j(obj) -> bytes:
    return json.dumps(obj).encode()


def test_every_proxy_only_route_in_the_catalog_has_its_translation():
    """D1's table is data-driven from the catalog: each proxy-only route, on each engine that has one, translates to
    that engine's primary route. A new one without a translation fails here, not as a 500."""
    found = 0
    for name, task in CAT.tasks.items():
        for engine, rows in task.engines.items():
            for r in rows:
                if r.proxy_only:
                    found += 1
                    assert (engine, r.shape, rows[0].shape) in TRANSLATIONS, (name, engine, r.path)
    assert found == len(TRANSLATIONS) == 4  # TEI's two, and the Ray apps' same two (E1)


VECTORS = json.loads((SPIKES / "v.json").read_text())["b2"]["vectors"]


def test_openai_embeddings_become_teis_embed_and_back():
    assert embed_request({"input": "hi", "model": DEP}) == {"inputs": "hi"}
    assert embed_request({"input": ["a", "b"], "encoding_format": "float"}) == {"inputs": ["a", "b"]}
    out = embeddings_reply(VECTORS[:1], {"input": "hi"}, DEP, "gbx-0")
    assert out["object"] == "list" and out["model"] == DEP and out["usage"] == {"prompt_tokens": 0, "total_tokens": 0}
    assert out["data"] == [{"object": "embedding", "index": 0, "embedding": VECTORS[0]}]
    two = embeddings_reply(VECTORS[:2], {"input": ["a", "b"]}, "org/e", "gbx-0")
    assert [d["index"] for d in two["data"]] == [0, 1] and two["model"] == "org/e"


def test_base64_embeddings_are_little_endian_float32_as_the_openai_sdk_decodes_them():
    """The OpenAI SDK asks for base64 by default and decodes it as little-endian float32."""
    out = embeddings_reply(VECTORS[:1], {"input": "hi", "encoding_format": "base64"}, DEP, "gbx-0")
    raw = base64.b64decode(out["data"][0]["embedding"])
    got = struct.unpack(f"<{len(raw) // 4}f", raw)
    assert len(got) == len(VECTORS[0]) == 384 and all(abs(a - b) < 1e-6 for a, b in zip(got, VECTORS[0], strict=True))


def test_embedding_requests_teis_embed_cannot_serve_are_refused():
    for doc in ({}, {"input": []}, {"input": ["a", 1]}, {"input": None}):
        with pytest.raises(ProxyError) as e:
            embed_request(doc)
        assert (e.value.status, e.value.code) == (400, "bad-request"), doc
    for doc in ({"input": "x", "encoding_format": "int8"}, {"input": "x", "dimensions": 0}):
        with pytest.raises(ProxyError) as e:
            embed_request(doc)
        assert (e.value.status, e.value.code) == (400, "unsupported-parameter"), doc
    assert embed_request({"input": "x", "dimensions": 384}) == {"inputs": "x"}
    assert embeddings_reply(VECTORS[:1], {"input": "x", "dimensions": 384}, DEP, "gbx-0")["data"][0]["embedding"]
    with pytest.raises(ProxyError) as e:  # TEI can't shorten a vector: only the model's own size is served
        embeddings_reply(VECTORS[:1], {"input": "x", "dimensions": 256}, DEP, "gbx-0")
    assert (e.value.status, e.value.code) == (400, "unsupported-parameter") and "384" in e.value.message


def test_a_reply_that_isnt_what_tei_answers_is_a_502():
    for got in ({"x": 1}, [], [[0.1, "a"]], [[]], [[0.1], [0.2]], [[True]]):
        with pytest.raises(ProxyError) as e:
            embeddings_reply(got, {"input": "hi"}, DEP, "gbx-0")
        assert (e.value.status, e.value.code) == (502, "bad-engine-reply"), got
    with pytest.raises(ProxyError) as e:  # past float32's range: no packing it
        embeddings_reply([[1e300]], {"input": "hi", "encoding_format": "base64"}, DEP, "gbx-0")
    assert e.value.code == "bad-engine-reply"


DOCS = ["Paris is in France.", {"text": "Berlin is in Germany."}, "The sea is wet."]
TEI_RANKED = [{"index": 0, "score": 0.91}, {"index": 2, "score": 0.03}, {"index": 1, "score": 0.42}]


def test_cohere_rerank_becomes_teis_rerank_and_back():
    assert rerank_request({"query": "France?", "documents": DOCS, "model": DEP}) == {
        "query": "France?",
        "texts": ["Paris is in France.", "Berlin is in Germany.", "The sea is wet."],
    }
    out = rerank_reply(TEI_RANKED, {"query": "France?", "documents": DOCS}, DEP, "gbx-1")
    assert out["id"] == "gbx-1" and out["meta"] == {"api_version": {"version": "1"}}
    assert out["results"] == [
        {"index": 0, "relevance_score": 0.91},
        {"index": 1, "relevance_score": 0.42},
        {"index": 2, "relevance_score": 0.03},
    ]
    top = rerank_reply(TEI_RANKED, {"query": "q", "documents": DOCS, "top_n": 1, "return_documents": True}, DEP, "r")
    assert top["results"] == [{"index": 0, "relevance_score": 0.91, "document": {"text": "Paris is in France."}}]


def test_rerank_requests_and_replies_tei_cannot_serve_are_refused():
    for doc in (
        {"documents": DOCS},
        {"query": "", "documents": DOCS},
        {"query": "q", "documents": []},
        {"query": "q", "documents": [{"title": "x"}]},
        {"query": "q", "documents": DOCS, "top_n": 0},
        {"query": "q", "documents": DOCS, "top_n": True},
        {"query": "q", "documents": DOCS, "return_documents": "yes"},
    ):
        with pytest.raises(ProxyError) as e:
            rerank_request(doc)
        assert (e.value.status, e.value.code) == (400, "bad-request"), doc
    for got in ({"x": 1}, [{"index": 7, "score": 0.1}], [{"index": 0}], [{"index": "0", "score": 0.1}], ["x"]):
        with pytest.raises(ProxyError) as e:
            rerank_reply(got, {"query": "q", "documents": DOCS}, DEP, "r")
        assert (e.value.status, e.value.code) == (502, "bad-engine-reply"), got


def test_a_translated_reply_is_parsed_only_under_the_cap():
    spec = TEI.route("/v1/embeddings")
    assert spec is not None
    ok = translated(TEI, spec, Reply(200, j(VECTORS[:1]), "application/json"), {"input": "hi"}, "gbx-3")
    assert ok.status_code == 200 and json.loads(bytes(ok.body))["data"][0]["embedding"] == VECTORS[0]
    assert ok.headers["x-request-id"] == "gbx-3"
    for body in (b" " * (MAX_BODY + 1), b"{nope", b"[" * 100_000):  # over the cap: refused unparsed
        with pytest.raises(ProxyError) as e:
            translated(TEI, spec, Reply(200, body, "application/json"), {"input": "hi"}, "gbx-3")
        assert (e.value.status, e.value.code) == (502, "bad-engine-reply")
    rank = TEI_RANK.route("/v1/rerank")
    assert rank is not None
    got = translated(
        TEI_RANK, rank, Reply(200, j(TEI_RANKED), "application/json"), {"query": "q", "documents": DOCS}, "gbx-4"
    )
    assert json.loads(bytes(got.body))["id"] == "gbx-4"


def test_an_engine_error_body_over_its_parse_cap_is_kept_as_text_unparsed():
    spec = TEI.route("/v1/embeddings")
    assert spec is not None
    big = b'{"error": "' + b"x" * ENGINE_ERROR_MAX + b'", "error_type": "Validation"}'
    r = translated(TEI, spec, Reply(413, big, "application/json"), {}, "gbx-7")
    err = json.loads(bytes(r.body))["error"]
    assert (r.status_code, err["code"], len(err["message"])) == (413, "engine-error", ENGINE_TEXT_MAX)
    odd = translated(TEI, spec, Reply(422, b'{"error": "e", "error_type": "no spaces!"}', "x"), {}, "gbx-7")
    assert json.loads(bytes(odd.body))["error"]["code"] == "engine-error"  # a code gpubox can't name stays generic


def test_the_translated_body_is_compact_utf8_and_held_to_the_cap():
    """M5: the body TEI gets is re-serialized compactly with UTF-8 kept (\\uXXXX escapes would double CJK text), and
    held to the 6 MiB cap again, since translation can add a few bytes: over it is gpubox's 413, not SageMaker's
    ValidationError."""
    how = TRANSLATIONS["tei", "openai.embeddings", "tei.embed"]
    assert engine_body(how, {"input": "日本"}) == '{"inputs":"日本"}'.encode()
    fits = {"input": "x" * (MAX_BODY - len(b'{"inputs":""}'))}
    assert len(engine_body(how, fits)) == MAX_BODY
    with pytest.raises(ProxyError) as e:  # one byte more: refused (never sent)
        engine_body(how, {"input": fits["input"] + "x"})
    assert (e.value.status, e.value.code) == (413, "body-too-large")
    with pytest.raises(ProxyError) as e:  # JSON can carry a lone surrogate; UTF-8 can't
        engine_body(how, json.loads(b'{"input": "\\ud800"}'))
    assert (e.value.status, e.value.code) == (400, "bad-request")

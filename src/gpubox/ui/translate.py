"""D1's engine-generic translations on /r/ (ruling R34): OpenAI `/v1/embeddings` and Cohere `/v1/rerank` on a TEI
(or a Ray embeddings or rerank) deployment become TEI's `/embed` and `/rerank`, and the engine's reply comes back in
the caller's terms."""

from __future__ import annotations

import base64
import contextlib
import json
import re
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

from starlette.responses import JSONResponse

from gpubox.invoke import MAX_BODY
from gpubox.ui.answers import ProxyError, error
from gpubox.ui.web import PROXIED_CSP

if TYPE_CHECKING:
    from collections.abc import Callable

    from starlette.responses import Response

    from gpubox.invoke.reply import Reply
    from gpubox.serve_runtime.contract import Contract, RouteSpec

ENGINE_TEXT_MAX = 1000  # the most of an engine's error text a re-enveloped error carries
ENGINE_ERROR_MAX = 65_536  # an engine error body parsed as JSON only up to this size
ERROR_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}")


def _bad_request(message: str) -> ProxyError:
    return ProxyError(400, "bad-request", message)


def _bad_reply(what: str) -> ProxyError:
    return ProxyError(502, "bad-engine-reply", f"the engine's reply isn't what {what} answers")


def _object(doc: object) -> dict:
    if not isinstance(doc, dict):
        raise _bad_request("the body must be a JSON object")
    return doc


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def embed_request(doc: object) -> dict:
    """OpenAI's embeddings request as TEI's /embed takes it. Token-ID input is refused before this (checked)."""
    doc = _object(doc)
    text = doc.get("input")
    if not (isinstance(text, str) or (isinstance(text, list) and text and all(isinstance(t, str) for t in text))):
        raise _bad_request("input must be a string or a non-empty list of strings")
    if (doc.get("encoding_format") or "float") not in {"float", "base64"}:
        raise ProxyError(400, "unsupported-parameter", "encoding_format must be float or base64")
    if doc.get("dimensions") is not None and not _count(doc["dimensions"]):
        raise ProxyError(400, "unsupported-parameter", "dimensions must be a positive integer")
    return {"inputs": text}


def _float32(vector: list) -> str:
    """A vector as the OpenAI SDK decodes base64 embeddings: little-endian float32."""
    try:
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    except (struct.error, OverflowError) as e:
        raise _bad_reply("TEI's /embed") from e


def embeddings_reply(vectors: object, doc: dict, model: str, request_id: str) -> dict:
    """TEI's /embed reply (one vector per input) as OpenAI's embeddings response. TEI can't shorten a vector, so a
    `dimensions` other than the model's own is refused. TEI counts no tokens: usage is 0."""
    del request_id  # OpenAI's embeddings response carries no ID
    n = 1 if isinstance(doc["input"], str) else len(doc["input"])
    if not (
        isinstance(vectors, list)
        and len(vectors) == n
        and all(isinstance(v, list) and v and all(_number(x) for x in v) for v in vectors)
    ):
        raise _bad_reply("TEI's /embed")
    size = len(vectors[0])
    if doc.get("dimensions") is not None and any(len(v) != doc["dimensions"] for v in vectors):
        raise ProxyError(
            400,
            "unsupported-parameter",
            f"this deployment's embeddings have {size} dimensions, and TEI can't shorten them: omit dimensions or "
            f"send dimensions={size}",
        )
    b64 = (doc.get("encoding_format") or "float") == "base64"
    data = [{"object": "embedding", "index": i, "embedding": _float32(v) if b64 else v} for i, v in enumerate(vectors)]
    return {"object": "list", "data": data, "model": model, "usage": {"prompt_tokens": 0, "total_tokens": 0}}


def _texts(doc: dict) -> list | None:
    docs = doc.get("documents")
    if not isinstance(docs, list) or not docs:
        return None
    texts = [d if isinstance(d, str) else d.get("text") if isinstance(d, dict) else None for d in docs]
    return texts if all(isinstance(t, str) for t in texts) else None


def rerank_request(doc: object) -> dict:
    """Cohere's rerank request as TEI's /rerank takes it: query and documents (strings, or {"text": ...} objects);
    top_n and return_documents are applied to TEI's reply."""
    doc = _object(doc)
    query, texts = doc.get("query"), _texts(doc)
    if not (isinstance(query, str) and query):
        raise _bad_request("query must be a non-empty string")
    if texts is None:
        raise _bad_request('documents must be a non-empty list of strings (or of {"text": "..."} objects)')
    if doc.get("top_n") is not None and not _count(doc["top_n"]):
        raise _bad_request("top_n must be a positive integer")
    if not isinstance(doc.get("return_documents", False), bool):
        raise _bad_request("return_documents must be true or false")
    return {"query": query, "texts": texts}


def rerank_reply(results: object, doc: dict, model: str, request_id: str) -> dict:
    """TEI's /rerank reply ({index, score} per document) as Cohere's: best first, top_n of them, the documents' text
    when return_documents is set."""
    del model  # Cohere's rerank response names no model
    texts = _texts(doc) or []
    if not (
        isinstance(results, list)
        and all(
            isinstance(r, dict)
            and isinstance(r.get("index"), int)
            and not isinstance(r["index"], bool)
            and 0 <= r["index"] < len(texts)
            and _number(r.get("score"))
            for r in results
        )
    ):
        raise _bad_reply("TEI's /rerank")
    ranked = sorted(results, key=lambda r: -r["score"])[: doc.get("top_n") or None]
    shown_text = bool(doc.get("return_documents"))
    out = [
        {
            "index": r["index"],
            "relevance_score": r["score"],
            **({"document": {"text": texts[r["index"]]}} if shown_text else {}),
        }
        for r in ranked
    ]
    return {"id": request_id, "results": out, "meta": {"api_version": {"version": "1"}}}


@dataclass(frozen=True)
class Translation:
    """A proxy-only route (D1), served by the engine's primary route: the caller's body as the engine's, and the
    engine's parsed reply as the caller's (with the caller's body, the model name and the request ID)."""

    request: Callable[[object], dict]
    reply: Callable[[object, dict, str, str], dict]


# (engine, the proxy-only route's shape, the engine's primary shape): data-driven from the catalog, never by model
TRANSLATIONS = {
    ("tei", "openai.embeddings", "tei.embed"): Translation(embed_request, embeddings_reply),
    ("tei", "cohere.rerank", "tei.rerank"): Translation(rerank_request, rerank_reply),
    # the Ray embeddings and rerank apps serve TEI's routes and shapes (spec E1)
    ("ray", "openai.embeddings", "tei.embed"): Translation(embed_request, embeddings_reply),
    ("ray", "cohere.rerank", "tei.rerank"): Translation(rerank_request, rerank_reply),
}


def engine_body(how: Translation, doc: object) -> bytes:
    """The engine's request body for a translated call: compact, with UTF-8 kept (ASCII escapes would double CJK text:
    M5), and held to the cap again, since the translation can add a few bytes (gpubox's 413, not SageMaker's
    ValidationError). Text holding a lone surrogate, which isn't text, is refused."""
    try:
        body = json.dumps(how.request(doc), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:
        raise _bad_request("the body's text holds a lone surrogate (\\ud800 to \\udfff), which isn't text") from None
    if len(body) > MAX_BODY:
        raise ProxyError(
            413, "body-too-large", f"the request is {len(body)} bytes as the engine takes it; the cap is {MAX_BODY}"
        )
    return body


def translation(contract: Contract, spec: RouteSpec) -> Translation | None:
    """The translation a proxy-only route takes (KeyError for one without: test_proxy_rules checks the catalog has
    none), or None for a route the engine serves as it is."""
    if not spec.proxy_only:
        return None
    return TRANSLATIONS[contract.engine, spec.shape, contract.primary.shape]


def _engine_error(body: bytes) -> tuple[str, str]:
    """TEI's {"error", "error_type"} as a code and a message; any other body as its text."""
    doc = None
    if len(body) <= ENGINE_ERROR_MAX:
        with contextlib.suppress(ValueError, RecursionError):
            doc = json.loads(body)
    if isinstance(doc, dict) and isinstance(doc.get("error"), str):
        kind = doc.get("error_type")
        code = kind.lower() if isinstance(kind, str) and ERROR_TYPE.fullmatch(kind) else "engine-error"
        return code, doc["error"][:ENGINE_TEXT_MAX]
    return "engine-error", body[:ENGINE_TEXT_MAX].decode("utf-8", "replace")


def translated(contract: Contract, spec: RouteSpec, reply: Reply, doc: object, request_id: str) -> Response:
    """The engine's reply to a translated call, in the caller's terms: an error (TEI's 413, 422, 429 and the rest)
    re-enveloped in the route's family, a success translated. A reply over the cap is refused unparsed."""
    how = TRANSLATIONS[contract.engine, spec.shape, contract.primary.shape]
    if 400 <= reply.status <= 599:
        code, message = _engine_error(reply.body)
        headers = {"retry-after": "1"} if reply.status == 429 else None
        return error(spec.family, reply.status, code, message, headers, request_id)
    what = f"{contract.engine}'s {contract.primary.path}"
    if not 200 <= reply.status <= 299 or len(reply.body) > MAX_BODY:
        raise _bad_reply(what)
    try:
        parsed = json.loads(reply.body)
    except (ValueError, RecursionError) as e:
        raise _bad_reply(what) from e
    caller = _object(doc)
    model = caller.get("model") if isinstance(caller.get("model"), str) else (contract.models or ("",))[0]
    out = how.reply(parsed, caller, model, request_id)
    return JSONResponse(out, headers={"x-request-id": request_id, "content-security-policy": PROXIED_CSP})

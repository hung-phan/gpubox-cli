"""The /r/ proxy's checks, its TEI translations (D1, ruling R34) and its ModelError restoration (study 4.4), pure: no
server, no AWS. The ModelErrors are the ones spikes V and R recorded from botocore (docs/spikes/te/v.json and r.json),
and the embedding values are spike V's real vectors (v.json b2), sent back in the shape TEI's /embed answers."""

import json
from pathlib import Path

import pytest

from gpubox.contracts import catalog
from gpubox.invoke import MAX_BODY
from gpubox.invoke.reply import Reply
from gpubox.invoke.sagemaker import restore
from gpubox.ui.answers import CUSTOM_ATTRIBUTES, ProxyError, passthrough
from gpubox.ui.proxy import checked, discovery, models_list
from gpubox.ui.translate import (
    TRANSLATIONS,
    embed_request,
    rerank_request,
    translated,
    translation,
)

DEP = "dep-1a2b3c"
CAT = catalog.load()
CHAT = CAT.contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m"))
VISION = CAT.contract("vision-chat", "vllm", deployment=DEP, models=(DEP,))
EMB = CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))
TEI = CAT.contract("embeddings", "tei", deployment=DEP)
TEI_NAMED = CAT.contract("embeddings", "tei", deployment=DEP, models=(DEP, "org/e"))
TEI_RANK = CAT.contract("text-ranking", "tei", deployment=DEP)
SPIKES = Path(__file__).resolve().parents[2] / "docs/spikes/te"


def j(obj) -> bytes:
    return json.dumps(obj).encode()


def code_of(contract, path, body, ctype="application/json"):
    with pytest.raises(ProxyError) as e:
        checked(contract, path, body, ctype)
    return e.value.status, e.value.code


def test_known_routes_pass_with_the_parsed_body():
    spec, doc = checked(CHAT, "/v1/chat/completions", j({"messages": []}), "application/json")
    assert spec.path == "/v1/chat/completions" and doc == {"messages": []}
    assert checked(CHAT, "/v1%2Fchat%2Fcompletions", j({}), "application/json")[0].path == "/v1/chat/completions"


def test_routes_outside_the_contract_and_bad_paths():
    assert code_of(CHAT, "/v1/embeddings", j({})) == (404, "unknown-route")
    assert code_of(CHAT, "/v1/chat/completions/", j({})) == (404, "unknown-route")
    assert code_of(CHAT, "//v1/models", j({})) == (400, "bad-route")
    assert code_of(TEI, "/v1/chat/completions", j({})) == (404, "unknown-route")
    # D1 (R34): /v1/embeddings on a TEI deployment is translated to TEI's /embed, not refused
    spec, _ = checked(TEI, "/v1/embeddings", j({"input": "hi"}), "application/json")
    assert spec.proxy_only and translation(TEI, spec) is TRANSLATIONS["tei", "openai.embeddings", "tei.embed"]
    assert translation(TEI, checked(TEI, "/embed", j({"inputs": "hi"}), "application/json")[0]) is None


@pytest.mark.parametrize(
    "path",
    ["/metrics", "/ping", "/health", "/v2/embed", "/scale_elastic_ep", "/v1/chat/completions/batch", "/tokenize"],
)
def test_vllms_own_and_always_on_routes_are_never_proxied(path):
    """R60: vLLM's /metrics (Prometheus text) and the always-on admin routes are in no contract's route list, so /r/
    refuses them before any AWS call."""
    status, code = code_of(CHAT, path, j({}))
    assert (status, code) == (404, "unknown-route")


def test_size_media_and_json():
    assert code_of(CHAT, "/v1/chat/completions", b"x" * (MAX_BODY + 1)) == (413, "body-too-large")
    assert code_of(CHAT, "/v1/chat/completions", b"hi", "text/plain") == (415, "unsupported-media-type")
    assert code_of(CHAT, "/v1/chat/completions", b"{nope") == (400, "bad-json")
    assert code_of(CHAT, "/v1/chat/completions", b"[" * 100_000) == (400, "bad-json")  # too deep for json: no 500
    assert checked(CHAT, "/v1/chat/completions", b"[1]", "application/json") == (CHAT.primary, [1])  # not an object


def test_an_unknown_model_name_is_refused_with_the_names_that_work():
    with pytest.raises(ProxyError) as e:
        checked(CHAT, "/v1/chat/completions", j({"model": "gpt-4o", "messages": []}), "application/json")
    assert (e.value.status, e.value.code) == (404, "model-not-found")
    assert DEP in e.value.message and "org/m" in e.value.message
    assert checked(CHAT, "/v1/chat/completions", j({"model": "org/m"}), "application/json")
    with pytest.raises(ProxyError) as e:  # the caller's name is quoted, cut short
        checked(CHAT, "/v1/chat/completions", j({"model": "m" * 5000}), "application/json")
    assert len(e.value.message) < 400
    # a TEI deployment checks the names it serves when its contract lists them, and takes any name otherwise
    assert code_of(TEI_NAMED, "/v1/embeddings", j({"model": "other", "input": "x"})) == (404, "model-not-found")
    assert checked(TEI_NAMED, "/v1/embeddings", j({"model": "org/e", "input": "x"}), "application/json")
    assert checked(TEI, "/v1/embeddings", j({"model": "anything", "input": "x"}), "application/json")


def test_media_urls_are_refused_and_data_urls_pass():
    part = lambda url: {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}  # noqa: E731
    assert code_of(VISION, "/v1/chat/completions", j(part("https://x.example/a.png"))) == (400, "remote-url")
    assert code_of(VISION, "/v1/chat/completions", j(part("file:///etc/passwd"))) == (400, "remote-url")
    assert code_of(VISION, "/v1/chat/completions", j(part(" HTTP://x.example/a.png"))) == (400, "remote-url")
    assert code_of(VISION, "/v1/chat/completions", j(part("s3://bucket/a.png"))) == (400, "remote-url")
    assert checked(VISION, "/v1/chat/completions", j(part("data:image/png;base64,AAAA")), "application/json")
    flat = {"messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": "https://x.example/a.wav"}]}]}
    assert code_of(VISION, "/v1/chat/completions", j(flat)) == (400, "remote-url")
    nested = b'{"a": [' * 200 + b'{"text": "no media"}' + b"]}" * 200  # a deep body is walked without recursion
    assert checked(VISION, "/v1/chat/completions", nested, "application/json")


def test_token_id_inputs_and_batches_over_the_limit():
    assert code_of(EMB, "/v1/embeddings", j({"input": [[1, 2, 3]]})) == (400, "unsupported-parameter")
    assert code_of(EMB, "/v1/embeddings", j({"input": [1, 2, 3]})) == (400, "unsupported-parameter")
    assert code_of(EMB, "/v1/embeddings", j({"input": ["x"] * 257})) == (413, "too-many-inputs")
    assert checked(EMB, "/v1/embeddings", j({"input": ["x"] * 256}), "application/json")


def test_tei_batches_are_held_to_the_contracts_limit_before_any_call():
    """R26: a TEI contract carries its batch limit, so the proxy answers over it at once (TEI's own answer is 422)."""
    assert code_of(TEI, "/embed", j({"inputs": ["x"] * 33})) == (413, "too-many-inputs")
    assert code_of(TEI, "/v1/embeddings", j({"input": ["x"] * 33})) == (413, "too-many-inputs")
    assert code_of(TEI_RANK, "/v1/rerank", j({"query": "q", "documents": ["d"] * 33})) == (413, "too-many-inputs")
    assert checked(TEI, "/v1/embeddings", j({"input": ["x"] * 32}), "application/json")
    assert code_of(TEI, "/v1/embeddings", j({"input": [[1, 2]]})) == (400, "unsupported-parameter")


def test_teis_own_errors_come_back_in_the_callers_family():
    """R34: TEI's 413, 422 and 429 are re-enveloped as the OpenAI or Cohere caller reads errors. The 422 is spike V's
    recorded batch-limit ModelError (v.json c.over_batch), restored."""
    reply = restore(_response(json.loads((SPIKES / "v.json").read_text())["c"]["over_batch"]))
    assert reply is not None and reply.status == 422
    spec = TEI.route("/v1/embeddings")
    assert spec is not None
    r = translated(TEI, spec, reply, {"input": ["x"] * 33}, "gbx-2")
    body = json.loads(bytes(r.body))
    assert r.status_code == 422 and r.headers["x-request-id"] == "gbx-2"
    assert body["error"] == {
        "message": "batch size 33 > maximum allowed batch size 32",
        "type": "invalid_request_error",
        "param": None,
        "code": "validation",
        "request_id": "gbx-2",
    }
    busy = translated(TEI, spec, Reply(429, b'{"error":"model is overloaded","error_type":"Overloaded"}', "x"), {}, "r")
    assert busy.status_code == 429 and busy.headers["retry-after"] == "1"
    assert json.loads(bytes(busy.body))["error"]["type"] == "rate_limit_error"
    text = translated(TEI, spec, Reply(500, b"upstream went away", "text/plain"), {}, "r")
    assert json.loads(bytes(text.body))["error"]["message"] == "upstream went away" and text.status_code == 500
    with pytest.raises(ProxyError) as e:  # neither a success nor an error: not what TEI answers
        translated(TEI, spec, Reply(302, b"", "text/plain"), {}, "r")
    assert (e.value.status, e.value.code) == (502, "bad-engine-reply")


def test_discovery_and_models_describe_what_the_proxy_serves():
    d = discovery(DEP, TEI, "http://127.0.0.1:8000")
    assert (d["base_url"], d["openai_base_url"], d["models"]) == (
        f"http://127.0.0.1:8000/r/{DEP}",
        f"http://127.0.0.1:8000/r/{DEP}/v1",
        [],
    )
    assert [(r["path"], r.get("proxy_only", False)) for r in d["routes"]] == [
        ("/embed", False),
        ("/v1/embeddings", True),
    ]
    assert not any(r["stream"] for r in d["routes"])  # TEI streams nothing
    ray = CAT.contract("text-classification", "ray", deployment=DEP)
    assert "openai_base_url" not in discovery(DEP, ray, "http://localhost:9")
    assert [r.get("alias_of") for r in discovery(DEP, ray, "http://localhost:9")["routes"]] == [
        None,
        "/pipeline/text-classification",
    ]
    assert models_list(CHAT)["data"][1] == {"id": "org/m", "object": "model", "created": 0, "owned_by": "gpubox"}


def test_a_reply_passes_through_with_its_own_status_and_no_retry_on_a_failed_load():
    r = passthrough(Reply(500, b'{"error": "load-failed", "detail": "x"}', "application/json"), "gbx-5")
    assert (r.status_code, r.headers["x-should-retry"], r.headers["x-request-id"]) == (500, "false", "gbx-5")
    assert "x-should-retry" not in passthrough(Reply(500, b'{"error": "boom"}', "application/json"), "gbx-5").headers
    ok = passthrough(Reply(200, b"\x89PNG", "image/png"), "gbx-5")
    assert (ok.status_code, ok.headers["content-type"], bytes(ok.body)) == (200, "image/png", b"\x89PNG")
    assert ok.headers["content-security-policy"] == "default-src 'none'; sandbox"
    text = passthrough(Reply(200, b"hi", "text/plain"))  # the container's own type, never rewritten
    assert text.headers["content-type"] == "text/plain" and "x-request-id" not in text.headers
    assert CUSTOM_ATTRIBUTES not in text.headers
    # final re-review RT4-A: the reply's CustomAttributes (gpubox-cut=max_time) reach /r/'s caller, escaped
    cut = passthrough(Reply(200, b"{}", "application/json", custom_attributes="gpubox-cut=max_time\x1b"))
    assert cut.headers[CUSTOM_ATTRIBUTES] == "gpubox-cut=max_time\\u{001B}"


def test_the_pages_buffered_reply_carries_the_custom_attributes_for_its_status_line():
    """RT4-A: the page's buffered reply (playground.page_reply) is the bytes and type as they came under the reply CSP,
    with the reply's CustomAttributes, escaped, in x-gpubox-custom-attributes; playground.html's showResponse puts them
    on the status line."""
    from gpubox.ui.playground import page_reply

    r = page_reply(Reply(200, b"[1]", "application/json", custom_attributes="gpubox-cut=max_time"))
    assert (bytes(r.body), r.headers["content-type"]) == (b"[1]", "application/json")
    assert r.headers["content-security-policy"] == "default-src 'none'; sandbox"
    assert r.headers["x-gpubox-custom-attributes"] == "gpubox-cut=max_time"
    assert "x-gpubox-custom-attributes" not in page_reply(Reply(200, b"[1]", "application/json")).headers
    page = (Path(__file__).resolve().parents[2] / "src/gpubox/ui/static/playground.html").read_text()
    assert 'r.headers.get("x-gpubox-custom-attributes")' in page


def test_gpubox_errors_answer_with_the_shared_status_and_retry_tables():
    """R42: one status table and one Retry-After table (invoke.sagemaker), the UI's invoke route's and /r/'s; zero
    copies is never retried (it needs consent to start), and a cause is scrubbed."""
    from gpubox.errors import GpuboxError
    from gpubox.invoke.errors import no_capacity_error
    from gpubox.ui.answers import answer

    stopped, waking = no_capacity_error(0), no_capacity_error(1)
    r = answer(stopped, "openai", "gbx-6")
    assert (r.status_code, r.headers["x-should-retry"], r.headers["x-request-id"]) == (409, "false", "gbx-6")
    assert (answer(waking, "openai").status_code, answer(waking, "openai").headers["retry-after"]) == (503, "30")
    busy = answer(GpuboxError("invoke", "ThrottlingException", "slow down", "retry after a few seconds"), "rerank")
    assert (busy.status_code, busy.headers["retry-after"]) == (429, "5")
    assert json.loads(bytes(busy.body))["error"]["type"] == "rate_limit_error"
    leak = GpuboxError("preflight", "AccessDenied", "arn:aws:iam::123456789012:role/x is denied", "")
    body = json.loads(bytes(answer(leak, "tei").body))
    assert (answer(leak, "tei").status_code, body["error_type"]) == (403, "AccessDenied")
    assert "arn:" not in body["error"] and "123456789012" not in body["error"]
    assert answer(GpuboxError("invoke", "aws-unreachable", "x", "y"), "openai").status_code == 502


def test_a_body_that_isnt_json_skips_the_json_checks():
    image = CAT.contract("image-classification", "ray", deployment=DEP)
    assert checked(image, "/pipeline/image-classification", b"\x89PNG", "image/png") == (image.primary, None)
    for build in (embed_request, rerank_request):
        with pytest.raises(ProxyError) as e:  # a translated route takes a JSON object
            build([1])
        assert (e.value.status, e.value.code) == (400, "bad-request")


def recorded_model_errors() -> list[dict]:
    """The ModelErrors the spikes recorded through botocore, rebuilt as the response dicts botocore gives a caller
    (the keys and values as recorded, redacted): vLLM's 400 from spike V when it has run, TEI's 422 (V's c), and the
    probe's 400, 413 and 500 from spike R (CPU), so this test doesn't wait for GPU capacity."""
    out = []
    for name, picks in (
        ("v.json", lambda d: [d.get("a", {}).get("model_error"), d.get("c", {}).get("over_batch")]),
        ("r.json", lambda d: list(d.get("r2", {}).get("model_errors", {}).values())),
    ):
        path = SPIKES / name
        for rec in picks(json.loads(path.read_text())) if path.exists() else []:
            if rec and rec.get("code") == "ModelError":
                out.append(_response(rec))
    return out


def _response(rec: dict) -> dict:
    return {
        "Error": {"Code": rec["code"], "Message": rec["message"]},
        "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
        "OriginalStatusCode": rec["original_status"],
        "OriginalMessage": rec["original_message"],
        **({"LogStreamArn": "<redacted>"} if rec.get("has_log_stream_arn") else {}),
    }


def test_restore_gives_back_the_containers_status_and_body_never_the_log_stream():
    errors = recorded_model_errors()
    assert errors, "run spike R (Task 4) or spike V (Task 3) first: this test reads their recorded ModelErrors"
    for response in errors:
        r = restore(response)
        assert r is not None
        assert r.status == response["OriginalStatusCode"] and 400 <= r.status <= 599
        assert r.body == str(response["OriginalMessage"]).encode() and b"LogStream" not in r.body
        assert r.content_type in {"application/json", "text/plain; charset=utf-8"}
    assert any(r.status == 413 for r in (restore(e) for e in errors) if r)  # the container's 413 stays a 413
    assert restore({"Error": {"Code": "ThrottlingException"}}) is None


def recorded_timeouts() -> list[dict]:
    """Every container timeout the spikes recorded: spike R2's two start errors while a Ray copy loaded (424/0 and,
    with RAYSERVE_BACKEND_TIMEOUT=58, the adapter's 424/504), R2's 70 s call (424/0), and spike V's vLLM generations
    past 60 s (v.json a.timeout_storm.sample_error, 424/0)."""
    from tests.unit.test_invoke_classify import recorded_start_errors

    slow = json.loads((SPIKES / "r.json").read_text())["r2"]["slow_70s"]["non_stream"]
    storm = json.loads((SPIKES / "v.json").read_text())["a"]["timeout_storm"]["sample_error"]
    return [*recorded_start_errors(), slow, storm]


def test_a_model_error_with_no_container_status_is_a_502():
    """OriginalStatusCode 0 isn't a status to answer with (spikes R and V saw it when SageMaker gave up waiting). On
    an endpoint whose engine isn't known, restore keeps the answer before Task 14: the container's message as a 502
    (spike V's recorded vLLM timeout)."""
    storm = json.loads((SPIKES / "v.json").read_text())["a"]["timeout_storm"]["sample_error"]
    r = restore(_response(storm))
    assert r is not None and (r.status, r.body) == (502, storm["original_message"].encode())


@pytest.mark.parametrize("engine", ["ray", "vllm", "tei"])
def test_a_copy_still_starting_or_a_call_past_60_s_is_gpuboxs_timeout_from_the_shared_tables(engine):
    """R42 and ruling I1: the still-starting answer (STILL_STARTING) is in restore's mapping. On every engine,
    SageMaker's container timeout (424, OriginalStatusCode 0) and the Ray adapter's 504 Request timeout (424/504) are
    never restored as the container's reply: /r/ answers them as gpubox invoke reads them, `timeout`, with the status
    the shared table (gpubox.invoke.INVOKE_STATUS) gives it, in the route family's shape. Only a Ray copy's is "still
    loading"."""
    from botocore.exceptions import ClientError

    from gpubox.invoke import INVOKE_STATUS, RETRY_AFTER
    from gpubox.invoke.sagemaker import aws_failure
    from gpubox.ui.answers import answer

    for rec in recorded_timeouts():
        response = _response(rec)
        assert restore(response, engine=engine) is None, rec
        failure = aws_failure(ClientError(response, "InvokeEndpoint"), engine=engine)  # call_raw's path after restore
        assert failure.code == "timeout", rec
        reply = answer(failure, "openai", "gbx-1")
        body = json.loads(bytes(reply.body))["error"]
        assert (reply.status_code, body["code"], body["request_id"]) == (INVOKE_STATUS["timeout"], "timeout", "gbx-1")
        assert ("still loading" in body["message"]) is (engine == "ray") and "retry-after" not in reply.headers
    assert INVOKE_STATUS["timeout"] == 504 and "timeout" not in RETRY_AFTER  # one table each, unchanged (R42)


def test_a_restored_loading_503_keeps_its_retry_after():
    """M8: SageMaker drops the container's headers, so the Ray runtime's Retry-After on its 503 loading never arrives;
    the proxy puts it back (the model-loading one: 20 s) for a restored 503 whose body is the runtime's loading error.
    The body is M0's recorded one (docs/spikes/m0/d.json loading_503, its message as SageMaker quoted it)."""
    recorded = json.loads((SPIKES.parent / "m0" / "d.json").read_text())["loading_503"]["body"]
    body = recorded.split('with message "', 1)[1].split('". See', 1)[0]
    reply = restore({"Error": {"Code": "ModelError"}, "OriginalStatusCode": 503, "OriginalMessage": body})
    assert reply is not None and reply.status == 503
    r = passthrough(reply, "gbx-8")
    assert (r.status_code, r.headers["retry-after"]) == (503, "20")
    openai_shaped = Reply(503, b'{"error": {"message": "loading", "code": "loading"}}', "application/json")
    assert passthrough(openai_shaped).headers["retry-after"] == "20"
    assert "retry-after" not in passthrough(Reply(503, b'{"error": "busy"}', "application/json")).headers


def test_calls_are_capped_across_every_deployment_too():
    """Final review PU-2: a call holds a worker thread for up to RUNTIME's 70 s, so calls are capped across every
    deployment as streams are (PROXY_CALLS_TOTAL): with the streams' total and a reserve for the page, they never take
    all of gpubox ui's THREAD_TOKENS. Past the cap: 429 proxy-busy at once, never a queue for a thread."""
    import contextlib

    from gpubox.invoke import PROXY_CALLS, PROXY_CALLS_TOTAL, PROXY_STREAMS_TOTAL
    from gpubox.ui.limits import Limits
    from gpubox.ui.server import THREAD_TOKENS

    assert PROXY_CALLS <= PROXY_CALLS_TOTAL and PROXY_CALLS_TOTAL + PROXY_STREAMS_TOTAL < THREAD_TOKENS
    limits = Limits(calls=2, streams=1, streams_total=1, calls_total=3)
    with contextlib.ExitStack() as held:
        for dep in ("a", "a", "b"):
            held.enter_context(limits.enter(dep, "call"))
        with pytest.raises(ProxyError) as e:
            held.enter_context(limits.enter("c", "call"))
        assert (e.value.status, e.value.code, e.value.headers) == (429, "proxy-busy", {"retry-after": "1"})
        assert "3 calls in flight across every deployment" in e.value.message
        held.enter_context(limits.enter("c", "stream"))  # streams have their own total
    with limits.enter("c", "call"):  # released: the cap counts calls in flight
        pass


def test_jobs_have_slots_of_their_own_per_deployment_and_in_all():
    """The page's jobs hold a thread for hours: their caps stand apart from the calls' and streams'."""
    import contextlib

    from gpubox.ui.limits import Limits

    limits = Limits(calls=1, streams=1, jobs=2, jobs_total=3)
    with contextlib.ExitStack() as held:
        for dep in ("a", "a", "b"):
            held.enter_context(limits.enter(dep, "job"))
        with pytest.raises(ProxyError, match="a already has 2 jobs in flight"):
            held.enter_context(limits.enter("a", "job"))
        with pytest.raises(ProxyError, match="3 jobs in flight across every deployment"):
            held.enter_context(limits.enter("c", "job"))
        held.enter_context(limits.enter("a", "call"))  # a job fills no call slot
    with limits.enter("c", "job"):
        pass

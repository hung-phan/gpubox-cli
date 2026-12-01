import json

import botocore.session
import pytest
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ParamValidationError,
    ReadTimeoutError,
    TokenRetrievalError,
)
from botocore.validate import ParamValidator, validate_parameters

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.invoke import bedrock, status_of
from gpubox.ledger import Ledger
from gpubox.targets.aws_session import CREDENTIALS_FIX

CHAT = {
    "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi"}],
    "max_tokens": 16,
    "temperature": 0.2,
    "top_p": 0.9,
    "stop": "\n\n",
    "model": "vendor.model-a-v1:0",
}
# A Converse answer as spike (e) recorded it (docs/spikes/bedrock/m.json), a reasoning block first
ANSWER = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [{"reasoningContent": {"reasoningText": {"text": "x"}}}, {"text": "Hi!"}],
        }
    },
    "stopReason": "max_tokens",
    "usage": {"inputTokens": 9, "outputTokens": 16, "totalTokens": 25},
    "metrics": {"latencyMs": 210},
}
URL = "https://bedrock-runtime.us-east-1.amazonaws.com/x"


def test_an_openai_chat_body_becomes_converse():
    assert bedrock.converse_request(CHAT) == {
        "messages": [{"role": "user", "content": [{"text": "Say hi"}]}],
        "system": [{"text": "Be brief."}],
        "inferenceConfig": {"maxTokens": 16, "temperature": 0.2, "topP": 0.9, "stopSequences": ["\n\n"]},
    }
    parts = {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}
    assert bedrock.converse_request(parts) == {"messages": [{"role": "user", "content": [{"text": "ab"}]}]}


@pytest.mark.parametrize(
    "body,field",
    [
        ({**CHAT, "tools": []}, "tools"),
        ({**CHAT, "n": 2}, "n"),
        ({**CHAT, "logprobs": True}, "logprobs"),
        ({**CHAT, "response_format": {"type": "json_object"}}, "response_format"),
        ({"messages": [{"role": "tool", "content": "x"}]}, "messages[0]"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
            "messages[0]",
        ),
        ({"messages": []}, "messages"),
        ([1], "JSON object"),
        ({**CHAT, "stream": "yes"}, "stream"),
        ({**CHAT, "temperature": "hot"}, "temperature"),
        ({**CHAT, "temperature": 1.5}, "temperature"),
        ({**CHAT, "temperature": True}, "temperature"),
        ({**CHAT, "temperature": float("nan")}, "temperature"),
        ({**CHAT, "top_p": -0.1}, "top_p"),
        ({**CHAT, "max_tokens": 1.5}, "max_tokens"),
        ({**CHAT, "max_tokens": 0}, "max_tokens"),
        ({**CHAT, "max_completion_tokens": 8}, "not both"),
        ({**CHAT, "stop": 5}, "stop"),
        ({**CHAT, "stop": ["a", "b", "c", "d", "e"]}, "stop"),
        ({**CHAT, "stop": [""]}, "stop"),
        ({"messages": [{"role": "system", "content": "x"}]}, "only system"),
        ({"messages": [{"role": "user", "content": "x", "name": "bob"}]}, "messages[0]"),
    ],
)
def test_what_converse_cannot_carry_is_refused_by_name(body, field):
    with pytest.raises(GpuboxError, match=field.replace("[", r"\[")) as e:
        bedrock.converse_request(body)
    assert (e.value.cls, e.value.code, status_of(e.value)[0]) == ("invoke", "bad-request", 400)


def test_what_converse_request_builds_passes_botocore_and_the_range_ends_are_kept():
    """Checked against botocore's model of Converse offline; a value that still gets through boto3's check is a 400."""
    shape = botocore.session.get_session().get_service_model("bedrock-runtime").operation_model("Converse").input_shape
    edges = {
        "messages": CHAT["messages"],
        "max_completion_tokens": 1,
        "temperature": 1,
        "top_p": 0,
        "stop": ["a", "b", "c", "d"],
    }
    for body in (CHAT, edges, {**edges, "stop": []}):
        assert not ParamValidator().validate({"modelId": "arn", **bedrock.converse_request(body)}, shape).has_errors()
    assert bedrock.converse_request(edges)["inferenceConfig"] == {
        "maxTokens": 1,
        "temperature": 1,
        "topP": 0,
        "stopSequences": ["a", "b", "c", "d"],
    }
    with pytest.raises(ParamValidationError) as e:  # what boto3 raises before any call
        validate_parameters({"modelId": "arn", "messages": [], "inferenceConfig": {"temperature": "hot"}}, shape)
    err = bedrock.failure(e.value)
    assert (err.code, status_of(err)[0]) == ("bad-request", 400) and "temperature" in err.cause


def test_a_converse_answer_is_a_chat_completion():
    out = bedrock.chat_reply(ANSWER, model="vendor.model-a-v1:0", request_id="r1")
    assert out["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "length"}
    ]
    assert out["usage"] == {"prompt_tokens": 9, "completion_tokens": 16, "total_tokens": 25}
    assert (out["object"], out["model"], out["id"]) == ("chat.completion", "vendor.model-a-v1:0", "chatcmpl-r1")


def test_the_finish_reasons_and_a_reply_without_output():
    for reason, finish in (("model_context_window_exceeded", "length"), ("tool_use", "stop"), ("end_turn", "stop")):
        out = bedrock.chat_reply({**ANSWER, "stopReason": reason}, model="vendor.model-a-v1:0", request_id="r1")
        assert out["choices"][0]["finish_reason"] == finish
    for resp in ({}, {"output": {}}, {"output": {"message": {"content": None}}}):
        with pytest.raises(GpuboxError) as e:
            bedrock.chat_reply(resp, model="vendor.model-a-v1:0", request_id="r1")
        assert (e.value.code, status_of(e.value)[0]) == ("bad-reply", 502)


@pytest.mark.parametrize(
    "code,status,fix",
    [
        ("ThrottlingException", 429, "retry later"),
        ("ServiceQuotaExceededException", 429, "retry later"),
        ("ValidationException", 400, "chat contract"),
        ("AccessDeniedException", 403, "BedrockModelArns"),
        ("ResourceNotFoundException", 404, "gpubox down, then deploy again"),
        ("InternalServerException", 502, "retry later"),
        ("ModelErrorException", 502, "retry later"),
        ("ServiceUnavailableException", 503, "retry later"),
        ("ModelNotReadyException", 503, "retry later"),
        ("ModelTimeoutException", 504, "retry later"),
    ],
)
def test_bedrock_refusals_keep_their_meaning(code, status, fix):
    arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz789"
    err = bedrock.failure(ClientError({"Error": {"Code": code, "Message": f"on {arn}"}}, "Converse"))
    assert status_of(err)[0] == status and fix in err.fix
    assert err.cause == "on <arn>"  # scrubbed: no account ID, ARN or profile ID
    assert bedrock.failure(ClientError({"Error": {"Code": code}}, "Converse")).cause == code
    assert len(bedrock.failure(ClientError({"Error": {"Code": code, "Message": "x" * 600}}, "Converse")).cause) == 500


@pytest.mark.parametrize("err", [ReadTimeoutError(endpoint_url=URL), ConnectTimeoutError(endpoint_url=URL)])
def test_a_timeout_is_a_timeout_not_the_network(err):
    e = bedrock.failure(err)
    assert (e.cls, e.code, status_of(e)[0]) == ("invoke", "timeout", 504)


@pytest.mark.parametrize("err", [NoCredentialsError(), TokenRetrievalError(provider="sso", error_msg="expired")])
def test_missing_credentials_are_no_credentials_not_the_network(err):
    e = bedrock.failure(err)
    assert (e.cls, e.code, e.fix) == ("invoke", "no-credentials", CREDENTIALS_FIX)


def test_no_answer_from_bedrock_is_the_network():
    e = bedrock.failure(EndpointConnectionError(endpoint_url=URL))
    assert (e.cls, e.code, e.fix) == ("invoke", "bedrock-unreachable", "check the network, then retry")


def test_a_body_converse_cannot_carry_is_refused_before_any_call():
    with pytest.raises(GpuboxError, match="messages must be a non-empty list"):  # rt=None: a call would fail otherwise
        bedrock.converse(None, "arn", {"messages": []}, model="vendor.model-a-v1:0", request_id="r1")


def test_the_profile_arn_comes_from_the_ledger(gpubox_home):
    dep, arn = "vendor-model-a1b2c3", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    with pytest.raises(GpuboxError, match="no Bedrock inference profile"):
        bedrock.profile_arn(dep)
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="bedrock", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("intent", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep))
    with pytest.raises(GpuboxError):  # an intent has no ARN yet
        bedrock.profile_arn(dep)
    led.append("created", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep), arn=arn)
    assert bedrock.profile_arn(dep) == arn


def test_the_contract_is_openai_chat_only():
    c = bedrock.contract_for("vendor.model-a-v1:0")
    assert (c.task, c.engine, c.paths(), c.models) == (
        "chat",
        "bedrock",
        ["/v1/chat/completions"],
        ("vendor.model-a-v1:0",),
    )


def test_every_bedrock_runtime_client_sends_one_attempt_and_waits_out_a_whole_generation():
    """R66 for Converse, as SageMaker's RUNTIME: one attempt in all (a retry would run and bill the generation again)
    and a read timeout a whole buffered generation fits in. runtime_client is the one place gpubox builds a
    bedrock-runtime client (gpubox invoke, the smoke, gpubox ui's /r/ and page)."""
    import boto3

    from gpubox.targets.sagemaker.aws import Aws, Stack

    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.7-draft")
    aws = Aws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    c = bedrock.runtime_client(aws).meta.config
    assert (c.read_timeout, c.connect_timeout, c.retries) == (3600, 10, {"mode": "standard", "total_max_attempts": 1})
    c = bedrock.runtime_client(aws, True).meta.config
    assert (c.read_timeout, c.connect_timeout, c.retries) == (480, 10, {"mode": "standard", "total_max_attempts": 1})


# A ConverseStream reply's events as botocore yields them (Bedrock's ConverseStream API reference), a reasoning delta in
STREAMED = [
    {"messageStart": {"role": "assistant"}},
    {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "x"}}, "contentBlockIndex": 0}},
    {"contentBlockDelta": {"delta": {"text": "Hi"}, "contentBlockIndex": 1}},
    {"contentBlockDelta": {"delta": {"text": " there"}, "contentBlockIndex": 1}},
    {"contentBlockStop": {"contentBlockIndex": 1}},
    {"messageStop": {"stopReason": "max_tokens"}},
    {"metadata": {"usage": {"inputTokens": 9, "outputTokens": 2, "totalTokens": 11}, "metrics": {"latencyMs": 90}}},
]


def _data(events: list[bytes]) -> list:
    return [e.removeprefix(b"data: ").removesuffix(b"\n\n").decode() for e in events]


def test_a_stream_body_maps_as_a_buffered_one():
    assert bedrock.converse_request({**CHAT, "stream": True}) == bedrock.converse_request(CHAT)


def test_converse_stream_events_become_openai_chunks():
    out = list(bedrock.chunks(STREAMED, model="vendor.model-a-v1:0", request_id="r1"))
    assert all(e.startswith(b"data: ") and e.endswith(b"\n\n") for e in out)
    *docs, done = _data(out)
    assert done == "[DONE]"
    docs = [json.loads(d) for d in docs]
    assert {(d["id"], d["object"], d["model"]) for d in docs} == {
        ("chatcmpl-r1", "chat.completion.chunk", "vendor.model-a-v1:0")
    }
    assert [d["choices"] for d in docs] == [
        [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
        [{"index": 0, "delta": {"content": " there"}, "finish_reason": None}],
        [{"index": 0, "delta": {}, "finish_reason": "length"}],
        [],
    ]
    assert docs[-1]["usage"] == {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}


def test_a_stream_through_stream_joins_and_a_cut_or_broken_one_ends_with_an_error_event():
    from gpubox.invoke.stream import Stream

    def stream(events):
        return Stream(
            events, "openai", "r1", parts=bedrock.chunks(events, model="m", request_id="r1"), time_limit=False
        )

    whole = stream(iter(STREAMED))
    assert _data(list(whole))[-1] == "[DONE]" and whole.failed is None
    cut = stream(iter(STREAMED[:4]))  # no messageStop: no [DONE], so stream-broken
    last = json.loads(_data(list(cut))[-1])
    assert cut.failed == "stream-broken" and last["error"]["code"] == "stream-broken"

    def broken():
        yield STREAMED[0]
        raise ClientError({"Error": {"Code": "modelStreamErrorException", "Message": "boom"}}, "ConverseStream")

    mid = stream(broken())
    got = _data(list(mid))
    assert len(got) == 2 and mid.failed == "modelStreamErrorException"
    assert json.loads(got[-1])["error"]["message"] == "boom"
    events = iter(STREAMED[:4])  # cut 9 minutes in: Bedrock has no 8-minute end, so it isn't labelled one
    parts = bedrock.chunks(events, model="m", request_id="r1")
    late = Stream(events, "openai", "r1", started=-540, now=lambda: 0.0, parts=parts, time_limit=False)
    assert list(late) and late.failed == "stream-broken"


def test_a_stream_body_converse_cannot_carry_is_refused_before_any_call():
    with pytest.raises(GpuboxError, match="messages"):
        bedrock.open_stream(None, "arn", {"messages": [], "stream": True}, model="m", request_id="r1")

"""Bedrock calls through Converse, and ConverseStream for "stream": true (rulings B5, B7, W4): the OpenAI chat body
every chat deployment takes, translated to Converse and back, for the smoke, `gpubox invoke`, the page's invoke route,
gpubox ui's /r/ and the snippets. A body Converse can't carry is refused by name before any call, never dropped. Text
chat only. Free of botocore at import (P2): gpubox ui imports it at start, and botocore loads with the first call."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.invoke.reply import Reply, elapsed_ms
from gpubox.invoke.request import check_body
from gpubox.ledger import Ledger
from gpubox.serve_runtime.contract import Contract, RouteSpec

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from gpubox.invoke.request import InvokeRequest
    from gpubox.invoke.stream import Stream
    from gpubox.targets.sagemaker.aws import Aws

ENGINE, KIND = "bedrock", "inference-profile"
CHAT_ROUTE = RouteSpec(
    path="/v1/chat/completions", family="openai", shape="openai.chat", media=("application/json",), example="chat.json"
)
ROLES = ("system", "user", "assistant")
INFERENCE = {
    "max_tokens": "maxTokens",
    "max_completion_tokens": "maxTokens",
    "temperature": "temperature",
    "top_p": "topP",
    "stop": "stopSequences",
}
IGNORED = ("model", "user")  # model: /r/ checked it against the contract; user: no Converse field
# Converse's inferenceConfig ranges (botocore's model), checked here: a wrong value is a 400 by name, not boto3's error
NUMBERS = {"max_tokens": (1, math.inf), "max_completion_tokens": (1, math.inf), "temperature": (0, 1), "top_p": (0, 1)}
MAX_STOPS = 4  # OpenAI's limit on `stop`
FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
}
CODES = {  # Bedrock's error code -> gpubox's (class, code); invoke.INVOKE_STATUS gives the HTTP status
    "ValidationException": ("invoke", "bad-request"),  # 400
    "AccessDeniedException": ("preflight", "access-denied"),  # 403
    "ResourceNotFoundException": ("preflight", "not-deployed"),  # 404
    "ThrottlingException": ("invoke", "ThrottlingException"),  # 429
    "ServiceQuotaExceededException": ("invoke", "ThrottlingException"),  # 429: a tokens or requests per minute quota
    "InternalServerException": ("invoke", "InternalServerException"),  # 502
    "ModelErrorException": ("invoke", "ModelErrorException"),  # 502: the model failed on this request
    "ServiceUnavailableException": ("invoke", "ServiceUnavailable"),  # 503
    "ModelNotReadyException": ("invoke", "ModelNotReadyException"),  # 503
    "ModelTimeoutException": ("invoke", "timeout"),  # 504
}
FIXES = {  # any other refusal: RETRY_FIX
    "AccessDeniedException": "the operator role may not call this model: an admin adds it to the stack's "
    "BedrockModelArns (`gpubox bootstrap print --bedrock-model <id>` prints the parameter)",
    "ValidationException": "Bedrock refused the request as sent: check the body against the chat contract (an OpenAI "
    "chat body of text messages)",
    "ResourceNotFoundException": "the profile or its model is gone (deleted, or past its end of life on Bedrock): "
    "gpubox down, then deploy again",
}
RETRY_FIX = "retry later; gpubox status shows the profile"
# A buffered Converse sends no byte until its whole generation is done; Bedrock's docs give an inference call up to
# 60 min and advise this read timeout, so the client never drops a generation Bedrock still runs and bills
READ_S = 3600


def runtime_client(aws: Aws, stream: bool = False):
    """The one place a bedrock-runtime client is built, as SageMaker's RUNTIME (R66): one attempt in all, since a
    retried Converse runs and bills its generation again; /r/'s calls on one deployment share its pool. A stream's
    client waits for each part at most STREAM_S, as SageMaker's STREAM does. Built on use (P2)."""
    from botocore.config import Config

    from gpubox import __version__
    from gpubox.invoke import PROXY_CALLS, STREAM_S

    config = Config(
        read_timeout=STREAM_S if stream else READ_S,
        connect_timeout=10,
        retries={"mode": "standard", "total_max_attempts": 1},
        max_pool_connections=PROXY_CALLS,
        user_agent_extra=f"gpubox/{__version__}",
    )
    return aws.client("bedrock-runtime", config=config)


def profile_name(dep: str) -> str:
    return f"gpubox-{dep}"


def contract_for(model: str) -> Contract:
    """A Bedrock deployment's contract (W3): OpenAI chat only; the model ID is the one `model` a client may send."""
    return Contract(task="chat", engine=ENGINE, routes=(CHAT_ROUTE,), models=(model,))


def bad(message: str) -> GpuboxError:
    return GpuboxError("invoke", "bad-request", message, "send an OpenAI chat body of text messages")


def _text(content: object, i: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in content
    ):
        return "".join(p["text"] for p in content)
    raise bad(f"messages[{i}]'s content isn't text: a Bedrock deployment takes text chat only")


def _setting(k: str, v: object) -> object:
    """An inference setting as Converse takes it, or refused by name."""
    if k == "stop":
        stops = [v] if isinstance(v, str) else v
        if isinstance(stops, list) and len(stops) <= MAX_STOPS and all(isinstance(s, str) and s for s in stops):
            return stops
        raise bad(f"stop must be a non-empty string or a list of at most {MAX_STOPS} of them")
    lo, hi = NUMBERS[k]
    whole = k.startswith("max_")
    if not isinstance(v, bool) and isinstance(v, int if whole else (int, float)) and lo <= v <= hi:  # NaN fails too
        return v
    raise bad(f"{k} must be " + ("an integer of at least 1" if whole else f"a number from {lo} to {hi}"))


def converse_request(doc: object) -> dict:
    """Converse's keyword arguments for an OpenAI chat body (pure), without modelId."""
    if not isinstance(doc, dict):
        raise bad("the body isn't a JSON object")
    if unknown := sorted(set(doc) - {"messages", "stream", *INFERENCE, *IGNORED}):
        raise bad(f"{', '.join(unknown)} can't be sent to Bedrock's Converse")
    if not isinstance(doc.get("stream"), (bool, type(None))):  # true: the caller opens ConverseStream instead
        raise bad('"stream" must be true or false')
    msgs = doc.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("messages must be a non-empty list")
    system, out = [], []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES or set(m) - {"role", "content"}:  # name: no field
            raise bad(f"messages[{i}] must be a system, user or assistant message of role and content only")
        text = _text(m.get("content"), i)
        if m["role"] == "system":
            system.append({"text": text})
        else:
            out.append({"role": m["role"], "content": [{"text": text}]})
    if not out:
        raise bad("messages has only system messages: send a user message too")
    if doc.get("max_tokens") is not None and doc.get("max_completion_tokens") is not None:
        raise bad("set max_tokens or max_completion_tokens, not both")
    cfg = {INFERENCE[k]: _setting(k, v) for k, v in doc.items() if k in INFERENCE and v is not None}
    return {"messages": out, **({"system": system} if system else {}), **({"inferenceConfig": cfg} if cfg else {})}


def chat_reply(resp: dict, *, model: str, request_id: str) -> dict:
    """Converse's answer as an OpenAI chat.completion (pure); a reasoning block isn't the reply's text."""
    try:
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
    except (KeyError, TypeError, AttributeError):
        raise GpuboxError("invoke", "bad-reply", "Bedrock's answer has no output message", RETRY_FIX) from None
    u = resp.get("usage", {})
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": FINISH.get(resp.get("stopReason", ""), "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": u.get("inputTokens", 0),
            "completion_tokens": u.get("outputTokens", 0),
            "total_tokens": u.get("totalTokens", 0),
        },
    }


def failure(e: Exception) -> GpuboxError:
    from botocore.exceptions import (  # on use (P2)
        ClientError,
        ConnectTimeoutError,
        ParamValidationError,
        ReadTimeoutError,
    )

    from gpubox.targets.aws_session import CREDENTIALS_FIX, NO_CREDENTIALS, scrub  # boto3's module: on use

    if isinstance(e, ClientError):
        err = e.response.get("Error", {})  # pyrefly: ignore[missing-attribute]  botocore is untyped here, so isinstance does not narrow to ClientError
        name = err.get("Code") or "bedrock-error"
        cls, code = CODES.get(name, ("invoke", name))
        return GpuboxError(cls, code, scrub(err.get("Message", ""))[:500] or name, FIXES.get(name, RETRY_FIX))
    if isinstance(e, ParamValidationError):  # a value converse_request let through: still the client's
        return bad(scrub(str(e))[:500])
    if isinstance(e, ConnectTimeoutError):
        return GpuboxError(
            "invoke",
            "timeout",
            "the connection to Bedrock timed out before the call was sent",
            "check your network, then retry",
        )
    if isinstance(e, ReadTimeoutError):
        return GpuboxError(
            "invoke",
            "timeout",
            "Bedrock didn't answer before the read timeout",
            "retry; a lower max_tokens answers sooner",
        )
    if isinstance(e, NO_CREDENTIALS):  # none, or expired and not refreshable: not the network
        return GpuboxError("invoke", "no-credentials", scrub(f"{type(e).__name__}: {e}"), CREDENTIALS_FIX)
    return GpuboxError("invoke", "bedrock-unreachable", scrub(str(e)), "check the network, then retry")


def profile_arn(dep: str) -> str:
    """The deployment's application profile ARN, from the ledger's `created` record (no AWS call)."""
    r = Ledger(state.ledger_path(dep)).replay().resources.get((KIND, profile_name(dep)))
    if r is None or r.status != "created" or not r.ref.get("arn"):
        raise GpuboxError(
            "preflight",
            "not-deployed",
            f"{dep} has no Bedrock inference profile",
            f"deploy it (gpubox deploy), or see gpubox status -d {dep}",
        )
    return r.ref["arn"]


def converse(rt, arn: str, doc: object, *, model: str, request_id: str) -> dict:
    """One buffered call on the profile: the body refused before any call when Converse can't carry it."""
    from botocore.exceptions import BotoCoreError, ClientError  # on use (P2)

    kw = converse_request(doc)
    try:
        return chat_reply(rt.converse(modelId=arn, **kw), model=model, request_id=request_id)
    except (ClientError, BotoCoreError) as e:
        raise failure(e) from e


def chunks(events: Iterable[dict], *, model: str, request_id: str) -> Iterator[bytes]:
    """ConverseStream's events as OpenAI chat.completion.chunk server-sent events (pure), the shape vLLM streams: the
    role first, one chunk per text delta (a reasoning delta isn't the reply's text), the finish reason, the usage
    (choices empty) when Bedrock sends it, then `data: [DONE]`, only after messageStop: a stream cut before it ends
    without, so Stream ends it with stream-broken."""
    head = {"id": f"chatcmpl-{request_id}", "object": "chat.completion.chunk", "created": int(time.time())}

    def event(choices: list, **more) -> bytes:
        return b"data: " + json.dumps({**head, "model": model, "choices": choices, **more}).encode() + b"\n\n"

    stopped = False
    for e in events:
        if "messageStart" in e:
            yield event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
        elif text := ((e.get("contentBlockDelta") or {}).get("delta") or {}).get("text"):
            yield event([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
        elif "messageStop" in e:
            stopped = True
            why = FINISH.get(e["messageStop"].get("stopReason", ""), "stop")
            yield event([{"index": 0, "delta": {}, "finish_reason": why}])
        elif u := (e.get("metadata") or {}).get("usage"):
            usage = {
                "prompt_tokens": u.get("inputTokens", 0),
                "completion_tokens": u.get("outputTokens", 0),
                "total_tokens": u.get("totalTokens", 0),
            }
            yield event([], usage=usage)
    if stopped:
        yield b"data: [DONE]\n\n"


def open_stream(rt, arn: str, doc: object, *, model: str, request_id: str) -> Stream:
    """One ConverseStream call on the profile (the body as converse maps it), its events as OpenAI chunks in a
    sagemaker.Stream: an error mid-way ends it with one error event, as a vLLM stream's does."""
    from botocore.exceptions import BotoCoreError, ClientError  # on use (P2)

    from gpubox.invoke.stream import Stream

    kw = converse_request(doc)
    started = time.monotonic()
    try:
        body = rt.converse_stream(modelId=arn, **kw)["stream"]
    except (ClientError, BotoCoreError) as e:
        raise failure(e) from e
    parts = chunks(body, model=model, request_id=request_id)  # AWS-only from here: T2 test_t2_bedrock_stream.py
    return Stream(body, "openai", request_id, started=started, parts=parts, time_limit=False)


@dataclass(frozen=True)
class BedrockCaller:
    """Calls to one Bedrock deployment's profile on its bedrock-runtime client (`runtime`: runtime_client's, a stream's
    own for a stream), `model` the one model ID its contract names. The body is the OpenAI chat body (check_body's)."""

    runtime: Any  # botocore is untyped
    deployment: str
    model: str

    @staticmethod
    def check(doc: object, /) -> None:
        """A body Converse can't carry is refused by name before any credential or call (P1)."""
        converse_request(doc)

    @staticmethod
    def streams(_contract: Contract, _spec: RouteSpec, doc: object, /) -> bool:
        return isinstance(doc, dict) and doc.get("stream") is True

    def converse(self, doc: object, request_id: str) -> dict:
        """One buffered Converse on the profile: the chat.completion as a dict."""
        return converse(self.runtime, profile_arn(self.deployment), doc, model=self.model, request_id=request_id)

    def call(self, req: InvokeRequest) -> Reply:
        """converse's chat.completion as a JSON reply."""
        t0 = time.monotonic()
        out = self.converse(check_body(req.body), req.inference_id or "")
        return Reply(status=200, body=json.dumps(out).encode(), content_type="application/json", ms=elapsed_ms(t0))

    def open(self, doc: object, request_id: str) -> Stream:
        """One ConverseStream on the profile: its reply as OpenAI chunk events (open_stream)."""
        return open_stream(self.runtime, profile_arn(self.deployment), doc, model=self.model, request_id=request_id)

    def stream(self, req: InvokeRequest, family: str = "openai") -> Stream:
        return self.open(check_body(req.body), req.inference_id or "")

"""T2 GPU (task-endpoints plan Task 12): the vLLM preset through gpubox's deploy, the /r/ proxy with the OpenAI SDK,
gpubox invoke --stream, the library's stream, the UI's invoke route and the snippets, on one GPU endpoint that
takes six models in turn (chat, vision chat, an LLM embedder, an encoder embedder on vLLM, an LLM reranker, speech to
text), then down and the verify sweep.

Task 11's stream T2 is merged in, so the account's one GPU endpoint holds one chat deploy: the chat phase deploys with
[engine_args] max_model_len STREAM_CONTEXT beside init's reasoning parser, so its hang-up step can queue behind long
prompts (long_prompt). The other models' checks don't depend on it (each swap takes the model's own [engine_args]).

Before any AWS call, every swap's Hub-only half runs on a scratch copy of the app (preflight_swaps), so a selection
that moved since Task 12 fails before the first GPU minute. What gpubox controls (shapes, codes, routes, its own
proxy, plan and status) fails at once. What it doesn't (vLLM's and SageMaker's behaviour, a model's quality) is a
finding: printed as a FINDING line when it happens and asserted empty at the very end, after down and the reaper, so
one surprise doesn't throw away the rest of a paid run (Task 12 fix round 1, I2).

Prints (-s) the measured update downtime (recreate) or wall time (rolling) and the throughput at concurrency 8, which docs/verification.md,
update.UPDATE_DOWN_MIN[("vllm", "gpu")] and the vllm-cpu-cores warning's figure (plan_warnings.V_DECODE) record from Task 19's
run, the hang-up's quiet window and what vLLM generated for streams whose clients left. Written with Task 12 and run
at the end with the rest of T2 (the human's "e2e at the end"). Cost on ml.g6.xlarge, before the account
dropped it: 101.1 min at $1.1267/h (2026-10-22), about $1.90; on p4d, below.

The swaps take the path the plan's engine.availability.update names: recreate on a one-GPU quota (the downtime is
measured), rolling through one surge instance when the quota allows a second (aws_instances(2); the encoder swap
keeps /v1/embeddings, so a background caller asserts every call during it answered 200).

The instance is .env's GPUBOX_AWS_LLM_INSTANCE (harness.llm_instance; the human, 2026-10-15), ml.p4d.24xlarge unless it
names another allowlisted GPU type: on ml.p4d.24xlarge ($25.2513/h, billed whole) the same 85 min cost about $36.
Every model here fits one GPU, so the copy reserves one of its eight. What was sized on the L4 scales with the GPU:
the hang-up's prompts ahead (stream_ahead: prefill rate), the KV check (the plan's own kv_tokens), and DRAIN_S, which
a faster GPU only shortens the need for."""

import base64
import json
import math
import shutil
import ssl
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import openai
import pytest
from openai.types.chat import ChatCompletionContentPartParam, ChatCompletionMessageParam

from gpubox import targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.contracts import catalog
from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect import detect
from gpubox.detect.rules import staged_bytes
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.invoke.defaults import for_app, smoke_request
from gpubox.invoke.reply import Reply
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import Clients, Endpoint, SageMakerCaller
from gpubox.invoke.sse import data_of
from gpubox.invoke.stream import Stream
from gpubox.serve_runtime.contract import Contract
from gpubox.snippets import invocation, snippets
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.prepare import plan_contract, select_engine
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import connect, pin
from gpubox.targets.sagemaker.instance_walk import check_fit
from gpubox.targets.sagemaker.plan_warnings import contract_change
from gpubox.targets.sagemaker.status import SERVING_SINCE, SERVING_SOURCE
from gpubox.targets.sagemaker.target import SageMakerTarget, smoke_checks, smoke_example
from gpubox.ui.playground import ATTRS_HEADER
from gpubox.ui.proxy_key import ProxyKey
from tests.harness.helpers import STREAM_CONTEXT, STREAM_PROMPT_TOKENS, stream_ahead
from tests.integration.aws import t2 as harness

# Test fixtures, never product code (gpubox has no model-specific code; the model-name guard scans src/)
CHAT, VISION = "Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolVLM-256M-Instruct"
EMBED, ENCODER, RERANK = "Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-small-en-v1.5", "Qwen/Qwen3-Reranker-0.6B"
ASR = "openai/whisper-large-v3-turbo"
RERANK_ARGS = {
    "hf_overrides": {
        "architectures": ["Qwen3ForSequenceClassification"],
        "classifier_from_token": ["no", "yes"],
        "is_original_qwen3_reranker": True,
    }
}
CHAT_ROUTE = "/v1/chat/completions"
HI: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Say hi in one word."}]
MESSAGES: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Count from 1 to 20, one per line."}]
# Room for Qwen3's thinking, then its answer: the reasoning parser init proposes takes the thinking out of `content`,
# and a short reply can be all thinking (Task 11 fix round 3), so the answer checks give it this many tokens
THINK_TOKENS = 1024
CHAT_CALLS = 4  # check_chat's requests that reach vLLM and get a first token: two chats, a stream, a completion
# check_abandoned_streams: streams left after their second chunk, each asking for this many tokens (ignore_eos: none
# ends early), and how long after the first one opened a vLLM that kept generating has finished them all (2048 tokens
# at spike V's single-stream decode, 139.3 tokens/s, take 15 s)
ABANDONED, ABANDONED_TOKENS, DRAIN_S = 3, 2048, 60
# The ITL counter's calibration (M1): one stream of this many tokens read to its end grows it by one less, give or take
CALIBRATION_TOKENS, CALIBRATION_SLACK = 64, 2
# Qwen3-Reranker's input format, from its model card (huggingface.co/Qwen/Qwen3-Reranker-0.6B, README: prefix,
# format_instruction, suffix): vLLM 0.31.1 scores the query and document text as given, with no template of its own, and
# the model's yes/no head is trained on this one (Task 12 fix round 1, I3). Test fixture strings, never product code.
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_TASK = "Given a web search query, retrieve relevant passages that answer the query"
RERANK_QUERY = f"{RERANK_PREFIX}<Instruct>: {RERANK_TASK}\n<Query>: what is gpubox\n"
RERANK_DOCUMENTS = [f"<Document>: {d}{RERANK_SUFFIX}" for d in ("a fruit", "a CLI that deploys models")]


finding = harness.finding  # what vLLM did that the test expected otherwise (I2; the T2 files share it: T-5)


def request(**more) -> bytes:
    return json.dumps({"messages": MESSAGES, "max_tokens": 64, "stream": True, **more}).encode()


def long_prompt(tag: str) -> bytes:
    """A chat request whose prompt is STREAM_PROMPT_TOKENS tokens (" hello" is one), `tag` first: vLLM's prefix
    cache would skip a repeated prompt's prefill, and a new first block makes every block after it new. Sized from
    Qwen3-0.6B's config.json (28 layers, 8 KV heads, head_dim 128, bfloat16; 16 x 128 query heads; about 0.44 B
    parameters outside the embedding), on a deployment with [engine_args] max_model_len STREAM_CONTEXT (32768):
    - KV: 28 x 8 x 128 x 2 (K, V) x 2 B = 114,688 B a token. One 26,214-token prompt holds 3.0 GB, the four at once
      (STREAM_AHEAD prompts and the hang-up request) 12.0 GB, within the plan's 162,150-token (18.6 GB) cache, so
      vLLM preempts none of them (test_plan_engine_lines.py checks the plan offline; the test, before the deploy).
    - Prefill: 2 x 0.44e9 x 26,214 = 23 TFLOP of linear work and 2 x 28 x 26,214^2 x 2048 = 79 TFLOP of causal
      attention, about 100 TFLOP a prompt: 1.7-4.2 s on the L4 (121 TFLOPS dense bfloat16, at 20-50 %).
    - Quiet: vLLM takes waiting requests first come, first served, so the hang-up request's first part comes after
      the STREAM_AHEAD prompts' prefills, 5-13 s after they were sent. Less the second or so before its own headers,
      SageMaker has nothing to send it for about 4-11 s, against the 1 s the test needs.
    - Another GPU (GPUBOX_AWS_LLM_INSTANCE): stream_ahead queues as many more prompts as it prefills faster (the
      A100's 312 TFLOPS: 8), so the window stays about as long; one A100's cache holds the nine (27.1 GB), as
      test_plan_engine_lines.py checks offline and the test checks on the plan."""
    content = tag + ":" + " hello" * STREAM_PROMPT_TOKENS
    return json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": 8, "stream": True}).encode()


def said(delta: dict) -> str:
    """What one chunk's delta (or a reply's message) says: its content or, with the reasoning parser init proposes for
    this model, its thinking, which vLLM sends apart (`reasoning_content`, or `reasoning` in later versions). A
    64-token reply can be all thinking (spike V's recording had no parser: `<think>` came in content)."""
    return delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""


def text_of(events: list[bytes]) -> str:
    chunks = [json.loads(data_of(e + b"\n\n") or b"") for e in events]
    return "".join(said(c["choices"][0]["delta"]) for c in chunks if c.get("choices"))


def deploy(approve_plan, app_dir, *, accept_quality_risk: bool = False) -> dict:
    """Plan and apply as the CLI does after consent (`accept_quality_risk`: gpubox deploy --accept-quality-risk); the
    plan document."""
    doc = harness.plan("deploy", app_dir, accept_quality_risk=accept_quality_risk)
    harness.deploy(doc, approve_plan)
    return doc


def client(srv, dep) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1",
        api_key=ProxyKey.home().get(),
        max_retries=0,
        timeout=120,
    )


def stream_slots(srv, dep) -> int:
    """The /r/ stream slots the deployment holds now (proxy.Limits)."""
    limits = srv.server.config.app.state.limits  # pyrefly: ignore[missing-attribute]  uvicorn's app is a union
    return limits.held.get((dep, "stream"), 0)


def serving(t2, dep) -> dict:
    """`gpubox status --serving --json`'s serving doc (Task 20): vLLM's /metrics on the copy, one InvokeEndpoint.

    It needs status's session to hold sagemaker:InvokeEndpoint (M4). On this branch, without MFA, `connect(write=False)`
    assumes the operator role, which does. P6's read-only session doesn't: after the P6 rebase its carry (give the
    --serving read an invoke-capable session) must land before this runs, or the run fails here (Task 19, Step 4)."""
    r = t2.cli("status", "-d", dep, "--serving", "--json", timeout=120)
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert "serving" in doc and "serving_error" not in doc, doc  # not serving_error: the operator session can invoke
    return doc["serving"]


def check_chat(srv, dep, findings: list[str]) -> None:
    """Review Focus 1: both served names answer through /r/ with the OpenAI SDK, the reasoning parser init proposed
    keeps the thinking out of the answer, a model the deployment doesn't serve is refused before any AWS call, and the
    container's own 400 comes back restored from SageMaker's ModelError. CHAT_CALLS of these reach vLLM. A reply cut
    at THINK_TOKENS (the model still thinking: its behaviour, not gpubox's) is a finding; its parser check can't be
    read."""
    c = client(srv, dep)
    assert [m.id for m in c.models.list()] == [dep, CHAT]
    for name in (dep, CHAT):  # both served names work end to end (Review Focus 1)
        r = c.chat.completions.create(model=name, messages=HI, max_completion_tokens=THINK_TOKENS)
        assert r.choices, r
        if r.choices[0].finish_reason == "length":
            finding(findings, "chat-thought-past-the-cap", model=name, max_completion_tokens=THINK_TOKENS)
            continue
        content = r.choices[0].message.content
        assert content and "<think>" not in content and "</think>" not in content, r  # init's parser (Task 9)
    with pytest.raises(openai.NotFoundError) as missing:
        c.chat.completions.create(model="gpt-4o", messages=HI, max_tokens=8)
    assert missing.value.code == "model-not-found"
    with pytest.raises(openai.BadRequestError) as refused:  # the container's own 400, restored from the ModelError
        c.chat.completions.create(model=dep, messages=HI, max_tokens=10**9)
    assert refused.value.status_code == 400 and "arn:" not in str(refused.value)
    chunks = list(c.chat.completions.create(model=dep, messages=HI, max_tokens=32, stream=True))
    assert len(chunks) >= 2 and "".join(said(ch.choices[0].delta.model_dump()) for ch in chunks if ch.choices)
    assert c.completions.create(model=dep, prompt="Once upon a time", max_tokens=8).choices[0].text


def check_status_serving(t2, dep, endpoint_config: str) -> None:
    """Task 20 (ruling R61): plain `status --json` sends no InvokeEndpoint and has none of --serving's keys; with
    --serving, after check_chat's calls, vLLM's /metrics gives the time to first token and the inter-token latency
    (means since the copy started) and the queue and KV cache now. Endpoint metrics are on by default (spec
    2026-11-09, render.METRICS_CONFIG), as plan and consent say: the endpoint config SageMaker holds has both on."""
    r = t2.cli("status", "-d", dep, "--json", timeout=120)
    assert r.returncode == 0, r.stderr.decode()
    plain = json.loads(r.stdout)
    assert not {"serving", "serving_error", "serving_skipped", "serving_fix"} & set(plain), plain
    s = serving(t2, dep)
    assert (s["source"], s["since"]) == (SERVING_SOURCE, SERVING_SINCE), s
    # the read is one copy's: on a filled multi-GPU type (8 copies on a p4d) that copy may have served none of the calls
    one = harness.llm_gpu()["count"] == 1
    assert {"ttft_s", "itl_s"} <= set(s) or not one, s
    if "ttft_s" in s:
        assert s["ttft_s"]["count"] >= (CHAT_CALLS if one else 1) and s["ttft_s"]["mean"] > 0, s
    if "itl_s" in s:
        assert s["itl_s"]["count"] >= 1 and s["itl_s"]["mean"] > 0, s
    assert s["waiting"]["now"] >= 0 and 0 <= s["kv_cache_used"]["now"] <= 1, s
    config = t2.admin.client("sagemaker").describe_endpoint_config(EndpointConfigName=endpoint_config)
    print(f"MEASURED endpoint config MetricsConfig: {config.get('MetricsConfig')}")
    metrics = config.get("MetricsConfig", {})
    assert metrics.get("EnableDetailedObservability") is True and metrics.get("EnableEnhancedMetrics") is True, metrics


def check_concurrency_and_throughput(srv, dep) -> float:
    """Review Focus 6: 16 SDK calls at once all succeed; and the aggregate decode rate at concurrency 8 on
    the instance (the vllm-cpu-cores warning's number was g6.xlarge's two cores; printed only, so it holds on any
    GPU)."""
    c = client(srv, dep)
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda _: c.chat.completions.create(model=dep, messages=HI, max_tokens=16), range(16)))
    assert all(said(r.choices[0].message.model_dump()) for r in got)  # 16 tokens may be all thinking
    t0 = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        done = list(
            pool.map(
                lambda _: c.completions.create(
                    model=dep, prompt="Count:", max_tokens=256, extra_body={"ignore_eos": True}
                ),
                range(8),
            )
        )
    rate = sum(r.usage.completion_tokens for r in done if r.usage) / (time.monotonic() - t0)
    print(f"\nMEASURED vllm c8 tokens/s on {harness.llm_instance()}: {rate:.1f}")
    return rate


def check_abandoned_streams(t2, srv, dep, findings: list[str]) -> None:
    """Review Focus 2: a client that breaks out of a stream frees its proxy thread, its stream slot and the upstream
    stream (gpubox's: asserted), and vLLM stops generating for it (vLLM's and SageMaker's: a finding).

    vLLM's own counters say whether it stopped. vLLM 0.31.1 logs an abort only with --enable-log-requests
    (AsyncLLM.abort logs under log_requests, which defaults to False; [engine_args] doesn't take it), so "Aborted
    request" lines never come, whatever vLLM does (spike V's after_storm counted 0 of them). Its inter-token latency
    histogram counts one sample per token after a request's first (vllm:inter_token_latency_seconds, which status
    --serving reads), so once every stream would have ended, its count has grown by about
    ABANDONED x (ABANDONED_TOKENS - 1) if vLLM generated what the clients asked for (ignore_eos: no stream ends early),
    and by a few tokens a stream if it stopped when they left. The ten short calls after them add three tokens each at
    most.

    The counter is calibrated on the DLC first (M1): one CALIBRATION_TOKENS stream read to its end must grow it by one
    less. If it doesn't (multi-token steps, or another histogram), that is its own finding, and the abandoned streams'
    number can't be read as tokens."""
    # status reads one copy's counter and SageMaker spreads calls over a multi-GPU type's copies: vLLM's side needs one
    one = harness.llm_gpu()["count"] == 1
    c = client(srv, dep)
    baseline = threading.active_count()
    start = serving(t2, dep)["itl_s"]["count"] if one else 0  # every call so far made some
    whole = c.chat.completions.create(
        model=dep, messages=HI, max_tokens=CALIBRATION_TOKENS, stream=True, extra_body={"ignore_eos": True}
    )
    assert len([ch for ch in whole if ch.choices]) >= 2
    before = serving(t2, dep)["itl_s"]["count"] if one else 0
    calibrated = before - start
    if one and abs(calibrated - (CALIBRATION_TOKENS - 1)) > CALIBRATION_SLACK:
        finding(findings, "itl-counter-not-one-per-token", tokens=CALIBRATION_TOKENS, itl_samples=calibrated)
    t0 = time.monotonic()
    for _ in range(ABANDONED):
        stream = c.chat.completions.create(
            model=dep, messages=HI, max_tokens=ABANDONED_TOKENS, stream=True, extra_body={"ignore_eos": True}
        )
        for n, _chunk in enumerate(stream):
            if n == 1:
                break
        stream.close()
    t1 = time.monotonic()
    for _ in range(10):
        assert c.chat.completions.create(model=dep, messages=HI, max_tokens=4).choices
    assert time.monotonic() - t1 < 120
    deadline = time.monotonic() + 60
    while (threading.active_count() > baseline + 2 or stream_slots(srv, dep)) and time.monotonic() < deadline:
        time.sleep(2)
    assert threading.active_count() <= baseline + 2 and stream_slots(srv, dep) == 0
    if not one:
        print("\nSKIPPED vLLM's abandoned-streams counter: it needs one copy", flush=True)
        return
    time.sleep(max(0.0, t0 + DRAIN_S - time.monotonic()))  # a vLLM that kept generating has finished by now
    grown = serving(t2, dep)["itl_s"]["count"] - before
    asked = ABANDONED * (ABANDONED_TOKENS - 1)
    seen = {"streams": ABANDONED, "asked_tokens": asked, "itl_samples": grown, "calibration": calibrated}
    print(f"\nABANDONED STREAMS {json.dumps(seen)}")
    if grown >= asked / 2:  # vLLM kept generating behind a closed stream: GPU time and batch slots nobody reads
        finding(findings, "vllm-kept-generating-for-clients-that-left", **seen)


def check_cli_ui_snippets_and_logs(t2, srv, dep) -> None:
    """gpubox invoke --stream piped (the agent's view: Task 11), the UI's invoke route with a stream request, the script
    panel's OpenAI snippet run as a user's script, and a refused /r/ call found by its x-request-id."""
    # gpubox invoke --stream, piped: the events as they came, whole, ending with [DONE]
    r = t2.cli("invoke", "-d", dep, "--stream", "--route", CHAT_ROUTE, "--data", request().decode(), timeout=600)
    assert r.returncode == 0, r.stderr.decode()
    events = r.stdout.split(b"\n\n")[:-1]
    assert len(events) > 2 and events[-1] == b"data: [DONE]" and text_of(events[:-1]).strip(), r.stdout[-2000:]
    # The page's invoke route takes a stream request too: vLLM's events in one reply (it streams them once Task 17's
    # branch lands; the content type and [DONE] hold either way)
    body = json.dumps({"messages": HI, "max_tokens": 16, "stream": True})
    page_headers = {"content-type": "application/json", ATTRS_HEADER: f"route={CHAT_ROUTE}"}
    ui = harness.page(srv).post(f"/api/d/{dep}/invoke", content=body, timeout=120, headers=page_headers)
    assert ui.status_code == 200, ui.text[-2000:]
    assert ui.headers["content-type"].startswith("text/event-stream") and b"[DONE]" in ui.content, ui.text[-2000:]
    # one the container refuses before its first event: its own answer, logged too (PU-7, N2)
    refused_body = json.dumps({"messages": HI, "max_tokens": 10**9, "stream": True})
    refused = harness.page(srv).post(f"/api/d/{dep}/invoke", content=refused_body, timeout=120, headers=page_headers)
    assert refused.status_code == 400, refused.text[-2000:]
    # the script panel's OpenAI snippet (Task 11: snippets through /r/ at this launch's loopback), run as a script
    code = snippets(
        invocation(SageMakerTarget().config_for("invoke", dep)),
        json.dumps({"messages": HI, "max_tokens": 8}),
        custom_attributes=f"route={CHAT_ROUTE}",
        contract=DeployedRecord(dep).contract(),
        base=srv.launch.proxy_base(),
    )
    run = subprocess.run([sys.executable, "-c", code["openai"]], env=t2.env, capture_output=True, timeout=120)
    assert run.returncode == 0 and b'"choices"' in run.stdout, run.stderr.decode()
    # a refused call (the container's 400) carries x-request-id, and gpubox logs --request-id finds its access-log line
    bad = httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{dep}{CHAT_ROUTE}",
        timeout=120,
        headers={"authorization": f"Bearer {ProxyKey.home().get()}"},
        json={"model": dep, "messages": HI, "max_tokens": 10**9},
    )
    assert bad.status_code == 400, bad.text
    # each found by its x-request-id: the page's stream logs when it ends, the page's refused stream before its answer
    for r, status in ((bad, 400), (ui, 200), (refused, 400)):
        rid = r.headers["x-request-id"]
        found = t2.cli("logs", "-d", dep, "--request-id", rid, "--json", timeout=120)
        assert found.returncode == 0, found.stderr.decode()
        call = json.loads(found.stdout.splitlines()[0])  # the call's line, then the window's CloudWatch lines
        assert (call["request_id"], call["deployment"], call["route"], call["status"]) == (rid, dep, CHAT_ROUTE, status)


def check_library_streams(dep) -> None:
    """Task 11, the library: InvokeEndpointWithResponseStream's parts joined into whole server-sent events
    (invoke.stream.Stream). A stream closed after two events ends at once, its live TLS socket shut first; one
    refused before its first event is the container's own 400, restored, as spike V recorded."""
    caller = SageMakerCaller.connect(dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT)
    attrs = f"route={CHAT_ROUTE}"
    opened = caller.stream(InvokeRequest(request(max_tokens=512), custom_attributes=attrs))
    assert isinstance(opened, Stream)
    it = iter(opened)
    first = [next(it), next(it)]
    # Fix round 2, C1's mechanism on the live response: urllib3's shutdown(), unsuppressed, must not raise. That
    # proves the TLS socket to SageMaker is attached and can be shut (behind an https:// proxy it would be urllib3's
    # SSLTransport, shut_read's fallback: test_proxy_stream.py).
    raw = opened._body._raw_stream  # the urllib3 response under botocore's EventStream
    assert isinstance(getattr(raw.connection, "sock", None), ssl.SSLSocket), raw.connection
    raw.shutdown()
    t0 = time.monotonic()
    opened.close()
    assert time.monotonic() - t0 < 5 and list(it) == [] and opened.failed is None
    assert all(e.startswith(b"data: ") and e.endswith(b"\n\n") for e in first)
    # refused before its first event (spike V a.stream_error): the container's own status and body
    refused = caller.stream(InvokeRequest(request(max_tokens=100_000), custom_attributes=attrs))
    assert isinstance(refused, Reply) and refused.status == 400 and b"max_tokens" in refused.body, refused


def check_proxy_stream_and_hang_up(srv, dep, findings: list[str]) -> None:
    """Task 11, gpubox ui's /r/: the OpenAI SDK's stream=True through the proxy's stream branch, the container's 400
    restored before the first event, then (fix rounds 1 to 3, C1) a client that hangs up at the headers while SageMaker
    has nothing to send it. Its request queues behind stream_ahead long prompts sent first (long_prompt: seconds of
    prefill), so the stream's upstream read is blocked for quiet_s at least. A close that waited for that read would
    freeze gpubox ui's event loop until the first part; an unrelated GET (served from the ledger, no AWS call) is
    answered at once instead, and the stream's slot is free again. The long prompts share one connect() (one STS
    assume-role for the three: Task 11 re-review 3, M1) and its clients (boto3's clients are thread-safe).

    The quiet window is vLLM's and SageMaker's timing (first come, first served; headers before the first part), not
    gpubox's: under 1 s it is a finding, and the stall check, which needs it, can't be read. gpubox's own side (no
    stall in a window that held, the slot freed) is asserted."""
    c = client(srv, dep)
    chunks = list(c.chat.completions.create(model=dep, messages=MESSAGES, max_tokens=64, stream=True))
    assert "".join(said(ch.choices[0].delta.model_dump()) for ch in chunks if ch.choices).strip()
    with pytest.raises(openai.BadRequestError):  # the container's 400, restored before the first event
        c.chat.completions.create(model=dep, messages=MESSAGES, max_tokens=100_000, stream=True)
    base = f"http://127.0.0.1:{srv.launch.port}/r/{dep}"
    headers = {"authorization": f"Bearer {ProxyKey.home().get()}", "content-type": "application/json"}
    aws = connect(
        UserConfig.load(), region=harness.REGION, deployment=dep, write=True
    )  # as SageMakerCaller.connect connects
    pin(aws, harness.ACCOUNT, aws.region)
    clients, n = Clients.of(aws), render.ResourceNames.of(dep)
    ep = Endpoint(n.endpoint, n.ic, engine="")
    ahead_n = stream_ahead(harness.llm_gpu()["model"])  # STREAM_AHEAD on the L4, more on a GPU that prefills faster
    sent = [threading.Event() for _ in range(ahead_n)]

    def first_part_at(i: int) -> float:
        """Long prompt i's stream, held until its first part: when that came."""
        try:
            req = InvokeRequest(long_prompt(f"ahead-{i}"), custom_attributes=f"route={CHAT_ROUTE}")
            ahead = SageMakerCaller(clients, ep).stream(req)
        finally:
            sent[i].set()
        assert isinstance(ahead, Stream), ahead
        try:
            next(iter(ahead))
            return time.monotonic()
        finally:
            ahead.close()

    with ThreadPoolExecutor(ahead_n) as pool:
        firsts = [pool.submit(first_part_at, i) for i in range(ahead_n)]
        assert all(e.wait(120) for e in sent), "the long prompts ahead never reached SageMaker"
        body = long_prompt("hang-up")
        with httpx.stream("POST", f"{base}{CHAT_ROUTE}", headers=headers, content=body, timeout=60) as r:
            assert r.status_code == 200  # SageMaker's headers came: hang up before its first part
            hung_up_at = time.monotonic()
        t0 = time.monotonic()
        assert httpx.get(f"{base}/", headers=headers, timeout=30).status_code == 200
        waited = time.monotonic() - t0
        # first come, first served: SageMaker had nothing for the hung-up request until the last of the first parts of
        # the prompts ahead of it, at least
        quiet_s = max(f.result(timeout=300) for f in firsts) - hung_up_at
    seen = {"context": STREAM_CONTEXT, "ahead": ahead_n, "prompt_tokens": STREAM_PROMPT_TOKENS}
    print(f"\nSTREAM HANG-UP {json.dumps(seen | {'quiet_s': round(quiet_s, 2), 'get_s': round(waited, 3)})}")
    # on a multi-GPU type the prompts ahead spread over its copies and hold nothing back: the window needs one copy
    if quiet_s < 1 and harness.llm_gpu()["count"] == 1:  # SageMaker had something to send too soon
        finding(findings, "hang-up-window-too-short", quiet_s=round(quiet_s, 2), get_s=round(waited, 3), **seen)
    else:
        assert waited < min(1.0, quiet_s / 2), f"gpubox ui stalled {waited:.2f} s behind a hung-up stream"
    deadline = time.monotonic() + 10
    while stream_slots(srv, dep) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert stream_slots(srv, dep) == 0


def check_vision(srv, dep, findings: list[str]) -> None:
    del findings  # every check here is of gpubox's route, its proxy and the reply's shape
    c = client(srv, dep)
    png = base64.b64encode(catalog.load().example("image.png")).decode()
    part: ChatCompletionContentPartParam = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}
    ask: ChatCompletionContentPartParam = {"type": "text", "text": "What colour is the square?"}
    r = c.chat.completions.create(model=dep, max_tokens=32, messages=[{"role": "user", "content": [ask, part]}])
    assert r.choices[0].message.content
    remote: ChatCompletionContentPartParam = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    with pytest.raises(openai.BadRequestError) as e:  # no egress: media inline only (the proxy refuses a URL)
        c.chat.completions.create(model=dep, max_tokens=8, messages=[{"role": "user", "content": [remote]}])
    assert e.value.code == "remote-url"


def check_embeddings(srv, dep, findings: list[str]) -> None:
    """The shapes and refusals gpubox owns: the dimension, the normalization its selection relied on (the model's
    Normalize module, which vLLM serves as its files say), token-ID input refused, the batch cap from the dimension."""
    del findings  # nothing here is a model's quality
    c = client(srv, dep)
    v = c.embeddings.create(model=dep, input=["gpubox deploys models"]).data[0].embedding  # the SDK sends base64
    assert len(v) == 1024 and abs(math.sqrt(sum(x * x for x in v)) - 1) < 0.01
    f = c.embeddings.create(model=dep, input=["x"], encoding_format="float").data[0].embedding
    assert len(f) == 1024
    with pytest.raises(openai.BadRequestError) as e:
        c.embeddings.create(model=dep, input=[[1, 2, 3]])
    assert e.value.code == "unsupported-parameter"
    route = DeployedRecord(dep).contract().route("/v1/embeddings")
    assert route is not None
    limit = route.limits["max_client_batch_size"]  # from the dimension (prepare.embedding_limits)
    with pytest.raises(openai.APIStatusError) as over:
        c.embeddings.create(model=dep, input=["x"] * (limit + 1))
    assert over.value.status_code == 413


def check_encoder_embeddings(srv, dep, findings: list[str]) -> None:
    """D1's option: an encoder on vLLM's pooling runner, OpenAI's route and SDK (spike V's parity test compared its
    vectors to the reference library). The dimension is the shape (asserted); which text is nearer is the model's
    quality (a finding)."""
    c = client(srv, dep)
    texts = ["what does gpubox deploy?", "gpubox deploys models", "a fruit salad recipe"]
    q, near, far = (d.embedding for d in c.embeddings.create(model=dep, input=texts).data)

    def cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))

    assert (len(q), len(near), len(far)) == (384, 384, 384)
    if not cos(q, near) > cos(q, far):
        finding(findings, "encoder-similarity-order", near=round(cos(q, near), 4), far=round(cos(q, far), 4))


def check_rerank(srv, dep, findings: list[str]) -> None:
    """vLLM's /v1/rerank through /r/, in the model card's own input format (RERANK_QUERY, RERANK_DOCUMENTS: vLLM
    applies none). The reply's shape is asserted: both documents, by index, each with a finite score. The score's
    range ([0, 1] from the from_2_way_softmax head, unverified live) and the order are vLLM's and the model's: findings
    (I3; re-review 1, M-a)."""
    r = httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1/rerank",
        timeout=120,
        headers={"authorization": f"Bearer {ProxyKey.home().get()}"},
        json={"query": RERANK_QUERY, "documents": RERANK_DOCUMENTS},
    )
    assert r.status_code == 200, r.text
    results = r.json()["results"]
    assert sorted(x["index"] for x in results) == [0, 1], results
    scores = {x["index"]: x["relevance_score"] for x in results}
    assert all(isinstance(s, float | int) and math.isfinite(s) for s in scores.values()), results
    if not all(0 <= s <= 1 for s in scores.values()):
        finding(findings, "rerank-score-range", scores=scores)
    if not scores[1] > scores[0]:  # the CLI that deploys models answers "what is gpubox", the fruit doesn't
        finding(findings, "rerank-order", scores=scores)


def check_transcription(srv, dep, findings: list[str]) -> None:
    del findings  # the route answers with text: gpubox's route and the reply's shape
    c = client(srv, dep)
    text = c.audio.transcriptions.create(model=dep, file=("a.wav", catalog.load().example("audio.wav")))
    assert isinstance(text.text, str)  # a 440 Hz tone: the route answers; spike V's real speech checked the words


# Each swap: the model, the gpubox.toml fields set with it, its check, whether the deployed API changes (the
# contract-change warning: preflight_swaps checks it offline before the deploy, plan again at each swap), and whether
# the plan accepts a quality risk (hf_overrides changes outputs: --accept-quality-risk, else eval-gate-required).
# The vision swap loses /v1/completions, the embedder trades chat for /v1/embeddings, the encoder keeps
# /v1/embeddings on the same engine (only update-downtime), the reranker trades it for /v1/rerank and /v2/rerank,
# and speech for /v1/audio/transcriptions.
SWAPS = (
    (VISION, {}, check_vision, True, False),
    (EMBED, {}, check_embeddings, True, False),
    (ENCODER, {"engine": "vllm"}, check_encoder_embeddings, False, False),
    (RERANK, {"engine_args": RERANK_ARGS}, check_rerank, True, True),
    (ASR, {"goal": "latency"}, check_transcription, True, False),
)


def planned(app: Path, accept: bool) -> tuple[str, Contract]:
    """gpubox's own selection and contract for an app dir, from the Hub's small files only (no AWS call): the model,
    and the contract plan would deploy, once the selection is vLLM on the GPU, the weights fit the LLM instance
    (harness.llm_instance) and the smoke request fits the contract (smoke_checks refuses smoke-route or smoke-shape)."""
    cfg = load_app(app / APP_FILE)
    found = detect(cfg.model, cfg.revision)
    size = staged_bytes(found.meta)
    sel = select_engine(cfg, found.meta, found.files, size, accept)
    assert (sel.engine, sel.accelerator) == ("vllm", "gpu"), (cfg.model, sel)
    check_fit(
        cfg.model,
        size,
        harness.llm_instance(),
        cpu_size=cpu_bytes(dict(found.meta.dtypes), found.files.config, size),
        family=sel.engine,
    )
    smoke = smoke_request(for_app(app))
    contract = plan_contract(sel, cfg, found.files, {}, smoke)
    assert smoke_checks(contract, smoke, smoke_example(smoke)) == [], (cfg.model, smoke.get("custom_attributes"))
    return cfg.model, contract


def preflight_swaps(t2, app_dir: Path) -> None:
    """I4: before any AWS call, the Hub-only half of the chat phase and every swap, on a scratch copy of the app:
    T2.retarget (init's small files), then gpubox's own selection, fit, smoke check and contract (planned). It asserts
    what the run relies on: vLLM on the GPU each time, the quality-risk gate exactly where SWAPS accepts one (refused
    without --accept-quality-risk, served with it), and each swap's contract-change warning (contract_change, the
    comparison plan makes against what is deployed). Tasks 13-18 change selection and contracts before Task 19's run,
    and init reads the Hub's main: a moved selection fails here, seconds in, not 75 min (about $1.40) into the run."""
    copy = t2.tmp / "swap-preflight"
    shutil.copytree(app_dir, copy)
    _, before = planned(copy, False)  # the chat phase, as it will deploy
    for model, fields, _check, changes, accept in SWAPS:
        t2.retarget(copy, model, **fields)
        if accept:  # the fields set a quality risk: plan refuses it without --accept-quality-risk
            with pytest.raises(GpuboxError) as gate:
                planned(copy, False)
            assert gate.value.code == "eval-gate-required", (model, gate.value)
        got, contract = planned(copy, accept)
        assert got == model
        warned = contract_change(before, contract)
        assert (warned is not None) is changes, (model, before.paths(), contract.paths(), warned)
        before = contract


class Embeds(threading.Thread):
    """One /v1/embeddings call every 2 s through the proxy while a swap rolls, one attempt each (the client's
    max_retries is 0): the time and the status (200, or the HTTP code, or the exception's name) of every call."""

    def __init__(self, srv, dep: str):
        super().__init__(daemon=True)
        self.c, self.dep, self.done, self.calls = client(srv, dep), dep, threading.Event(), []

    def run(self) -> None:
        while not self.done.is_set():
            t = time.monotonic()
            try:
                self.c.embeddings.create(model=self.dep, input=["gpubox deploys models"])
                status = 200
            except openai.APIStatusError as e:
                status = e.status_code
            except openai.OpenAIError as e:  # a dropped connection or a timeout: no answer at all
                status = type(e).__name__
            self.calls.append((time.strftime("%H:%M:%S"), status))
            self.done.wait(max(0.0, 2 - (time.monotonic() - t)))


def timed_swap(
    t2, approve_plan, srv, dep, app_dir, model, fields, *, accept_quality_risk: bool, rolling: bool, embeds: bool
) -> tuple[dict, float]:
    """Retarget and redeploy, timing it. Recreate (a one-GPU quota): the downtime a caller sees, from the deploy's
    start (the old IC goes first) to its smoke request's 200 from the new contract's primary route (the
    update-downtime warning's number); the wall time includes staging the new weights before the old IC goes: it
    overstates the downtime a little, never understates it. Rolling: the update's wall time, and with embeds (the swap
    keeps /v1/embeddings) every embeddings call made meanwhile must have answered 200."""
    t2.retarget(app_dir, model, **fields)
    caller = Embeds(srv, dep)
    if rolling and embeds:
        caller.start()
    t0 = time.monotonic()
    try:
        doc = deploy(approve_plan, app_dir, accept_quality_risk=accept_quality_risk)
    finally:
        caller.done.set()
        if caller.is_alive():
            caller.join(timeout=150)  # a call in flight ends at the client's 120 s timeout
    wall_s = time.monotonic() - t0
    codes = {w["code"] for w in doc["warnings"]}
    assert ("update-rolling" in codes and "update-downtime" not in codes) if rolling else "update-downtime" in codes, (
        codes
    )
    if rolling and embeds:
        failed = [c for c in caller.calls if c[1] != 200]
        assert caller.calls and not failed, (
            f"{len(failed)} of {len(caller.calls)} embeddings calls during the roll: {failed}"
        )
    return doc, wall_s


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one GPU endpoint (GPUBOX_AWS_LLM_INSTANCE); the account's GPU endpoint quota is 1")
@pytest.mark.aws_instances(2)  # a rolled swap holds the surge instance beside the serving one
def test_vllm_serves_every_llm_route_then_down_leaves_nothing(t2, approve_plan):
    prefixes: tuple[str, ...] = ()
    findings: list[str] = []  # what vLLM, SageMaker or a model did otherwise: asserted empty after the cleanup (I2)
    dep = ""
    llm = harness.llm_instance()
    ahead_n = stream_ahead(harness.llm_gpu()["model"])
    try:
        dep, app_dir = t2.init_model("vllm", CHAT, instance_type=llm)
        # init's [engine_args] (its reasoning parser) kept and the long context added by hand: init_model's
        # engine_args field would replace init's table rather than merge into it (Task 11 re-review 3, N3)
        cfg = load_app(app_dir / APP_FILE)
        cfg.engine_args = {**cfg.engine_args, "max_model_len": STREAM_CONTEXT}
        cfg.gpus = 1  # 8 copies of 1 GPU, no tensor parallel; the layout T2 measures the picker's rule
        harness.rewrite_app(app_dir, cfg)  # create-only write_app (R2): the edit replaces init's file
        preflight_swaps(t2, app_dir)  # Hub reads only, before any AWS call (I4)
        doc = harness.plan("deploy", app_dir)
        assert doc["engine"]["family"] == "vllm" and doc["instance_type"] == llm
        assert doc["engine"]["engine_args"].get("reasoning_parser"), doc["engine"]
        # before anything is paid for: the plan took the long context, and its KV cache holds the long prompts
        assert doc["engine"]["max_model_len"] == STREAM_CONTEXT, doc["engine"]
        assert doc["engine"]["kv_tokens"] >= (ahead_n + 1) * STREAM_PROMPT_TOKENS, doc["engine"]
        # a model that fits one GPU reserves one, without tensor parallel (on a multi-GPU type the plan says so)
        assert doc["engine"].get("gpus", {"reserved": 1})["reserved"] == 1, doc["engine"]
        ic = next(r["request"] for r in doc["requests"] if r["kind"] == "inference-component")
        assert ic["Specification"]["ComputeResourceRequirements"]["NumberOfAcceleratorDevicesRequired"] == 1, ic
        assert "SM_VLLM_TENSOR_PARALLEL_SIZE" not in harness.model_request(doc)["PrimaryContainer"]["Environment"]
        prefixes = harness.blob_prefixes(doc)
        # the swaps take the path the quota gives (the plan says which): recreate on a one-GPU quota,
        # else rolling through one surge instance (the human, 2026-10-18: roll all five on p4d, the spend is fine)
        a = doc["engine"]["availability"]
        rolling = a.get("update") == "rolling"
        assert rolling or (a.get("update"), a.get("update_reason")) == ("recreate", "quota"), a
        harness.deploy(doc, approve_plan)
        endpoint_config = next(r["name"] for r in doc["requests"] if r["kind"] == "endpoint-config")
        with harness.proxy() as srv:
            check_chat(srv, dep, findings)
            check_status_serving(t2, dep, endpoint_config)
            check_concurrency_and_throughput(srv, dep)
            check_abandoned_streams(t2, srv, dep, findings)
            check_cli_ui_snippets_and_logs(t2, srv, dep)
            check_library_streams(dep)
            check_proxy_stream_and_hang_up(srv, dep, findings)
            downtimes = []
            for model, fields, check, changes, accept in SWAPS:
                doc, down_s = timed_swap(
                    t2,
                    approve_plan,
                    srv,
                    dep,
                    app_dir,
                    model,
                    fields,
                    accept_quality_risk=accept,
                    rolling=rolling,
                    embeds=not changes,
                )
                prefixes += harness.blob_prefixes(doc)
                downtimes.append(down_s)
                assert (doc["engine"]["family"], doc["instance_type"]) == ("vllm", llm), doc["engine"]
                assert any(w["code"] == "contract-change" for w in doc["warnings"]) is changes, doc["warnings"]
                assert bool(doc.get("quality_risk")) is accept, doc.get("quality_risk")  # only there when accepted
                check(srv, dep, findings)
            median_min = math.ceil(statistics.median(downtimes) / 60)  # update.UPDATE_DOWN_MIN's vLLM figure
            print(
                f"\nMEASURED vllm update {'wall time' if rolling else 'downtime'} s: {[round(d) for d in downtimes]}; "
                f"median {median_min} min"
            )
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        if dep:
            assert t2.reap(dep) == []
    # after down, its receipt, the standing check and the reaper: the cleanup always ran first (I2)
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)

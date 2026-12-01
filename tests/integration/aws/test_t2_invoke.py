"""T2: invoke/sagemaker.py's refusals from the real account, as the operator role, for a deployment that isn't there
(the buffered call, the /r/ proxy's raw path and the stream path). Nothing is created and nothing can wake: no
endpoint, IC or wake alarm has the name. Cost: $0. A real stream is test_t2_vllm.py's."""

import time

import pytest
from botocore.exceptions import ClientError

from gpubox.errors import GpuboxError
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import (
    RUNTIME,
    Clients,
    CopyCount,
    Endpoint,
    SageMakerCaller,
    call,
    restore,
    smoke,
)
from gpubox.invoke.wait import SMOKE_WAITS_S
from gpubox.targets.sagemaker.render import ResourceNames
from tests.integration.aws import t2 as harness


@pytest.mark.aws
def test_invoking_a_deployment_that_is_not_there(t2):
    dep = harness.run_id("t2-inv")
    n = ResourceNames.of(dep)
    ep = Endpoint(n.endpoint, n.ic, engine="")
    try:
        op = harness.operator(dep)
        # The copy-count read comes first: DescribeInferenceComponent's "Could not find" is not-deployed.
        with pytest.raises(GpuboxError) as e:
            SageMakerCaller(Clients.of(op), ep).call(InvokeRequest(b"{}", route="/predict"))
        assert (e.value.cls, e.value.code, e.value.exit_code) == ("invoke", "not-deployed", 15)
        # The smoke request ends on the first try: waiting can't make a missing deployment appear.
        t0 = time.monotonic()
        with pytest.raises(GpuboxError) as e:
            smoke(
                op,
                ep,
                {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": "e30="},
            )
        assert e.value.code == "not-deployed" and time.monotonic() - t0 < SMOKE_WAITS_S[0]
        # InvokeEndpoint itself (call() skips the copy check): SageMaker's refusal keeps AWS's code (not-deployed if
        # it says "Could not find"), and its cause names no account, ARN or resource.
        with pytest.raises(GpuboxError) as e:
            call(op.client("sagemaker-runtime", config=RUNTIME), ep, InvokeRequest(b"{}", route="/predict"))
        refusal = e.value.__cause__
        assert isinstance(refusal, ClientError), refusal
        err = refusal.response["Error"]  # pyrefly: ignore[missing-attribute]  botocore is untyped: no narrowing
        want = "not-deployed" if "Could not find" in err.get("Message", "") else err["Code"]
        assert (e.value.cls, e.value.code) == ("invoke", want), e.value
        assert harness.ACCOUNT not in e.value.cause and "arn:" not in e.value.cause and dep not in e.value.cause
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_the_proxys_raw_path_on_a_deployment_that_is_not_there(t2):
    """The /r/ proxy's calls (Task 8), on the real account: one set of clients from the operator session (Clients.of,
    as Sessions.clients builds it), the copy-count read refusing a missing IC as not-deployed before any
    InvokeEndpoint (and caching nothing), then InvokeEndpoint itself (SageMakerCaller.call_raw, in a copy-count
    window) with the request ID as InferenceId: SageMaker's own refusal is no ModelError, so nothing is restored and
    it is a gpubox error, its cause scrubbed."""
    dep = harness.run_id("t2-raw")
    n = ResourceNames.of(dep)
    ep = Endpoint(n.endpoint, n.ic, engine="")
    rid = "gbx-0123456789abcdef"
    try:
        clients = Clients.of(harness.operator(dep))
        caller = SageMakerCaller(clients, ep)
        req = InvokeRequest(b"{}", custom_attributes="route=/predict", inference_id=rid)
        with pytest.raises(GpuboxError) as e:
            caller.call_raw(req)
        assert (e.value.cls, e.value.code) == ("invoke", "not-deployed") and clients.copies_ok_until == 0.0
        CopyCount(clients, ep).counted(1, 1)  # a copy-count window, as a positive count opens it: on to the call
        with pytest.raises(GpuboxError) as e:
            caller.call_raw(req)
        refusal = e.value.__cause__
        assert isinstance(refusal, ClientError), refusal
        assert restore(refusal.response) is None  # pyrefly: ignore[missing-attribute]  botocore is untyped
        assert harness.ACCOUNT not in e.value.cause and "arn:" not in e.value.cause and dep not in e.value.cause
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_the_stream_path_on_a_deployment_that_is_not_there(t2):
    """Task 11's stream call (SageMakerCaller.stream), on the real account, for a deployment that isn't there: the
    copy-count read refuses the missing IC as not-deployed before any InvokeEndpointWithResponseStream (caching nothing); then, in a
    copy-count window opened as a positive count opens it, the stream call itself, on the stream client (STREAM's):
    SageMaker's own refusal is no ModelError, so nothing is restored, and it is a gpubox error, its cause scrubbed.
    Nothing exists to wake: $0."""
    dep = harness.run_id("t2-stream")
    n = ResourceNames.of(dep)
    ep = Endpoint(n.endpoint, n.ic, engine="")
    kw = {"content_type": "application/json", "custom_attributes": "route=/v1/chat/completions"}
    body = b'{"messages": [{"role": "user", "content": "hi"}], "stream": true}'
    try:
        clients = Clients.of(harness.operator(dep))
        with pytest.raises(GpuboxError) as e:
            SageMakerCaller(clients, ep).stream(InvokeRequest(body, **kw, inference_id="gbx-0123456789abcdef"))
        assert (e.value.cls, e.value.code) == ("invoke", "not-deployed") and clients.copies_ok_until == 0.0
        CopyCount(clients, ep).counted(1, 1)
        with pytest.raises(GpuboxError) as e:
            SageMakerCaller(clients, ep).stream(InvokeRequest(body, **kw, inference_id="gbx-0123456789abcdef"))
        refusal = e.value.__cause__
        assert isinstance(refusal, ClientError), refusal
        assert restore(refusal.response) is None  # pyrefly: ignore[missing-attribute]  botocore is untyped
        assert harness.ACCOUNT not in e.value.cause and "arn:" not in e.value.cause and dep not in e.value.cause
    finally:
        assert t2.reap(dep) == []

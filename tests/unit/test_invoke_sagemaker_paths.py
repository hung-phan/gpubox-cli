"""invoke/sagemaker.py's failure paths that need no account: a body too deep for the schema walk, a load-failed detail
that isn't JSON string text, the two timeouts, and a call botocore can't send. The errors are built as botocore raises
them, or come from a real boto3 session in the offline tier, which has no credentials anywhere (tests/conftest.py's
offline_tier): botocore refuses to sign, so the call stops before it reaches the network. No stub, no fake service."""

import http.server
import json
import threading
import time
from pathlib import Path
from typing import ClassVar

import boto3
import pytest
from botocore.exceptions import ClientError, ConnectTimeoutError, NoCredentialsError, ReadTimeoutError

from gpubox.errors import GpuboxError
from gpubox.invoke import PROXY_CALLS, PROXY_STREAMS
from gpubox.invoke.errors import classify
from gpubox.invoke.reply import Reply
from gpubox.invoke.request import InvokeRequest, check_body, route_attributes
from gpubox.invoke.sagemaker import (
    COPIES_TTL_S,
    RUNTIME,
    SMOKE_DEADLINE_S,
    Clients,
    CopyCount,
    Endpoint,
    SageMakerCaller,
    aws_failure,
    call,
    smoke,
)
from gpubox.invoke.wait import SMOKE_WAITS_S, wait_served
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker.aws import Aws, Stack
from tests.harness.helpers import DEP

EP = Endpoint(f"gpubox-{DEP}", f"gpubox-{DEP}", engine="")
RUNTIME_URL = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/x/invocations"
R_JSON = Path(__file__).resolve().parents[2] / "docs/spikes/te/r.json"


def _no_credentials() -> Aws:
    """A real session as gpubox holds one after connect or connect_operator, in a process with no credentials to
    sign with."""
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.9.1-draft")
    return Aws(boto3.Session(region_name="us-east-1"), "111111111111", "us-east-1", stack, as_operator=True)


class _Schemas(http.server.BaseHTTPRequestHandler):
    """A real HTTP server on loopback that serves a JSON Schema and counts each request: a project-chosen URL."""

    hits: ClassVar[list[str]] = []

    def do_GET(self):
        type(self).hits.append(self.path)
        body = b'{"type": "integer"}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002  BaseHTTPRequestHandler's own parameter name
        pass


def test_a_project_written_remote_ref_is_never_fetched(tmp_path):
    """The project's input_schema can $ref a URL, and jsonschema fetches a remote $ref by default, with no timeout:
    gpubox would request a URL of the project's choosing (instance metadata, a local service) and wait on it. No
    gpubox path evaluates the schema (merge review I1, re-review N1): the page's defaults carry it, and a body is
    checked for gpubox's own limits only. A real server stands for the project's URL and counts what reaches it."""
    from gpubox.invoke.defaults import for_app

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Schemas)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/schema.json"
        (tmp_path / "playground.json").write_text(json.dumps({"v": 1, "input_schema": {"$ref": url}, "examples": [1]}))
        assert for_app(tmp_path).input_schema == {"$ref": url}
        assert check_body(b'"x"') == "x"
        assert _Schemas.hits == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_load_failed_detail_that_is_not_json_string_text_is_kept_as_sent_and_scrubbed():
    """The app's detail is decoded as a JSON string when it is one; a Windows path's backslashes (\\m, \\g) or a raw
    newline aren't valid JSON string text, so the raw match is used instead, still scrubbed."""
    for detail, shown in (
        (r"FileNotFoundError: C:\models\gpubox-x", r"FileNotFoundError: C:\models\<name>"),
        ("OSError: line one\nline two", "OSError: line one\nline two"),
    ):
        body = f'Received server error (500) from m with message "{{"error":"load-failed","detail":"{detail}"}}"'
        e = classify(424, "ModelError", body)
        assert (e.cls, e.code, e.exit_code) == ("model-load", "load-failed", 14)
        assert e.cause == f"the model failed to load: {shown}"


def test_a_read_or_connect_timeout_is_timeout_not_aws_unreachable():
    """smoke() retries `timeout` (a cold model can take longer than one read), never `aws-unreachable`. A connect
    timeout says so (fix round 1, M7), on the buffered and the stream call alike: no answer within 70 s, or no part of
    a stream within 480 s, is a read's."""
    read = aws_failure(ReadTimeoutError(endpoint_url=RUNTIME_URL))
    assert (read.cls, read.code, read.exit_code) == ("invoke", "timeout", 15)
    assert read.cause == "SageMaker didn't answer within 70 s" and "retry" in read.fix
    for stream in (False, True):
        e = aws_failure(ConnectTimeoutError(endpoint_url=RUNTIME_URL), stream=stream)
        assert (e.cls, e.code, e.exit_code) == ("invoke", "timeout", 15)
        assert e.cause == "the connection to SageMaker timed out before the call was sent" and "network" in e.fix


def test_a_describe_that_cannot_be_sent_is_a_gpubox_error_not_an_exit_1():
    """`gpubox invoke` reads the copy count first; when that DescribeInferenceComponent can't be signed (no
    credentials), the botocore error becomes no-credentials (exit 15) and InvokeEndpoint is never reached."""
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller.connect(DEP, user=None, region="us-east-1", aws=_no_credentials()).call(
            InvokeRequest(b"{}", route="/predict")
        )
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("invoke", "no-credentials", 15)
    assert e.value.cause == "NoCredentialsError: Unable to locate credentials"
    assert isinstance(e.value.__cause__, NoCredentialsError)


def test_the_proxy_s_held_session_goes_straight_to_the_copy_count():
    """SageMakerCaller.connect with the proxy's held operator session (`aws`) connects nothing itself: it names the
    deployment's endpoint and IC and reads the copy count, which can't be signed here (no credentials)."""
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller.connect(DEP, user=None, region="us-east-1", aws=_no_credentials()).call(InvokeRequest(b"{}"))
    assert (e.value.cls, e.value.code) == ("invoke", "no-credentials")


def test_the_request_carries_accept_and_the_apps_custom_attributes_as_given():
    """[invoke]'s defaults reach InvokeEndpoint as they are: Accept when set, CustomAttributes as written ("" sends
    none), and route= only when no CustomAttributes are given."""
    from gpubox.invoke.request import check_headers

    kw = InvokeRequest(
        b"x", route=None, content_type="image/png", custom_attributes="a=1", accept="text/plain"
    ).to_kwargs(EP)
    assert (kw["ContentType"], kw["CustomAttributes"], kw["Accept"]) == ("image/png", "a=1", "text/plain")
    assert "CustomAttributes" not in InvokeRequest(b"x", route="/predict", custom_attributes="").to_kwargs(EP)
    assert "Accept" not in InvokeRequest(b"x", route="/predict").to_kwargs(EP)
    assert InvokeRequest(b"x", route="/predict").to_kwargs(EP)["CustomAttributes"] == "route=/predict"
    with pytest.raises(GpuboxError) as e:
        check_headers("application/json", "", "a" * 1025)
    assert e.value.code == "bad-request" and "Accept" in e.value.cause


def test_a_calls_milliseconds_count_from_before_invoke_endpoint_to_after_its_read():
    """Task 18 concern 5: call() takes its clock before InvokeEndpoint and reads it after the body is read
    (elapsed_ms), so `gpubox invoke --json`'s `ms` holds the call and the read, never the CLI's start-up. The
    successful call needs an endpoint: the T2 end-to-end test checks a real `ms` against the CLI's own wall time."""
    from gpubox.invoke.reply import elapsed_ms

    t0 = time.monotonic()
    time.sleep(0.02)
    assert 20 <= elapsed_ms(t0) < 2000
    assert elapsed_ms(10.0, now=lambda: 10.0127) == 13 and elapsed_ms(10.0, now=lambda: 9.0) == 0  # never negative


def test_an_invoke_is_sent_once_never_retried():
    """R66 (spike R): botocore's `max_attempts` counts retries, so `max_attempts: 1` sends an InvokeEndpoint up to
    twice and the app can run one inference twice. The runtime client (invoke, the smoke, the UI proxy) sends it once:
    `total_max_attempts: 1`, as the real client resolves it."""
    rt = _no_credentials().client("sagemaker-runtime", config=RUNTIME)
    assert rt.meta.config.retries["total_max_attempts"] == 1
    assert "max_attempts" not in rt.meta.config.retries


def test_an_invoke_endpoint_that_cannot_be_sent_is_a_gpubox_error():
    """call() (the page's and `gpubox invoke`'s InvokeEndpoint) maps botocore's own failure the same way."""
    rt = _no_credentials().client("sagemaker-runtime", config=RUNTIME)
    with pytest.raises(GpuboxError) as e:
        call(rt, EP, InvokeRequest(b'{"text": "Ada"}', route="/predict", content_type="application/json"))
    assert (e.value.cls, e.value.code) == ("invoke", "no-credentials")
    assert isinstance(e.value.__cause__, NoCredentialsError)


def test_the_smoke_request_raises_at_once_what_waiting_cannot_fix():
    """smoke() waits and retries only model-loading, timeout and waking; any other failure ends it on the first try,
    with no wait before a second."""
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        smoke(_no_credentials(), EP, {"content_type": "application/json", "body_base64": "e30="})
    assert (e.value.cls, e.value.code) == ("invoke", "no-credentials")
    assert time.monotonic() - t0 < SMOKE_WAITS_S[0]


def _container_timeout(engine: str) -> GpuboxError:
    """SageMaker's container timeout as spike R2 recorded it while a Ray copy loaded (r.json r2.start_errors 424/0),
    rebuilt as the response botocore gives a caller, and the gpubox error call() raises for it on `engine`."""
    rec = json.loads(R_JSON.read_text())["r2"]["start_errors"]["first_errors"]["424/0"]
    response = {
        "Error": {"Code": rec["code"], "Message": rec["message"]},
        "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
        "OriginalStatusCode": rec["original_status"],
        "OriginalMessage": rec["original_message"],
    }
    return aws_failure(ClientError(response, "InvokeEndpoint"), engine=engine)


def _send_after(first: GpuboxError) -> tuple:
    """The smoke's send: `first` raised on the first try, as call() raises it, then the copy's 200."""
    tries: list[int] = []

    def send():
        tries.append(1)
        if len(tries) == 1:
            raise first
        return Reply(200, b"[]", "application/json")

    return send, tries


def test_the_smoke_waits_on_the_still_starting_answer_only_for_a_ray_copy():
    """Ruling I1: only a Ray copy answers SageMaker's health check before its app has loaded (R67), so only its
    smoke waits on the still-starting answer. A vLLM or TEI copy that takes 60 s over the smoke's small request is
    stuck, and it bills while a smoke waits: the smoke ends at once, as it does for an endpoint whose engine isn't
    known (ModelError, the classification before Task 14). botocore's own read timeout still waits on every engine."""
    send, tries = _send_after(_container_timeout("ray"))
    assert wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))["attempt"] == 2
    for engine in ("vllm", "tei", ""):
        send, tries = _send_after(_container_timeout(engine))
        with pytest.raises(GpuboxError) as e:
            wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))
        assert (e.value.code, len(tries)) == ("timeout" if engine else "ModelError", 1), engine
    for engine in ("vllm", "tei", "ray", ""):
        read = aws_failure(ReadTimeoutError(endpoint_url=RUNTIME_URL), engine=engine)
        send, tries = _send_after(read)
        assert wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))["attempt"] == 2, engine


def test_a_smoke_body_the_app_refuses_says_which_file_to_edit():
    """A 4xx from the app itself ends the smoke, and its fix names the file the body came from. `gpubox invoke`'s own
    fix ("fix the body as the message says, then send it again") is wrong there: the smoke sends the plan's body, which
    is the file [invoke] example names, and init writes a placeholder into it (measured 2026-11-22, after a custom app
    refused that placeholder 15 minutes into a GPU deploy)."""
    from gpubox.invoke.errors import classify
    from gpubox.invoke.wait import SMOKE_BODY_FIX

    refused = classify(400, "ModelError", '{"error":"send an image","error_type":"bad-request"}', engine="ray")
    assert refused.cause.startswith("the app refused the request body")
    assert "send it again" in refused.fix  # an invoke keeps its own advice
    send, tries = _send_after(refused)
    with pytest.raises(GpuboxError) as e:
        wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))
    assert (e.value.fix, len(tries)) == (SMOKE_BODY_FIX, 1)  # not retried: the body won't become acceptable


def test_a_plans_engine_is_its_contracts_which_start_plans_carry(gpubox_home):
    """The deploy smoke and the start smoke read the engine from their plan (plan_engine): a start plan carries the
    deploy's contract but no engine doc (lifecycle.plan_lifecycle), a deploy plan has both. A plan from before either is
    a custom Ray app's, as DeployedRecord.contract reads that deployment (NN3)."""
    from gpubox.invoke.sagemaker import plan_engine

    assert plan_engine({"contract": {"engine": "ray"}, "engine": {"family": "ray"}}) == "ray"
    assert plan_engine({"contract": {"engine": "tei"}}) == "tei"  # a start plan
    assert plan_engine({"engine": {"family": "vllm"}}) == "vllm"
    assert plan_engine({}) == plan_engine({"contract": None}) == DeployedRecord("dep-0f0f0f").contract().engine == "ray"


@pytest.mark.parametrize(
    ("attrs", "want"),
    [
        (None, "route=/v1/x"),
        ("", "route=/v1/x"),
        ("route=/predict", "route=/v1/x"),
        ("trace=on; route=/predict; lang=en", "route=/v1/x,trace=on,lang=en"),
        ("trace=on", "route=/v1/x,trace=on"),
        ("route = /predict ;trace=on", "route=/v1/x,trace=on"),
    ],
)
def test_route_replaces_only_the_route_pair_of_the_apps_custom_attributes(attrs, want):
    """M6: `gpubox invoke --route` is sugar for route=X; the app's other [invoke] custom_attributes pairs stay."""
    from gpubox.serve_runtime.routes import with_route

    assert with_route("/v1/x", attrs) == want


def test_route_attributes_write_the_grammar_and_refuse_bad_paths():
    from gpubox.errors import GpuboxError

    assert route_attributes("/v1/chat/completions") == "route=/v1/chat/completions"
    assert route_attributes(None) is None
    with pytest.raises(GpuboxError) as e:
        route_attributes("/a/../b")
    assert e.value.code == "bad-request"


def _offline_clients() -> Clients:
    return Clients.of(_no_credentials())


def test_a_positive_copy_count_is_cached_and_a_zero_never():
    """ready() reads DescribeInferenceComponent at most once per COPIES_TTL_S while copies are up. Inside the window it
    makes no call: the control client here has no credentials, so a call would raise. Outside it, the call is made
    (and stops at no-credentials, before the network). counted() is the rule on the numbers: a positive count opens
    the window; waking or zero copies closes it and is never cached."""
    clients, t = _offline_clients(), [100.0]

    def now() -> float:
        return t[0]

    CopyCount(clients, EP).counted(1, 1, now)
    assert clients.copies_ok_until == 100.0 + COPIES_TTL_S
    CopyCount(clients, EP).ready(now)  # inside the window: no call, so no no-credentials
    t[0] += COPIES_TTL_S + 0.1
    with pytest.raises(GpuboxError) as e:
        CopyCount(clients, EP).ready(now)
    assert (e.value.code, clients.copies_ok_until) == ("no-credentials", 100.0 + COPIES_TTL_S)
    for current, desired, code in ((0, 1, "waking"), (0, 0, "zero-copies")):
        CopyCount(clients, EP).counted(1, 1, now)
        with pytest.raises(GpuboxError) as e:
            CopyCount(clients, EP).counted(current, desired, now)
        assert (e.value.code, clients.copies_ok_until) == (code, 0.0)
        with pytest.raises(GpuboxError) as e:  # a zero isn't cached: the next call reads the count again
            CopyCount(clients, EP).ready(now)
        assert e.value.code == "no-credentials"


def test_the_benchmarks_clients_pool_a_connection_per_call_in_flight_and_trust_the_count_for_the_run():
    """bench.run's clients: a pool as wide as its largest step and the copy count trusted for the run, so no step's
    calls wait on a connection or a DescribeInferenceComponent; the default stays the proxy's caps (gpubox ui)."""
    from gpubox.invoke import PROXY_CALLS, PROXY_STREAMS

    plain, wide = _offline_clients(), Clients.of(_no_credentials(), pool_size=64, copies_ttl_s=2360)
    assert plain.stream.meta.config.max_pool_connections == PROXY_CALLS + PROXY_STREAMS
    assert {c.meta.config.max_pool_connections for c in (wide.control, wide.runtime, wide.stream)} == {64}
    CopyCount(wide, EP).counted(1, 1, lambda: 100.0)
    assert wide.copies_ok_until == 2460.0 and plain.copies_ttl_s == COPIES_TTL_S


def test_the_proxys_raw_path_reads_the_copy_count_first_and_maps_botocores_own_failures():
    """call_raw never reaches InvokeEndpoint before the copy count, and maps a call botocore can't sign once the
    count is cached. Both stop before the network here (no credentials)."""
    clients = _offline_clients()
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller(clients, EP).call_raw(
            InvokeRequest(b"{}", content_type="application/json", inference_id="gbx-0123456789abcdef")
        )
    assert (e.value.cls, e.value.code) == ("invoke", "no-credentials")
    warm = Clients(control=None, runtime=clients.runtime)  # no control client: a copy-count read would be a bug
    CopyCount(warm, EP).counted(1, 1)  # copies up a moment ago: call_raw goes straight to InvokeEndpoint
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller(warm, EP).call_raw(InvokeRequest(b"{}", content_type="application/json"))
    assert e.value.code == "no-credentials" and isinstance(e.value.__cause__, NoCredentialsError)


def test_a_no_capacity_answer_never_reopens_the_copy_count_window():
    """M3: SageMaker said no capacity, so whatever CurrentCopyCount says (it lags), the answer is waking (copies are
    wanted) or zero-copies, and no positive count is cached: the next call reads the count again instead of going to
    InvokeEndpoint, where each refused call fires the wake alarm (M0 (b)). When the re-read fails, the no-capacity
    answer stands."""
    from gpubox.invoke.errors import no_capacity_error

    assert no_capacity_error(1).code == "waking" and no_capacity_error(0).code == "zero-copies"
    clients = _offline_clients()
    CopyCount(clients, EP).counted(1, 1)
    stood = no_capacity_error(0)
    # the describe can't be signed
    assert CopyCount(clients, EP).recount(stood) is stood and clients.copies_ok_until == 0.0


def test_the_pages_buffered_call_uses_the_deployments_clients_and_recounts_after_no_capacity():
    """Final review PU-1: the page's buffered invoke takes Sessions.clients (built once, under the lock), the cached
    copy count and CONTROL's short timeouts (SageMakerCaller.call), and after a no-capacity answer (M0's recorded one)
    it drops the cache as call_raw does, so the next Send reads the count instead of waking the deployment."""

    clients = _offline_clients()
    with pytest.raises(GpuboxError) as e:  # the copy count first: it can't be signed here
        SageMakerCaller(clients, EP).call(
            InvokeRequest(b"{}", route=None, content_type="application/json", custom_attributes="", accept=None)
        )
    assert e.value.code == "no-credentials" and clients.copies_ok_until == 0.0
    # copies up a moment ago: straight to InvokeEndpoint, which can't be signed either
    CopyCount(clients, EP).counted(1, 1)
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller(clients, EP).call(
            InvokeRequest(b"{}", route=None, content_type="application/json", custom_attributes="", accept=None)
        )
    assert e.value.code == "no-credentials" and isinstance(e.value.__cause__, NoCredentialsError)
    b = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/m0/b.json").read_text())
    refused = ClientError(
        {
            "Error": {"Code": "ValidationError", "Message": b["no_capacity_message"]},
            "ResponseMetadata": {"HTTPStatusCode": b["no_capacity_status"]},
        },
        "InvokeEndpoint",
    )
    failure = aws_failure(refused)
    assert failure.code == "zero-copies"
    CopyCount(clients, EP).counted(1, 1)
    # the re-read can't sign
    assert CopyCount(clients, EP).recounted(failure) is failure and clients.copies_ok_until == 0.0
    other = GpuboxError("invoke", "ModelError", "x", "")
    CopyCount(clients, EP).counted(1, 1)
    assert CopyCount(clients, EP).recounted(other) is other and clients.copies_ok_until > 0.0


def test_the_copy_count_read_is_quick_to_give_up():
    """M7: the copy count is in every /r/ call's path, so its client tries 3 times at most, with short timeouts,
    instead of CONFIG's 9 tries at botocore's 60 s each, which would hold a call slot and a thread for minutes."""
    from gpubox.invoke.sagemaker import CONTROL

    control = _offline_clients().control.meta.config
    assert control.retries == {"mode": "standard", "total_max_attempts": 3}
    assert (control.connect_timeout, control.read_timeout) == (CONTROL.connect_timeout, CONTROL.read_timeout)
    assert control.connect_timeout <= 5 and control.read_timeout <= 10


def test_the_raw_request_carries_the_request_id_and_only_the_given_headers():
    kw = InvokeRequest(
        b"x", content_type="image/png", custom_attributes=None, accept=None, inference_id=None
    ).to_kwargs(EP, raw=True)
    assert kw == {
        "EndpointName": EP.endpoint,
        "InferenceComponentName": EP.ic,
        "Body": b"x",
        "ContentType": "image/png",
    }
    kw = InvokeRequest(
        b"x",
        content_type="application/json",
        custom_attributes="route=/v1/x",
        accept="text/event-stream",
        inference_id="gbx-0123456789abcdef",
    ).to_kwargs(EP, raw=True)
    assert (kw["CustomAttributes"], kw["Accept"], kw["InferenceId"]) == (
        "route=/v1/x",
        "text/event-stream",
        "gbx-0123456789abcdef",
    )


def test_every_runtime_client_sends_a_request_once():
    """R66: botocore's `max_attempts` counts retries, so 1 there sends a request twice, and a retried InvokeEndpoint
    runs the inference again. RUNTIME, the proxy's runtime client and its stream client (Task 11) resolve to one
    attempt in total; the proxy's clients pool one connection per call and stream slot; the copy-count read, a read,
    still retries (CONTROL's). A stream waits STREAM_S for a part, where a buffered call waits 70 s."""
    from gpubox.invoke import STREAM_S

    clients = _offline_clients()
    for client in (clients.runtime, clients.stream, _no_credentials().client("sagemaker-runtime", config=RUNTIME)):
        assert client.meta.config.retries == {"mode": "standard", "total_max_attempts": 1}
    assert clients.runtime.meta.config.read_timeout == RUNTIME.read_timeout == 70
    assert clients.stream.meta.config.read_timeout == STREAM_S == 480
    for client in (clients.runtime, clients.stream, clients.control):
        assert client.meta.config.max_pool_connections == PROXY_CALLS + PROXY_STREAMS
    assert clients.control.meta.config.retries["total_max_attempts"] > 1


def test_a_stream_that_cannot_be_sent_is_a_gpubox_error_and_never_wakes():
    """SageMakerCaller.stream reads the copy count first (it can't be signed here: no-credentials, and
    InvokeEndpointWithResponseStream is never reached); inside the copy-count window the stream call itself can't be
    signed either, and maps the same way. Its request is the proxy's raw one, the request ID as InferenceId, valid for
    the stream API."""
    from botocore.validate import ParamValidator

    clients = _offline_clients()
    kw = {"content_type": "application/json", "custom_attributes": "route=/v1/chat/completions"}
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller(clients, EP).stream(InvokeRequest(b'{"stream": true}', **kw))
    assert e.value.code == "no-credentials" and clients.copies_ok_until == 0.0
    CopyCount(clients, EP).counted(1, 1)  # copies are up: on to the stream call
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller(clients, EP).stream(
            InvokeRequest(b'{"stream": true}', **kw, inference_id="gbx-0123456789abcdef")
        )
    assert e.value.code == "no-credentials" and isinstance(e.value.__cause__, NoCredentialsError)
    shape = clients.stream.meta.service_model.operation_model("InvokeEndpointWithResponseStream").input_shape
    request = InvokeRequest(b"{}", **kw, accept="application/json", inference_id="gbx-0123456789abcdef").to_kwargs(
        EP, raw=True
    )
    assert not ParamValidator().validate(request, shape).has_errors()


def test_the_caller_connects_the_operator_session_first():
    """`gpubox invoke` (buffered or --stream) opens the operator session first (SageMakerCaller.connect): with no AWS
    credentials here it stops at the source identity, before any SageMaker call."""
    from types import SimpleNamespace

    user = SimpleNamespace(aws=SimpleNamespace(region="us-east-1", profile=None, stack="gpubox"))
    with pytest.raises(GpuboxError) as e:
        SageMakerCaller.connect(DEP, user=user, region="us-east-1", account="111111111111")
    assert (e.value.cls, e.value.code) == ("preflight", "no-credentials")


def test_a_timeout_names_the_stream_limit():
    """A buffered call's timeout says a long generation can stream (STREAM_S); the stream call's own says how long it
    waited for a part."""
    from gpubox.invoke import STREAM_S

    buffered = aws_failure(ReadTimeoutError(endpoint_url=RUNTIME_URL))
    assert '"stream": true' in buffered.fix and f"{STREAM_S} s" in buffered.fix
    streamed = aws_failure(ReadTimeoutError(endpoint_url=RUNTIME_URL), stream=True)
    assert streamed.code == "timeout" and f"within {STREAM_S} s" in streamed.cause


@pytest.mark.parametrize(
    ("code", "fix"),
    [
        ("ThrottlingException", "retry after a few seconds"),
        ("ServiceUnavailable", "retry in half a minute"),
        ("ModelNotReadyException", "retry in half a minute"),
    ],
)
def test_sagemakers_own_busy_answers_keep_their_code_and_say_when_to_retry(code, fix):
    """Built from spike R's recorded ModelError response (r.json), its error code changed: no spike recorded these
    three, and the branch reads the code alone. The message stays scrubbed (its console URL goes)."""
    rec = json.loads(R_JSON.read_text())["r2"]["model_errors"]["400"]
    response = {"Error": {"Code": code, "Message": rec["message"]}, "ResponseMetadata": {"HTTPStatusCode": 400}}
    e = aws_failure(ClientError(response, "InvokeEndpoint"))
    assert (e.cls, e.code, e.fix) == ("invoke", code, fix)
    assert "https://" not in e.cause and "<url>" in e.cause


def test_the_smoke_waits_on_an_own_images_still_starting_answer_and_says_it_in_its_own_words():
    """Task 13 M1: an image whose /ping answers before it can serve is still loading, as a Ray copy is; the wait is
    still bounded by the deadline, and the cause and fix are the image's, never TEI's "fewer inputs"."""
    send, tries = _send_after(_container_timeout("image"))
    assert wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))["attempt"] == 2
    send, tries = _send_after(_container_timeout("image"))
    with pytest.raises(GpuboxError) as e:
        wait_served(send, waits=(0.01,), deadline_s=0.0)
    assert e.value.code == "timeout" and len(tries) == 1 and "after" in e.value.cause
    assert "fewer inputs" not in e.value.fix and "/ping" in e.value.fix
    assert "still loading" in e.value.cause


def test_an_images_loading_reply_is_waited_on_not_failed():
    """Task 13: an image still loading answers {"error": "loading"} (the SKILL.md contract); classify maps it to
    model-loading on any engine, WAITING holds it, so the smoke waits and the next 200 ends it."""
    from gpubox.invoke.errors import classify

    first = classify(503, "ModelError", '{"error": "loading"}', engine="image")
    assert first.code == "model-loading"
    send, tries = _send_after(first)
    assert wait_served(send, deadline_s=SMOKE_DEADLINE_S, waits=(0.01,))["attempt"] == 2 and len(tries) == 2

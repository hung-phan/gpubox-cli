import json
import re
from pathlib import Path

import pytest
from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    EndpointConnectionError,
    LoginRefreshRequired,
    NoCredentialsError,
    PartialCredentialsError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)

from gpubox.invoke.errors import classify, no_capacity_error
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import Endpoint, aws_failure
from gpubox.targets.aws_session import CREDENTIALS_FIX
from gpubox.targets.sagemaker.render import validate
from gpubox.targets.sagemaker.wake import copy_counts

M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"


def test_a_refused_stream_points_at_a_stack_from_before_streaming():
    """Merge review IAM-2: a stack bootstrapped before 0.9.1-draft has no InvokeEndpointWithResponseStream, and
    invokes don't check the version (R9), so the stream's AccessDenied says what to do; a plain invoke's keeps the
    generic fix."""
    e = classify(400, "AccessDeniedException", "User: x is not authorized to perform: sagemaker:Invoke...", stream=True)
    assert e.code == "AccessDeniedException" and "0.9.1-draft" in e.fix and "gpubox bootstrap print" in e.fix
    assert classify(400, "AccessDeniedException", "no", stream=False).fix == "check gpubox status and gpubox logs"


def test_the_m0_loading_answer_is_still_loading():
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    e = classify(d["status"], d["error"], d["body"])
    assert (e.cls, e.code, e.exit_code) == ("invoke", "model-loading", 15)


def test_a_failed_load_is_model_load_not_still_loading():
    """The M0 (d) answer with the app's load-failed body (Task 2) in place of the loading one."""
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    body = (
        d["body"]
        .replace("(503)", "(500)")
        .replace(
            '"error":"loading","detail":null',
            '"error":"load-failed","detail":"OSError: no file named model.safetensors"',
        )
    )
    e = classify(d["status"], d["error"], body)
    assert (e.cls, e.code, e.exit_code) == ("model-load", "load-failed", 14)
    assert e.cause == "the model failed to load: OSError: no file named model.safetensors" and "gpubox logs" in e.fix


def test_the_m0_no_capacity_answer_is_zero_copies():
    b = json.loads((M0 / "b.json").read_text())
    e = classify(b["no_capacity_status"], "ValidationError", b["no_capacity_message"])
    assert e.code == "zero-copies" and "gpubox start" in e.fix


def test_other_app_errors_keep_their_code():
    assert classify(424, "ModelError", "Received client error (400) from model").code == "ModelError"
    assert classify(429, "ThrottlingException", "Rate exceeded").code == "ThrottlingException"


def test_causes_carry_no_arns():
    msg = "Received client error (400) from arn:aws:sagemaker:us-east-1:123456789012:inference-component/x"
    for e in (classify(424, "ModelError", msg), classify(403, "AccessDeniedException", msg)):
        assert "arn:aws" not in e.cause and "123456789012" not in e.cause


def test_zero_copies_never_reaches_invoke_endpoint():
    stopped, waking = no_capacity_error(0), no_capacity_error(1)
    assert stopped.code == "zero-copies" and stopped.fix == "run `gpubox start` (needs consent)"
    assert waking.code == "waking"


def test_a_network_failure_is_aws_unreachable_not_an_internal_error():
    e = aws_failure(EndpointConnectionError(endpoint_url="https://runtime.sagemaker.us-east-1.amazonaws.com/x"))
    assert (e.cls, e.code, e.exit_code) == ("invoke", "aws-unreachable", 15)


# botocore's own errors for credentials it can't find or can't refresh, built as botocore raises them.
NO_CREDENTIALS = (
    NoCredentialsError(),
    PartialCredentialsError(provider="env", cred_var="AWS_SECRET_ACCESS_KEY"),
    CredentialRetrievalError(provider="custom-process", error_msg="the helper's session expired"),
    TokenRetrievalError(provider="sso", error_msg="the SSO token can't be refreshed"),
    UnauthorizedSSOTokenError(),
    LoginRefreshRequired(),
)


@pytest.mark.parametrize("err", NO_CREDENTIALS, ids=lambda e: type(e).__name__)
def test_missing_or_expired_credentials_are_no_credentials_not_aws_unreachable(err):
    """The network is fine; the credentials aren't. The fix says to refresh them, not to check the network."""
    e = aws_failure(err)
    assert (e.cls, e.code, e.exit_code) == ("invoke", "no-credentials", 15)
    assert e.cause == f"{type(err).__name__}: {err}" and e.fix == CREDENTIALS_FIX
    assert "network" not in e.fix


def test_a_describe_client_error_maps_through_the_classifier_and_scrubs():
    denied = ClientError(
        {
            "Error": {
                "Code": "AccessDeniedException",
                "Message": "not allowed on arn:aws:sagemaker:us-east-1:123456789012:x",
            },
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "DescribeInferenceComponent",
    )
    e = aws_failure(denied)
    assert e.code == "AccessDeniedException" and "arn:aws" not in e.cause
    missing = ClientError(
        {
            "Error": {"Code": "ValidationException", "Message": "Could not find inference component x"},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "DescribeInferenceComponent",
    )
    assert aws_failure(missing).code == "not-deployed"


def test_an_app_error_saying_could_not_find_is_the_apps_not_not_deployed():
    """Audit ui.0: a ModelError's message carries the container's own body, so an app whose load failed on "Could not
    find model.safetensors" is load-failed with that cause, never SageMaker's not-deployed ("run gpubox deploy")."""
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    body = d["body"].replace(
        '"error":"loading","detail":null', '"error":"load-failed","detail":"OSError: Could not find model.safetensors"'
    )
    e = aws_failure(
        ClientError(
            {"Error": {"Code": "ModelError", "Message": body}, "ResponseMetadata": {"HTTPStatusCode": 424}},
            "InvokeEndpoint",
        )
    )
    assert (e.code, e.cause) == ("load-failed", "the model failed to load: OSError: Could not find model.safetensors")


def test_a_real_sagemaker_body_leaks_no_names_urls_or_accounts():
    d = json.loads((M0 / "d.json").read_text())["loading_503"]
    e = classify(d["status"], d["error"], d["body"].replace('"error":"loading"', '"error":"other"'))
    assert e.code == "ModelError" and e.cause
    assert not re.search(r"arn:|gpubox-|\b\d{12}\b|http", e.cause)


def test_a_load_failed_detail_is_decoded_and_scrubbed():
    body = (
        'Received server error (500) from m with message "{"error":"load-failed",'
        '"detail":"OSError: a\\nb \\"x\\" see https://hf.co/gpubox-1 acct 123456789012"}"'
    )
    e = classify(424, "ModelError", body)
    assert e.code == "load-failed" and e.cause == 'the model failed to load: OSError: a\nb "x" see <url> acct <account>'


def test_the_contract_runtimes_load_failure_is_load_failed():
    """The Ray contract runtime's load-failed body in both of its families' shapes (TEI's for the Hugging Face task
    routes, OpenAI's), as SageMaker quotes it, reads as the skeleton's: the cause without the runtime's own prefix."""
    tei_shape = '{"error": "the model failed to load: OSError: no weights", "error_type": "load-failed"}'
    openai_shape = (
        '{"error": {"message": "the model failed to load: OSError: no weights", "type": "server_error", '
        '"param": null, "code": "load-failed"}}'
    )
    for body in (tei_shape, openai_shape):
        e = classify(424, "ModelError", f'Received server error (500) from primary with message "{body}". See x')
        assert (e.code, e.cause) == ("load-failed", "the model failed to load: OSError: no weights")
    bare = classify(424, "ModelError", '{"error_type": "load-failed"}')  # no detail and no message: the text itself
    assert (bare.code, bare.cause) == ("load-failed", 'the model failed to load: {"error_type": "load-failed"}')


R2 = Path(__file__).resolve().parents[2] / "docs/spikes/te/r.json"


def recorded_start_errors() -> list[dict]:
    """Every non-200 spike R2 (iv) saw while a Ray copy loaded (docs/spikes/te/r.json): its start run with the
    image's default backend timeout (424, OriginalStatusCode 0: SageMaker's own container timeout) and its rerun with
    RAYSERVE_BACKEND_TIMEOUT=58 (R68: 424, OriginalStatusCode 504, the Ray adapter's Request timeout), and any its
    scale-out run saw."""
    r2 = json.loads(R2.read_text())["r2"]
    runs = (r2["start_errors"], r2["backend_58"]["start_errors"], r2["scale_out_errors"])
    return [e for run in runs for e in run["first_errors"].values() if e["status"]]


def test_what_a_loading_ray_copy_answers_is_waited_on():
    """Every non-200 spike R2 (iv) saw while a Ray copy loaded is `timeout` on a Ray endpoint, one the smoke waits
    on (WAITING, still_starting), never a failed deploy, and says so; an app's own 500 stays its error."""
    from gpubox.invoke.errors import STILL_STARTING, StillStartingError
    from gpubox.invoke.wait import WAITING

    seen = recorded_start_errors()
    assert sorted((e["status"], e["original_status"]) for e in seen) == [(424, 0), (424, 504)]  # both of R67's
    for e in seen:
        assert STILL_STARTING.search(e["message"]), e
        got = classify(e["status"], e["code"], e["message"], engine="ray")
        assert isinstance(got, StillStartingError) and got.engine == "ray", e
        assert got.code == "timeout" and got.code in WAITING and "still loading" in got.cause, e
        assert "stream" not in got.fix, e  # a Ray route doesn't stream
    adapter = 'Received server error (504) from primary with message "{"error": "Request timeout"}".'
    assert classify(424, "ModelError", adapter, engine="ray").code == "timeout"
    crashed = 'Received server error (500) with message "{"error": "boom"}"'
    assert classify(424, "ModelError", crashed, engine="ray").code == "ModelError"
    timed = 'Received server error (500) with message "{"error": "Request timeout while calling the db"}"'
    assert classify(424, "ModelError", timed, engine="ray").code == "ModelError"  # only the adapter's exact body


V_JSON = Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json"


def test_a_call_past_sagemakers_60_s_is_the_callers_timeout_on_every_engine_and_as_before_on_none():
    """Ruling I1: for gpubox invoke and /r/ SageMaker's container timeout is `timeout` (504) whatever the engine,
    since that is what the caller met; spike V recorded it on vLLM generations past 60 s (v.json
    a.timeout_storm.sample_error). Only a Ray copy's is "still loading". An endpoint whose engine isn't known keeps
    the classification before Task 14 (ModelError)."""
    from gpubox.invoke.errors import TIMEOUT_FIX, StillStartingError

    storm = json.loads(V_JSON.read_text())["a"]["timeout_storm"]["sample_error"]
    assert storm["original_status"] == 0
    for engine in ("vllm", "tei"):
        got = classify(storm["status"], storm["code"], storm["message"], engine=engine)
        assert isinstance(got, StillStartingError) and (got.code, got.engine) == ("timeout", engine)
        assert "60 s" in got.cause and "still loading" not in got.cause
    assert classify(424, "ModelError", storm["message"], engine="vllm").fix == TIMEOUT_FIX  # it can stream instead
    streaming = classify(424, "ModelError", storm["message"], engine="vllm", stream=True)  # NN4: it already streams
    assert streaming.code == "timeout" and streaming.fix != TIMEOUT_FIX and "stream instead" not in streaming.fix
    assert classify(storm["status"], storm["code"], storm["message"]).code == "ModelError"  # no engine: as before


def test_a_describe_without_runtime_config_is_zero_copies():
    assert copy_counts({}) == (0, 0)
    assert no_capacity_error(copy_counts({})[1]).code == "zero-copies"
    assert copy_counts({"RuntimeConfig": {"CurrentCopyCount": 2, "DesiredCopyCount": 3}}) == (2, 3)


def test_the_invoke_request_validates_and_takes_an_explicit_content_type_and_custom_attributes():
    """The proxy sends what the playground's editor says (any content type, its own CustomAttributes); without an
    override it sends route= from playground.json, as gpubox invoke does. Checked against botocore's model offline."""
    ep = Endpoint("gpubox-gliner2-base-v1-3fa9c2", "gpubox-gliner2-base-v1-3fa9c2", engine="")
    default = InvokeRequest(b"{}", route="/predict").to_kwargs(ep)
    assert (default["ContentType"], default["CustomAttributes"]) == ("application/json", "route=/predict")
    raw = InvokeRequest(b"a,b\n", route="/predict", content_type="text/csv", custom_attributes="trace=1").to_kwargs(ep)
    assert (raw["ContentType"], raw["CustomAttributes"], raw["Body"]) == ("text/csv", "trace=1", b"a,b\n")
    assert "CustomAttributes" not in InvokeRequest(b"{}", route="/predict", custom_attributes="").to_kwargs(ep)
    assert "CustomAttributes" not in InvokeRequest(b"{}", route=None).to_kwargs(ep)
    validate([{"api": "sagemaker-runtime:InvokeEndpoint", "name": ep.ic, "request": r} for r in (default, raw)])


def test_an_app_4xx_says_the_body_was_refused_and_drops_the_aws_log_sentence():
    log = " See https://example.com/logs in account 123456789012 for more information."
    refused = classify(
        424, "ModelError", 'Received client error (400) from primary with message "{"error": "bad"}".' + log
    )
    assert refused.code == "ModelError" and refused.cause.startswith("the app refused the request body: ")
    assert "<url>" not in refused.cause and "<account>" not in refused.cause and "bad" in refused.cause
    assert "fix the body" in refused.fix and "logs" not in refused.fix
    assert classify(422, "ModelError", "bad field").cause.startswith(
        "the app refused"
    )  # EKS and streams: its own status
    crashed = classify(424, "ModelError", 'Received server error (500) from primary with message "boom".' + log)
    assert crashed.cause == 'the app returned an error: Received server error (500) from primary with message "boom"'
    assert "gpubox logs" in crashed.fix

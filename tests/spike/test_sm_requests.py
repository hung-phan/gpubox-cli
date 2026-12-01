"""Offline: the spike helpers' SageMaker requests (task-endpoints Task 3, rulings R15 and R44), checked against botocore's
own SageMaker service model (`botocore.validate`, no network). Each field sits where the API has it: network isolation
on the Model and the endpoint config, MetricsConfig on the endpoint config, DataCacheConfig on the inference
component's Specification. Also: which Describe error means gone (R44's wait), on recorded error dicts."""

import time

import botocore.session
import pytest
from botocore.exceptions import ParamValidationError
from botocore.validate import validate_parameters

from tests.spike import sm

API = botocore.session.get_session().get_service_model("sagemaker")
TAGS = [{"Key": "gpubox:app", "Value": "test-m0x-000000"}]
ROLE = "arn:aws:iam::<account-id>:role/gpubox-runtime"


def valid(operation: str, params: dict) -> None:
    validate_parameters(params, API.operation_model(operation).input_shape)


def test_a_model_is_isolated_only_when_asked():
    plain = sm.model_request("m", "img", ROLE, TAGS, env={"A": "1"}, data={"S3Uri": "s3://b/p/"})
    isolated = sm.model_request("m", "img", ROLE, TAGS, isolated=True)
    assert "EnableNetworkIsolation" not in plain
    assert isolated["EnableNetworkIsolation"] is True
    assert plain["PrimaryContainer"] == {
        "Image": "img",
        "Environment": {"A": "1"},
        "ModelDataSource": {"S3DataSource": {"S3Uri": "s3://b/p/"}},
    }
    valid("CreateModel", isolated)


def test_an_endpoint_config_carries_isolation_and_detailed_metrics():
    cfg = sm.endpoint_config_request("c", "ml.g6.xlarge", ROLE, TAGS, ami="al2023-ami-sagemaker-inference-gpu-4-1")
    assert "EnableNetworkIsolation" not in cfg and "MetricsConfig" not in cfg
    full = sm.endpoint_config_request("c", "ml.g6.xlarge", ROLE, TAGS, isolated=True, detailed_metrics=True)
    assert full["EnableNetworkIsolation"] is True
    assert full["MetricsConfig"] == {"EnableDetailedObservability": True, "MetricPublishFrequencyInSeconds": 60}
    assert full["ProductionVariants"][0]["ManagedInstanceScaling"]["MinInstanceCount"] == 0
    valid("CreateEndpointConfig", full)


def test_the_data_cache_is_an_inference_component_field():
    """R15 names create_endpoint_config for the data-cache field, but the API has none there: DataCacheConfig is a
    member of InferenceComponentSpecification only (gpubox's render.py puts it there too)."""
    ic = sm.ic_request("ic", "ep", "m", cpus=1, memory_mb=512, tags=TAGS, gpus=1, data_cache=True)
    assert ic["Specification"]["DataCacheConfig"] == {"EnableCaching": True}
    assert ic["Specification"]["ComputeResourceRequirements"] == {
        "MinMemoryRequiredInMb": 512,
        "NumberOfCpuCoresRequired": 1,
        "NumberOfAcceleratorDevicesRequired": 1,
    }
    valid("CreateInferenceComponent", ic)
    assert "DataCacheConfig" not in sm.ic_request("ic", "ep", "m", cpus=None, memory_mb=512, tags=TAGS)["Specification"]
    cfg = sm.endpoint_config_request("c", "ml.g6.xlarge", ROLE, TAGS)
    with pytest.raises(ParamValidationError, match="DataCacheConfig"):
        valid("CreateEndpointConfig", {**cfg, "DataCacheConfig": {"EnableCaching": True}})
    with pytest.raises(ParamValidationError, match="DataCacheConfig"):
        valid(
            "CreateEndpointConfig",
            {
                **cfg,
                "ProductionVariants": [{**cfg["ProductionVariants"][0], "DataCacheConfig": {"EnableCaching": True}}],
            },
        )


def test_isolation_is_not_an_inference_component_field():
    ic = sm.ic_request("ic", "ep", "m", cpus=1, memory_mb=512, tags=TAGS)
    with pytest.raises(ParamValidationError, match="EnableNetworkIsolation"):
        valid("CreateInferenceComponent", {**ic, "EnableNetworkIsolation": True})


def test_wait_gone_returns_once_the_thing_is_gone():
    left = iter([True, True, False])
    assert sm.wait_gone(lambda: next(left), "inference component ic-1", deadline_s=5, poll_s=0.01) >= 0


def test_wait_gone_raises_a_timeout_naming_what_is_still_there():
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match=r"inference component ic-stuck still exists after 0\.05s"):
        sm.wait_gone(lambda: True, "inference component ic-stuck", deadline_s=0.05, poll_s=0.01)
    assert time.monotonic() - t0 < 2


def test_placement_attempts_get_distinct_names_under_a_suffix():
    """Each attempt is its own IC name (and so its own CloudWatch log group): spike V's sections pass a suffix."""
    assert [sm.attempt_suffix("", n) for n in range(3)] == ["", "p1", "p2"]
    assert [sm.attempt_suffix("b2", n) for n in range(3)] == ["b2", "b2p1", "b2p2"]


# Real error dicts (botocore's `response["Error"]`, code plus message) as recorded, redacted by the evidence writer.
COULD_NOT_FIND = [  # docs/spikes/p6/s6.json, sagemaker:DescribeEndpoint and DescribeModel of made-up names
    {"Code": "ValidationException", "Message": 'Could not find endpoint "gpubox-p6-s6-17b2af".'},
    {"Code": "ValidationException", "Message": 'Could not find model "gpubox-p6-s6-17b2af-m".'},
]
NOT_GONE = [
    # spike V run 1's (b2) section error (its run file, redacted): CreateInferenceComponent of a name still in use
    {
        "Code": "ValidationException",
        "Message": 'Cannot create already existing inference component "arn:aws:sagemaker:us-east-1:<account-id>:'
        'inference-component/gpubox-m0tev-c79a6d".',
    },
    # docs/spikes/p6/s6.json: logs:FilterLogEvents of a missing group; an explicit deny; STS refusing a malformed value
    {"Code": "ResourceNotFoundException", "Message": "The specified log group does not exist."},
    {
        "Code": "AccessDeniedException",
        "Message": "User: arn:aws:sts::<account-id>:assumed-role/gpubox-p6-agent/<session> is not authorized to perform: "
        "iam:PassRole on resource: arn:aws:iam::<account-id>:role/gpubox-p6-spike-runtime with an explicit deny in an "
        "identity-based policy",
    },
    {
        "Code": "ValidationError",
        "Message": "1 validation error detected: Value '899' at 'durationSeconds' failed to satisfy constraint: Member "
        "must have value greater than or equal to 900",
    },
]


def test_gone_is_a_validation_exception_that_says_could_not_find():
    """drop_ic waits until DescribeInferenceComponent says gone: code and message together. A ValidationException alone
    is not gone (run 1's "already existing" is one), and neither is any other code."""
    assert [sm.describe_gone(e) for e in COULD_NOT_FIND] == [True, True]
    assert [sm.describe_gone(e) for e in NOT_GONE] == [False] * len(NOT_GONE)
    assert sm.describe_gone({}) is False

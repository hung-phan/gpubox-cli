"""vLLM's serving metrics in `gpubox status --serving` (Task 20, R61; fix round 1): one InvokeEndpoint request,
route=/metrics, made only to a copy that is serving and steady (its IC described again right before the request);
its Prometheus text read to a 1 MiB cap and refused over it before any parse; the four families vLLM 0.31.1 defines,
summed across label sets, a histogram's _sum and _count paired per label set, and no input that can fail status.

The Prometheus text here is a small, realistic sample written for these tests from vLLM 0.30.0's own metric definitions
(vllm/v1/metrics/loggers.py at tag v0.30.0) in prometheus_client's text format. It wasn't recorded from a copy, and it
doesn't stand in for an AWS answer: the InvokeEndpoint read itself is Task 12's T2 check, against the real account.
The IC describes are inputs to a pure decision, shaped as DescribeInferenceComponent answers (InferenceComponentStatus,
RuntimeConfig's copy counts, as status.report reads them). The AWS calls run on a real boto3 client in the offline tier,
which has no credentials: botocore refuses to sign, so they stop before the network. No stub, no fake service."""

import io
import json
import os
from typing import Any, NoReturn

import boto3
import pytest
from urllib3.exceptions import ProtocolError

from gpubox import state
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.events import SchemaError, validate_doc
from gpubox.invoke.errors import classify, no_capacity_error
from gpubox.invoke.reply import read_capped
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import Endpoint
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.render import validate
from gpubox.targets.sagemaker.status import (
    BUSY,
    NOT_SERVING,
    NOT_VLLM,
    SERVING,
    SERVING_BODY,
    SERVING_CAP,
    SERVING_RUNTIME,
    SERVING_SINCE,
    SERVING_SOURCE,
    deployed_family,
    fresh_ic,
    read_serving,
    read_serving_of,
    serving_doc,
    serving_part,
    serving_skip,
    status,
)
from gpubox.targets.sagemaker.target import METRICS
from tests.harness.helpers import DEP, deployed
from tests.unit.test_skill import pack

EP = Endpoint(f"gpubox-{DEP}", f"gpubox-{DEP}", engine="")
NAME = "gpubox-chat-1a2b3c"  # the served model name gpubox gives vLLM: the model_name label's value

# A small sample of vLLM's /metrics for one engine (engine="0"), written from v0.30.0's definitions (the same four in
# 0.31.1), in prometheus_client's text format: labels sorted, histogram buckets cumulative, a `_created` series,
# process and Python metrics around vLLM's own, and vllm:num_requests_waiting_by_reason, whose name starts with
# another family's.
ONE_ENGINE = f"""\
# HELP python_gc_objects_collected_total Objects collected during gc
# TYPE python_gc_objects_collected_total counter
python_gc_objects_collected_total{{generation="0"}} 12345.0
# HELP process_resident_memory_bytes Resident memory size in bytes.
# TYPE process_resident_memory_bytes gauge
process_resident_memory_bytes 2.147483648e+09
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{{engine="0",model_name="{NAME}"}} 4.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{engine="0",model_name="{NAME}"}} 2.0
# HELP vllm:num_requests_waiting_by_reason Number of waiting requests by reason.
# TYPE vllm:num_requests_waiting_by_reason gauge
vllm:num_requests_waiting_by_reason{{engine="0",model_name="{NAME}",reason="capacity"}} 2.0
vllm:num_requests_waiting_by_reason{{engine="0",model_name="{NAME}",reason="deferred"}} 7.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0",model_name="{NAME}"}} 0.0421
# HELP vllm:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{{engine="0",le="0.1",model_name="{NAME}"}} 1.0
vllm:time_to_first_token_seconds_bucket{{engine="0",le="0.5",model_name="{NAME}"}} 3.0
vllm:time_to_first_token_seconds_bucket{{engine="0",le="+Inf",model_name="{NAME}"}} 4.0
vllm:time_to_first_token_seconds_count{{engine="0",model_name="{NAME}"}} 4.0
vllm:time_to_first_token_seconds_sum{{engine="0",model_name="{NAME}"}} 0.9
# HELP vllm:time_to_first_token_seconds_created Histogram of time to first token in seconds.
# TYPE vllm:time_to_first_token_seconds_created gauge
vllm:time_to_first_token_seconds_created{{engine="0",model_name="{NAME}"}} 1.7919481e+09
# HELP vllm:inter_token_latency_seconds Histogram of inter-token latency in seconds.
# TYPE vllm:inter_token_latency_seconds histogram
vllm:inter_token_latency_seconds_bucket{{engine="0",le="0.01",model_name="{NAME}"}} 150.0
vllm:inter_token_latency_seconds_bucket{{engine="0",le="+Inf",model_name="{NAME}"}} 400.0
vllm:inter_token_latency_seconds_count{{engine="0",model_name="{NAME}"}} 400.0
vllm:inter_token_latency_seconds_sum{{engine="0",model_name="{NAME}"}} 6.0
# HELP vllm:request_time_per_output_token_seconds Histogram of time_per_output_token_seconds per request.
# TYPE vllm:request_time_per_output_token_seconds histogram
vllm:request_time_per_output_token_seconds_count{{engine="0",model_name="{NAME}"}} 4.0
vllm:request_time_per_output_token_seconds_sum{{engine="0",model_name="{NAME}"}} 0.06
"""
# A second engine's samples (data parallel: engine="1"), as its lines would join each family above
SECOND_ENGINE = f"""\
vllm:num_requests_waiting{{engine="1",model_name="{NAME}"}} 1.0
vllm:kv_cache_usage_perc{{engine="1",model_name="{NAME}"}} 0.5
vllm:time_to_first_token_seconds_count{{engine="1",model_name="{NAME}"}} 2.0
vllm:time_to_first_token_seconds_sum{{engine="1",model_name="{NAME}"}} 0.3
vllm:inter_token_latency_seconds_count{{engine="1",model_name="{NAME}"}} 100.0
vllm:inter_token_latency_seconds_sum{{engine="1",model_name="{NAME}"}} 1.0
"""
# A copy that has served no request yet: its histograms are at 0, its gauges at 0
FRESH = f"""\
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{{engine="0",model_name="{NAME}"}} 0.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{{engine="0",model_name="{NAME}"}} 0.0
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{{engine="0",le="+Inf",model_name="{NAME}"}} 0.0
vllm:time_to_first_token_seconds_count{{engine="0",model_name="{NAME}"}} 0.0
vllm:time_to_first_token_seconds_sum{{engine="0",model_name="{NAME}"}} 0.0
# TYPE vllm:inter_token_latency_seconds histogram
vllm:inter_token_latency_seconds_count{{engine="0",model_name="{NAME}"}} 0.0
vllm:inter_token_latency_seconds_sum{{engine="0",model_name="{NAME}"}} 0.0
"""
LABEL = {"source": SERVING_SOURCE, "since": SERVING_SINCE}
BASE = {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "serving"}
TTFT = "vllm:time_to_first_token_seconds"
GAUGES = 'vllm:num_requests_waiting{engine="0"} 1\nvllm:kv_cache_usage_perc{engine="0"} 0.5\n'
NOW = {"waiting": {"now": 1.0}, "kv_cache_used": {"now": 0.5}}


def _ic(status: str, current: int, desired: int) -> dict:
    """A DescribeInferenceComponent answer's fields the decision reads."""
    return {
        "InferenceComponentStatus": status,
        "RuntimeConfig": {"CurrentCopyCount": current, "DesiredCopyCount": desired},
    }


STEADY = _ic("InService", 1, 1)
RELEASING = _ic("InService", 1, 0)  # an idle release under way: CurrentCopyCount lags it (invoke/sagemaker.py, M3)
WAKING = _ic("InService", 0, 1)
ZERO = _ic("InService", 0, 0)
CHANGING = _ic("Updating", 1, 1)
SERVING_NOW: dict[str, Any] = {"family": "vllm", "state": "serving", "locked": False, "ic": STEADY}


def never() -> NoReturn:
    raise AssertionError("no AWS call may be made here")


def hist(labels: str, count: object, total: object, name: str = TTFT) -> str:
    """One label set's _count and _sum lines."""
    return f"{name}_count{labels} {count}\n{name}_sum{labels} {total}\n"


def doc_of(text: str) -> dict:
    """serving_doc, checked as status prints it: strict JSON (no Infinity, no NaN) and valid for the status schema."""
    doc = serving_doc(text)
    json.dumps(doc, allow_nan=False)
    validate_doc("status", {**BASE, "serving": doc})
    return doc


def test_the_metric_names_are_the_pinned_vllms_own():
    """vllm/v1/metrics/loggers.py at 1a3a7a8 (PrometheusStatLogger, labels model_name and engine, line 493):
    vllm:num_requests_waiting (gauge, line 532), vllm:kv_cache_usage_perc (gauge, 1 means 100 percent, line 614),
    vllm:time_to_first_token_seconds (histogram, line 889) and vllm:inter_token_latency_seconds (histogram,
    line 899); the same four as v0.30.0's, which the samples below were written from."""
    assert SERVING == {
        "ttft_s": ("vllm:time_to_first_token_seconds", "histogram"),
        "itl_s": ("vllm:inter_token_latency_seconds", "histogram"),
        "waiting": ("vllm:num_requests_waiting", "gauge-sum"),
        "kv_cache_used": ("vllm:kv_cache_usage_perc", "gauge-max"),
    }
    assert SERVING_SOURCE == "vLLM /metrics on one copy (one InvokeEndpoint request, counted as traffic)"
    assert SERVING_SINCE == "the copy started"


def test_the_doc_reads_histograms_as_means_since_the_copy_started_and_gauges_as_now():
    """A histogram is its _sum over its _count (Prometheus counters are cumulative: a mean since the copy started, no
    window), with the count; vllm:num_requests_waiting is now's sum, vllm:kv_cache_usage_perc now's max. Buckets,
    `_created`, other families and a family whose name only starts with one of them count for nothing."""
    assert doc_of(ONE_ENGINE) == {
        **LABEL,
        "ttft_s": {"mean": 0.225, "count": 4},
        "itl_s": {"mean": 0.015, "count": 400},
        "waiting": {"now": 2.0},
        "kv_cache_used": {"now": 0.042},
    }


def test_the_doc_sums_across_label_sets_and_takes_the_fullest_kv_cache():
    """Several engines (data parallel) or served models: each family is summed across its label sets, the KV cache
    is the fullest one's."""
    assert doc_of(ONE_ENGINE + SECOND_ENGINE) == {
        **LABEL,
        "ttft_s": {"mean": 0.2, "count": 6},  # (0.9 + 0.3) / (4 + 2)
        "itl_s": {"mean": 0.014, "count": 500},  # (6.0 + 1.0) / (400 + 100)
        "waiting": {"now": 3.0},
        "kv_cache_used": {"now": 0.5},
    }


def test_a_family_with_no_samples_is_left_out_and_the_label_stays():
    assert doc_of(FRESH) == {**LABEL, "waiting": {"now": 0.0}, "kv_cache_used": {"now": 0.0}}
    assert doc_of("vllm:num_requests_waiting NaN\n") == LABEL  # vLLM's names are there, with no usable value


def test_text_without_vllms_gauges_is_metrics_not_found_never_an_idle_copy():
    """N7: a live vLLM always serves both gauges, at 0 when idle (FRESH). Text with neither name (not vLLM's /metrics,
    or a vLLM that renamed them) is metrics-not-found, so it never reads as a copy with no requests yet."""
    for text in ("", "# HELP process_cpu_seconds_total x\nprocess_cpu_seconds_total 1.5\n", hist("", 3, 1.2)):
        with pytest.raises(GpuboxError) as e:
            serving_doc(text)
        assert (e.value.cls, e.value.code) == ("invoke", "metrics-not-found")
    assert serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=lambda: "") == {
        "serving_error": "metrics-not-found"
    }


def test_the_parse_follows_the_text_format_and_skips_what_it_cannot_read():
    """Prometheus's text format: a label value may hold a '}', a space, an escaped quote or backslash; a sample may
    carry a timestamp after its value; NaN and +Inf are values, but no mean or level; a line with no number is
    skipped, and so is a label set that never closes."""
    text = "\n".join(
        [
            'vllm:num_requests_waiting{model_name="a} 9 \\" \\\\",engine="0"} 2 1791948146000',
            "vllm:num_requests_waiting 1.5",
            'vllm:num_requests_waiting{engine="1"} NaN',
            'vllm:num_requests_waiting{engine="2"} oops',
            'vllm:num_requests_waiting{engine="3"}',
            'vllm:num_requests_waiting{engine="4" 9',
            'vllm:kv_cache_usage_perc{engine="0"} +Inf',
            "vllm:time_to_first_token_seconds_count 3",
            "vllm:time_to_first_token_seconds_sum 1.236",
            "  ",
        ]
    )
    assert doc_of(text) == {**LABEL, "ttft_s": {"mean": 0.412, "count": 3}, "waiting": {"now": 3.5}}


def test_lines_split_on_newlines_only():
    """N3: the text format is \\n-separated (a \\r before it is dropped). A label value may hold U+2028, U+0085 or
    \\x1c, which str.splitlines would split on, losing the sample."""
    text = "".join(
        f'vllm:num_requests_waiting{{model_name="a{sep}b",engine="{i}"}} 1\r\n'
        for i, sep in enumerate((" ", "\x85", "\x1c"))
    )
    assert doc_of(text + "vllm:kv_cache_usage_perc 0.25\r\n") == {
        **LABEL,
        "waiting": {"now": 3.0},
        "kv_cache_used": {"now": 0.25},
    }


def test_extreme_values_never_fail_status_and_always_print_strict_json():
    """M2: a count is used only when it is finite, non-negative and whole, a value only when finite, and a histogram's
    _sum and _count only as a pair from the same label set. A total that overflows to infinity is left out, never
    printed as Infinity (not JSON) and never rounded (OverflowError). Nothing here raises."""
    two = '{engine="0"}', '{engine="1"}'
    assert doc_of(GAUGES + hist(two[0], "1e308", 1) + hist(two[1], "1e308", 1)) == {**LABEL, **NOW}  # count overflow
    assert doc_of(GAUGES + hist(two[0], 1, "1e308") + hist(two[1], 1, "1e308")) == {**LABEL, **NOW}  # sum overflow
    one_good = {**LABEL, **NOW, "ttft_s": {"mean": 0.15, "count": 2}}
    for bad in (
        hist(two[0], 0.4, 0.1),
        hist(two[0], -4, 0.9),
        hist(two[0], "+Inf", 1),
        hist(two[0], "NaN", 1),
        hist(two[0], 4, "NaN"),
        hist(two[0], 4, "-Inf"),
        hist(two[0], 4, "x"),
        f"{TTFT}_count{two[0]} 4\n",
        f"{TTFT}_sum{two[0]} 0.9\n",
    ):
        assert doc_of(GAUGES + bad + hist(two[1], 2, 0.3)) == one_good, bad  # the bad label set counts for nothing
    assert doc_of(GAUGES + f"{TTFT}_sum{two[0]} 0.9\n") == {**LABEL, **NOW}  # a sum alone has no mean
    assert doc_of(GAUGES + hist("", 1, "1e308"))["ttft_s"] == {"mean": 1e308, "count": 1}  # huge, finite: a number
    waiting = 'vllm:num_requests_waiting{engine="0"} 1e308\nvllm:num_requests_waiting{engine="1"} 1e308\n'
    assert doc_of(waiting + "vllm:kv_cache_usage_perc 0.5\n") == {**LABEL, "kv_cache_used": {"now": 0.5}}


def test_an_answer_over_the_cap_is_refused_before_it_is_parsed():
    """The human's rule: a cap is tested with a cap+1 input, refused without being parsed. The answer is read
    SERVING_CAP + 1 bytes at most (read_capped); one byte over is reply-too-large, naming the cap, and the body is
    closed. This one is real Prometheus text (the sample, then comment padding), so its refusal is its size."""
    assert SERVING_CAP == 1 << 20
    at_cap = (ONE_ENGINE + "#" * (SERVING_CAP - len(ONE_ENGINE))).encode()
    assert len(at_cap) == SERVING_CAP and read_capped(io.BytesIO(at_cap), SERVING_CAP) == at_cap
    over = io.BytesIO(at_cap + b"#")
    with pytest.raises(GpuboxError) as e:
        read_capped(over, SERVING_CAP)
    assert (e.value.cls, e.value.code) == ("invoke", "reply-too-large") and str(SERVING_CAP) in e.value.cause
    assert over.closed
    with pytest.raises(GpuboxError) as e:  # serving_doc refuses text over the cap too, unparsed (direct callers)
        serving_doc("#" * (SERVING_CAP + 1))
    assert e.value.code == "reply-too-large"


def test_the_capped_read_stops_one_byte_past_the_cap_and_always_closes_the_body(tmp_path):
    """read_capped asks for cap + 1 bytes and no more, so the rest of a longer answer is never read: on a real file
    of 20 bytes and a cap of 8, the file's offset is 9 after the refusal (its descriptor outlives the closed reader).
    The body is closed on every path (N4), an answer under the cap too."""
    path = tmp_path / "answer"
    path.write_bytes(b"0123456789abcdefghij")
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(GpuboxError) as e:
            read_capped(io.FileIO(fd, "rb", closefd=False), 8)
        assert "8-byte cap" in e.value.cause and os.lseek(fd, 0, os.SEEK_CUR) == 9
    finally:
        os.close(fd)
    short = io.BytesIO(b"12345")  # under the cap: read to its end
    assert read_capped(short, 8) == b"12345" and short.closed


def test_the_read_is_one_route_metrics_request_on_the_ic_as_gpubox_invoke_sends_a_route():
    """The request gpubox already sends for a route (InvokeRequest.to_kwargs: CustomAttributes route=<path>, R36/R60), with
    spike V's body for vLLM's GET-only routes ({} as JSON; /metrics answered 200 through route=, v.json a.observe), and
    valid for botocore's InvokeEndpoint model. One attempt in total (R66) and a short read timeout."""
    kw = InvokeRequest(SERVING_BODY, route=METRICS).to_kwargs(EP)
    assert kw == {
        "EndpointName": EP.endpoint,
        "InferenceComponentName": EP.ic,
        "Body": b"{}",
        "ContentType": "application/json",
        "CustomAttributes": "route=/metrics",
    }
    validate([{"api": "sagemaker-runtime:InvokeEndpoint", "name": EP.ic, "request": kw}])
    config = boto3.Session(region_name="us-east-1").client("sagemaker-runtime", config=SERVING_RUNTIME).meta.config
    assert config.retries == {"mode": "standard", "total_max_attempts": 1}
    assert (config.connect_timeout, config.read_timeout) == (5, 10)


def test_the_read_is_made_only_for_a_vllm_copy_that_is_serving_and_steady():
    """I1: InvokeEndpoint refused for no capacity fires the wake alarm (M0 (b)), and CurrentCopyCount lags a release:
    while target tracking releases an idle copy, the IC reads current 1, desired 0 (status's `updating`). So the read
    needs a vLLM deployment (the lasting reason, checked first: N2), no apply holding its lock, status's state
    `serving`, and an IC InService with CurrentCopyCount and DesiredCopyCount both >= 1 and no scale-in under way."""
    assert serving_skip("vllm", "serving", False, STEADY) is None
    assert (NOT_SERVING, NOT_VLLM, BUSY) == ("no copy serving", "not a vLLM deployment", "an apply is running")
    for family in ("tei", "ray", None):
        assert serving_skip(family, "serving", False, STEADY) == NOT_VLLM
        assert serving_skip(family, "scaled-to-zero", False, ZERO) == NOT_VLLM
    assert serving_skip("vllm", "serving", True, STEADY) == BUSY
    for state_, ic in (
        ("updating", RELEASING),
        ("serving", RELEASING),
        ("waking", WAKING),
        ("serving", WAKING),
        ("scaled-to-zero", ZERO),
        ("serving", ZERO),
        ("serving", CHANGING),
        ("updating", STEADY),
        ("creating", STEADY),
        ("failed", STEADY),
        ("deploying", STEADY),
        ("serving", None),
        ("serving", {}),
        ("serving", _ic("InService", 2, 1)),
    ):
        assert serving_skip("vllm", state_, False, ic) == NOT_SERVING, (state_, ic)


def test_plain_status_never_reads_serving():
    """M3: without --serving there is no request and no key, whatever the deployment's state; no AWS call at all."""
    for ic in (STEADY, RELEASING, ZERO, None):
        got = serving_part(
            False, DEP, family="vllm", state="serving", locked=False, ic=ic, describe_ic=never, read=never
        )
        assert got == {}


def test_the_ic_is_described_again_right_before_the_read():
    """I1: status's own IC describe is three scaling describes old by the read, so the IC is described again right
    before it; a release that began in between skips the read. Nothing is described while the first check fails."""
    calls: list[str] = []

    def described(ic: dict | None):
        def run() -> dict | None:
            calls.append("describe")
            return ic

        return run

    def read() -> str:  # the answer's text: serving_part parses it (serving_doc)
        calls.append("read")
        return ONE_ENGINE

    got = serving_part(True, DEP, **SERVING_NOW, describe_ic=described(STEADY), read=read)
    assert got == {"serving": serving_doc(ONE_ENGINE)}
    assert calls == ["describe", "read"]
    for fresh in (RELEASING, ZERO, CHANGING, None):
        calls.clear()
        got = serving_part(True, DEP, **SERVING_NOW, describe_ic=described(fresh), read=never)
        assert got == {"serving_skipped": NOT_SERVING} and calls == ["describe"]
    first: list[dict[str, Any]] = [{"state": "updating", "ic": RELEASING}, {"locked": True}, {"family": "tei"}]
    for change in first:  # the first check fails: no describe, no read
        got = serving_part(True, DEP, **{**SERVING_NOW, **change}, describe_ic=never, read=never)
        assert set(got) == {"serving_skipped"}


def _no_credentials() -> Aws:
    """A real session as status holds one after connect(), in a process with no credentials to sign with."""
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.7-draft")
    return Aws(boto3.Session(region_name="us-east-1"), "111111111111", "us-east-1", stack, as_operator=True)


def test_a_models_deployment_reads_its_main_slots_ic_and_endpoint():
    """status --serving on a [models] deployment names slot 0's IC and endpoint (gpubox-<dep>-m0), as status's own
    describes do. botocore's own parameter event records what each call names; the calls still can't be signed."""
    aws, seen = _no_credentials(), []
    aws.session.events.register("provide-client-params", lambda params, **_: seen.append(dict(params)))
    for call in (lambda: fresh_ic(aws, DEP, 0), lambda: read_serving_of(aws, DEP, 0)):
        with pytest.raises(GpuboxError):
            call()
    assert [p.get("InferenceComponentName") for p in seen] == [f"gpubox-{DEP}-m0"] * 2
    assert seen[1]["EndpointName"] == f"gpubox-{DEP}-m0"


def test_a_failed_read_is_a_serving_error_and_never_fails_status():
    """The describe's and the read's failures are gpubox errors (invoke.errors.classify); serving_part turns
    one into serving_error with its code and leaves `serving` out. Here the calls can't be signed: no-credentials,
    before the network. A connection cut in a way botocore doesn't wrap is aws-unreachable; text over the cap is
    refused by the parse, unparsed."""
    aws = _no_credentials()
    with pytest.raises(GpuboxError) as e:
        read_serving(aws.client("sagemaker-runtime", config=SERVING_RUNTIME), EP)
    assert e.value.code == "no-credentials"
    with pytest.raises(GpuboxError) as e:
        fresh_ic(aws, DEP)
    assert e.value.code == "no-credentials"
    got = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: fresh_ic(aws, DEP), read=never)
    assert got == {"serving_error": "no-credentials"}
    got = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=lambda: read_serving_of(aws, DEP))
    assert got == {"serving_error": "no-credentials"}

    def over_the_cap() -> str:
        return "#" * (SERVING_CAP + 1)  # refused unparsed, as read_capped refuses the bytes first

    def cut() -> str:  # a connection broken mid-read in a way botocore doesn't wrap (urllib3's own errors)
        raise ProtocolError("Connection broken: IncompleteRead")

    for read, code in ((over_the_cap, "reply-too-large"), (cut, "aws-unreachable")):
        assert serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=read) == {"serving_error": code}


def test_only_the_parse_is_under_the_bad_metrics_net():
    """Task 20 re-review, Minor 2: the last net (an arithmetic or value error, which serving_doc can't raise: M2, so
    status never fails on a container's text) wraps the parse alone. The same errors from the IC describe or the read
    are bugs there: they surface, never relabelled bad-metrics."""

    def overflow(*_: object) -> NoReturn:
        raise OverflowError("int too large to convert to float")

    def bad_value(*_: object) -> NoReturn:
        raise ValueError("a bug outside the parse")

    for bug in (overflow, bad_value):
        got = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=lambda: ONE_ENGINE, parse=bug)
        assert got == {"serving_error": "bad-metrics"}
        with pytest.raises((OverflowError, ValueError)):
            serving_part(True, DEP, **SERVING_NOW, describe_ic=bug, read=never)
        with pytest.raises((OverflowError, ValueError)):
            serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=bug)
    # the default parse is serving_doc's, on the read's text
    got = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=lambda: ONE_ENGINE)
    assert got == {"serving": serving_doc(ONE_ENGINE)}


def test_a_read_refused_for_no_capacity_says_a_copy_may_be_starting_and_how_to_release_it():
    """I1's residual race: a release that lands between the second describe and the read gets SageMaker's
    no-capacity refusal (zero-copies, from the classifier gpubox invoke uses; waking as recount names it), and that
    refusal fires the wake alarm. serving_fix says a copy may be starting again, which bills, and what releases it."""
    refused = classify(400, "ValidationError", "Endpoint gpubox-x has no capacity to process this request")
    for err in (refused, no_capacity_error(1)):

        def read(err: GpuboxError = err) -> NoReturn:
            raise err

        got = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=read)
        assert got["serving_error"] == err.code and err.code in {"zero-copies", "waking"}
        assert "may be starting again" in got["serving_fix"] and f"`gpubox stop -d {DEP}`" in got["serving_fix"]
        validate_doc("status", {**BASE, **got})
        # wake = "start" (P6's default) has no wake alarm: the same refusal wakes nothing, so there is no fix to give
        quiet = serving_part(True, DEP, **SERVING_NOW, describe_ic=lambda: STEADY, read=read, alarm=False)
        assert quiet == {"serving_error": err.code}


def test_the_status_schema_takes_the_serving_keys_and_pins_their_shape():
    for extra in (
        {"serving": serving_doc(ONE_ENGINE)},
        {"serving": LABEL},
        {"serving_error": "ModelError"},
        {"serving_error": "zero-copies", "serving_fix": "f"},
        {"serving_skipped": NOT_SERVING},
        {"serving_skipped": NOT_VLLM},
        {"serving_skipped": BUSY},
    ):
        validate_doc("status", {**BASE, **extra})
    for bad in (
        {"serving": {**LABEL, "ttft_s": {"mean": 1.0}}},
        {"serving": {"source": "x"}},
        {"serving": {**LABEL, "p99": {"now": 1.0}}},
        {"serving_skipped": "no copy up"},
        {"serving": {**LABEL, "ttft_s": {"mean": 1.0, "count": 0}}},
    ):
        with pytest.raises(SchemaError):
            validate_doc("status", {**BASE, **bad})


@pytest.fixture
def vllm_deployed(gpubox_home):
    """A finished vLLM chat deploy on disk (plan.json carries its contract), no AWS anywhere (the offline tier)."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    deployed(DEP, contract=catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    return DEP


def test_status_reads_serving_only_when_asked_and_a_down_deployment_has_no_copy(vllm_deployed):
    """Without --serving, status shows no serving key (it makes no InvokeEndpoint). With it, a deleted deployment's
    answer says no copy is serving, with no AWS call at all."""
    state.update_deployment(DEP, state="deleted")
    plain = status(DEP)
    assert not {"serving", "serving_error", "serving_skipped", "serving_fix"} & set(plain)
    asked = status(DEP, serving=True)
    assert asked == {**plain, "serving_skipped": NOT_SERVING}
    validate_doc("status", asked)


def test_status_serving_of_a_deployment_never_deployed_has_no_copy(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    doc = status(DEP, serving=True)
    assert (doc["state"], doc["serving_skipped"]) == ("initialized", NOT_SERVING) and "serving" not in doc
    assert deployed_family(DEP) is None  # nothing deployed: no contract, no engine


def test_the_engine_family_is_the_deployed_contracts(vllm_deployed):
    """What status --serving asks the family of: the last approved plan's contract, which stop and start carry
    forward, never gpubox.toml's."""
    assert deployed_family(DEP) == "vllm"
    tei = catalog.load().contract("embeddings", "tei", deployment=DEP).to_dict()
    state.atomic_write_json(state.plan_path(DEP), {"command": "stop", "requests": [], "contract": tei})  # carried
    assert deployed_family(DEP) == "tei"


def test_plain_status_prints_the_serving_line(capsys):
    """gpubox status --serving without --json: one line of gpubox's own after the state line, from the same keys."""
    from gpubox.cli.base import Globals
    from gpubox.cli.observe import _print_status

    base = {"v": 1, "deployment": DEP, "target": "sagemaker", "state": "initialized"}
    full = (
        "serving: time to first token 0.225 s (mean of 4), inter-token latency 0.015 s (mean of 400), 2 waiting, "
        f"KV cache 4.2% used; means since the copy started; from {SERVING_SOURCE}"
    )
    for extra, want in (
        ({"serving": serving_doc(ONE_ENGINE)}, full),
        ({"serving": LABEL}, f"serving: no samples yet; from {SERVING_SOURCE}"),
        ({"serving_skipped": NOT_SERVING}, "serving: not read: no copy serving"),
        ({"serving_error": "ModelError"}, "serving: the read failed (ModelError); status itself is unaffected"),
        ({"serving_error": "zero-copies", "serving_fix": "F"}, "serving: the read failed (zero-copies): F"),
        ({}, None),
    ):
        _print_status(Globals(), {**base, **extra})
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == f"{DEP}: initialized" and lines[1:] == ([want] if want else [])


def test_the_help_and_the_skill_say_when_the_read_is_skipped_and_that_a_racing_release_can_still_wake_a_copy():
    """No absolute "never wakes": the read is skipped unless a copy is serving, and a release racing it can still
    wake one. `gpubox --help`'s line for status names the request too (N6)."""
    from typer.main import get_command

    from gpubox.cli import app

    cmd = get_command(app).commands["status"]  # pyrefly: ignore[missing-attribute]  the root is a click Group
    flag = next(p for p in cmd.params if p.name == "serving")
    text = " ".join(str(getattr(flag, "help", "")).split())
    assert "skipped unless a copy is serving" in text and "can still wake one" in text and "never wakes" not in text
    assert "--serving" in (cmd.help or "").split("\n")[0]
    skill = pack()
    bullet = " ".join(
        next(p for p in skill.split("\n- ") if p.startswith("`gpubox status --dir <dir> --serving"))
        .split("\n\n")[0]
        .split()
    )
    assert "skipped unless a copy is serving" in bullet and "can still wake one" in bullet
    assert "never wakes" not in bullet and "serving_fix" in bullet


def test_past_idle_tail_waits_out_the_deployments_own_tail():
    from datetime import datetime, timedelta, timezone

    from gpubox.targets.sagemaker import status

    now = datetime(2026, 10, 24, 12, 0, tzinfo=timezone.utc)
    end = now - timedelta(minutes=30)
    assert status.tail_warnings(now, end, held=False, copies=1, floor=0) != []  # today's 10 min grace
    assert status.tail_warnings(now, end, held=False, copies=1, floor=0, grace=timedelta(hours=1)) == []


def test_the_grace_changes_only_with_idle_after_or_a_hold():  # review L1
    from datetime import timedelta

    from gpubox.targets.sagemaker import status
    from gpubox.targets.sagemaker.lifecycle import IDLE_ALARM_LAG_S, IDLE_TAIL_CPU

    assert status.grace_for({"instance_type": "ml.c6i.xlarge"}) == status.TAIL_MISSED_AFTER  # every deployment today
    # an idle_after's grace is that window plus the alarm lag; a hold's is the measured CPU tail (both from the source)
    assert status.grace_for({"instance_type": "ml.c6i.xlarge", "idle_after_s": 3600}) == timedelta(
        seconds=3600 + IDLE_ALARM_LAG_S
    )
    assert status.grace_for({"instance_type": "ml.c6i.xlarge", "hold_s": 10800}) == timedelta(
        seconds=IDLE_TAIL_CPU["to_zero_copies_s"]
    )
    assert status.grace_for({"hold_s": 10800}) == status.TAIL_MISSED_AFTER  # no type: no tail to wait out

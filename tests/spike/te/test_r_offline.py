"""Offline self-tests of spike R's helpers (tests/spike/te/r.py) and of the probe app's own parser, so the CPU run only
measures what SageMaker and the Ray image do with them. No mocks: the probe's stdlib-only code runs here for real
(read from its source, since ray isn't installed outside the image), and the record-reading functions run on what the
real run recorded (docs/spikes/te/r.json)."""

import ast
import json
import os
import sys
from pathlib import Path

import botocore.session
from botocore.exceptions import BotoCoreError, ClientError

from tests.spike.te import r

PROBE = Path(__file__).with_name("apps") / "probe" / "deployment.py"


def probe_stdlib_part() -> dict:
    """The probe's module-level stdlib imports, constants and functions (not the Serve deployment, which needs ray),
    executed from its source."""
    tree = ast.parse(PROBE.read_text(encoding="utf-8"))

    def stdlib(node: ast.Import | ast.ImportFrom) -> bool:
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
        return all(n.split(".")[0] in sys.stdlib_module_names for n in names)

    keep: list[ast.stmt] = [
        n
        for n in tree.body
        if (isinstance(n, (ast.Import, ast.ImportFrom)) and stdlib(n))
        or isinstance(n, ast.FunctionDef)
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))
    ]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(PROBE), "exec"), ns)  # noqa: S102  the probe's own code
    return ns


def test_a_call_is_never_retried():
    """botocore's `max_attempts` counts retries (1 is two attempts); RT sets the total to one attempt."""
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", os.devnull)
    bs.set_config_variable("credentials_file", os.devnull)
    client = bs.create_client(
        "sagemaker-runtime", region_name="us-east-1", config=r.RT, aws_access_key_id="x", aws_secret_access_key="y"
    )
    assert client.meta.config.retries == {"total_max_attempts": 1, "mode": "standard"}
    assert client.meta.config.read_timeout == 600


def test_the_probe_parses_r1s_form_into_the_expected_fields():
    body, ctype = r.multipart()
    assert probe_stdlib_part()["form_fields"](ctype, body) == r.expected_fields()
    assert b"\r" in r.WAV and b"\n" in r.WAV and len(r.WAV) == 10_240  # every byte value, lone CR and LF included


def test_the_probe_parses_nothing_from_a_body_that_isnt_multipart():
    assert probe_stdlib_part()["form_fields"]("application/json", b"{}") == []


def test_the_probe_reads_the_route_from_custom_attributes():
    route = probe_stdlib_part()["ROUTE_RE"]
    assert route.search("route=/slow").group(1) == "/slow"
    assert route.search("trace=1,route=/big").group(1) == "/big"
    assert route.search("a=b; route=/fail;c").group(1) == "/fail"
    assert route.search("xroute=/echo") is None


def test_multipart_passes_only_when_bytes_digest_type_and_fields_match():
    ok = {"same_bytes": True, "same_sha256": True, "same_content_type": True, "fields": r.expected_fields()}
    assert r.multipart_passes(ok)
    assert not r.multipart_passes({**ok, "same_sha256": False})
    assert not r.multipart_passes({**ok, "fields": r.expected_fields()[:1]})


def test_error_kind_keeps_the_containers_own_status():
    assert r.error_kind({"status": 424, "original_status": 0}) == "424/0"
    assert r.error_kind({"status": 424, "original_status": 504}) == "424/504"
    assert r.error_kind({"status": 503}) == "503"
    assert r.error_kind({"status": None, "error": "ReadTimeoutError"}) == "ReadTimeoutError"


def test_abandoned_reads_the_copys_counts():
    assert r.abandoned({"app_state": {"finished": 2, "cancelled": 0}}) == "ran-to-end"
    assert r.abandoned({"app_state": {"finished": 0, "cancelled": 2}}) == "cancelled"
    assert r.abandoned({"app_state": {"finished": 1, "cancelled": 1}}) == "mixed"
    assert r.abandoned({"app_state": {"status": 424}}) == "unknown"


def test_the_response_cap_drops_only_when_both_apis_failed_at_the_promise():
    def at(invoke: int | None, stream: int | None) -> dict:
        return {"invoke": {"status": invoke}, "stream": {"status": stream}}

    held = {r.PROMISE: at(200, 200), 7_000_000: at(424, 200)}
    assert r.response_cap(held) == {
        "largest_200": {"invoke": r.PROMISE, "stream": 7_000_000},
        "promise_held": True,
        "cap": r.PROMISE,
    }
    dropped = {1_000_000: at(200, 200), r.PROMISE: at(424, 424)}
    assert r.response_cap(dropped)["cap"] == 1_000_000
    cut = {r.PROMISE: {"invoke": {"status": 424}, "stream": {"status": 200, "error_at": "stream"}}}
    assert r.response_cap(cut) == {"largest_200": {"invoke": None, "stream": None}, "promise_held": False, "cap": None}


# ---- on the real run's record (docs/spikes/te/r.json) ----------------------------------------------------------------

RECORD = Path(__file__).resolve().parents[3] / "docs" / "spikes" / "te" / "r.json"


def record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def watches(rec: dict) -> dict:
    r2 = rec["r2"]
    return {
        "start": r2["start_errors"],
        "scale_out": r2["scale_out_errors"],
        "start_b58": r2["backend_58"]["start_errors"],
    }


def test_the_container_parsed_r1s_form_as_the_probe_does_here():
    """The fields the probe found in the container are the ones its own parser finds in the same form here: the
    body and its boundary reached the app unchanged (the digest says so too)."""
    r1 = record()["r1"]
    body, ctype = r.multipart()
    assert r1["fields"] == probe_stdlib_part()["form_fields"](ctype, body) == r.expected_fields()
    assert r1["sent_bytes"] == len(body) and r1["same_sha256"] and r1["same_content_type"]
    assert r.multipart_passes(r1)


def test_summarize_rebuilds_each_recorded_watch_from_its_timeline():
    for name, w in watches(record()).items():
        raw = {k: w[k] for k in ("t0_epoch", "copies_reached_s", "timeline")}
        again = r.summarize(raw)
        assert {k: again[k] for k in again} == {k: w[k] for k in again}, name


def test_the_loading_gap_is_the_constructor_time_left_after_in_service():
    rec = record()
    start = rec["r2"]["start_errors"]
    assert r.loading_gap(start, rec["ic"]["probe"]["in_service"]["epoch"]) == start["ready_after_in_service_s"]
    scale = rec["r2"]["scale_out_errors"]
    seen_at = scale["t0_epoch"] + scale["copies_reached_s"]
    gap = r.loading_gap(scale, seen_at, before=set(start["copies_seen"]))
    assert gap == scale["ready_after_in_service_s"] and len(gap) == 1  # only the scale-out's new copy


def test_error_kind_names_the_recorded_loading_answers():
    rec = record()
    kinds = {k for w in watches(rec).values() for k in w["first_errors"]}
    assert kinds == {"424/0", "424/504"}
    for w in watches(rec).values():
        for kind, e in w["first_errors"].items():
            assert r.error_kind(e) == kind


def test_decisions_match_the_raw_measurements():
    """Each decision line against the raw fields it comes from, read here directly (not through decisions()), and the
    outcome the results doc states for them."""
    rec = record()
    r1, r2, got = rec["r1"], rec["r2"], r.decisions(rec)
    b58 = r2["backend_58"]
    # R1: the app's digest, Content-Type and fields are the sent form's
    assert (r1["same_sha256"], r1["content_type_seen"] == r1["content_type_sent"]) == (True, True)
    assert got["multipart_passes"] is True
    # R2 (iii): every size, the promise included, came back 200 on both APIs
    sizes = {n: (s["invoke"]["status"], s["stream"]["status"]) for n, s in r2["sizes"].items()}
    assert sizes == dict.fromkeys(("6291456", "7000000", "20000000", "26000000"), (200, 200))
    assert "error_at" not in r2["sizes"]["26000000"]["stream"]
    assert got["response_cap"] == {
        "largest_200": {"invoke": 26_000_000, "stream": 26_000_000},
        "promise_held": True,
        "cap": r.PROMISE,
    }
    # R2 (i) and (ii)
    assert r2["one_part"]["parts"] == got["buffered_parts"] == 14
    assert (r2["slow_70s"]["stream"]["status"], r2["slow_70s"]["stream"]["s"] > 60) == (200, True)
    assert got["stream_past_60s"] is True
    assert {k: r2["slow_70s"]["app_state"][k] for k in ("finished", "cancelled")} == {"finished": 2, "cancelled": 0}
    assert {k: b58["slow_70s"]["app_state"][k] for k in ("finished", "cancelled")} == {"finished": 0, "cancelled": 2}
    assert got["abandoned"] == {"default_timeout": "ran-to-end", "backend_58": "cancelled"}
    # R2 (iv): the loading answers' statuses as botocore returned them
    first = next(iter(r2["start_errors"]["first_errors"].values()))
    first58 = next(iter(b58["start_errors"]["first_errors"].values()))
    assert (first["status"], first["original_status"], first58["status"], first58["original_status"]) == (
        424,
        0,
        424,
        504,
    )
    assert [a["kind"] for a in got["loading_answers"]] == ["424/0"]
    assert [a["kind"] for a in got["loading_answers_backend_58"]] == ["424/504"]
    assert (r2["scale_out_errors"]["non_200"], got["scale_out_errors"]) == (0, False)
    # InferenceId: the value sent is the one the app echoed
    assert r2["inference_id"]["echoed"] == r2["inference_id"]["sent"] is not None
    assert got["inference_id_reaches_container"] is True
    assert rec["decisions"] == got  # and the run recorded the same lines


def test_two_missing_inference_ids_are_not_a_match():
    assert not r.inference_id_reached({"sent": None, "echoed": None})
    assert not r.inference_id_reached({"sent": "gpubox-1", "echoed": None})
    assert r.inference_id_reached({"sent": "gpubox-1", "echoed": "gpubox-1"})


def test_the_recorded_model_errors_carry_what_task_8s_restore_reads():
    """Task 8's recorded_model_errors() rebuilds botocore's error dict from these fields."""
    for status, e in record()["r2"]["model_errors"].items():
        assert (e["status"], e["code"], e["original_status"]) == (424, "ModelError", int(status))
        assert e["has_log_stream_arn"] and "LogStreamArn" in e["response_keys"]
        assert json.loads(e["original_message"]) == {"error": f"probe failure {status}", "error_type": "probe"}


def test_part_sizes_and_a_stream_error_record():
    assert r.part_sizes([]) == {}
    assert r.part_sizes([343, 2048, 8192]) == {"min": 343, "max": 8192, "first": [343, 2048, 8192]}
    err = ClientError({"Error": {"Code": "ModelStreamError", "Message": "cut"}}, "InvokeEndpointWithResponseStream")
    assert r.stream_error(err)["code"] == "ModelStreamError"
    assert r.stream_error(BotoCoreError()) == {
        "error_at": "stream",
        "type": "BotoCoreError",
        "code": None,
        "detail": "An unspecified error occurred",
    }

"""Offline self-tests of spike V's helpers (tests/spike/te/v.py): the env it renders, the bodies it sends, how it reads
streams and logs, and the planted code of the R53 check, run here for real (python and an offline install into a
scratch venv), so the GPU run only measures what the container does with them."""

import base64
import email.parser
import email.policy
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from gpubox import engines
from tests.spike.te import v

NONCE = "n0nce42"
UV = shutil.which("uv") or "uv"


def test_vllm_env_renders_gpubox_settings():
    env = v.vllm_env("gpubox-m0tev-1", "org/m", {"SM_VLLM_RUNNER": "pooling"})
    assert env["SM_VLLM_MODEL"] == "/opt/ml/model"
    assert json.loads(env["SM_VLLM_SERVED_MODEL_NAME"]) == ["gpubox-m0tev-1", "org/m"]
    assert (env["SM_VLLM_MAX_MODEL_LEN"], env["SM_VLLM_GPU_MEMORY_UTILIZATION"]) == ("8192", "0.90")
    assert env["VLLM_NO_USAGE_STATS"] == env["DO_NOT_TRACK"] == env["HF_HUB_OFFLINE"] == "1"
    assert env["SM_VLLM_RUNNER"] == "pooling"
    # R53 extended: no auto-install; the pinned image's telemetry switch (r0.json) is off
    assert env["STANDARD_AUTO_INSTALL_REQ"] == "false"
    assert env[engines.VllmCaps.load().telemetry_opt_out] == "true"
    assert [k for k in env if k.startswith(("CUSTOM_", "SUPERVISOR_", "PROCESS_", "SAGEMAKER_"))] == []


def test_multipart_is_a_form_a_server_can_parse():
    body, ctype = v.multipart(
        {"model": "dep", "response_format": "json"}, ("speech.flac", b"\x00fLaC\x01", "audio/flac")
    )
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + ctype.encode() + b"\r\n\r\n" + body
    )
    parts = {p.get_param("name", header="content-disposition"): p for p in msg.iter_parts()}
    assert parts["model"].get_content() == "dep" and parts["response_format"].get_content() == "json"
    assert parts["file"].get_filename() == "speech.flac" and parts["file"].get_content() == b"\x00fLaC\x01"
    assert ctype.startswith("multipart/form-data; boundary=")


def test_sse_summary_counts_parts_that_split_an_event():
    parts = [b'data: {"a":1}\n\n', b'data: {"b"', b":2}\n\n", b"data: [DONE]\n\n"]
    assert v.sse_summary(parts) == {"parts": 4, "parts_not_ending_on_event": 1, "events": 3, "done": True}
    assert v.sse_summary([])["done"] is False


def test_container_status_is_the_model_containers_own():
    assert v.container_status({"status": 424, "original_status": 404}) == 404
    assert v.container_status({"status": 200}) == 200
    assert v.container_status({"status": None, "error": "ReadTimeoutError"}) is None


def test_vllm_stats_reads_the_engine_log_line():
    line = (
        "(APIServer pid=1) INFO 10-14 12:00:00 [loggers.py:259] Engine 000: Avg prompt throughput: 12.5 tokens/s, "
        "Avg generation throughput: 3071.2 tokens/s, Running: 32 reqs, Waiting: 4 reqs, GPU KV cache usage: 81.0%, "
        "Prefix cache hit rate: 0.0%"
    )
    assert v.vllm_stats([{"timestamp": 1000, "message": line}, {"timestamp": 2, "message": "other"}]) == [
        {"t": 1000, "running": 32, "waiting": 4, "gen_tok_s": 3071.2}
    ]


def test_foreign_finds_canaries_and_container_internals():
    assert v.foreign('{"choices":[{"text":"hi"}]}', ["gpubox-canary-1"]) == []
    hits = v.foreign(
        '{"x":"gpubox-canary-1 /opt/ml/model AWS_REGION arn:aws:iam::<account-id>:role/r"}', ["gpubox-canary-1"]
    )
    assert hits == ["gpubox-canary-1", "/opt/ml", "AWS_", "arn:aws"]


def test_capacity_failure_matches_sagemakers_reasons():
    assert v.capacity_failure(
        "endpoint failed: Unable to provision requested ML compute capacity due to InsufficientInstanceCapacity error"
    )
    assert not v.capacity_failure("endpoint failed: The primary container for production variant failed the ping")


def test_cost_is_minutes_times_the_rate():
    assert v.cost_usd(3600, 1.1267) == 1.13
    assert v.cost_usd(90 * 60, 1.1267) == 1.69


def test_blobs_clean_refuses_an_account_id_inside_a_payload():
    ok = base64.b64encode(b'data: {"created":1791750581}\n\n').decode()
    bad = base64.b64encode(b"arn:aws:sagemaker:us-east-1:123456789012:endpoint/x").decode()
    assert v.blobs_clean([ok])
    assert not v.blobs_clean([ok, bad])


def test_marks_reads_what_the_planted_code_and_the_installer_log():
    lines = [
        f"GPUBOX-R53 nonce={NONCE} model.py ran pid=7",
        f'GPUBOX-R53 nonce={NONCE} inventory {{"dirs": {{"/srv": []}}, "entry_points": {{}}}}',
        f"GPUBOX-R53 nonce={NONCE} requirements.txt was installed: a .pth from requirements/ ran pid=8",
        "INFO Installing dependencies from /opt/ml/model/requirements.txt ...",
        "INFO Dependency installation completed successfully",
        "GPUBOX-R53 nonce=other model.py ran pid=1",
    ]
    m = v.marks([{"message": x} for x in lines], NONCE)
    assert (m["model_py"], m["pth"], m["install_started"], m["install_done"], m["install_failed"]) == (1, 1, 1, 1, 0)
    assert m["inventory"] == {"dirs": {"/srv": []}, "entry_points": {}}
    assert v.marks([{"message": "INFO Automatic requirements installation disabled"}], NONCE)["install_disabled"] == 1


def test_the_planted_model_py_only_writes_its_mark(tmp_path):
    files = v.planted(NONCE)
    script = tmp_path / "model.py"
    script.write_bytes(files["model.py"])
    r = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert r.returncode == 0 and r.stdout == "", r
    m = v.marks([{"message": line} for line in r.stderr.splitlines()], NONCE)
    assert m["model_py"] == 1
    assert set(m["inventory"]) == {"VLLM_PLUGINS", "dirs", "entry_points", "gpu", "python", "uid"}
    assert set(m["inventory"]["dirs"]) == set(v.EMPTY_DIR_CANDIDATES) | {"/opt/ml", "/opt/ml/model"}


def _venv(tmp_path: Path, env: dict) -> Path:
    subprocess.run([UV, "venv", "-q", str(tmp_path / "venv")], check=True, env=env, timeout=120)
    return tmp_path / "venv" / "bin" / "python"


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_the_planted_requirements_install_offline_and_leave_a_mark(tmp_path):
    """What the hosting library runs (dependency_manager.install_requirements: `uv pip install --python <py> -r
    <dir>/requirements.txt --find-links <dir>/requirements`), offline: the wheel installs and its .pth writes the mark
    at the next interpreter start."""
    model = tmp_path / "model"
    for rel, data in v.planted(NONCE).items():
        (model / rel).parent.mkdir(parents=True, exist_ok=True)
        (model / rel).write_bytes(data)
    env = {**os.environ, "UV_OFFLINE": "1", "UV_CACHE_DIR": str(tmp_path / "uv-cache"), "UV_NO_CONFIG": "1"}
    python = _venv(tmp_path, env)
    cmd = [UV, "pip", "install", "--python", str(python), "-r", str(model / "requirements.txt")]
    r = subprocess.run(
        [*cmd, "--find-links", str(model / "requirements")], capture_output=True, text=True, env=env, timeout=120
    )
    assert r.returncode == 0, r.stderr
    after = subprocess.run([str(python), "-c", "pass"], capture_output=True, text=True, timeout=60)
    # at least once: site runs a .pth once per site-packages path, and a venv's lib64 symlink is a second one
    assert v.marks([{"message": line} for line in after.stderr.splitlines()], NONCE)["pth"] >= 1
    assert after.stdout == ""


def test_the_planted_requirements_install_offline_with_pip_too(tmp_path):
    """The library's fallback when uv isn't on PATH: `<python> -m pip install -r ... --find-links ...`."""
    model = tmp_path / "model"
    for rel, data in v.planted(NONCE).items():
        (model / rel).parent.mkdir(parents=True, exist_ok=True)
        (model / rel).write_bytes(data)
    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / "venv")], check=True, timeout=300)
    python = tmp_path / "venv" / "bin" / "python"
    env = {**os.environ, "PIP_NO_INPUT": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_CONFIG_FILE": os.devnull}
    cmd = [str(python), "-m", "pip", "install", "-q", "-r", str(model / "requirements.txt")]
    r = subprocess.run(
        [*cmd, "--find-links", str(model / "requirements")], capture_output=True, text=True, env=env, timeout=300
    )
    assert r.returncode == 0, r.stderr
    after = subprocess.run([str(python), "-c", "pass"], capture_output=True, text=True, timeout=60)
    assert v.marks([{"message": line} for line in after.stderr.splitlines()], NONCE)["pth"] >= 1


def test_the_planted_wheel_is_a_valid_wheel():
    name, data = next((k, d) for k, d in v.planted(NONCE).items() if k.endswith(".whl"))
    assert name == "requirements/gpubox_r53_mark-0.0.1-py3-none-any.whl"
    path = Path(name)
    with zipfile.ZipFile(__import__("io").BytesIO(data)) as z:
        names = set(z.namelist())
        record = z.read("gpubox_r53_mark-0.0.1.dist-info/RECORD").decode().splitlines()
    assert names == {
        "gpubox_r53_mark.pth",
        "gpubox_r53_mark-0.0.1.dist-info/METADATA",
        "gpubox_r53_mark-0.0.1.dist-info/WHEEL",
        "gpubox_r53_mark-0.0.1.dist-info/RECORD",
    }
    assert sorted(r.split(",")[0] for r in record) == sorted(names)
    assert path.suffix == ".whl"


# ---- reading what AWS answers, on what the real runs recorded ----------------------------------------------------


def test_body_text_reads_a_real_body_whole_past_run_1s_20000_character_cut():
    """A real response body as it arrived: the 68 HTTP chunks of run 1's chat stream (v-stream-raw.json `ok`, 23 725
    bytes). All of it comes back, its last event included; only what is stored is cut (`clip`)."""
    from tests.spike.te import test_v_engines_gpu as gpu

    chunks = [base64.b64decode(c) for c in json.loads(gpu.RAW.read_text(encoding="utf-8"))["ok"]]  # 32 KB
    body = v.body_text(chunks)
    assert len(body) > 20000 and body.count(":event-type") == len(chunks) == 68
    assert "data: [DONE]" in body[20000:]  # the stream's end lies past run 1's cut
    r = {"status": 200, "s": 0.1, "body": body}
    assert v.clip(r) == {"status": 200, "s": 0.1, "body": body[:2000]} and r["body"] == body


def test_error_record_keeps_a_model_errors_fields_but_never_the_log_stream_arn():
    """Run 1's 424 for an unknown served name (v.json a.served_names_gpt4o), as botocore parsed it: rebuilt from the
    record's own keys and fields, its LogStreamArn redacted (the record keeps only that one came back)."""
    from tests.spike.te import test_v_engines_gpu as gpu

    rec = json.loads(gpu.OUT.read_text(encoding="utf-8"))["a"]["served_names_gpt4o"]
    resp = {
        "Error": {"Code": rec["code"], "Message": rec["message"]},
        "Message": rec["message"],
        "OriginalStatusCode": rec["original_status"],
        "OriginalMessage": rec["original_message"],
        "LogStreamArn": "<log-stream-arn>",
        "ResponseMetadata": {"HTTPStatusCode": rec["status"]},
    }
    assert sorted(resp) == rec["response_keys"]
    got = v.error_record(resp)
    assert got == {k: val for k, val in rec.items() if k != "s"}
    assert (got["code"], got["original_status"], got["has_log_stream_arn"]) == ("ModelError", 404, True)
    assert "<log-stream-arn>" not in json.dumps(got)
    assert v.clip(got) == got  # a record without a body is stored as it is


# Real IC log lines: a container's start then SageMaker's health checks (docs/spikes/ds/c.json `log_head`), and the
# gpubox r53 copy's start (v.json r53.gpubox.log_lines). No raw FilterLogEvents page was recorded, so the pages hold
# these events as FilterLogEvents can return them: a first page empty but with a next token (run 3's TEI log head came
# back empty from reading only that one), then the rest. Events are trimmed to what the readers read.
DS_HEAD = [
    "byoc server: argv=['/opt/byoc/server.py', 'serve'] uid=0 port=8080",
    '169.254.178.30 - - [12/Oct/2026 09:48:22] "GET /ping HTTP/1.1" 200 -',
    '169.254.178.30 - - [12/Oct/2026 09:48:27] "GET /ping HTTP/1.1" 200 -',
]
R53_HEAD = [
    (
        "[INFO] model_hosting_container_standards.supervisor.scripts.standard_supervisor - standard_supervisor.py:161: "
        "Automatic requirements installation disabled"
    ),
    "(APIServer pid=56) GPUBOX-R53 nonce=6ac6dabc model.py ran pid=56",
    "(APIServer pid=56) INFO 10-14 03:54:27 [entry.py:139] Starting vLLM server on http://0.0.0.0:8080",
    "(APIServer pid=56) INFO:     Application startup complete.",
]


def _events(lines: list[str]) -> list[dict]:
    return [{"message": m} for m in lines]


def test_page_events_reads_past_an_empty_page_and_stops_at_the_limit():
    pages = [{"events": []}, {"events": _events(DS_HEAD)}, {"events": _events(R53_HEAD)}]
    assert [e["message"] for e in v.page_events(pages, 100)] == DS_HEAD + R53_HEAD
    rest = iter(pages)
    assert [e["message"] for e in v.page_events(rest, 2)] == DS_HEAD[:2]
    assert next(rest) == pages[2]  # the page past the limit is never asked for (each page is a FilterLogEvents call)


def test_head_lines_leaves_out_the_health_checks():
    events = _events(DS_HEAD + R53_HEAD)
    assert v.head_lines(events, 60) == [DS_HEAD[0], *R53_HEAD]
    assert v.head_lines(events, 2) == [DS_HEAD[0], R53_HEAD[0]]
    assert any("Starting vLLM server" in line for line in v.head_lines(events, 60))


def test_wanted_sections_reads_the_rerun_list():
    every = ("a", "a2", "r53", "b", "b2", "c", "c_r53", "d")
    assert v.wanted_sections("", every) == every
    assert v.wanted_sections("b, b2,d", every) == ("b", "b2", "d")
    with pytest.raises(ValueError, match="unknown sections: zz"):
        v.wanted_sections("b,zz", every)


def test_union_observed_merges_two_runs():
    one = {"namespaces": {"AWS/SageMaker": {"Invocations": ["EndpointName"]}}, "series": 1}
    two = {"namespaces": {"AWS/SageMaker": {"ModelLatency": ["EndpointName"]}, "/aws/x": {"m": ["A"]}}, "series": 2}
    assert v.union_observed([one, two]) == {
        "namespaces": {
            "/aws/x": {"m": ["A"]},
            "AWS/SageMaker": {"Invocations": ["EndpointName"], "ModelLatency": ["EndpointName"]},
        },
        "series": 3,
    }


def test_a_rerun_keeps_the_other_sections_and_moves_the_first_run_into_runs(tmp_path):
    from tests.spike.te import test_v_engines_gpu as gpu

    first = {
        "status": "failed",
        "name": "gpubox-m0tev-1",
        "started": "2026-10-14T03:12:00+00:00",
        "endpoint_minutes": 67.0,
        "cost_usd": 1.26,
        "leftovers": [],
        "observability": {"namespaces": {}, "series": 0},
        "failed_checks": ["b: x"],
        "a": {"decode": {"c1_tok_s": 139.3}},
        "b": {"error": "JSONDecodeError"},
        "always_on": {"generate": {}},
        "staged": {"chat": "s3://<bucket>/w/"},
    }
    out = tmp_path / "v.json"
    out.write_text(json.dumps(first), encoding="utf-8")
    merged = gpu.prior_result(("b", "d"), out)
    assert merged["a"] == first["a"] and merged["always_on"] == first["always_on"]
    assert merged["b"] == first["b"]  # a rerun section stays until the new run has a result (run 4)
    assert "failed_checks" not in merged and "status" not in merged
    assert merged["runs"] == [
        {
            "name": "gpubox-m0tev-1",
            "started": "2026-10-14T03:12:00+00:00",
            "endpoint_minutes": 67.0,
            "cost_usd": 1.26,
            "leftovers": [],
            "status": "failed",
            "sections": ["a", "b"],
            "observability": {"namespaces": {}, "series": 0},
        }
    ]
    assert gpu.prior_result(gpu.SECTIONS, out) == {"runs": []}
    assert gpu.prior_result(("b",), tmp_path / "none.json") == {"runs": []}


def test_cosine_and_the_cohere_v2_embed_vectors():
    assert v.cosine([1.0, 0.0], [2.0, 0.0]) == 1.0 and v.cosine([1.0, 0.0], [0.0, 3.0]) == 0.0
    body = json.dumps({"id": "e", "embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]]}, "texts": ["a", "b"]})
    assert v.v2_vectors(body) == [[0.1, 0.2], [0.3, 0.4]]
    assert v.v2_vectors('{"error": {"code": 400}}') == []


# ---- the section harness: IC names, live ICs, verdicts (no AWS: each section runs up to its first AWS call) ----


def test_every_ic_the_run_creates_has_its_own_name():
    """Run 1's bug: every IC reused the run's name, so a failed section's IC blocked the next create and all ICs shared
    one CloudWatch log group. Every section (and its fallback) and every planted copy names its IC from IC_SUFFIXES
    (Ctx.serve and r53_ic look the key up): with each placement retry, no two names are the same, and each fits
    SageMaker's 63 characters."""
    from tests.spike import sm
    from tests.spike.te import test_v_engines_gpu as gpu

    keys = {k for k in gpu.SECTIONS if k != "r53"} | {"a2_fallback"} | {f"r53_{role}" for role in gpu.R53_ROLES}
    assert set(gpu.IC_SUFFIXES) == keys
    run = sm.Run(run_id="m0tev-c79a6d", session=None)  # run 1's id
    names = [run.name(sm.attempt_suffix(s, n)) for s in gpu.IC_SUFFIXES.values() for n in range(4)]
    assert len(names) == len(set(names)) and all(len(n) <= 63 for n in names)


def test_live_ics_are_counted_by_position_so_a_reused_name_still_counts():
    created = [
        ("model", "m"),
        ("inference-component", "gpubox-x"),
        ("endpoint", "e"),
        ("inference-component", "gpubox-x"),
        ("inference-component", "gpubox-x-p1"),
    ]
    assert v.created_since(created, 2) == ["gpubox-x", "gpubox-x-p1"]
    assert v.created_since(created, 5) == []


def test_call_kind_tells_a_refusal_from_a_body_that_did_not_validate():
    assert [v.call_kind(s) for s in (200, 400, 422, 404, 405, 500, None)] == [
        "answered",
        "invalid",
        "invalid",
        "refused",
        "refused",
        "refused",
        "none",
    ]


def _call(path_body: dict, status: int, response: str = "", foreign: list | None = None) -> dict:
    return {"body": path_body, "container_status": status, "response": response, "foreign": foreign or []}


GENERATE = {  # run 1's always_on.generate, trimmed to what d2_verdict reads
    "calls": {
        "/is_scaling_elastic_ep": [_call({}, 200, '{"is_scaling_elastic_ep":false}')],
        "/ping": [_call({}, 200)],
        "/generative_scoring": [_call({"query": "q"}, 200)],
        "/v1/chat/completions/batch": [_call({"messages": [[]]}, 200)],
        "/v1/messages/count_tokens": [_call({"messages": []}, 200, '{"input_tokens":10}')],
        "/scale_elastic_ep": [
            _call({"new_data_parallel_size": 1, "drain_timeout": 5}, 200),
            _call({"new_data_parallel_size": 2, "drain_timeout": 5}, 500, "Scale failed"),
        ],
    },
    "chat_after": {"status": 200, "s": 0.44},
    "before": {"starts": 4, "instances": 1},
    "after": {"starts": 4, "instances": 1},
}
POOLING = {  # run 3's always_on.pooling: the only /v2/embed call had an input_type the model doesn't have
    "calls": {
        "/v2/embed": [_call({"input_type": "search_document"}, 400, "Unsupported input_type 'search_document'")],
        "/ping": [_call({}, 200)],
    },
    "chat_after": {"status": 200, "s": 0.32},
    "before": {"starts": 2, "instances": 1},
    "after": {"starts": 2, "instances": 1},
}


def test_d2_verdict_passes_run_1s_generate_calls():
    from tests.spike.te import test_v_engines_gpu as gpu

    assert gpu.d2_verdict(GENERATE) == {"pass": True, "problems": [], "unvetted": []}


def test_d2_verdict_does_not_count_a_call_whose_body_did_not_validate():
    """Run 3's pooling verdict said pass with no well-formed /v2/embed call at all."""
    from tests.spike.te import test_v_engines_gpu as gpu

    assert gpu.d2_verdict(POOLING) == {"pass": False, "problems": [], "unvetted": ["/v2/embed"]}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            lambda d: d["calls"]["/scale_elastic_ep"][1].update(container_status=200),
            "accepted new_data_parallel_size=2",
        ),
        (lambda d: d["calls"]["/ping"][0].update(foreign=["gpubox-canary-1"]), "returned ['gpubox-canary-1']"),
        (
            lambda d: d["calls"]["/is_scaling_elastic_ep"][0].update(response='{"is_scaling_elastic_ep":true}'),
            "is true",
        ),
        (lambda d: d.update(chat_after={"status": 424, "s": 0.3}), "chat after the calls"),
        (lambda d: d["after"].update(starts=6), "restart"),
        (lambda d: d["after"].update(instances=0), "instance count changed"),
    ],
)
def test_d2_verdict_fails_on_each_of_r35s_conditions(change, problem):
    from tests.spike.te import test_v_engines_gpu as gpu

    d = json.loads(json.dumps(GENERATE))
    change(d)
    got = gpu.d2_verdict(d)
    assert got["pass"] is False and any(problem in p for p in got["problems"]), got
    assert gpu.d2_verdict({**GENERATE, "calls": {}})["pass"] is False  # nothing called: nothing vetted


R53 = {  # run 1's r53 marks and envs, trimmed to what r53_verdict reads
    "ctrl": {
        "marks": {"model_py": 1, "pth": 16, "install_started": 0, "install_disabled": 0},
        "state": {"status": "InService"},
    },
    "gpubox": {
        "marks": {"model_py": 1, "pth": 0, "install_started": 0, "install_disabled": 1},
        "state": {"status": "InService"},
    },
    "empty": {"marks": {"model_py": 0, "pth": 0, "install_started": 0, "install_disabled": 1}, "chat": {"status": 200}},
    "envs": {"empty": ["SAGEMAKER_MODEL_PATH", "STANDARD_AUTO_INSTALL_REQ"]},
    "empty_dir": "/srv",
    "empty_dir_exists": True,
}


def test_r53_verdict_on_run_1s_marks_says_exactly_what_was_shown():
    from tests.spike.te import test_v_engines_gpu as gpu

    got = gpu.r53_verdict(R53)
    assert got["marks_work"] == {"model_py": True, "requirements": True}
    assert got["requirements_blocked_by_STANDARD_AUTO_INSTALL_REQ_false"] is True
    assert got["model_py_runs_with_gpubox_settings"] is True
    assert got["model_py_stopped_by_SAGEMAKER_MODEL_PATH"] is True
    # the empty-dir copy also had STANDARD_AUTO_INSTALL_REQ=false, so it shows nothing about requirements on its own
    assert got["empty_copy_also_sets_STANDARD_AUTO_INSTALL_REQ_false"] is True
    assert got["empty_model_path"] == {"dir": "/srv", "dir_exists_and_empty": True, "nothing_ran": True, "serves": True}
    moved = json.loads(json.dumps(R53))
    moved["empty"]["marks"]["model_py"] = 1
    assert gpu.r53_verdict(moved)["model_py_stopped_by_SAGEMAKER_MODEL_PATH"] is False


def test_the_recorded_verdicts_are_what_the_code_computes_from_the_recorded_calls():
    """v.json's verdicts were recomputed with these functions in fix round 1 (`hand_edited`); they must stay in step."""
    from tests.spike.te import test_v_engines_gpu as gpu

    rec = json.loads(gpu.OUT.read_text(encoding="utf-8"))  # tens of KB
    aon = rec["always_on"]
    assert gpu.d2_verdict(aon["generate"]) == aon["generate_verdict"]
    assert gpu.d2_verdict(aon["pooling"]) == aon["pooling_verdict"]
    assert gpu.r53_verdict(rec["r53"]) == rec["r53"]["verdict"]


def test_a_rerun_result_replaces_the_old_evidence_only_when_it_has_one():
    """Run 4 hit capacity before (b) ran, and the old harness had already dropped run 3's (b)."""
    from tests.spike.te import test_v_engines_gpu as gpu

    result: dict = {"b": {"embeddings": {"dims": 1024}}}
    gpu.keep(result, "b", {"error": "RuntimeError: endpoint failed: InsufficientInstanceCapacity", "section_s": 1.0})
    assert result["b"] == {"embeddings": {"dims": 1024}}
    assert result["rerun_errors"]["b"]["error"].startswith("RuntimeError")
    gpu.keep(result, "b", {"embeddings": {"dims": 1024}, "v2_embed_query": {"status": 200}})
    assert result["b"]["v2_embed_query"] == {"status": 200}
    fresh: dict = {}
    gpu.keep(fresh, "c", {"error": "x"})  # nothing earlier: the error is the section's evidence
    assert fresh == {"c": {"error": "x"}}


def test_raw_fixture_keeps_a_cut_only_when_the_stream_was_cut():
    ok, cut = ["b2s="], ["Y3V0", "dA=="]
    drained = {"ended": "complete", "cut_at_s": 0.31, "chunks": 7162, "bytes": 2519175, "done_seen": True, "s": 52.92}
    got = v.raw_fixture(ok, cut, drained)
    assert got["ok"] == ok and got["cut"] == []
    assert "drained" in got["cut_note"] and "0.31" in got["cut_note"] and "52.92" in got["cut_note"]
    broken = {**drained, "ended": "ProtocolError", "done_seen": False}
    assert v.raw_fixture(ok, cut, broken) == {"ok": ok, "cut": cut}


def test_a_failed_rerun_section_is_a_failed_check_even_when_the_old_evidence_stays():
    from tests.spike.te import test_v_engines_gpu as gpu

    result = {"rerun_errors": {"b2": {"error": "RuntimeError: IC failed"}}}
    assert "b2 (rerun): RuntimeError: IC failed" in gpu.failed_checks(result)


def test_r53_renders_its_three_copies_as_run_1_recorded_them():
    """check_r53's copies, against run 1's r53 in v.json (the dirs the planted model.py listed in the container, each copy's env
    keys): the control lacks STANDARD_AUTO_INSTALL_REQ, gpubox's copy is gpubox's env, and only the empty-dir copy sets
    SAGEMAKER_MODEL_PATH, at the empty dir the planted code saw."""
    from tests.spike.te import test_v_engines_gpu as gpu

    r53 = json.loads(gpu.OUT.read_text(encoding="utf-8"))["r53"]  # v.json: tens of KB
    assert v.pick_empty_dir(r53["dirs_seen"]) == (r53["empty_dir"], r53["empty_dir_exists"]) == ("/srv", True)
    base = v.vllm_env("gpubox-m0tev-c79a6d", gpu.CHAT_MODEL[0])
    envs = {role: gpu.r53_env(role, base, "/srv") for role in gpu.R53_ROLES}
    assert {role: sorted(env) for role, env in envs.items()} == r53["envs"]
    assert envs["gpubox"] == base and base["STANDARD_AUTO_INSTALL_REQ"] == "false"
    assert envs["empty"] == {**base, "SAGEMAKER_MODEL_PATH": "/srv"}
    no_candidate = {d: r53["dirs_seen"][d] for d in ("/opt/ml", "/opt/ml/model")}  # the listed dirs that aren't one
    assert v.pick_empty_dir(no_candidate) == (v.ABSENT_DIR, False)
    with pytest.raises(ValueError, match="empty"):
        gpu.r53_env("empty", base)  # no empty dir: no copy

"""The Ray contract runtime's request path (study 6.2), served in process as a real Starlette app: routing, the
allowlist, the checks before the model runs, error bodies per family, honest loading and the reply cap."""

import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from gpubox.contracts import catalog
from gpubox.serve_runtime import stamp
from gpubox.serve_runtime.ingress import MAX_BODY, Reply, Runtime


def app_dir(tmp_path: Path, task: str = "text-classification", extra: tuple[str, ...] = ()) -> Path:
    """An app folder as init writes it (Task 15): its contract.json. The request schemas are the runtime's own
    (validate.ROOT, app/gpubox_serve/schemas/ in a Ray app), never a folder the app names."""
    contract = catalog.load().contract(task, "ray", deployment="dep-1a2b3c", extra_routes=extra)
    (tmp_path / "contract.json").write_text(json.dumps(contract.to_dict()))
    return tmp_path


def client(rt: Runtime) -> TestClient:
    return TestClient(Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])]))


OPEN: list[Runtime] = []


def make(app: Path, **kw) -> Runtime:
    """Runtime.from_app, closed when the test ends (`closed`): no model thread outlives its test."""
    runtime = Runtime.from_app(app, **kw)
    OPEN.append(runtime)
    return runtime


@pytest.fixture(autouse=True)
def closed():
    yield
    while OPEN:
        OPEN.pop().close()


def classify(model, call):
    if call.doc["inputs"] == "boom":
        raise ValueError("the model broke")
    if call.doc["inputs"] == "gpu":
        raise torch_cuda_failure()
    if call.doc["inputs"] == "huge":
        return Reply(b"x" * (MAX_BODY + 1), "application/octet-stream")
    return [{"label": model["label"], "score": 0.9}]


@pytest.fixture
def rt(tmp_path):
    return make(app_dir(tmp_path), load=lambda _weights: {"label": "POSITIVE"}, predict=classify)


def test_the_route_comes_from_the_path_the_attributes_or_the_primary(rt):
    c = client(rt)
    attrs = {"x-amzn-sagemaker-custom-attributes": "route=/pipeline/text-classification,trace=1"}
    assert c.post("/invocations", json={"inputs": "hi"}, headers=attrs).json() == [{"label": "POSITIVE", "score": 0.9}]
    assert c.post("/invocations", json={"inputs": "hi"}).status_code == 200  # no route: the primary
    assert c.post("/pipeline/text-classification", json={"inputs": "hi"}).status_code == 200
    alias = {"x-amzn-sagemaker-custom-attributes": "route=/predict"}
    assert c.post("/invocations", json={"inputs": "hi"}, headers=alias).status_code == 200  # the alias


def test_the_allowlist_and_bad_paths(rt):
    c = client(rt)
    r = c.post("/pipeline/fill-mask", json={"inputs": "x"})
    assert r.status_code == 404 and r.json()["error_type"] == "unknown-route" and "/predict" in r.json()["error"]
    bad = c.post("/invocations", json={}, headers={"x-amzn-sagemaker-custom-attributes": "route=/a/../predict"})
    assert bad.status_code == 400 and bad.json()["error_type"] == "bad-route"


def test_the_path_is_decoded_once_as_it_was_sent(rt):
    """The allowlist compares the path as sent (the ASGI raw_path), percent-decoded once (routes.normalize), as the
    proxy does: a doubly encoded path is another path, even where a server decodes it twice."""
    c = client(rt)
    assert c.post("/pipeline/text%2Dclassification", json={"inputs": "hi"}).status_code == 200
    twice = c.post("/pipeline/text%252Dclassification", json={"inputs": "hi"})
    assert twice.status_code == 404 and "/pipeline/text%2Dclassification isn't a route" in twice.json()["error"]


def test_a_proxy_only_route_is_never_served(tmp_path):
    """A proxy-only route is gpubox ui's to translate (D1), never the app's: the runtime treats it as unknown."""
    contract = catalog.load().contract("text-classification", "ray", deployment="d")
    extra = replace(contract.primary, path="/v1/translated", proxy_only=True)
    doc = replace(contract, routes=(*contract.routes, extra)).to_dict()
    (tmp_path / "contract.json").write_text(json.dumps(doc))
    rt = make(tmp_path, load=lambda _weights: {"label": "P"}, predict=classify)
    r = client(rt).post("/v1/translated", json={"inputs": "hi"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown-route"
    listed = r.json()["error"]["message"].split("its routes: ", 1)[1].split(", ")
    assert listed == ["/pipeline/text-classification", "/predict"]


def test_checks_before_the_model_runs(rt):
    c = client(rt)
    assert c.post("/predict", content=b"x" * (MAX_BODY + 1)).status_code == 413
    assert c.post("/predict", content=b"hi", headers={"content-type": "text/plain"}).status_code == 415
    nope = c.post("/predict", content=b"{nope", headers={"content-type": "application/json"})
    assert nope.json()["error_type"] == "bad-json"
    invalid = c.post("/predict", json={"inputs": 3})
    assert invalid.status_code == 400 and invalid.json()["error_type"] == "invalid-request"
    many = c.post("/predict", json={"inputs": ["x"] * 33})  # the HF spec takes one string: an array is invalid
    assert many.status_code == 400 and many.json()["error_type"] == "invalid-request"
    long = c.post("/predict", json={"inputs": "x" * 20_001})
    assert long.status_code == 400 and long.json()["error_type"] == "input-too-long"


def test_a_body_over_the_cap_is_refused_however_it_is_sent(rt):
    """A declared Content-Length over the cap is refused before a byte is read; a chunked body as soon as it
    passes the cap, so neither is ever held whole."""

    def chunks():
        for _ in range(7):
            yield b" " * 1_000_000

    r = client(rt).post("/predict", content=chunks(), headers={"content-type": "application/json"})
    assert (r.status_code, r.json()["error_type"]) == (413, "body-too-large")
    assert "6291456" in r.json()["error"]


def test_model_failures_say_why_and_a_lost_gpu_fails_health(rt):
    c = client(rt)
    broke = c.post("/predict", json={"inputs": "boom"})
    assert broke.status_code == 500 and "the model broke" in broke.json()["error"]
    rt.check_health()
    assert c.post("/predict", json={"inputs": "huge"}).json()["error_type"] == "response-too-large"
    pytest.importorskip("torch")  # the lost GPU is torch's error (torch_cuda_failure)
    c.post("/predict", json={"inputs": "gpu"})
    with pytest.raises(RuntimeError, match="CUDA error"):
        rt.check_health()


def test_a_load_that_fails_answers_every_route_with_its_cause(tmp_path):
    def load(weights):
        raise FileNotFoundError(f"no weights in {weights!r}")

    rt = make(
        app_dir(tmp_path), load=load, predict=classify, weights="/opt/ml/w", restart_after_s=0, state_dir=str(tmp_path)
    )
    r = client(rt).post("/predict", json={"inputs": "hi"})
    assert r.status_code == 500 and r.headers["x-should-retry"] == "false"
    assert r.json()["error_type"] == "load-failed" and "/opt/ml/w" in r.json()["error"]
    assert rt.loaded is not None and rt.loaded.attempts == 1  # a missing file is permanent: no retry
    rt.check_health()  # and no restart: it would fail again


def test_a_load_is_retried_and_a_retryable_failure_restarts_the_replica_at_most_twice(tmp_path):
    from gpubox.serve_runtime.loading import Loaded, PermanentLoadError

    tries = []

    def flaky(weights):
        tries.append(weights)
        if len(tries) < 3:
            raise RuntimeError("CUDA driver initialization failed")
        return "model"

    ok = Loaded(flaky, "w", backoff_s=(0.01,), state_dir=str(tmp_path))
    assert (ok.model, ok.error, ok.attempts) == ("model", None, 3)

    def unsupported(weights):
        raise PermanentLoadError("no config.json in /opt/ml/model")

    final = Loaded(unsupported, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
    assert final.attempts == 1 and not final.retryable and "config.json" in str(final.error)
    final.check_health()

    def broken(weights):
        raise RuntimeError("out of memory")

    Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=60, state_dir=str(tmp_path)).check_health()  # not yet
    for n in (1, 2):
        sick = Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
        assert sick.attempts == 3 and sick.retryable
        for _ in range(3):  # it keeps failing until Serve replaces the replica, counted once
            with pytest.raises(RuntimeError, match=f"restart {n} of 2"):
                sick.check_health()
    capped = Loaded(broken, "w", backoff_s=(0.01,), restart_after_s=0, state_dir=str(tmp_path))
    capped.check_health()  # past the cap the cause stays the answer: never a crash loop
    assert capped.restarts() == 2


def test_without_gpubox_bundle_no_answer_carries_the_bundle(rt):
    """SageMaker never sets GPUBOX_BUNDLE (M4b ruling 30): the runtime answers as before, with no bundle header."""
    assert stamp.ENV not in os.environ
    r = client(rt).post("/predict", json={"inputs": "hi"})
    assert r.status_code == 200 and stamp.HEADER not in r.headers


def test_a_mount_that_is_the_bundle_loads_and_every_answer_says_so(tmp_path, monkeypatch):
    app = app_dir(tmp_path)
    monkeypatch.setenv(stamp.ENV, want := stamp.mounted_digest(app))
    rt = make(app, load=lambda _weights: {"label": "POSITIVE"}, predict=classify)
    c = client(rt)
    for r in (c.post("/predict", json={"inputs": "hi"}), c.post("/nope", json={}), c.post("/predict", json={"x": 1})):
        assert r.headers[stamp.HEADER] == want, r.status_code
    assert rt.loaded is not None and rt.loaded.model == {"label": "POSITIVE"}
    rt.check_health()


def test_a_mount_that_isnt_the_bundle_yet_loads_nothing_and_asks_for_a_new_replica(tmp_path, monkeypatch, capsys):
    """The kubelet hasn't synced the mount (M4b ruling 30): no load, 503 loading on every route with the mount's own
    digest, and the health check fails STAMP_RESTART_S after the start, on the runtime's clock, so Serve replaces it."""
    app, now, loads = app_dir(tmp_path), [100.0], []
    monkeypatch.setenv(stamp.ENV, "0" * 64)
    rt = make(app, load=loads.append, predict=classify, clock=lambda: now[0])
    for path in ("/predict", "/nope"):
        r = client(rt).post(path, json={"inputs": "hi"})
        assert (r.status_code, r.json(), r.headers[stamp.HEADER]) == (
            503,
            {"error": "loading"},
            stamp.mounted_digest(app),
        )
    assert loads == [] and rt.loaded is None
    line = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert (line["gpubox"], line["want"], line["mounted"]) == (
        "bundle-not-mounted",
        "0" * 64,
        stamp.mounted_digest(app),
    )
    now[0] += stamp.STAMP_RESTART_S - 0.1
    rt.check_health()
    now[0] += 0.1
    with pytest.raises(RuntimeError, match="GPUBOX_BUNDLE's bundle"):
        rt.check_health()
    rt.close()


def test_the_copys_memory_limit_is_one_line_at_load(tmp_path, capsys):
    """Task 16 re-review (6): once at load the runtime says the memory limit its cgroup gives the copy, read from the
    real cgroup files (v2 memory.max of the process's own cgroup, else the namespace root's, else v1
    memory.limit_in_bytes), so Task 19's Ray T2 reads from the IC's log whether SageMaker enforces the IC's
    reservation. Under v2 the limit is the smallest memory.max from the copy's own cgroup up to the namespace root (a
    child's "max" never lifts its parent's: re-review 2 m-b), with its path relative to the root (n-a). "max" (v2)
    and v1's no-limit value are no limit (None), which reads as "no limit visible": one above the namespace root is
    out of a container's sight. No file is none found, and nothing in the files ever raises (m-a): a crash in the
    replica's constructor would loop."""
    from gpubox.serve_runtime.loading import Loaded, memory_limit

    v2 = tmp_path / "v2"
    (v2 / "user.slice").mkdir(parents=True)
    (v2 / "user.slice" / "memory.max").write_text("4294967296\n")
    (v2 / "memory.max").write_text("max\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice\n")
    want = {"gpubox": "memory-limit", "bytes": 4294967296, "file": "user.slice/memory.max"}
    assert memory_limit(v2, proc) == want
    proc.write_text("0::/\n")
    assert memory_limit(v2, proc) == {"gpubox": "memory-limit", "bytes": None, "file": "memory.max"}  # max: none
    (v2 / "a" / "b").mkdir(parents=True)
    (v2 / "a" / "b" / "memory.max").write_text("max\n")
    (v2 / "a" / "memory.max").write_text("4294967296\n")
    proc.write_text("0::/a/b\n")
    assert memory_limit(v2, proc) == {"gpubox": "memory-limit", "bytes": 4294967296, "file": "a/memory.max"}  # parent
    (v2 / "a" / "b" / "memory.max").write_text("2147483648\n")
    assert memory_limit(v2, proc) == {"gpubox": "memory-limit", "bytes": 2147483648, "file": "a/b/memory.max"}
    (v2 / "a" / "b" / "memory.max").write_text("²\n")  # str.isdigit takes it, int() doesn't
    assert memory_limit(v2, proc)["bytes"] == 4294967296
    (v2 / "a" / "memory.max").write_bytes(b"\xff\xfe4096\n")  # not UTF-8
    assert memory_limit(v2, proc) == {"gpubox": "memory-limit", "bytes": None, "file": "a/b/memory.max"}
    proc.write_bytes(b"0::/\xff\n")  # not UTF-8 either: the root's file, never a raise
    assert memory_limit(v2, proc) == {"gpubox": "memory-limit", "bytes": None, "file": "memory.max"}
    proc.write_text("0::/\n")
    v1 = tmp_path / "v1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text("2147483648\n")
    assert memory_limit(v1, proc) == {
        "gpubox": "memory-limit",
        "bytes": 2147483648,
        "file": "memory/memory.limit_in_bytes",
    }
    (v1 / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")  # v1's no limit
    assert memory_limit(v1, proc)["bytes"] is None
    assert memory_limit(tmp_path / "none", tmp_path / "no-proc") == {
        "gpubox": "memory-limit",
        "bytes": None,
        "file": None,
    }
    (v2 / "memory.max").write_text("garbage\n")
    assert memory_limit(v2, proc)["bytes"] is None  # unreadable: never a failed load
    Loaded(lambda _weights: "m", "w", state_dir=str(tmp_path))  # this machine's own cgroup files, whatever they say
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    found = [x for x in lines if x["gpubox"] == "memory-limit"]
    assert len(found) == 1 and (found[0]["bytes"] is None or found[0]["bytes"] > 0), lines


def test_an_unwritten_load_is_501_with_what_to_edit(tmp_path, capsys):
    """Study 5: a half-written app says what's missing. The skeleton's EDIT marker, a NotImplementedError load()
    raises itself, ends the load at once (no retry, no restart) and every route answers 501 with its message."""

    def load(weights):
        raise NotImplementedError("load() isn't written yet: edit app/deployment.py")

    rt = make(app_dir(tmp_path, "custom"), load=load, predict=classify, restart_after_s=0, state_dir=str(tmp_path))
    r = client(rt).post("/predict", json={})
    assert r.status_code == 501 and "edit app/deployment.py" in r.json()["error"]
    assert rt.loaded is not None and r.json()["error_type"] == "not-implemented"
    assert rt.loaded.attempts == 1 and rt.loaded.error is None
    rt.check_health()  # not a failure: Serve keeps the replica
    assert json.loads(capsys.readouterr().err.strip().splitlines()[-2])["gpubox"] == "unwritten"


def test_a_not_implemented_error_from_what_load_calls_is_a_load_failure(tmp_path):
    """A library's NotImplementedError inside load() (torch's "Cannot copy out of meta tensor") is the model's
    failure, final at once: only load()'s own raise is the EDIT marker."""

    def library_call(weights):
        raise NotImplementedError("Cannot copy out of meta tensor; no data!")

    def load(weights):
        return library_call(weights)

    rt = make(app_dir(tmp_path, "custom"), load=load, predict=classify, state_dir=str(tmp_path))
    r = client(rt).post("/predict", json={})
    assert r.status_code == 500 and r.json()["error_type"] == "load-failed" and "meta tensor" in r.json()["error"]
    assert rt.loaded is not None and rt.loaded.unwritten is None and rt.loaded.attempts == 1


def missing_kernel(x):
    """As a library raises it: torch's NotImplementedError for an operator its backend lacks."""
    raise NotImplementedError("Could not run 'aten::_fused_op' with arguments from the 'CUDA' backend")


def test_a_libraries_not_implemented_error_in_predict_is_a_model_failure_and_only_the_apps_own_is_501(tmp_path, capsys):
    """M7: 501 not-implemented says a function is unwritten, so only app code's own NotImplementedError (the app's
    deployment.py, or a stub's) and a route with no handler answer it; a library's is the model's failure, 500
    predict-failed with its traceback on stderr (gpubox logs shows it)."""
    import importlib.util

    (tmp_path / "lib").mkdir()
    (tmp_path / "app").mkdir()
    rt = make(app_dir(tmp_path / "lib"), load=lambda _weights: None, predict=lambda _m, call: missing_kernel(call))
    r = client(rt).post("/predict", json={"inputs": "x"})
    assert (
        r.status_code == 500 and r.json()["error_type"] == "predict-failed" and "aten::_fused_op" in r.json()["error"]
    )
    err = capsys.readouterr().err
    assert "Traceback" in err and "missing_kernel" in err
    app = app_dir(tmp_path / "app")
    (app / "deployment.py").write_text(
        'def predict(model, call):\n    raise NotImplementedError("predict() isn\'t written yet: edit app/deployment.py")\n'
    )
    spec = importlib.util.spec_from_file_location("app_deployment", app / "deployment.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    own = make(app, load=lambda _weights: None, predict=module.predict)
    r = client(own).post("/predict", json={"inputs": "x"})
    assert r.status_code == 501 and r.json()["error_type"] == "not-implemented" and "edit app/deployment.py" in r.text
    assert "Traceback" not in capsys.readouterr().err  # not a failure: what to write
    assert not own._unwritten(NotImplementedError("never raised"))  # no traceback: nobody's code raised it


def test_the_load_says_how_it_went_in_one_line(tmp_path, capsys):
    """One JSON line on stderr when the load ends, with its cause when it failed (gpubox logs shows it), after the
    traceback; a restart count that can't be read counts as none."""
    from gpubox.serve_runtime.loading import RESTARTS_FILE, Loaded

    Loaded(lambda _weights: "m", "w", state_dir=str(tmp_path))
    ok = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert (ok["gpubox"], ok["attempts"]) == ("loaded", 1) and "cause" not in ok

    def missing(weights):
        raise FileNotFoundError("no config.json")

    (tmp_path / RESTARTS_FILE).write_text("not a number")
    failed = Loaded(missing, "w", state_dir=str(tmp_path))
    err = capsys.readouterr().err
    line = json.loads(err.strip().splitlines()[-1])
    assert "Traceback" in err and line == {
        "gpubox": "load-failed",
        "seconds": line["seconds"],
        "attempts": 1,
        "retryable": False,
        "cause": "FileNotFoundError: no config.json",
    }
    assert failed.restarts() == 0


def test_one_model_call_at_a_time_on_one_model_thread(tmp_path, monkeypatch):
    """PS4: a replica runs one model call at a time, all on one thread that also ran the load (no two calls share
    a tokenizer or torch's threads), however many requests arrive at once."""
    import asyncio
    import threading
    import time

    import httpx

    names, active, peak = set(), [0], [0]
    lock = threading.Lock()

    def load(weights):
        names.add(threading.current_thread().name)
        return {"label": "POSITIVE"}

    def slow(model, call):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        names.add(threading.current_thread().name)
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        return [{"label": model["label"], "score": 0.9}]

    monkeypatch.setenv("GPUBOX_CPUS", "2")
    rt = make(app_dir(tmp_path), load=load, predict=slow)
    app = Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])])

    async def burst():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            return await asyncio.gather(*(c.post("/predict", json={"inputs": "hi"}) for _ in range(16)))

    replies = asyncio.run(burst())
    assert [r.status_code for r in replies] == [200] * 16
    assert peak[0] == 1 and len(names) == 1 and next(iter(names)).startswith("gpubox-model")
    assert rt.threads == 2
    monkeypatch.setenv("GPUBOX_CPUS", "x")
    assert make(app_dir(tmp_path), load=load, predict=slow).threads is None
    monkeypatch.setenv("GPUBOX_CPUS", "0")
    assert make(app_dir(tmp_path), load=load, predict=slow).threads is None
    assert make(app_dir(tmp_path), load=load, predict=slow, threads=1).threads == 1  # given: it wins
    rt.close()


def test_a_batch_hook_answers_the_routes_predict_answers(tmp_path):
    seen = []

    from gpubox.serve_runtime.errors import ContractError

    async def batch(call):  # deployment.py's @serve.batch method, as one call sees it
        seen.append(call.doc["inputs"])
        if call.doc["inputs"] == "bad":
            return ContractError(400, "invalid-request", "not this one")  # predict_batch's per-call failure
        assert rt.loaded is not None
        return await rt.run(lambda model, _call: [{"label": model["label"], "score": 1.0}], rt.loaded.model, call)

    rt = make(app_dir(tmp_path), load=lambda _weights: {"label": "P"}, predict=classify, batch=batch)
    assert client(rt).post("/predict", json={"inputs": "hi"}).json() == [{"label": "P", "score": 1.0}]
    bad = client(rt).post("/predict", json={"inputs": "bad"})
    assert (bad.status_code, bad.json()["error_type"]) == (400, "invalid-request")
    assert seen == ["hi", "bad"]


def test_the_largest_batch_yet_is_one_stderr_line(tmp_path, capsys):
    """Task 16 review M2: how full Serve's batches get is observable. run_batch (what deployment.py's @serve.batch
    method calls) runs predict_batch on the model thread, and writes one JSON line on stderr each time Serve hands it a
    batch of more than one call, larger than any before: at most max_batch_size - 1 lines in a replica's life."""
    import asyncio

    rt = make(app_dir(tmp_path), load=lambda _weights: {"label": "P"}, predict=classify)

    def predict_batch(model, calls):
        return [(model["label"], len(calls))] * len(calls)

    for n in (1, 3, 2, 3, 5):
        assert asyncio.run(rt.run_batch(predict_batch, list(range(n)))) == [("P", n)] * n
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]
    batches = [x for x in lines if x["gpubox"] == "batch"]
    assert batches == [{"gpubox": "batch", "calls": 3}, {"gpubox": "batch", "calls": 5}]
    rt.close()


def test_error_lines_carry_sagemakers_inference_id(rt, capsys):
    """One JSON line per error on stderr, with the InferenceId SageMaker passes (the proxy's request ID, Task 8) and,
    for a server-side failure, its cause: never the request body."""
    client(rt).post("/predict", json={"inputs": "boom"}, headers={"x-amzn-sagemaker-inference-id": "gbx-0a1b"})
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line == {
        "gpubox": "error",
        "status": 500,
        "code": "predict-failed",
        "route": "/predict",
        "inference_id": "gbx-0a1b",
        "cause": "ValueError: the model broke",
    }
    client(rt).post("/predict", json={"inputs": 3})
    bad = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert bad["code"] == "invalid-request" and "cause" not in bad


def test_check_limits_holds_each_routes_lengths_before_the_model():
    from gpubox.serve_runtime.errors import ContractError
    from gpubox.serve_runtime.ingress import check_limits

    qa = catalog.load().contract("question-answering", "ray", deployment="d").primary
    check_limits(qa, {"inputs": {"question": "q", "context": "c" * 50_000}})
    for doc, param in (
        ({"inputs": {"question": "q" * 2001, "context": "c"}}, "/inputs/question"),
        ({"inputs": {"question": "q", "context": "c" * 50_001}}, "/inputs/context"),
    ):
        with pytest.raises(ContractError) as e:
            check_limits(qa, doc)
        assert (e.value.status, e.value.code, e.value.param) == (400, "input-too-long", param)
    check_limits(qa, [1, 2, 3])  # not an object: the schema's business, not the limits'
    labels = catalog.load().contract("zero-shot-image-classification", "ray", deployment="d").primary
    check_limits(labels, {"inputs": "x", "parameters": {"candidate_labels": ["a"] * 32}})
    with pytest.raises(ContractError) as e:
        check_limits(labels, {"inputs": "x", "parameters": {"candidate_labels": ["a"] * 33}})
    assert (e.value.status, e.value.code, e.value.param) == (400, "too-many-labels", "/parameters/candidate_labels")


def test_openai_routes_get_the_openai_envelope_and_unwritten_code_is_501(tmp_path):
    rt = make(app_dir(tmp_path, "text-to-speech"), load=lambda _weights: None, handlers={})
    r = client(rt).post("/v1/audio/speech", json={"input": "hi", "voice": "default"})
    assert r.status_code == 501 and r.json()["error"]["code"] == "not-implemented"
    long = client(rt).post("/v1/audio/speech", json={"input": "x" * 2001, "voice": "default"})
    assert long.json()["error"]["code"] == "input-too-long"


def test_custom_routes_take_any_bytes(tmp_path):
    rt = make(
        app_dir(tmp_path, "custom", ("/score",)),
        load=lambda _weights: None,
        predict=lambda _model, call: Reply(call.body[::-1], "application/octet-stream"),
    )
    c = client(rt)
    assert c.post("/score", content=b"abc", headers={"content-type": "application/x-thing"}).content == b"cba"


def test_replies_are_json_bytes_of_the_routes_type_or_the_apps_own_response(tmp_path):
    """JSON for anything JSON encodes (arrays and tensors through their tolist), bytes as the route's reply type, a
    Reply's status and headers, or a Response the app built; what can't be encoded is the model's failure, with its
    cause."""
    import numpy as np

    answers = {
        "array": {"scores": np.arange(3), "top": np.float32(0.5), "pair": (np.int64(2), np.array([1, 2]))},
        "own": PlainTextResponse("own", status_code=202),
        "status": Reply({"queued": True}, status=202, headers={"x-gpubox-test": "1"}),
        "set": {1, 2},
        "nan": float("nan"),
    }
    rt = make(app_dir(tmp_path), load=lambda _weights: None, predict=lambda _model, call: answers[call.doc["inputs"]])
    c = client(rt)
    assert c.post("/predict", json={"inputs": "array"}).json() == {"scores": [0, 1, 2], "top": 0.5, "pair": [2, [1, 2]]}
    own = c.post("/predict", json={"inputs": "own"})
    assert (own.status_code, own.text) == (202, "own")
    status = c.post("/predict", json={"inputs": "status"})
    assert (status.status_code, status.headers["x-gpubox-test"], status.json()) == (202, "1", {"queued": True})
    for name, cause in (("set", "TypeError"), ("nan", "ValueError")):
        r = c.post("/predict", json={"inputs": name})
        assert (r.status_code, r.json()["error_type"]) == (500, "predict-failed")
        assert r.json()["error"].startswith(cause)

    speech = tmp_path / "speech"
    speech.mkdir()
    tts = make(app_dir(speech, "text-to-speech"), load=lambda _weights: None, predict=lambda _model, _call: b"RIFF")
    r = client(tts).post("/v1/audio/speech", json={"input": "hi", "voice": "default"})
    assert (r.content, r.headers["content-type"]) == (b"RIFF", "audio/wav")


def test_raw_media_and_forms_reach_the_handler_decoded(tmp_path):
    """An image route takes the raw image; the transcription route a multipart form (the catalog's own examples, as
    the smoke sends them); undecodable media is a 400 in the route family's shape."""
    cat = catalog.load()
    images, speech = tmp_path / "images", tmp_path / "speech"
    images.mkdir()
    speech.mkdir()
    img = make(
        app_dir(images, "image-classification"),
        load=lambda _weights: None,
        predict=lambda _model, call: [{"label": "w", "score": float(call.image().size[0])}],
    )
    c = client(img)
    png = cat.example("image.png")
    raw = c.post("/predict", content=png, headers={"content-type": "image/png"})
    assert raw.json() == [{"label": "w", "score": 32.0}]
    bad = c.post("/predict", content=b"not an image", headers={"content-type": "image/png"})
    assert (bad.status_code, bad.json()["error_type"]) == (400, "bad-media")

    asr = make(
        app_dir(speech, "automatic-speech-recognition"),
        load=lambda _weights: None,
        predict=lambda _model, call: {"text": str(call.audio(target_sr=16000)[1])},
    )
    form = {"content-type": catalog.MULTIPART_CONTENT_TYPE}
    c = client(asr)
    assert c.post("/v1/audio/transcriptions", content=cat.example("transcription.multipart"), headers=form).json() == {
        "text": "16000"
    }
    broken = c.post("/v1/audio/transcriptions", content=b"junk", headers=form)
    assert broken.status_code == 400 and broken.json()["error"]["code"] == "bad-multipart"


METADATA_URL = "http://169.254.169.254/latest/meta-data/"
URLS = ("http://x.example/a.png", "https://x.example/a.png", METADATA_URL, "data:image/png;base64,iVBORw0KGgo=")


def test_no_url_reaches_the_handler_on_any_route_that_takes_images_or_audio(tmp_path):
    """Rulings I2 and NI1, failing closed: a route takes media when its schema marks a field `"comment":
    "type=binary"` (HF's task specs) or its media types name an image or audio type. On every such Ray catalog route,
    with a schema or none (image-feature-extraction), a URL where the body carries media (the marked fields, and
    MEDIA_KEYS) is a 400 remote-url: http, https, the instance metadata address and a data: URL alike. The handler, whose
    library might fetch or open it, never runs. The bodies are the catalog's examples (or a bare one) with the media
    replaced."""
    from gpubox.serve_runtime.ingress import media_fields
    from gpubox.serve_runtime.media import MEDIA_KEYS
    from gpubox.serve_runtime.validate import SchemaStore

    cat, store, ran, unmarked, marked = catalog.load(), SchemaStore(), [], set(), set()
    for name, task in cat.tasks.items():
        if "ray" not in task.engines or name == "custom":
            continue
        routes = []
        for r in cat.contract(name, "ray", deployment="d").routes:
            fields = media_fields(store.validator(r.schema).schema) if r.schema else frozenset()
            if fields or any(m.startswith(("image/", "audio/")) for m in r.media):
                routes.append((r, fields))
        if not routes:
            continue
        (tmp_path / name).mkdir()
        rt = make(app_dir(tmp_path / name, name), load=lambda _weights: None, predict=lambda _m, c: ran.append(c))
        for r, fields in routes:
            body = json.loads(cat.filled(r.example)) if r.example.endswith(".json") else {}
            for field in fields or MEDIA_KEYS:
                for url in URLS:
                    got = client(rt).post(r.path, json={**body, field: url})
                    answer = (got.status_code, (got.json() or {}).get("error_type"))
                    assert answer == (400, "remote-url"), (r.path, field, url, answer)
            (marked if fields else unmarked).add(r.schema or name)
            if not r.schema:  # no schema to require an object: a bare string or list is the media itself
                for doc in (METADATA_URL, [METADATA_URL]):
                    got = client(rt).post(r.path, json=doc)
                    assert (got.json() or {}).get("error_type") == "remote-url", (r.path, doc, got.status_code)
    assert ran == [] and len(marked) == 8 and "image-feature-extraction" in unmarked


def test_zero_shot_object_detection_never_hands_the_app_a_url(tmp_path):
    rt = make(
        app_dir(tmp_path, "zero-shot-object-detection"),
        load=lambda _weights: None,
        predict=lambda _model, _call: [{"label": "a", "score": 1.0, "box": {}}],
    )
    body = {"inputs": METADATA_URL, "parameters": {"candidate_labels": ["a"]}}
    r = client(rt).post("/predict", json=body)
    assert (r.status_code, r.json()["error_type"]) == (400, "remote-url")
    assert "/inputs holds a URL (http:)" in r.json()["error"] and "never fetches" in r.json()["error"]


def test_a_media_field_naming_a_file_on_the_host_never_reaches_the_handler(tmp_path):
    """NM3: HF's pipelines open a media string that names a file (the ASR pipeline reads it whole: "/dev/zero" never
    ends), and base64 never names one, so a media field naming a file that exists is a 400 bad-media. Real base64
    still reaches the handler."""
    import base64

    ran = []
    for task in ("automatic-speech-recognition", "image-classification"):
        (tmp_path / task).mkdir()
        rt = make(app_dir(tmp_path / task, task), load=lambda _weights: None, predict=lambda _m, c: ran.append(c))
        for path in ("/etc/passwd", "/dev/zero", " /etc//passwd "):
            r = client(rt).post("/predict", json={"inputs": path})
            assert (r.status_code, r.json()["error_type"]) == (400, "bad-media"), path
    assert ran == []
    png = base64.b64encode(catalog.load().example("image.png")).decode()
    assert client(rt).post("/predict", json={"inputs": png}).status_code == 200 and len(ran) == 1


def test_a_schemaless_media_route_refuses_a_url_anywhere_in_the_body(tmp_path):
    """Ruling N-N1: a route that takes media with no schema to say where (image-feature-extraction) refuses any string
    in the body that starts with a URL scheme, after strip and casefold, under any key and at any depth: an own-code
    app may read media from a key no catalog names. A route with a schema keeps its text fields: a label that is a
    URL is text there."""
    import base64

    png = base64.b64encode(catalog.load().example("image.png")).decode()
    ran = []
    rt = make(
        app_dir(tmp_path, "image-feature-extraction"), load=lambda _weights: None, predict=lambda _m, c: ran.append(c)
    )
    for extra in (
        {"input": METADATA_URL},
        {"image_urls": ["https://x.example/a.png"]},
        {"parameters": {"source": {"src": " HTTP://x.example/a"}}},
        {"x": "data:image/png;base64,AAAA"},
        {"x": "http\u017f://x.example/a"},  # a long s casefolds to s
    ):
        r = client(rt).post("/predict", json={"inputs": png, **extra})
        assert (r.status_code, (r.json() or {}).get("error_type")) == (400, "remote-url"), extra
    assert ran == []
    assert client(rt).post("/predict", json={"inputs": png, "parameters": {"pool": True}}).status_code == 200
    (tmp_path / "labels").mkdir()
    labels = make(
        app_dir(tmp_path / "labels", "zero-shot-image-classification"), load=lambda _w: None, predict=lambda _m, _c: []
    )
    body = {"inputs": png, "parameters": {"candidate_labels": ["http://x.example/a"]}}
    assert client(labels).post("/predict", json=body).status_code == 200


def test_a_file_on_the_host_and_bad_base64_get_the_one_answer(tmp_path):
    """Rulings N-I1 and N-N2: a media string naming a file that exists is refused with the very answer invalid base64
    gets from the app's decoder, so a caller can't learn which paths exist on the replica; and a long '/'-free run (a
    small base64 file's) is media like any other, a 400, never a 500, on every Python."""
    ran = []

    def decode(model, call):
        ran.append(call)
        return {"samples": len(call.audio()[0])}

    rt = make(app_dir(tmp_path, "automatic-speech-recognition"), load=lambda _weights: None, predict=decode)
    exists = client(rt).post("/predict", json={"inputs": "/etc/passwd"})
    missing = client(rt).post("/predict", json={"inputs": "/no/such/file"})
    assert (exists.status_code, exists.json()) == (missing.status_code, missing.json())
    assert (exists.status_code, exists.json()["error_type"]) == (400, "bad-media") and len(ran) == 1  # missing's
    run = client(rt).post("/predict", json={"inputs": "A" * 300})  # valid base64: 225 zero bytes, no audio
    assert (run.status_code, run.json()["error_type"]) == (400, "bad-media")


def test_only_a_cuda_failure_can_ask_serve_for_a_new_replica(rt):
    """Ruling I4: exception texts quote the request (a caller's hypothesis_template, a label), so only a RuntimeError
    whose message starts with CUDA's own "CUDA error" (torch's form, AcceleratorError included) marks the process
    unusable; a caller's "CUDA error" anywhere else never fails health."""
    from gpubox.serve_runtime.loading import Loaded

    def quoting(model, call):  # as a library quotes a bad argument (transformers' hypothesis_template check)
        raise ValueError(f'The provided hypothesis_template "{call.doc["inputs"]}" was not able to be formatted')

    rt.handlers["/pipeline/text-classification"] = quoting
    for template in ("CUDA error", "CUDA error: an illegal memory access was encountered"):
        r = client(rt).post("/predict", json={"inputs": template})
        assert r.status_code == 500 and "CUDA error" in r.json()["error"]
    rt.check_health()
    pytest.importorskip("torch")  # the forged and the real failure below need torch loaded
    loaded, fatal = Loaded(lambda _weights: "m", "w"), torch_cuda_failure()  # torch loaded, CUDA never initialised
    for e in (
        RuntimeError("bad label: CUDA error"),
        NotImplementedError("CUDA error: no kernel"),
        OSError("CUDA error"),
        RuntimeError("CUDA error: forged"),  # NN2: a plain RuntimeError counts only once this process uses CUDA
    ):
        loaded.note_failure(e)
        loaded.check_health()
    loaded.note_failure(fatal)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        loaded.check_health()


def test_a_replica_that_never_loaded_torch_never_fails_health_from_a_message():
    """NN2: in a fresh process with no torch (an own-code app's CPU replica), no RuntimeError in CUDA's words counts."""
    import subprocess
    import sys

    code = (
        "import sys; from gpubox.serve_runtime.loading import cuda_failure; "
        "print('torch' in sys.modules, cuda_failure(RuntimeError('CUDA error: an illegal memory access')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.split() == ["False", "False"]


def torch_cuda_failure() -> Exception:
    """A lost CUDA context as torch 2.8 and later raise it: torch.AcceleratorError, which a CPU host can construct.
    Skipped where torch isn't installed (the Ray Python run, make test-ray-python, has the dev group only)."""
    torch = pytest.importorskip("torch")
    return torch.AcceleratorError("CUDA error: an illegal memory access was encountered")


def test_the_limits_refuse_a_body_before_its_schema_is_walked(tmp_path):
    """Ruling I5: check_limits runs before the schema (it reads only the top of the body), so 100 candidate labels
    that the schema would also refuse (ints, not strings) are too-many-labels, decided without the schema's walk."""
    rt = make(app_dir(tmp_path, "zero-shot-image-classification"), load=lambda _weights: None, predict=classify)
    body = {"inputs": "aGk=", "parameters": {"candidate_labels": list(range(100))}}
    r = client(rt).post("/predict", json=body)
    assert (r.status_code, r.json()["error_type"]) == (400, "too-many-labels")
    small = {"inputs": "aGk=", "parameters": {"candidate_labels": [1, 2]}}  # within the limit: the schema's refusal
    assert client(rt).post("/predict", json=small).json()["error_type"] == "invalid-request"


def test_a_slow_check_never_holds_up_another_request(tmp_path):
    """Ruling I5: the JSON parse, the limits, the schema walk and a form's parse run in a worker thread
    (asyncio.to_thread: never the model thread, whose FIFO would queue them behind model calls), as the proxy's do
    (M1). 300,000 inputs take the schema walk most of a second; small calls sent meanwhile are answered all along."""
    import asyncio

    import httpx

    rt = make(app_dir(tmp_path, "embeddings"), load=lambda _weights: None, predict=lambda _m, _c: [[0.0]])
    app = Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])])
    slow = json.dumps({"inputs": [""] * 300_000}).encode()

    async def race() -> tuple[int, int]:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://rt") as c:
            big = asyncio.create_task(c.post("/embed", content=slow, headers={"content-type": "application/json"}))
            answered = 0
            while not big.done():
                assert (await c.post("/embed", json={"inputs": "hi"})).status_code == 200
                answered += not big.done()
            return answered, (await big).status_code

    answered, status = asyncio.run(race())
    assert status == 200 and answered >= 5, answered


def test_the_schemas_error_walk_is_capped():
    """Ruling I5: a refusal ranks at most ERRORS_MAX of the schema's errors (validate.refusal), so a body with millions
    of bad values is refused after a bounded walk. Here 100 bad items come first in the walk and a shallower, more
    relevant error after them: uncapped, best_match would name it; capped, the refusal names one of the first."""
    from gpubox.serve_runtime.validate import ERRORS_MAX, refusal, validator_for

    schema = {
        "type": "object",
        "properties": {"a": {"type": "array", "items": {"type": "string"}}, "b": {"type": "string"}},
    }
    capped = refusal(validator_for(schema), {"a": [1] * (ERRORS_MAX + 36), "b": 3})
    assert capped is not None and str(capped.param).startswith("/a/")
    ranked = refusal(validator_for(schema), {"a": [1], "b": 3})  # under the cap: the most relevant of them all
    assert ranked is not None and ranked.param == "/b"


def test_a_load_failure_is_retried_only_when_a_retry_can_fix_it(tmp_path):
    """M1: a GPU still initialising or a neighbour's memory (RuntimeError, MemoryError) is retried; the app's own
    bug (TypeError, KeyError, ...), a missing file or an unsupported checkpoint is final at once."""
    from gpubox.serve_runtime.loading import Loaded

    for error, retried in (
        (TypeError("load() takes 0 positional arguments"), False),
        (KeyError("model_type"), False),
        (OSError("no file named config.json"), False),
        (RecursionError("maximum recursion depth exceeded"), False),
        (NotImplementedError("load() isn't written yet"), False),
        (RuntimeError("CUDA driver initialization failed"), True),
        (MemoryError(), True),
    ):

        def load(_weights, error=error):
            raise error

        got = Loaded(load, "w", backoff_s=(0.01,), state_dir=str(tmp_path))
        assert (got.retryable, got.attempts) == (retried, 3 if retried else 1), error


def test_a_request_that_cant_be_read_is_never_the_models_failure(tmp_path, capsys):
    """M2: a caller gone mid-body gets a bare 400 and no error line; a check that fails for a reason of the runtime's
    own (here a contract whose limit isn't a number) is a 500 request-check-failed. Neither is predict-failed, and
    neither touches the replica's health."""
    import asyncio

    from starlette.requests import Request

    rt = make(app_dir(tmp_path), load=lambda _weights: {"label": "P"}, predict=classify)

    async def gone():
        async def receive():  # noqa: RUF029  ASGI's receive is a coroutine, awaited by starlette
            return {"type": "http.disconnect"}

        headers = [(b"content-type", b"application/json")]
        scope = {"type": "http", "method": "POST", "path": "/predict", "raw_path": b"/predict", "headers": headers}
        return await rt.handle(Request({**scope, "query_string": b""}, receive))

    capsys.readouterr()
    r = asyncio.run(gone())
    assert (r.status_code, r.body, capsys.readouterr().err) == (400, b"", "")

    doc = json.loads((tmp_path / "contract.json").read_text())
    for route in doc["routes"]:
        route["limits"] = {"max_input_length": "many"}
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "contract.json").write_text(json.dumps(doc))
    broken = make(tmp_path / "broken", load=lambda _weights: {"label": "P"}, predict=classify)
    r = client(broken).post("/predict", json={"inputs": "hi"})
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert (r.status_code, r.json()["error_type"]) == (500, "request-check-failed")
    assert line["code"] == "request-check-failed"
    assert "TypeError" in line["cause"]
    broken.check_health()


def test_an_apps_own_response_is_held_to_the_reply_cap(tmp_path):
    """M4: a Response the app built is within InvokeEndpoint's cap too."""
    from starlette.responses import Response

    rt = make(app_dir(tmp_path), load=lambda _weights: None, predict=lambda _m, _c: Response(b"x" * (MAX_BODY + 1)))
    r = client(rt).post("/predict", json={"inputs": "hi"})
    assert (r.status_code, r.json()["error_type"]) == (413, "response-too-large")


def test_a_model_failures_traceback_is_bounded(rt, capsys):
    """M6: the traceback before a predict-failed line is its last TRACEBACK_MAX characters: an exception's text
    can be the whole request."""
    from gpubox.serve_runtime.ingress import TRACEBACK_MAX

    def quoting(model, call):
        raise ValueError(call.doc["inputs"])

    rt.handlers["/pipeline/text-classification"] = quoting
    capsys.readouterr()
    client(rt).post("/predict", json={"inputs": "q" * 20_000})
    err = capsys.readouterr().err.strip().splitlines()
    trace = "\n".join(err[:-1])
    assert trace.startswith(("Traceback", "...")) and len(trace) <= TRACEBACK_MAX + 4
    assert json.loads(err[-1])["code"] == "predict-failed"


def test_a_thread_count_torch_refuses_is_said_and_the_model_thread_still_runs(tmp_path, capsys):
    """N2: a thread count torch can't apply leaves torch's default and says so in one line; the model thread lives."""
    rt = make(app_dir(tmp_path), load=lambda _weights: {"label": "P"}, predict=classify, threads=-1)
    assert client(rt).post("/predict", json={"inputs": "hi"}).status_code == 200
    lines = [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith('{"gpubox": "threads')]
    assert lines and lines[0]["gpubox"] == "threads-unset" and lines[0]["threads"] == -1


def test_close_frees_the_model(rt):
    """N3: close() ends the model thread and drops the model, so its memory (a GPU's) goes with the runtime."""
    assert rt.loaded.model is not None
    rt.close()
    assert rt.loaded.model is None


def test_a_text_body_on_a_custom_route_reaches_the_app_with_no_doc_and_its_own_failure_is_predict_failed(tmp_path):
    """The runtime parses only a JSON type into call.doc (ingress._check). A text/plain body on a custom route reaches
    the app's own code as call.body with doc None, and an app that reads doc fails in its own predict: 500
    predict-failed, which gpubox reports as the app's ModelError, never a refusal of its own (the hero e2e T2,
    2026-10-17, whose GLiNER2 fixture reads JSON only)."""
    seen: list = []

    def predict(_model, call):
        seen.append((call.doc, call.body, call.content_type))
        return call.doc["text"]

    rt = make(app_dir(tmp_path, "custom", ("/score",)), load=lambda _weights: None, predict=predict)
    r = client(rt).post("/score", content=b'{"text": "Ada"}', headers={"content-type": "text/plain"})
    assert seen == [(None, b'{"text": "Ada"}', "text/plain")]
    assert (r.status_code, r.json()["error_type"]) == (500, "predict-failed"), r.text


def test_every_request_is_one_server_span_named_for_its_route(rt, monkeypatch, capsys):
    """[eks] tracing: Ray Serve's proxy makes no span, so the runtime makes one per request, which Application Signals
    reads: named for the method and the contract's route (the method alone off the contract, so no stray path makes
    an operation), its status code, and the caller's trace when the request carries one. A no-op until an SDK is set
    up, as the CloudWatch add-on's injection does; here the SDK's own in-memory exporter."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    seen, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(seen))
    trace.set_tracer_provider(provider)  # the process's one provider: this is the only test that sets it

    from gpubox.serve_runtime import ingress

    monkeypatch.setenv(ingress.TRACE_LOGS, "1")  # what [eks] tracing sets on the pod
    ingress.trace_logs()
    ingress.trace_logs()  # once a process
    root = logging.getLogger()
    ours = [h for h in root.handlers if any(isinstance(f, ingress._Stamp) for f in h.filters)]
    assert len(ours) == 1
    capsys.readouterr()
    c = client(rt)
    caller = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    assert c.post("/predict", json={"inputs": "hi"}, headers={"traceparent": caller}).status_code == 200
    assert c.post("/nowhere", json={"inputs": "hi"}).status_code == 404
    assert c.post("/predict", json={"inputs": "boom"}).status_code == 500
    spans = [s for s in seen.get_finished_spans() if (s.instrumentation_scope or s).name == "gpubox.serve_runtime"]
    assert [
        (s.name, s.kind, dict(s.attributes or {}).get("http.method"), dict(s.attributes or {}).get("http.status_code"))
        for s in spans
    ] == [
        ("POST /predict", trace.SpanKind.SERVER, "POST", 200),
        ("POST", trace.SpanKind.SERVER, "POST", 404),
        ("POST /predict", trace.SpanKind.SERVER, "POST", 500),
    ]
    assert spans[0].context is not None and spans[0].parent is not None
    assert format(spans[0].context.trace_id, "032x") == caller.split("-")[1]
    assert spans[1].parent is None
    err = capsys.readouterr().err
    root.removeHandler(ours[0])
    lines = [x for x in err.splitlines() if "[gpubox.request]" in x]
    assert [(x.split(" - ")[1].split(" ")[:3], x.split("trace_id=")[1].split(" ")[0]) for x in lines] == [
        (["POST", "/predict", "200"], caller.split("-")[1]),
        (["POST", "/nowhere", "404"], format(spans[1].context.trace_id, "032x")),
        (["POST", "/predict", "500"], format(spans[2].context.trace_id, "032x")),
    ]

"""The generic skeleton, the app custom code gets, served whole on real uvicorn on gpubox's contract runtime (Task 15):
its class, its constructor's load and `__call__`, over the app's own copy of the runtime, with `load` and `predict`
written the way the agent writes them (only the `ray` import and Serve's decorators and `bind()` are dropped; the
container has Ray, this environment doesn't). The smoke's wait (I2) runs against it. `Served` plays the two hops
this environment lacks as the Ray image does them: Serve holds requests until the replica's constructor returns, and
the Ray adapter answers its own 504 {"error": "Request timeout"} once a request has waited RAYSERVE_BACKEND_TIMEOUT
(58 s in the image, ADAPTER_TIMEOUT_S here; aws/deep-learning-containers scripts/docker/ray/sagemaker_serve.py, its
httpx.TimeoutException branch); SageMaker's runtime hop builds its ModelError message from the reply, read by the
same classifier. T2 deploys it for real (tests/integration/aws/test_t2_skeleton.py)."""

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.invoke.errors import classify
from gpubox.invoke.reply import Reply
from gpubox.invoke.sagemaker import SMOKE_DEADLINE_S
from gpubox.invoke.wait import wait_served
from gpubox.serve_runtime.contract import dumps
from gpubox.targets.sagemaker.render import RAY_ENV, STARTUP_S
from gpubox.templates.render import render_app
from tests.harness.helpers import app_module

LOAD = """    raise NotImplementedError(
        "load() isn't written yet: edit app/deployment.py and requirements.txt (beside gpubox.toml)"
    )"""
PREDICT = """    raise NotImplementedError("predict() isn't written yet: edit app/deployment.py")"""
WAITS = (0.2, 0.4)  # the smoke's backoff, scaled down: the deadlines below are real seconds
ADAPTER_TIMEOUT_S = 0.5  # RAYSERVE_BACKEND_TIMEOUT, scaled down from the image's 58 s


def _written(app_dir, load_body: str, predict_body: str) -> dict:
    """The skeleton init renders, with load() and predict() written and the contract.json plan puts in its bundle,
    as the module the container imports (tests.harness.helpers.app_module)."""
    render_app(app_dir)
    code = app_dir / "app" / "deployment.py"
    text = code.read_text(encoding="utf-8")
    assert LOAD in text and PREDICT in text
    code.write_text(text.replace(LOAD, load_body).replace(PREDICT, predict_body), encoding="utf-8")
    contract = catalog.load().contract("custom", "ray", deployment="dep-1a2b3c")
    (app_dir / "app" / "contract.json").write_bytes(dumps(contract.to_dict()))
    return app_module(app_dir)


class Served:
    """One copy of the app on uvicorn, at /invocations as the Ray image routes SageMaker's calls."""

    def __init__(self, module: dict):
        self.replica = None
        self.ready = threading.Event()

        def construct():  # Serve marks a replica running only when its constructor (the load) returns
            self.replica = module["App"]()
            self.ready.set()

        threading.Thread(target=construct, daemon=True).start()

        async def invocations(request):
            for _ in range(int(ADAPTER_TIMEOUT_S / 0.02)):  # held in Serve's queue meanwhile
                replica = self.replica
                if self.ready.is_set() and replica is not None:
                    return await replica(request)
                await asyncio.sleep(0.02)
            return JSONResponse({"error": "Request timeout"}, status_code=504)  # the adapter's own answer

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        config = uvicorn.Config(
            Starlette(routes=[Route("/invocations", invocations, methods=["POST"])]),
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started:
            assert time.monotonic() < deadline, "uvicorn didn't start"
            time.sleep(0.02)

    def post(self, body: bytes, content_type: str = "application/json", attrs: str = "") -> httpx.Response:
        headers = {"content-type": content_type, "x-amzn-sagemaker-custom-attributes": attrs}
        return httpx.post(f"http://127.0.0.1:{self.port}/invocations", content=body, headers=headers, timeout=10)

    def send(self, body: bytes = b"{}", content_type: str = "application/json", attrs: str = ""):
        """What InvokeEndpoint gives gpubox: the reply, or the app's non-200 as SageMaker's 424 ModelError, whose
        message carries the app's body, read for a Ray endpoint (the deployed engine is known)."""

        def send() -> Reply:
            r = self.post(body, content_type, attrs)
            if r.status_code != 200:
                message = f'Received server error ({r.status_code}) from primary with message "{r.text}"'
                raise classify(424, "ModelError", message, engine="ray")
            return Reply(200, r.content, r.headers.get("content-type", ""))

        return send

    def loaded(self) -> None:
        assert self.ready.wait(10), "the replica never finished constructing"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(10)
        if self.replica is not None:
            self.replica.runtime.close()


@pytest.fixture
def serve(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"\0" * 16)
    monkeypatch.setenv("GPUBOX_WEIGHTS", str(weights))
    started: list[Served] = []

    def start(load_body: str, predict_body: str = "    return call.doc") -> Served:
        started.append(Served(_written(tmp_path / f"app{len(started)}", load_body, predict_body)))
        return started[-1]

    yield start
    for s in started:
        s.stop()


SLOW = "    import time\n\n    time.sleep({s})\n"
ECHO = """    return {"files": model, "payload": call.doc if call.doc is not None else len(call.body)}"""


def test_the_smoke_waits_while_a_slow_model_loads_then_passes(serve):
    """I2 on the runtime: the copy's constructor loads, Serve holds requests meanwhile, and the adapter answers its
    504 Request timeout, which the smoke reads as still loading (Task 14's `timeout` on a Ray endpoint). It backs
    off and tries again until the model answers."""
    app = serve(SLOW.format(s=1.5) + "    return sorted(os.listdir(weights))", ECHO)
    lines: list[str] = []
    t0 = time.monotonic()
    out = wait_served(app.send(b'{"inputs": "hi"}'), deadline_s=30, waits=WAITS, progress=lines.append)
    assert out["http_status"] == 200 and out["attempt"] >= 2 and out["seconds"] >= 1.0, out
    assert time.monotonic() - t0 < 10
    assert lines and all("it is still loading" in line for line in lines), lines
    reply = json.loads(app.send(b'{"inputs": "hi"}')().body)
    assert reply == {"files": ["config.json", "model.safetensors"], "payload": {"inputs": "hi"}}
    r = app.post(b"\x00\x01\x02", content_type="application/octet-stream")  # any other body arrives as its bytes
    assert r.json() == {"files": ["config.json", "model.safetensors"], "payload": 3}


def test_past_the_deadline_the_smoke_fails_saying_how_long_it_waited(serve):
    app = serve(SLOW.format(s=5) + "    return None")
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        wait_served(app.send(), deadline_s=1.0, waits=WAITS)
    assert e.value.code == "timeout" and "the smoke waits up to 1 s" in e.value.cause, e.value.cause
    assert time.monotonic() - t0 < 5


def test_a_load_that_raised_ends_the_smoke_at_once_with_its_cause(serve):
    """load-failed never loads: no wait, and the cause is the app's own. A missing file is final at once (no retry
    slows the constructor)."""
    app = serve('    raise FileNotFoundError("no model.bin in the staged files")')
    app.loaded()
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        wait_served(app.send(), deadline_s=30, waits=(5,))
    assert (e.value.cls, e.value.code) == ("model-load", "load-failed")
    assert "FileNotFoundError: no model.bin in the staged files" in e.value.cause
    assert time.monotonic() - t0 < 2  # no 5 s wait


def test_an_unknown_route_and_an_unencodable_result_end_it_at_once(serve):
    app = serve("    return 'm'", "    return {'v': object()}")
    app.loaded()
    with pytest.raises(GpuboxError) as e:
        wait_served(app.send(attrs="route=/nope"), deadline_s=30, waits=(5,))
    assert e.value.code == "ModelError" and "unknown-route" in e.value.cause and "/predict" in e.value.cause
    r = app.post(b"{}")  # encoded in the runtime's try, so the cause is named
    assert r.status_code == 500 and r.json()["error_type"] == "predict-failed" and "TypeError" in r.json()["error"]


def test_an_unwritten_app_is_501_and_the_smoke_stops_at_once(serve):
    """The skeleton as init wrote it: its load() is the EDIT marker, so every route answers 501 not-implemented with
    what to edit (study 5), and the smoke stops at once (plan's app-not-written refuses it before any of this)."""
    app = serve(LOAD, PREDICT)
    app.loaded()
    r = app.post(b"{}")
    assert r.status_code == 501 and r.json()["error_type"] == "not-implemented"
    assert "edit app/deployment.py" in r.json()["error"]
    t0 = time.monotonic()
    with pytest.raises(GpuboxError) as e:
        wait_served(app.send(), deadline_s=30, waits=(5,))
    assert e.value.code == "ModelError" and "not-implemented" in e.value.cause and time.monotonic() - t0 < 2


def test_the_default_deadline_is_the_copys_startup_timeout():
    assert SMOKE_DEADLINE_S == STARTUP_S == 1800
    assert RAY_ENV["RAYSERVE_BACKEND_TIMEOUT"] == "58"  # the adapter's 504 the smoke waits on, inside SageMaker's 60 s

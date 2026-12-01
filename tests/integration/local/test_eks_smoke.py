"""The EKS smoke's HTTP half (rayservice.post_smoke; M4 plan Task 5, Step 5) against a real uvicorn server on 127.0.0.1,
port 0, with a tiny Starlette app in the place of the port-forward: the plan's body, content type and route as the
URL path; loading answers and a refused connection tried again on the SageMaker schedule; load-failed at once; and M4b
ruling 30's bundle header, waited for until the replicas answer from the plan's bundle."""

from __future__ import annotations

import base64
import contextlib
import socket
import threading
import time

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from gpubox.errors import GpuboxError
from gpubox.serve_runtime import stamp
from gpubox.targets.eks import rayservice

BODY = b'{"inputs": "hi"}'
PLAN = {
    "smoke": {
        "content_type": "application/json",
        "custom_attributes": "route=/predict",
        "body_base64": base64.b64encode(BODY).decode(),
    }
}
FILES = {"deployment.py": "a" * 64, "gpubox_serve/ingress.py": "b" * 64}  # the plan's bundle record
WANT = stamp.tree_digest(FILES.items())


def planned(flow: str, code: str = "update") -> dict:
    """PLAN as a deploy of `flow` holds it: the ConfigMap's action, the RayService record's flow and the bundle."""
    return {
        **PLAN,
        "command": "deploy",
        "deployment": "app-a1b2c3",
        "requests": [
            {"kind": "configmap", "action": code},
            {"kind": "rayservice", "flow": flow},
            {"kind": "bundle", "request": {"FileSha256": FILES}},
        ],
    }


@contextlib.contextmanager
def serving(answers: list[tuple], port: int = 0):
    """A uvicorn server on 127.0.0.1 answering `answers` (status, body, and optionally headers) in turn (the last one
    again after them); yields its port and what it was sent."""
    seen: list[tuple[str, str, bytes]] = []

    async def handle(request):
        seen.append((request.url.path, request.headers.get("content-type", ""), await request.body()))
        status, body, *headers = answers[min(len(seen), len(answers)) - 1]
        return JSONResponse(body, status_code=status, headers=headers[0] if headers else None)

    app = Starlette(routes=[Route("/{path:path}", handle, methods=["POST"])])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    end = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < end and thread.is_alive(), "uvicorn didn't start"
        time.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1], seen
    finally:
        server.should_exit = True
        thread.join(10)


def test_a_2xx_passes_with_the_plans_body_type_and_route():
    with serving([(200, {"ok": True})]) as (port, seen):
        out = rayservice.post_smoke(port, PLAN)
    assert (out["http_status"], out["attempt"]) == (200, 1)
    assert seen == [("/predict", "application/json", BODY)]


def test_loading_answers_are_tried_again_until_it_serves():
    loading = (503, {"error": "loading"})
    with serving([loading, loading, (200, {"ok": True})]) as (port, seen):
        out = rayservice.post_smoke(port, PLAN)
    assert (out["http_status"], out["attempt"], len(seen)) == (200, 3, 3)


def test_load_failed_ends_the_smoke_at_once():
    failed = (500, {"error": "load-failed", "detail": "the model failed to load: OSError: no weights"})
    with serving([failed]) as (port, seen), pytest.raises(GpuboxError) as e:
        rayservice.post_smoke(port, PLAN)
    assert (e.value.cls, e.value.code, len(seen)) == ("model-load", "load-failed", 1)
    assert "OSError: no weights" in e.value.cause


def test_a_refused_connection_is_tried_again():
    with serving([(200, {"ok": True})]) as (port, _):
        pass  # stopped: the port refuses now

    done = threading.Event()

    def again() -> None:
        time.sleep(1)
        with serving([(200, {"ok": True})], port=port):
            done.wait(30)

    thread = threading.Thread(target=again, daemon=True)
    thread.start()
    try:
        out = rayservice.post_smoke(port, PLAN)
    finally:
        done.set()
        thread.join(15)
    assert (out["http_status"], out["attempt"]) == (200, 2)


def test_post_smoke_waits_for_the_plans_bundle():
    """An old replica answers 2xx with its own bundle twice; the smoke waits on the schedule until the plan's does."""
    old = (200, {"ok": True}, {stamp.HEADER: "old"})
    with serving([old, old, (200, {"ok": True}, {stamp.HEADER: WANT})]) as (port, seen):
        out = rayservice.post_smoke(port, planned("eks-code-redeploy"))
    assert (out["http_status"], out["attempt"], len(seen)) == (200, 3, 3)


def test_in_place_an_answer_with_no_bundle_never_passes():
    """eks-code-redeploy of new code (deploy's new_code: strict): every replica of the plan checks its mount, so a 2xx
    with no header is an old one."""
    with serving([(200, {"ok": True})]) as (port, _), pytest.raises(GpuboxError) as e:
        rayservice.post_smoke(port, planned("eks-code-redeploy"), deadline_s=5, strict=True)
    assert (e.value.cls, e.value.code) == ("preflight", "not-the-plan")
    assert f"no {stamp.HEADER}" in e.value.cause and WANT[:12] in e.value.cause and "gpubox down -d" in e.value.fix


def test_elsewhere_no_bundle_passes_and_another_one_is_loading_until_the_deadline():
    """eks-deploy: a runtime copy from before the check sends no header and still deploys; a wrong one never passes."""
    with serving([(200, {"ok": True})]) as (port, _):
        assert rayservice.post_smoke(port, planned("eks-deploy"))["attempt"] == 1
    with serving([(200, {"ok": True}, {stamp.HEADER: "old"})]) as (port, seen), pytest.raises(GpuboxError) as e:
        rayservice.post_smoke(port, planned("eks-deploy"), deadline_s=5)
    assert (e.value.code, len(seen)) == ("not-the-plan", 1) and "bundle old" in e.value.cause


def test_in_place_with_the_same_code_a_copy_with_no_bundle_passes():
    """An in-place redeploy whose RayService carries no new bundle (an idle flip, a take-back: not strict) serves the
    same code on old and new replicas, so a runtime copy from before the check, with no header, still passes; a wrong
    header still waits."""
    with serving([(200, {"ok": True})]) as (port, _):
        assert rayservice.post_smoke(port, planned("eks-code-redeploy", code="none"))["attempt"] == 1


def test_a_deadline_on_a_refused_connection_is_the_timeout_not_an_old_bundle():
    """Review M2: a 2xx from another bundle, then a refused connection at the deadline: the error is the refusal's.

    The retry's port is held by a bound socket that never listens, so the kernel refuses the connection and no other
    process can take the port meanwhile. It used to rely on the stopped server's ephemeral port staying free for the
    5 s until the retry, and under `make test` another worker's own server took it and answered 401 (seen
    2026-11-22), which read as a product failure in the gate.
    """
    out: dict = {}

    def smoke(port: int) -> None:
        try:
            rayservice.post_smoke(port, planned("eks-deploy"), deadline_s=8)
        except GpuboxError as e:
            out["error"] = e

    with serving([(200, {"ok": True}, {stamp.HEADER: "old"})]) as (port, seen):
        thread = threading.Thread(target=smoke, args=(port,), daemon=True)
        thread.start()
        while not seen:  # the stale answer arrived; the server stops, so the retry 5 s later is refused
            time.sleep(0.01)
    with socket.socket() as claim:  # bound, never listening: connect gets ECONNREFUSED and the port stays ours
        claim.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        claim.bind(("127.0.0.1", port))
        thread.join(30)
    assert (out["error"].cls, out["error"].code) == ("invoke", "timeout"), out

"""T2 ($0, S3 only): SGLang on Ray Serve's job store in the real gpubox bucket (serve_runtime/sglang_jobs.py, research
2026-11-13): a result, its running and failed markers, status, ranged fetch parts and delete as Ops answers them, a
named job that is there already, and Engine's failure path against gpubox's real adapter on 127.0.0.1 (a node-rank
adapter, so ping answers with no SGLang, and its submit can't be served): the failure stays in S3 under the job's id.
Everything lives under spike/<run>/, which the reaper removes."""

import asyncio
import base64
import json
import threading
import time
from types import SimpleNamespace

import pytest

from gpubox.serve_runtime import sglang_jobs
from tests.harness.adapter_local import adapter_at  # noqa: F401  the fixture
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_preflight_paths import scoped

pytestmark = pytest.mark.aws


def test_the_job_store_answers_any_replica_from_s3(t2, adapter_at):  # noqa: F811
    run = harness.run_id("t2sj")
    a = harness.operator(run)
    s3, bucket = a.client("s3"), a.stack.bucket
    store = sglang_jobs.Store(s3, bucket, f"spike/{run}/jobs/")
    ops = sglang_jobs.Ops(store=store)
    say = lambda body: asyncio.run(ops.answer(json.dumps(body).encode()))  # noqa: E731
    data = bytes(range(256)) * (sglang_jobs.PART // 256) + b"tail"  # two parts
    try:
        assert say({"op": "status", "id": "q-0"})[0] == 404
        store.put("q-0", b"", sglang_jobs.RUNNING)
        assert say({"op": "status", "id": "q-0", "wait": 3}) == (200, {"id": "q-0", "status": "running"})  # polled

        async def held(body: dict) -> list[bytes]:  # a call longer than every_s, as Ops's HTTP front holds it
            got = await ops.held(json.dumps(body).encode(), every_s=1)
            assert not isinstance(got, tuple), got
            return [b async for b in got]

        chunks = asyncio.run(held({"op": "status", "id": "q-0", "wait": 3}))
        assert set(chunks[:-1]) == {b" "} and json.loads(b"".join(chunks))["status"] == "running"
        threading.Timer(1.5, store.drop, ("q-0", sglang_jobs.RUNNING)).start()  # the job's marker goes mid-call
        gone = json.loads(b"".join(asyncio.run(held({"op": "status", "id": "q-0", "wait": 4}))))
        assert (gone["error"], gone["http_status"]) == ("job-gone", 404)
        store.put("q-0", b"", sglang_jobs.RUNNING)
        assert say({"op": "submit", "id": "q-0"})[0] == 409  # the caller's name is taken: no second job under it
        assert say({"op": "fetch", "id": "q-0", "part": 0})[0] == 409 and say({"op": "delete", "id": "q-0"})[0] == 409
        assert say({"op": "status", "id": "q-0", "wait": 99})[0] == 400
        store.put("q-0", data, "", "video/mp4")
        store.drop("q-0", sglang_jobs.RUNNING)
        assert say({"op": "submit", "id": "q-0"})[0] == 409  # a result is there: delete it first
        status, st = say({"op": "status", "id": "q-0", "wait": 5})
        assert (status, st) == (
            200,
            {"id": "q-0", "status": "done", "parts": 2, "bytes": len(data), "media_type": "video/mp4"},
        )
        got = b"".join(base64.b64decode(say({"op": "fetch", "id": "q-0", "part": i})[1]["b64"]) for i in (0, 1))
        assert got == data and say({"op": "fetch", "id": "q-0", "part": 2})[0] == 400
        assert say({"op": "delete", "id": "q-0"}) == (200, {"id": "q-0", "deleted": True})
        assert say({"op": "status", "id": "q-0"})[0] == 404

        engine = sglang_jobs.Engine(store, adapter_at(1), ready_s=30)  # a rank that answers ping, not jobs
        asyncio.run(engine.check_health())
        ops.engine = SimpleNamespace(run=SimpleNamespace(remote=engine.run))  # Serve's handle, as a plain call
        status, doc = say({"op": "submit", "id": "q-1", "prompt": "a cat"})
        assert status == 503 and doc["error"] == "sglang-error", doc
        st = say({"op": "status", "id": "q-1"})[1]
        assert st["status"] == "failed" and "sglang-error" in st["error"], st
        with pytest.raises(TypeError):  # a failure inside the job is the job's too, and raised
            engine.job({"id": "q-2", "prompt": object()})
        assert say({"op": "status", "id": "q-2"})[1]["status"] == "failed" and not store._head("q-2", ".running")
        broken = sglang_jobs.Ops(store=sglang_jobs.Store(s3, "not:a:bucket", "jobs/"))
        assert asyncio.run(broken.answer(b'{"op": "status", "id": "q-0"}'))[0] == 503  # S3 refusing: a 5xx
    finally:
        assert t2.reap(run) == []


def test_an_id_is_taken_once_and_a_marker_with_no_heartbeat_goes_stale(t2, monkeypatch):
    """Review fixes 1, 4 and 5: two claims of one id, S3's conditional write lets one through; a heartbeat moves the
    marker on; one that stopped (a killed pod) reads failed past STALE_S, and delete and a new submit work again; a
    role that may not write jobs/ is a 503 naming the fix."""
    run = harness.run_id("t2sh")
    a = harness.operator(run)
    s3, bucket = a.client("s3"), a.stack.bucket
    store = sglang_jobs.Store(s3, bucket, f"spike/{run}/jobs/")
    ops = sglang_jobs.Ops(store=store)
    say = lambda body: asyncio.run(ops.answer(json.dumps(body).encode()))  # noqa: E731
    try:
        store.claim("c-0")
        with pytest.raises(sglang_jobs.Refused, match="queued or running"):
            store.claim("c-0")  # the second submit of one id
        monkeypatch.setattr(sglang_jobs, "HEARTBEAT_S", 1)
        modified = lambda: (store._head("c-0", sglang_jobs.RUNNING) or {}).get("LastModified")  # noqa: E731
        first, stop = modified(), threading.Event()
        threading.Thread(target=store.beat, args=("c-0", stop), daemon=True).start()
        time.sleep(2.5)
        stop.set()
        assert first is not None and modified() > first  # beaten
        assert say({"op": "status", "id": "c-0"})[1]["status"] == "running"
        monkeypatch.setattr(sglang_jobs, "STALE_S", 1)
        time.sleep(2.5)  # no beat since: its holder is gone
        st = say({"op": "status", "id": "c-0"})[1]
        assert (st["status"], st["error"]) == ("failed", sglang_jobs.STALE), st
        assert say({"op": "submit", "id": "c-0"})[0] == 409  # delete first, as for any failed job
        assert say({"op": "delete", "id": "c-0"}) == (200, {"id": "c-0", "deleted": True})
        assert say({"op": "status", "id": "c-0"})[0] == 404
        store.claim("c-0")  # the id is free again
        denied = scoped(t2.admin, a.stack.role_arn, ["s3:GetObject", "s3:ListBucket"], f"{run}-ro")
        old_role = sglang_jobs.Ops(store=sglang_jobs.Store(denied.client("s3"), bucket, f"spike/{run}/jobs/"))
        status, doc = asyncio.run(old_role.answer(b'{"op": "submit", "id": "c-1", "prompt": "a cat"}'))
        assert (status, doc["error"]) == (503, "jobs-access-denied") and "put-role-policy" in doc["message"], doc
    finally:
        assert t2.reap(run) == []

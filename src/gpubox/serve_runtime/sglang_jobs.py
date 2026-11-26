"""SGLang diffusion on Ray Serve ([eks] nodes = 1, research 2026-11-13): the Serve app an EKS deployment's RayService
runs as gpubox_serve.sglang_jobs:app, beside the `sglang` container gpubox's adapter fronts on 127.0.0.1 in the same
worker pod. Two deployments: Engine, one replica a node (max_ongoing_requests 1), runs one job inside its request and
puts the result in S3 at <prefix><job id>; Ops, on the head (no GPU, never queued behind a job), answers ping and
reads S3 for status, fetch and delete, so any replica's job is anyone's to read. The caller may name the job ("id"),
so it knows the key before the call returns. Stdlib only at import; boto3 (both pinned Ray images have it) and Ray
inside the functions that run in the pod. Ships only in an SGLang deployment's ConfigMap (ship.bundle.jobs_bundle)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import datetime as dt
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any

PART = 4 * 2**20  # the adapter's fetch part (adapter.PART): base64 keeps a reply under 6 MB
WAIT_MAX_S = 50  # the longest status long-poll, as the adapter's
READY_S = 45 * 60  # a cold node's weights copy and SGLang's load, which the replica's constructor waits out
POLL_S = 2
# A held call idle this long gets a space: a load balancer or NAT in its path (the EKS API's, under kubectl
# port-forward) drops a connection idle for 350 s, which cancelled queued jobs in the first real run (2026-11-14)
KEEPALIVE_S = 20
ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
RUNNING, FAILED = ".running", ".failed"  # the markers beside a job's result
# .running is refreshed every HEARTBEAT_S while the job is queued (Ops) or runs (Engine); one older than STALE_S lost
# its holder (a pod killed, a scale-in, a dropped queued call), so status says failed and delete and resubmit work
HEARTBEAT_S, STALE_S = 60, 300
STALE = "its replica or its call stopped before it ended (no heartbeat for 5 min): delete it, then submit it again"
DENIED = (
    "the deployment's role can't write its jobs/<id>/ prefix in the gpubox bucket (a role from before SGLang ran on "
    "Ray Serve): an admin runs gpubox bootstrap print --eks again and its put-role-policy line"
)
OPS = ("ping", "submit", "status", "fetch", "delete")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the pod's own adapter: never a proxy


class Refused(Exception):  # noqa: N818  an answer, not a failure
    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


def job_id(body: dict, *, new: bool = False) -> str:
    """The body's job id, checked; with `new`, one made up when the caller named none."""
    jid = body.get("id") if "id" in body or not new else uuid.uuid4().hex
    if not (isinstance(jid, str) and ID.fullmatch(jid)):
        raise Refused(400, "bad-request", "id must be 1 to 128 letters, digits, '_' or '-'")
    return jid


class Store:
    """A deployment's jobs in S3: <prefix><id> the result, <id>.running while it runs, <id>.failed its error."""

    def __init__(self, client, bucket: str, prefix: str):
        self.client, self.bucket, self.prefix = client, bucket, prefix

    @classmethod
    def from_env(cls) -> Store:
        import boto3  # in the pinned Ray images

        env = os.environ  # read here, never at import: a module's globals are the Serve controller's (spike trap 3)
        client = boto3.client("s3", region_name=env["GPUBOX_JOBS_REGION"])
        return cls(client, env["GPUBOX_JOBS_BUCKET"], env["GPUBOX_JOBS_PREFIX"])

    def _key(self, jid: str, mark: str = "") -> str:
        return f"{self.prefix}{jid}{mark}"

    def _head(self, jid: str, mark: str = "") -> dict | None:
        from botocore.exceptions import ClientError

        try:
            return self.client.head_object(Bucket=self.bucket, Key=self._key(jid, mark))
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

    def put(self, jid: str, data: bytes, mark: str = "", media_type: str = "text/plain") -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(jid, mark), Body=data, ContentType=media_type)

    def claim(self, jid: str) -> None:
        """The job's id, taken once: .running put only where none is (S3's conditional write), so two submits of one
        id never both run; 409 job-exists for an id with a result, an error or a live marker. A stale marker (its
        status says failed) is the caller's to delete first."""
        from botocore.exceptions import ClientError

        if self._head(jid) is not None or self._head(jid, FAILED) is not None:
            raise Refused(409, "job-exists", f"job {jid} is in S3 already: delete it first, or name another")
        try:
            self.client.put_object(Bucket=self.bucket, Key=self._key(jid, RUNNING), Body=b"", IfNoneMatch="*")
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in {"PreconditionFailed", "ConditionalRequestConflict"}:
                raise
            raise Refused(409, "job-exists", f"job {jid} is queued or running: name another") from None

    def beat(self, jid: str, stop: threading.Event) -> None:
        """.running refreshed every HEARTBEAT_S until `stop` (a thread's loop)."""
        while not stop.wait(HEARTBEAT_S):
            with contextlib.suppress(Exception):  # one missed beat is no failure: STALE_S allows four more
                self.put(jid, b"", RUNNING)

    def drop(self, jid: str, *marks: str) -> None:
        for m in marks:
            self.client.delete_object(Bucket=self.bucket, Key=self._key(jid, m))

    def status(self, jid: str) -> dict:
        """done (with parts and bytes, as the adapter's status says them), failed, running, or 404 job-gone."""
        if (h := self._head(jid)) is not None:
            size = int(h["ContentLength"])
            return {"status": "done", "parts": math.ceil(size / PART), "bytes": size, "media_type": h["ContentType"]}
        if self._head(jid, FAILED) is not None:
            body = self.client.get_object(Bucket=self.bucket, Key=self._key(jid, FAILED))["Body"].read()
            return {"status": "failed", "error": body.decode(errors="replace")[:2000]}
        if (h := self._head(jid, RUNNING)) is not None:
            age = dt.datetime.now(dt.timezone.utc) - h["LastModified"]
            return {"status": "failed", "error": STALE} if age.total_seconds() > STALE_S else {"status": "running"}
        raise Refused(404, "job-gone", "no job by that id in S3: it was deleted, or never ran")

    def fetch(self, jid: str, part: object) -> dict:
        st = self.status(jid)
        if st["status"] != "done":
            raise Refused(409, "not-done", f"the job is {st['status']}: fetch it once status says done")
        if type(part) is not int or not 0 <= part < st["parts"]:
            raise Refused(400, "bad-request", f"part must be a whole number below {st['parts']}")
        span = f"bytes={part * PART}-{min((part + 1) * PART, st['bytes']) - 1}"
        data = self.client.get_object(Bucket=self.bucket, Key=self._key(jid), Range=span)["Body"].read()
        return {
            "id": jid,
            "part": part,
            "parts": st["parts"],
            "media_type": st["media_type"],
            "b64": base64.b64encode(data).decode(),
        }


class Engine:
    """One replica beside its pod's SGLang: ready once the adapter's /ping answers (Serve routes nothing to a replica
    before its constructor returns), unhealthy when it stops answering, one job at a time."""

    def __init__(self, store: Store | None = None, url: str | None = None, ready_s: float = READY_S):
        self.url = url or os.environ["GPUBOX_SGLANG_URL"]  # in __init__, as Store.from_env reads its own
        self.store = store or Store.from_env()
        end = time.monotonic() + ready_s
        while (got := self.call({"op": "ping"}, timeout=10))[0] != 200:
            if time.monotonic() >= end:
                raise RuntimeError(f"SGLang didn't load in {ready_s:.0f} s: {got[1]}")
            time.sleep(POLL_S)
        self.info = got[1]

    def call(self, body: dict, timeout: float = 90) -> tuple[int, dict]:
        """One adapter call: (status, its JSON answer); 503 sglang-error when nothing answers."""
        req = urllib.request.Request(  # noqa: S310  the pod's own http URL
            f"{self.url}/invocations", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            try:
                with OPENER.open(req, timeout=timeout) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read() or b"{}")
        except (OSError, ValueError) as e:
            return 503, {"error": "sglang-error", "message": f"SGLang didn't answer: {type(e).__name__}"}

    def healthy(self) -> None:
        if (got := self.call({"op": "ping"}, timeout=10))[0] != 200:
            raise RuntimeError(f"the adapter's ping answered {got[0]}: {got[1]}")

    async def check_health(self) -> None:  # Serve's health check: off the event loop, as the job is
        await asyncio.to_thread(self.healthy)

    async def run(self, body: dict) -> tuple[int, dict]:
        """Serve's call: the job in a thread, so the replica's loop still answers its health checks, held to its end
        even when the call is cancelled (to_the_end): the replica stays busy, so Serve neither sends it a second job nor
        scales it in mid-job, and the result still lands in S3."""
        return await to_the_end(self.job, body)

    def job(self, body: dict) -> tuple[int, dict]:
        """The job `body` (its "id" Ops's) on the adapter: submit, wait, fetch every part, the result to S3, then the
        adapter's copy deleted. The answer is S3's status; a refusal is the adapter's own, and stays in S3 too."""
        jid, stop = body["id"], threading.Event()
        self.store.put(jid, b"", RUNNING)
        threading.Thread(target=self.store.beat, args=(jid, stop), daemon=True).start()
        try:
            status, doc = self.call({**{k: v for k, v in body.items() if k != "id"}, "op": "submit"}, timeout=360)
            while status == 200 and doc.get("status") in {"queued", "running"}:
                status, doc = self.call({"op": "status", "id": doc["id"], "wait": WAIT_MAX_S})
            if status == 200 and doc["status"] == "done":
                parts = [self.call({"op": "fetch", "id": doc["id"], "part": i}) for i in range(doc["parts"])]
                if all(p[0] == 200 for p in parts):
                    self.store.put(jid, b"".join(base64.b64decode(p[1]["b64"]) for p in parts), "", doc["media_type"])
                    self.call({"op": "delete", "id": doc["id"]})
                    return 200, {"id": jid, **self.store.status(jid)}
                status, doc = next(p for p in parts if p[0] != 200)
            said = doc.get("error", "") if status == 200 else json.dumps(doc)
            self.store.put(jid, str(said).encode(), FAILED)
            return (200, {"id": jid, **self.store.status(jid)}) if status == 200 else (status, doc)
        except Exception as e:
            self.store.put(jid, f"{type(e).__name__}: {e}"[:2000].encode(), FAILED)
            raise
        finally:
            stop.set()
            self.store.drop(jid, RUNNING)


async def to_the_end(fn, *args):
    """fn(*args) in a thread, awaited until it ends even when this call is cancelled (the cancel re-raised then)."""
    task, cancelled = asyncio.ensure_future(asyncio.to_thread(fn, *args)), False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return task.result()


class Ops:
    """The app's ingress, on the head: every call's op; a submit goes to Engine through `engine` (Serve's handle,
    whose queue holds it until a replica is free), the rest to S3."""

    def __init__(self, engine: Any = None, store: Store | None = None):  # engine: Engine's DeploymentHandle
        self.engine = engine
        self.store = store or Store.from_env()
        self.output = os.environ.get("GPUBOX_SGLANG_OUTPUT", "")
        self.calls: set[asyncio.Task] = set()  # each held answer: asyncio keeps only a weak reference to a task

    async def held(self, raw: bytes, every_s: float = KEEPALIVE_S):
        """answer's (status, doc) when it comes within `every_s`; else the call is held: an async iterator of bytes,
        a space every `every_s` while the job runs (JSON allows leading whitespace), then the answer, a status other
        than 200 inside it as `http_status`, since the held call has sent its 200. The answer is its own task, strongly
        held (a caller that drops cancels the wait); whether Serve then cancels a queued handle call is Serve's."""
        task = asyncio.ensure_future(self.answer(raw))
        self.calls.add(task)
        task.add_done_callback(self.calls.discard)
        done, _ = await asyncio.wait({task}, timeout=every_s)
        if done:
            return task.result()

        async def body():
            while not (await asyncio.wait({task}, timeout=every_s))[0]:
                yield b" "
            status, doc = task.result()
            yield json.dumps(doc if status == 200 else {**doc, "http_status": status}).encode()

        return body()

    async def answer(self, raw: bytes) -> tuple[int, dict]:
        try:
            try:
                body = json.loads(raw or b"{}")
            except (ValueError, RecursionError):
                raise Refused(400, "bad-request", "the body isn't JSON") from None
            op = body.get("op", "ping") if isinstance(body, dict) else None
            if not isinstance(op, str) or op not in OPS:
                raise Refused(400, "bad-request", f"the body is a JSON object whose op is one of {', '.join(OPS)}")
            if op == "ping":
                return 200, {"ok": True, "output": self.output}
            if op == "submit":
                jid, stop = job_id(body, new=True), threading.Event()
                await asyncio.to_thread(self.store.claim, jid)
                threading.Thread(target=self.store.beat, args=(jid, stop), daemon=True).start()  # while it queues
                try:
                    return await self.engine.run.remote({**body, "id": jid})
                finally:
                    stop.set()
            return 200, await asyncio.to_thread(getattr(self, op), job_id(body), body)
        except Refused as e:
            return e.status, {"error": e.error, "message": e.message}
        except Exception as e:  # an engine gone mid-job, S3 refusing: a server error, never a 200
            if "AccessDenied" in str(e):
                return 503, {"error": "jobs-access-denied", "message": DENIED}
            return 503, {"error": "sglang-error", "message": f"{type(e).__name__}: {e}"[:2000]}

    def status(self, jid: str, body: dict) -> dict:
        wait = body.get("wait", 0)
        if isinstance(wait, bool) or not isinstance(wait, int | float) or not 0 <= wait <= WAIT_MAX_S:
            raise Refused(400, "bad-request", f"wait must be 0 to {WAIT_MAX_S} seconds")
        end = time.monotonic() + wait
        while (st := self.store.status(jid))["status"] == "running" and time.monotonic() < end:
            time.sleep(POLL_S)
        return {"id": jid, **st}

    def fetch(self, jid: str, body: dict) -> dict:
        return self.store.fetch(jid, body.get("part"))

    def delete(self, jid: str, _body: dict) -> dict:
        if self.store.status(jid)["status"] == "running":
            raise Refused(409, "not-done", "the job is running: delete it once it ends")
        self.store.drop(jid, "", FAILED, RUNNING)  # a stale marker too
        return {"id": jid, "deleted": True}


def __getattr__(name: str):
    if name == "app":
        return _app()  # pragma: no cover - inside the pinned Ray image only (the cluster tier)
    raise AttributeError(name)


def _app():  # pragma: no cover - Ray Serve's import of the app, inside the pinned Ray image only (the cluster tier)
    from ray import serve
    from starlette.responses import JSONResponse, StreamingResponse

    class Front(Ops):
        async def __call__(self, request):
            got = await self.held(await request.body())
            if isinstance(got, tuple):
                return JSONResponse(got[1], status_code=got[0])
            return StreamingResponse(got, media_type="application/json")

    return serve.deployment(name="Ops")(Front).bind(serve.deployment(name="Engine")(Engine).bind())

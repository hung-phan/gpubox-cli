"""The /r/ surface on real uvicorn (Task 8): auth, browser refusal, the deployed contract's routes, the checks before
any AWS call, local answers, the TEI translations' local half, the access log, and the OpenAI SDK's view of them.
There are no AWS credentials here, so a request that passes every check ends at the session step; the AWS path runs
in T2 (tests/integration/aws/test_t2_invoke.py for the raw call, Task 12's test_t2_vllm.py through the proxy). The
loopback-only rule for other peers (R31) is checked where another address exists: test_ui_exposed.py's namespace."""

import asyncio
import concurrent.futures
import contextlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import anyio.to_thread
import httpx
import openai
import pytest
from starlette.testclient import TestClient

from gpubox import state
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.ui.access_log import ACCESS_LOG_FILE, AccessLog, CallRecord
from gpubox.ui.answers import ProxyError
from gpubox.ui.context import Launch
from gpubox.ui.limits import Limits
from gpubox.ui.proxy import loopback_peer
from gpubox.ui.proxy_key import KEY_FILE, ProxyKey
from gpubox.ui.server import THREAD_TOKENS, UiServer, build_app
from tests.harness.helpers import DEP, NO_AWS, deployed

REPO = Path(__file__).resolve().parents[3]
OTHER = "tei-app-0a1b2c"
CHAT = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict()
TEI = catalog.load().contract("embeddings", "tei", deployment=OTHER, models=(OTHER,)).to_dict()


@pytest.fixture
def srv(gpubox_home, tmp_path, monkeypatch):
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(DEP, contract=CHAT)
    s = UiServer(0).start_in_thread()
    try:
        yield s
    finally:
        s.stop()


def base(s, dep: str = DEP) -> str:
    return f"http://127.0.0.1:{s.launch.port}/r/{dep}"


def auth() -> dict:
    return {"authorization": f"Bearer {ProxyKey.home().get()}"}


def sdk(s, dep: str = DEP) -> openai.OpenAI:
    return openai.OpenAI(base_url=base(s, dep) + "/v1", api_key=ProxyKey.home().get(), max_retries=0)


def post(s, route: str, body: bytes = b"{}", dep: str = DEP, **headers) -> httpx.Response:
    return httpx.post(
        base(s, dep) + route,
        headers={**auth(), "content-type": "application/json", **headers},
        content=body,
        timeout=30,
    )


def code(r: httpx.Response) -> tuple[int, str]:
    err = r.json()["error"]
    return r.status_code, err["code"] if isinstance(err, dict) else r.json()["error_type"]


def test_the_key_file_is_private_and_stable_until_rotated(srv, gpubox_home):
    path = gpubox_home / ".gpubox" / KEY_FILE
    assert path.stat().st_mode & 0o777 == 0o600
    first = ProxyKey.home().get()
    assert ProxyKey.home().get() == first != ProxyKey.home().get(rotate=True)
    assert path.stat().st_mode & 0o777 == 0o600 and path.read_text() == ProxyKey.home().get() + "\n"
    assert [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []  # no temp file left


def test_a_key_file_other_users_can_read_or_that_is_a_link_is_refused(gpubox_home, tmp_path):
    """The key is the human side's: read through no link, never from a FIFO, and refused when others can read it.
    A file that holds no key gets a new one; --rotate-key replaces even a link there, never what it points to."""
    path = gpubox_home / ".gpubox" / KEY_FILE
    key = ProxyKey.home().get()
    path.chmod(0o644)
    with pytest.raises(GpuboxError) as e:
        ProxyKey.home().get()
    assert (e.value.cls, e.value.code) == ("preflight", "proxy-key-mode") and "--rotate-key" in e.value.fix
    path.chmod(0o600)
    path.write_text("not a key\n")
    assert ProxyKey.home().get() != key and len(ProxyKey.home().get()) == 43
    path.write_text("x" * 300)  # over the cap: never a key, so a new one
    assert len(ProxyKey.home().get()) == 43
    # T-4: exactly at KEY_CAP a padded key is read; one byte more is refused by the cap itself (KEY_RE would take it)
    from gpubox.ui.proxy_key import KEY_CAP

    good = ProxyKey.home().get()
    path.write_text(good + " " * (KEY_CAP - len(good) - 1) + "\n")
    assert path.stat().st_size == KEY_CAP and ProxyKey.home().get() == good
    path.write_text(good + " " * (KEY_CAP - len(good)) + "\n")
    assert path.stat().st_size == KEY_CAP + 1 and ProxyKey.home().get() != good
    target = tmp_path / "elsewhere"
    target.write_text(ProxyKey.home().get() + "\n")
    target.chmod(0o600)
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(GpuboxError) as e:
        ProxyKey.home().get()
    assert e.value.code == "proxy-key-file" and "symlink" in e.value.cause
    fresh = ProxyKey.home().get(rotate=True)
    assert not path.is_symlink() and path.read_text() == fresh + "\n" and target.read_text() != fresh + "\n"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(GpuboxError) as e:  # opened without waiting for a writer, then refused
        ProxyKey.home().get()
    assert e.value.code == "proxy-key-file" and "regular file" in e.value.cause
    path.unlink()
    path.mkdir()
    with pytest.raises(GpuboxError) as e:  # a folder can't be replaced by the new key: nothing changes
        ProxyKey.home().get(rotate=True)
    assert e.value.code == "proxy-key-file" and "can't be written" in e.value.cause
    assert path.is_dir() and [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_concurrent_first_starts_agree_on_one_key(gpubox_home):
    """M4: gpubox ui processes starting together with no key file: exactly one new key is linked into place (os.link
    fails for the others), and every other starter reads that one back, so no server holds a key the file doesn't. 16
    threads released at once stand in for them."""
    import threading

    barrier, keys = threading.Barrier(16), []

    def start() -> None:
        barrier.wait()
        keys.append(ProxyKey.home().get())

    threads = [threading.Thread(target=start) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    path = gpubox_home / ".gpubox" / KEY_FILE
    assert len(keys) == 16 and set(keys) == {path.read_text().strip()}
    assert [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")] == []


def test_an_access_log_that_is_a_link_stops_gpubox_ui_before_it_binds(gpubox_home, tmp_path):
    root = gpubox_home / ".gpubox"
    root.mkdir(mode=0o700)
    (root / ACCESS_LOG_FILE).symlink_to(tmp_path / "elsewhere.log")
    with pytest.raises(GpuboxError) as e:
        UiServer(0)
    assert (e.value.cls, e.value.code) == ("preflight", "proxy-log") and not (tmp_path / "elsewhere.log").exists()


def test_the_access_log_find_reads_newest_first_and_skips_what_gpubox_never_wrote(gpubox_home):
    """The access log is read line by line, never whole: a line longer than any gpubox writes is skipped unparsed
    (here a cap+1 line that holds the ID), a rotated file that isn't a regular file is skipped, and so is a line that
    names the ID but isn't a call's record. Past the file cap nothing more is read."""
    root = gpubox_home / ".gpubox"
    root.mkdir(mode=0o700)
    rid = "gbx-00000000000000aa"
    line = json.dumps({"t": 2.0, "deployment": DEP, "route": "/", "request_id": rid, "status": 200, "ms": 3})
    padded = json.dumps({"request_id": rid, "pad": "x" * 64})
    (root / ACCESS_LOG_FILE).write_text(padded + "\n" + json.dumps({"request_id": rid, "t": "late"}) + "\n")
    log = AccessLog(root)
    assert log.find(rid, line_cap=32) is None  # the padded line is past the cap: skipped, never parsed
    (root / f"{ACCESS_LOG_FILE}.1").mkdir()  # not a file: skipped
    (root / f"{ACCESS_LOG_FILE}.2").write_text(line + "\n")
    assert log.find(rid) == CallRecord(DEP, "/", 2.0, 3, 200, request_id=rid)
    assert log.find(rid, file_cap=8) is None  # the whole line is past the file cap: not read
    assert log.find("gbx-00000000000000bb") is None


def test_no_key_a_wrong_key_and_browser_requests_are_refused(srv):
    assert httpx.get(base(srv) + "/v1/models").status_code == 401
    wrong = httpx.get(base(srv) + "/v1/models", headers={"authorization": "Bearer nope"})
    assert code(wrong) == (401, "unauthorized") and wrong.headers["www-authenticate"] == "Bearer"
    assert (
        httpx.get(base(srv) + "/v1/models", headers={"authorization": f"Basic {ProxyKey.home().get()}"}).status_code
        == 401
    )
    r = httpx.post(base(srv) + "/v1/chat/completions", headers={**auth(), "origin": "http://evil.example"}, json={})
    assert (r.status_code, r.json()["error"]["code"]) == (403, "browser-request")
    assert httpx.get(base(srv) + "/", headers={**auth(), "sec-fetch-site": "cross-site"}).status_code == 403
    host = httpx.get(base(srv) + "/v1/models", headers={**auth(), "host": "attacker.example"})
    assert code(host) == (403, "bad-host")
    upper = httpx.get(base(srv) + "/v1/models", headers={**auth(), "host": f"LOCALHOST:{srv.launch.port}"})
    assert upper.status_code == 200  # a name is case-insensitive, as the Guard compares it (R29)
    ok = httpx.get(base(srv) + "/", headers=auth())
    assert "access-control-allow-origin" not in ok.headers
    assert ok.headers.get_list("cache-control") == ["no-store"] and ok.headers["x-frame-options"] == "DENY"


def test_discovery_and_models_are_answered_locally(srv):
    d = httpx.get(base(srv) + "/", headers=auth()).json()
    assert (d["task"], d["engine"], d["openai_base_url"]) == ("chat", "vllm", base(srv) + "/v1")
    assert [r["path"] for r in d["routes"]] == ["/v1/chat/completions", "/v1/completions"]
    assert all(r["stream"] for r in d["routes"])
    assert d["limits"] == {"request_bytes": 6_291_456, "response_s": 60, "stream_s": 480}  # Task 11: streams run on
    assert [m.id for m in sdk(srv).models.list()] == [DEP, "org/m"]
    via = httpx.get(f"http://localhost:{srv.launch.port}/r/{DEP}", headers=auth()).json()  # the Host it was called on
    assert via["base_url"] == f"http://localhost:{srv.launch.port}/r/{DEP}"


def test_r_refuses_an_unknown_model_name_with_the_names_that_work(srv):
    with pytest.raises(openai.NotFoundError) as e:
        sdk(srv).chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    assert e.value.code == "model-not-found" and DEP in e.value.message
    assert e.value.request_id is not None and e.value.request_id.startswith("gbx-")


def test_r_encoded_and_near_miss_paths(srv):
    near = post(srv, "/v1/chat/completions/")
    assert near.json()["error"]["code"] == "unknown-route" and "/v1/chat/completions" in near.json()["error"]["message"]
    assert post(srv, "//v1/chat/completions").json()["error"]["code"] == "bad-route"
    encoded = post(srv, "/v1%2Fchat%2Fcompletions", json.dumps({"model": DEP}).encode())
    assert encoded.json()["error"]["code"] not in {"unknown-route", "bad-route"}  # it is the chat route: it met AWS
    assert code(post(srv, "/metrics")) == (404, "unknown-route")  # vLLM's own metrics: never (R60)
    hidden = httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{DEP[:-1]}%{ord(DEP[-1]):02x}/v1/chat/completions",
        headers=auth(),
        content=b"{}",
    )
    assert code(hidden) == (400, "bad-route")  # the deployment itself percent-encoded: read once, not twice


def test_checks_before_aws_answer_in_the_routes_family(srv):
    r = post(srv, "/v1/chat/completions", b"x", **{"content-type": "text/plain"})
    assert (r.status_code, r.json()["error"]["type"]) == (415, "invalid_request_error")
    big = post(srv, "/v1/chat/completions", b"x" * 6_291_457)
    assert code(big) == (413, "body-too-large")
    get = httpx.get(base(srv) + "/v1/chat/completions", headers=auth())
    assert code(get) == (405, "method-not-allowed") and get.headers["allow"] == "POST"
    assert code(post(srv, "/v1/chat/completions", b"{}", accept="a" * 1025)) == (400, "bad-request")
    unknown = post(srv, "/v1/chat/completions", dep="other-app-000000")
    assert code(unknown) == (404, "unknown-deployment")
    assert code(post(srv, "/v1/chat/completions", dep="Not-An-Id")) == (404, "unknown-deployment")


def test_a_request_that_passes_every_check_meets_aws_and_is_not_a_500(srv):
    with pytest.raises(openai.APIStatusError) as e:
        sdk(srv).chat.completions.create(model=DEP, messages=[{"role": "user", "content": "hi"}])
    assert e.value.status_code in {403, 502} and "arn:" not in e.value.message
    assert e.value.code == "no-credentials"


def test_a_deployment_with_no_account_or_taken_down_is_refused_before_aws(srv):
    entry = state.get_deployment(DEP) or {}
    state.put_deployment(DEP, {k: v for k, v in entry.items() if k != "account"})
    assert code(post(srv, "/v1/chat/completions")) == (409, "unpinned")
    assert httpx.get(base(srv) + "/", headers=auth()).status_code == 200  # discovery needs no account
    state.update_deployment(DEP, account="123456789012", state="deleted")
    assert code(post(srv, "/v1/chat/completions")) == (404, "not-deployed")


def test_r_uses_the_deployed_contract_not_the_edited_file(srv, tmp_path):
    (tmp_path / "gpubox.toml").write_text('v = 1\ndeployment = "x"\n')  # an edit after deploy: never read
    assert httpx.get(base(srv) + "/", headers=auth()).json()["task"] == "chat"


def test_every_answer_carries_a_request_id_and_errors_quote_it(srv):
    r = post(srv, "/v1/embeddings")
    rid = r.headers["x-request-id"]
    assert re.fullmatch(r"gbx-[0-9a-f]{16}", rid) and r.json()["error"]["request_id"] == rid
    assert httpx.get(base(srv) + "/", headers=auth()).headers["x-request-id"] != rid


def test_each_call_is_one_access_log_line_that_logs_request_id_finds(srv, gpubox_home):
    """No bodies or headers in it: the time, deployment, route, status, duration, request ID and sizes. The file is
    0600, and AccessLog.find reads it back."""
    r = post(srv, "/v1/chat/completions", json.dumps({"model": DEP, "messages": []}).encode())
    rid = r.headers["x-request-id"]
    path = gpubox_home / ".gpubox" / ACCESS_LOG_FILE
    assert path.stat().st_mode & 0o777 == 0o600
    call = AccessLog(state.root()).find(rid)
    assert call is not None and r.status_code in {403, 502}
    assert (call.deployment, call.route, call.request_id, call.status) == (
        DEP,
        "/v1/chat/completions",
        rid,
        r.status_code,
    )
    assert call.bytes_in == len(r.request.content) and call.bytes_out == len(r.content)
    assert "messages" not in path.read_text() and "authorization" not in path.read_text().lower()
    start, end = call.window()
    assert end.timestamp() - start.timestamp() == pytest.approx(10 + call.ms / 1000)


def test_a_tei_deployment_takes_openai_embeddings_and_cohere_rerank(srv, tmp_path):
    """D1: the OpenAI SDK's embeddings call (base64 by default) reaches the session step on a TEI deployment, its
    checks made against TEI's limits; TEI-native /embed passes through as it is. (TEI's replies are translated in
    test_proxy_rules.py, on spike V's recorded data; the real call is T2.)"""
    state.put_deployment(OTHER, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(OTHER, contract=TEI)
    with pytest.raises(openai.APIStatusError) as e:
        sdk(srv, OTHER).embeddings.create(model=OTHER, input=["a", "b"])
    assert e.value.code == "no-credentials"
    over = post(srv, "/v1/embeddings", json.dumps({"input": ["x"] * 33}).encode(), dep=OTHER)
    assert code(over) == (413, "too-many-inputs") and over.json()["error"]["type"] == "invalid_request_error"
    assert code(post(srv, "/v1/embeddings", b'{"input": []}', dep=OTHER)) == (400, "bad-request")
    assert code(post(srv, "/embed", b'{"inputs": "x"}', dep=OTHER)) == (403, "no-credentials")
    assert code(post(srv, "/v1/rerank", b'{"query": "q", "documents": ["d"]}', dep=OTHER)) == (404, "unknown-route")
    d = httpx.get(base(srv, OTHER) + "/", headers=auth()).json()
    assert "stream_s" not in d["limits"]  # TEI streams nothing
    assert [(r["path"], r.get("proxy_only", False)) for r in d["routes"]] == [
        ("/embed", False),
        ("/v1/embeddings", True),
    ]


def test_a_ray_rerank_deployment_takes_cohere_rerank_as_tei_does(srv, tmp_path):
    """E1: the rerank Ray app serves TEI's /rerank, so Cohere's /v1/rerank is translated to it (sent with
    route=/rerank) and reaches the session step, held to the same 32 documents."""
    state.put_deployment(OTHER, {"target": "sagemaker", "state": "initialized", "app_dir": str(tmp_path)})
    deployed(OTHER, contract=catalog.load().contract("text-ranking", "ray", deployment=OTHER).to_dict())
    assert code(post(srv, "/v1/rerank", b'{"query": "q", "documents": ["d"]}', dep=OTHER)) == (403, "no-credentials")
    over = post(srv, "/v1/rerank", json.dumps({"query": "q", "documents": ["d"] * 33}).encode(), dep=OTHER)
    assert code(over) == (413, "too-many-inputs")
    assert code(post(srv, "/rerank", b'{"query": "q", "texts": ["d"]}', dep=OTHER)) == (403, "no-credentials")


def _no_credentials():
    """A real session as Sessions holds one after connect(), in a process with no credentials to sign with."""
    import boto3

    from gpubox.targets.sagemaker.aws import Aws, Stack

    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.7-draft")
    return Aws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)


def test_a_held_session_builds_the_deployments_clients_once_and_the_call_reads_the_copy_count(srv, gpubox_home):
    """With the deployment's session held (as after a connect), /r/ builds its clients once (Sessions.clients, under
    the lock) and goes on to the copy-count read, which can't be signed here: no-credentials from the call itself
    (502), so the session isn't dropped. drop() forgets the clients with the session."""
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    key = (DEP, "us-east-1", "123456789012")
    srv.sessions._by_dep[key] = _no_credentials()
    r = post(srv, "/v1/chat/completions", json.dumps({"model": DEP, "messages": []}).encode())
    assert code(r) == (502, "no-credentials") and r.json()["error"]["request_id"] == r.headers["x-request-id"]
    assert r.headers["x-should-retry"] == "false"  # the SDK's own retries can't make credentials appear
    held = srv.sessions._clients[key]
    assert srv.sessions.clients(*key) is held  # built once
    post(srv, "/v1/chat/completions", b"{}")
    assert srv.sessions._clients[key] is held
    srv.sessions.drop(DEP)
    assert key not in srv.sessions._clients and key not in srv.sessions._by_dep


def test_a_broken_deployed_contract_is_a_bug_with_a_traceback_id(srv, capfd):
    plan = json.loads(state.plan_path(DEP).read_text())
    state.atomic_write_json(state.plan_path(DEP), {**plan, "contract": {"task": "chat", "engine": "vllm", "routes": 1}})
    r = post(srv, "/v1/chat/completions")
    err = r.json()["error"]
    assert (r.status_code, err["code"], err["type"]) == (500, "internal-error", "server_error")
    assert "traceback" in err["message"] and "TypeError" not in err["message"]
    assert "internal error" in capfd.readouterr().err  # the traceback: gpubox ui's terminal's


def test_a_client_that_goes_away_mid_upload_is_not_a_bug(srv, capfd):
    import socket

    port = srv.launch.port
    head = (
        f"POST /r/{DEP}/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Authorization: Bearer {ProxyKey.home().get()}\r\nContent-Type: application/json\r\nContent-Length: 1000\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(head.encode() + b'{"model": ')
    time.sleep(1)  # the server reads on and meets the disconnect
    assert httpx.get(base(srv) + "/", headers=auth()).status_code == 200
    assert "internal error" not in capfd.readouterr().err


def test_a_full_deployment_answers_429_before_reading_the_body(srv):
    """M2: the call slot is taken before the body is read, so a burst past the cap buffers and parses nothing: with
    every slot of the deployment held, a POST that declares 1000 bytes and sends none is answered 429 at once."""
    import contextlib
    import socket

    from gpubox.invoke import PROXY_CALLS

    limits, port = srv.server.config.app.state.limits, srv.launch.port
    head = (
        f"POST /r/{DEP}/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {ProxyKey.home().get()}"
        "\r\nContent-Type: application/json\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n"
    )
    reply = b""
    with contextlib.ExitStack() as held:
        for _ in range(PROXY_CALLS):
            held.enter_context(limits.enter(DEP, "call"))
        with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
            s.sendall(head.encode())  # no body follows: an answer can't have waited for one
            with contextlib.suppress(TimeoutError):
                while chunk := s.recv(65536):
                    reply += chunk
    assert reply.startswith(b"HTTP/1.1 429") and b"proxy-busy" in reply, reply[:200]
    assert post(srv, "/v1/chat/completions").status_code == 403  # the slots are free again: on to the session


def test_50_parallel_requests_stay_answered_and_the_page_stays_up(srv):
    """Review Focus 6: 50 SDK-shaped calls at once (each ends at the session step: no AWS credentials here) all get
    an answer, none a 500, and a discovery GET made meanwhile answers within a second."""

    def one(_):
        return post(srv, "/v1/chat/completions", json.dumps({"model": DEP, "messages": []}).encode()).status_code

    with concurrent.futures.ThreadPoolExecutor(50) as pool:
        futures = [pool.submit(one, i) for i in range(50)]
        t0 = time.monotonic()
        assert httpx.get(base(srv) + "/", headers=auth(), timeout=5).status_code == 200
        assert time.monotonic() - t0 < 1.0
        statuses = [f.result() for f in futures]
    assert all(s in {403, 429, 502} for s in statuses) and 500 not in statuses


def test_the_server_loop_has_room_for_the_proxys_threads(srv):
    """R28: AnyIO's default pool is 40 threads, per event loop; gpubox ui's loop has THREAD_TOKENS."""

    async def tokens() -> float:
        await asyncio.sleep(0)  # read on the server's loop, as its handlers run
        return anyio.to_thread.current_default_thread_limiter().total_tokens

    assert srv.loop is not None
    assert asyncio.run_coroutine_threadsafe(tokens(), srv.loop).result(5) == THREAD_TOKENS == 128


def test_the_limits_answer_429_when_full_and_free_their_slot():
    limits = Limits(calls=1, streams=1)
    with limits.enter("d", "call"):
        with pytest.raises(ProxyError) as e, limits.enter("d", "call"):
            pass
        assert (e.value.status, e.value.headers["retry-after"]) == (429, "1")
        with limits.enter("d", "stream"), limits.enter("other", "call"):
            pass
    with limits.enter("d", "call"):
        pass
    # Task 11: streams also have a cap across deployments (a stream holds a worker thread while it waits for a part)
    from gpubox.invoke import PROXY_STREAMS_TOTAL

    assert Limits(calls=1, streams=1).caps["streams_total"] == PROXY_STREAMS_TOTAL == 64
    total = Limits(calls=1, streams=2, streams_total=2)
    with total.enter("a", "stream"), total.enter("b", "stream"):
        with pytest.raises(ProxyError) as e, total.enter("c", "stream"):
            pass
        assert e.value.status == 429 and "across every deployment" in e.value.message
        with total.enter("c", "call"):  # calls aren't streams
            pass
    with total.enter("c", "stream"):
        pass
    assert total.held == {("a", "stream"): 0, ("b", "stream"): 0, ("c", "stream"): 0, ("c", "call"): 0}


def test_a_streaming_request_takes_a_stream_slot_of_its_own_then_meets_aws(srv):
    """Task 11: "stream": true on a route that streams (vLLM's) takes one of the deployment's stream slots before any
    AWS call: with all of them held it is 429 proxy-busy, while a buffered call still goes on. Either goes on to the
    session step (no AWS credentials here), and every slot is free again after."""
    from gpubox.invoke import PROXY_STREAMS

    limits = srv.server.config.app.state.limits
    streaming = json.dumps({"model": DEP, "messages": [], "stream": True}).encode()
    buffered = json.dumps({"model": DEP, "messages": [], "stream": False}).encode()
    assert code(post(srv, "/v1/chat/completions", streaming)) == (403, "no-credentials")
    with contextlib.ExitStack() as held:
        for _ in range(PROXY_STREAMS):
            held.enter_context(limits.enter(DEP, "stream"))
        busy = post(srv, "/v1/chat/completions", streaming)
        assert code(busy) == (429, "proxy-busy") and busy.headers["retry-after"] == "1"
        assert code(post(srv, "/v1/chat/completions", buffered)) == (403, "no-credentials")
    assert limits.held[DEP, "stream"] == 0 and limits.held[DEP, "call"] == 0


def test_a_stream_with_a_held_session_reads_the_copy_count_first_and_frees_its_slot(srv, gpubox_home):
    """With the deployment's session held, the stream branch builds its clients and opens the stream (SageMakerCaller.stream):
    the copy count comes first and can't be signed here, so no-credentials from the call itself (502, never a wake),
    and the stream slot is released."""
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    srv.sessions._by_dep[DEP, "us-east-1", "123456789012"] = _no_credentials()
    r = post(srv, "/v1/chat/completions", json.dumps({"model": DEP, "messages": [], "stream": True}).encode())
    assert code(r) == (502, "no-credentials") and r.json()["error"]["request_id"] == r.headers["x-request-id"]
    assert srv.server.config.app.state.limits.held[DEP, "stream"] == 0


def _upload(srv, pieces: list[bytes], gap_s: float, length: int | None = None) -> bytes:
    """A raw /r/ POST whose body goes out in `pieces`, `gap_s` apart (a slow link: R31's ssh -L from another machine),
    then the whole reply as the server sent it."""
    import socket

    port, body = srv.launch.port, b"".join(pieces)
    head = (
        f"POST /r/{DEP}/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {ProxyKey.home().get()}"
        f"\r\nContent-Type: application/json\r\nContent-Length: {length or len(body)}\r\nConnection: close\r\n\r\n"
    )
    reply = b""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(head.encode())
        for piece in pieces:
            time.sleep(gap_s)
            with contextlib.suppress(OSError):  # the server may answer (and close) before the last piece
                s.sendall(piece)
        while chunk := s.recv(65536):
            reply += chunk
    return reply


def test_an_upload_that_stalls_is_refused_and_frees_its_call_slot(srv, monkeypatch):
    """Task 8 re-review N1, fix round 1 M1: an authenticated upload that stops sending would hold a call slot until the
    client gave up. A body that sends nothing for BODY_IDLE_S (lowered here) is 408 body-timeout, and the slot is free
    again."""
    from gpubox.ui import proxy

    monkeypatch.setattr(proxy, "BODY_IDLE_S", 0.5)
    t0 = time.monotonic()
    reply = _upload(srv, [b'{"model": '], 0, length=1000)  # and then nothing more
    assert reply.startswith(b"HTTP/1.1 408") and b"body-timeout" in reply and b"no bytes for 0.5 s" in reply, reply
    assert time.monotonic() - t0 < 5 and srv.server.config.app.state.limits.held[DEP, "call"] == 0


def test_a_slow_upload_that_keeps_sending_goes_through_and_a_trickle_meets_the_overall_cap(srv, monkeypatch):
    """Fix round 1, M1: the deadline is inactivity, not the whole upload: a body that keeps arriving, each piece
    within BODY_IDLE_S, goes through however long it takes (to the session step: no credentials here), up to the
    generous overall cap BODY_TOTAL_S (both lowered here), past which it is 408 too."""
    from gpubox.ui import proxy

    monkeypatch.setattr(proxy, "BODY_IDLE_S", 0.5)
    body = json.dumps({"model": DEP, "messages": [{"role": "user", "content": "x" * 64}]}).encode()
    pieces = [body[i : i + 16] for i in range(0, len(body), 16)]
    assert len(pieces) * 0.2 > 1.0  # longer than the idle timeout twice over, each gap well within it
    reply = _upload(srv, pieces, 0.2)
    assert reply.startswith(b"HTTP/1.1 403") and b"no-credentials" in reply, reply[:400]
    monkeypatch.setattr(proxy, "BODY_TOTAL_S", 0.6)
    reply = _upload(srv, pieces, 0.2)
    assert reply.startswith(b"HTTP/1.1 408") and b"body-timeout" in reply and b"0.6 s in all" in reply, reply[:400]
    assert srv.server.config.app.state.limits.held[DEP, "call"] == 0


def test_r_is_off_in_an_app_without_a_key_and_needs_a_loopback_peer(gpubox_home):
    """build_app with no key answers /r/ 503 proxy-off. A peer that isn't a loopback is refused (R31); Starlette's
    in-process client names itself `testclient`, which no loopback is."""
    launch = Launch(port=80)
    with TestClient(build_app(launch), base_url="http://127.0.0.1:80") as c:
        r = c.get(f"/r/{DEP}/")
        assert (r.status_code, r.json()["error"]["code"]) == (503, "proxy-off")
    with TestClient(build_app(launch, proxy_key="k" * 43), base_url="http://127.0.0.1:80") as c:
        r = c.get(f"/r/{DEP}/v1/models", headers={"authorization": "Bearer " + "k" * 43})
        assert (r.status_code, r.json()["error"]["code"]) == (403, "proxy-loopback-only")
        assert "ssh -L" in r.json()["error"]["message"]


@pytest.mark.parametrize(
    ("peer", "ok"),
    [
        ("127.0.0.1", True),
        ("127.9.9.9", True),
        ("::1", True),
        ("::ffff:127.0.0.1", True),
        ("192.0.2.10", False),
        ("::ffff:192.0.2.10", False),
        ("2001:db8::10", False),
        ("testclient", False),
        (None, False),
    ],
)
def test_only_a_loopback_peer_is_a_loopback_peer(peer, ok):
    from starlette.requests import Request

    scope = {"type": "http", "headers": [], "client": (peer, 5000) if peer else None}
    assert loopback_peer(Request(scope)) is ok


def _ui(home: Path, *args: str) -> tuple[subprocess.Popen, int]:
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "ui", "--port", "0", *args],
        cwd=REPO,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "HOME": str(home), "BROWSER": "true"},
        close_fds=True,
    )
    os.close(slave)
    return p, master


def test_cli_ui_rotates_the_key_and_prints_where_scripts_call(gpubox_home):
    """gpubox ui --rotate-key replaces the key; the printed line says where scripts and SDKs call, on the loopback,
    and the key works there."""
    before = ProxyKey.home().get()
    p, master = _ui(gpubox_home, "--rotate-key")
    try:
        buf, deadline, line = b"", time.time() + 30, None
        while line is None and time.time() < deadline and p.poll() is None:
            if select.select([master], [], [], 0.2)[0]:
                try:
                    buf += os.read(master, 4096)
                except OSError:  # the child is gone (EIO): what it printed is in buf
                    break
                line = re.search(
                    rb"Scripts and SDKs: (http://127\.0\.0\.1:(\d+))/r/<deployment>/<route> [^\r\n]*\r?\n", buf
                )
        assert line, buf.decode(errors="replace")
        assert b"(OpenAI base_url: .../r/<deployment>/v1)" in line[0] and b"~/.gpubox/proxy-key" in line[0]
        after = (gpubox_home / ".gpubox" / KEY_FILE).read_text().strip()
        assert after != before
        r = httpx.get(f"{line[1].decode()}/r/{DEP}/", headers={"authorization": f"Bearer {after}"}, timeout=10)
        assert code(r) == (404, "unknown-deployment")
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)  # our own child: gpubox ui stops as on Ctrl-C
        try:
            status = p.wait(15)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(5)
            os.close(master)
    assert status == 0


def test_model_picks_a_models_contract_and_refuses_a_model_it_hasnt(srv, gpubox_home):
    """Part D: ?model=<name> calls a [models] model with its own contract (TEI's /v1/embeddings, which the main chat
    model doesn't serve, gets as far as the session); a name the deployment hasn't, or any on a single-model one, is
    refused before any AWS call."""
    from gpubox.targets.sagemaker.render import ResourceNames

    body = json.dumps({"input": "hi"}).encode()
    single = httpx.post(
        base(srv) + "/v1/embeddings?model=emb", headers={**auth(), "content-type": "application/json"}, content=body
    )
    assert code(single)[1] == "no-models", single.text
    plan = json.loads(state.plan_path(DEP).read_text())
    emb = {
        "name": "emb",
        "slot": 1,
        "model": "org/emb",
        "revision": "a" * 40,
        "engine": "tei-cuda",
        "gpus": 1,
        "ic": ResourceNames.of(DEP, 1).ic,
        "smoke": {"content_type": "application/json", "body_base64": "e30="},
        "contract": catalog.load().contract("embeddings", "tei", deployment=DEP).to_dict(),
    }
    state.atomic_write_json(state.plan_path(DEP), {**plan, "models": [emb]})
    url, headers = base(srv) + "/v1/embeddings", {**auth(), "content-type": "application/json"}
    assert code(httpx.post(url + "?model=nope", headers=headers, content=body))[1] == "unknown-model"
    assert code(httpx.post(url, headers=headers, content=body))[1] != "no-credentials"  # the chat contract's: no route
    assert code(httpx.post(url + "?model=emb", headers=headers, content=body))[1] == "no-credentials"

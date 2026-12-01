"""The SGLang adapter as real local processes on 127.0.0.1 (plan Task 3, ruling I10): its own process when `sglang
serve` can't start, and its HTTP half refusing bad calls with no SGLang at all, so every call that needs it is 503
loading. SGLang itself runs only in the container tier (tests/integration/containers/test_t1_sglang.py)."""

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

from gpubox.sglang_adapter import adapter
from gpubox.targets.sagemaker.logs import fatal_line

WAN = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_adapter_exits_with_a_fatal_line_when_sglang_cannot_start(tmp_path):
    bare = tmp_path / "bin"  # an empty PATH: no sglang on it
    bare.mkdir()
    assert shutil.which("sglang", path=str(bare)) is None
    weights = tmp_path / "weights"
    weights.mkdir()
    env = {
        **os.environ,
        "PATH": str(bare),
        "GPUBOX_SGLANG_BIND": "127.0.0.1",
        "GPUBOX_SGLANG_PORT": str(free_port()),
        "GPUBOX_SGLANG_TMP": str(tmp_path),
        "GPUBOX_SGLANG_OUTPUT": "video",
        "GPUBOX_MODEL_ID": WAN,
        "GPUBOX_WEIGHTS": str(weights),
        "GPUBOX_SGLANG_ARGV": '["--num-gpus", "8"]',
    }
    started = time.monotonic()
    r = subprocess.run(
        [sys.executable, "-m", "gpubox.sglang_adapter.adapter"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r.returncode == 1 and time.monotonic() - started < 10, r.stderr[-2000:]
    lines = r.stderr.splitlines()
    assert any(x.startswith("gpubox-sglang: starting sglang serve [") and '"--num-gpus", "8"' in x for x in lines)
    assert lines[-1].startswith("gpubox-sglang: sglang serve exited 127: FileNotFoundError")
    assert fatal_line(lines, "sglang") == lines[-1]
    assert (tmp_path / "gpubox-model/Wan-AI/Wan2.2-TI2V-5B-Diffusers").resolve() == weights


@pytest.fixture
def no_sglang(tmp_path):
    """The adapter's HTTP half on a free 127.0.0.1 port, with nothing on SGLang's port: its base URL."""
    nothing_on_sglangs_port()
    httpd = adapter.serve("127.0.0.1", 0, adapter.Jobs("video", out=tmp_path / "out", inp=tmp_path / "in"))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def test_the_adapter_refuses_bad_bodies_before_sglang(no_sglang):
    def post(path: str, content: bytes) -> httpx.Response:
        return httpx.post(no_sglang + path, content=content, timeout=30, trust_env=False)

    def call(body: dict) -> httpx.Response:
        return post("/invocations", json.dumps(body).encode())

    assert post("/invocations", b"x" * (7 * 2**20)).status_code == 413
    for content in (b"not json", b'{"op": "x"}'):
        r = post("/invocations", content)
        assert (r.status_code, r.json()["error"]) == (400, "bad-request"), content
    r = call({"op": "submit", "prompt": "a cat", "extra": {"conditions": [{"uri": "/etc/passwd"}]}})
    assert r.status_code == 400 and "extra.conditions[0].uri" in r.json()["message"]
    assert call({"op": "submit", "prompt": "a cat", "num_frames": 25}).json() == {
        "error": "loading",
        "message": "SGLang is loading the model",
    }
    assert call({"op": "submit", "prompt": "a cat"}).status_code == 503
    assert call({}).status_code == 503  # op ping
    assert httpx.get(no_sglang + "/ping", timeout=30, trust_env=False).status_code == 503
    assert post("/ping", b"").status_code == 503
    assert httpx.get(no_sglang + "/foo", timeout=30, trust_env=False).status_code == 404
    assert call({"op": "status", "id": "a-video"}).json()["error"] == "sglang-error"  # a video's state is SGLang's
    for length in ("-1", "\xb2"):  # httpx won't send a bad length; \xb2 is isdigit() but no number (audit 2026-11-17)
        conn = http.client.HTTPConnection(no_sglang.removeprefix("http://"), timeout=30)
        conn.putrequest("POST", "/invocations")
        conn.putheader("Content-Length", length)
        conn.endheaders()
        assert conn.getresponse().status == 400, length
        conn.close()


def nothing_on_sglangs_port() -> None:
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", int(adapter.SGLANG.rsplit(":", 1)[1]))) != 0, "something listens on 30010"


def test_an_image_job_whose_sglang_call_fails_is_failed_with_its_cause(tmp_path):
    nothing_on_sglangs_port()
    jobs = adapter.Jobs("image", out=tmp_path / "out", inp=tmp_path / "in")
    jobs.table["img_f"] = {"status": "queued", "inputs": []}
    jobs.make_image("img_f", adapter.image_body({"prompt": "a cat"}))  # nothing on SGLang's port
    st = jobs.status({"id": "img_f"})
    assert st["status"] == "failed" and st["error"] == "SGLang didn't answer: URLError" and "img_f" in jobs.table


def test_a_jobs_input_files_reach_the_other_pods_before_the_job_starts(tmp_path):
    """2026-11-17, measured in the pods: SGLang is handed an input's PATH and every rank opens it on its own disk, so a
    conditioned job whose image sat on the receiving pod's /tmp deadlocked a 2-node pair -- 16 GPUs at 0% for 30
    minutes, no error anywhere, both nodes billing. fanout copies each input to the copy's other pods over their own
    adapter (a real server here, on 127.0.0.1), and refuses the job when a pod won't take one."""
    peer_in = tmp_path / "peer-in"
    peer = adapter.serve("127.0.0.1", 0, adapter.Jobs("video", out=tmp_path / "peer-out", inp=peer_in, rank=1))
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{peer.server_address[1]}"
    name = f"{'0f' * 16}.png"
    jobs = adapter.Jobs("video", out=tmp_path / "out", inp=tmp_path / "in", peers=(url,))
    try:
        jobs.fanout([(tmp_path / "in" / name, b"\x89PNG\r\n\x1a\nbytes")])
        assert (peer_in / name).read_bytes() == b"\x89PNG\r\n\x1a\nbytes"
        for refused in ("../escape.png", "x.png", f"{'0f' * 16}.PNG", f"{'z' * 32}.png", 7):
            r = httpx.post(f"{url}/invocations", json={"op": "place", "name": refused, "b64": ""}, timeout=30)
            assert r.status_code == 400 and r.json()["error"] == "bad-request", refused
        for odd in (None, "not base64!"):  # the bytes must be base64 of the file
            r = httpx.post(f"{url}/invocations", json={"op": "place", "name": name, "b64": odd}, timeout=30)
            assert r.status_code == 400 and r.json()["error"] == "bad-request", odd
        assert sorted(p.name for p in peer_in.iterdir()) == [name]  # nothing else was written, and nothing escaped
        with pytest.raises(adapter.Refused) as e:  # a pod that answers but won't take the file refuses the job
            jobs.fanout([(tmp_path / "in" / "not-a-job-input.bin", b"x")])
        assert e.value.status == 503 and e.value.error == "nodes-not-ready" and "not-a-job-input.bin" in e.value.message
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(5)
    with pytest.raises(adapter.Refused) as e:  # the pod is gone: the job is refused, not started and left to hang
        jobs.fanout([(tmp_path / "in" / name, b"x")])
    assert e.value.status == 503 and e.value.error == "nodes-not-ready" and url in e.value.message
    adapter.Jobs("video", out=tmp_path / "out", inp=tmp_path / "in").fanout([(tmp_path / "in" / name, b"x")])  # 1 node

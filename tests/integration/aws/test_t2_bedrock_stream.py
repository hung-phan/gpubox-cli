"""T2: Bedrock streaming through ConverseStream (2026-11-09). One test, under 1 cent (B8's model, test data only;
the smoke at max_tokens 16, two streamed chats at 256: the model reasons first, so 64 may leave no text): init --on
bedrock, deploy and approve, then `gpubox invoke --stream` and gpubox ui's /r/ with "stream": true each print OpenAI
chat.completion.chunk events, the role, text and finish chunks that join to a non-empty reply, the usage, and data: [DONE]; then
down, approve, the profile read back gone and nothing standing.

Run: GPUBOX_T2=1 uv run --group dev --group spike pytest -m aws tests/integration/aws/test_t2_bedrock_stream.py,
then uv run --group dev --group spike python -m tests.reaper.reap --verify."""

import json

import pytest

from gpubox.invoke import bedrock
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_bedrock import CHAT, MODEL, approved, post

pytestmark = pytest.mark.aws


CAP = 256


def streamed_text(sse: bytes) -> str:
    """The reply an OpenAI chunk stream carries, checked: the role, text and finish chunks, the usage within CAP, and
    data: [DONE] last."""
    data = [e.removeprefix(b"data: ") for e in sse.split(b"\n\n") if e.startswith(b"data: ")]
    assert data and data[-1] == b"[DONE]", sse[-2000:]
    docs = [json.loads(d) for d in data[:-1]]
    assert not [d for d in docs if "error" in d], docs
    assert {d["object"] for d in docs} == {"chat.completion.chunk"}, docs
    texts = [c["delta"].get("content") or "" for d in docs for c in d["choices"]]
    # it came in parts: the role, the text (a short reply may be one delta), the finish
    assert docs[0]["choices"][0]["delta"].get("role") == "assistant" and any(texts), docs
    assert [c["finish_reason"] for d in docs for c in d["choices"] if c["finish_reason"]], docs
    usage = [d["usage"] for d in docs if d.get("usage")]
    assert usage and 0 < usage[-1]["completion_tokens"] <= CAP, usage
    assert "".join(texts).strip(), docs
    return "".join(texts)


def test_bedrock_streams_through_converse_stream(t2):
    dep = ""
    try:
        dep, app_dir = t2.init_model("stream", MODEL, on="bedrock")
        filed = t2.cli("deploy", "--dir", str(app_dir), "--json")
        assert filed.returncode == 3, filed.stdout.decode()[-2000:]
        approved(t2, dep)
        arn = bedrock.profile_arn(dep)
        body = {**CHAT, "max_tokens": CAP, "stream": True}
        inv = t2.cli("invoke", "-d", dep, "--data", json.dumps(body), "--stream")
        assert inv.returncode == 0, inv.stderr.decode()[-2000:]
        cli_text = streamed_text(inv.stdout)
        with harness.proxy() as srv:
            r = post(srv, dep, {**body, "model": MODEL})
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream"), r.text
            proxy_text = streamed_text(r.content)
        downed = t2.cli("down", "-d", dep, "--json")
        assert downed.returncode == 3, downed.stdout.decode()[-2000:]
        code, out = t2.on_pty("approve", "-d", dep, "--command", "down", timeout=600)
        assert code == 0, out[-3000:]
        br = t2.admin.client("bedrock")
        with pytest.raises(br.exceptions.ResourceNotFoundException):
            br.get_inference_profile(inferenceProfileIdentifier=arn)
        assert t2.standing(dep) == []
        harness.measured(f"bedrock-stream {dep}", cli_chars=len(cli_text), proxy_chars=len(proxy_text))
    finally:
        if dep:
            assert t2.reap(dep) == []

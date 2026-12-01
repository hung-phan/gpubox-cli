"""Every Ray task's default stub on its fixture model (study 6.5, T1): the files plan stages at the pinned sha, the
app init renders (contract.json, schemas, examples), the runtime as a real ASGI app, each route's catalog example,
OpenAI's multipart transcription, a clip past 30 s, and 32 requests at once (PS4). Real models on CPU, the models
group (the pinned Ray image's torch stack and Hub library). The stubs and the runtime are gpubox.serve_runtime's own,
so coverage counts them; one test serves the app's copy. Weights go to the git-ignored T1 cache
(tests.harness.engines_local.weights_dir), downloaded once."""

import asyncio
import base64
import functools
import importlib
import io
import json
import os
import re
import shutil
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from gpubox.contracts import catalog
from gpubox.contracts.select import select
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task, staged_bytes
from gpubox.serve_runtime.contract import dumps
from gpubox.serve_runtime.errors import ContractError
from gpubox.serve_runtime.ingress import Call, Reply, Runtime
from gpubox.serve_runtime.loading import PermanentLoadError
from gpubox.templates.render import render_task_app, stub_module, task_settings
from tests.harness import engines_local
from tests.harness.helpers import app_module

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
CAT = catalog.load()
DEP = "dep-1a2b3c"
BOX = ("xmin", "ymin", "xmax", "ymax")


def detections(b) -> bool:
    """R40: each detection has a label (str), a score from 0 to 1 and a box of four ints, HF's object-detection
    output (no response schema is vendored: the HF spec's shape, field by field)."""
    return isinstance(b, list) and all(
        isinstance(d["label"], str)
        and 0.0 <= d["score"] <= 1.0
        and set(d["box"]) == set(BOX)
        and all(isinstance(d["box"][k], int) and not isinstance(d["box"][k], bool) for k in BOX)
        for d in b
    )


SHAPES = {
    "text-classification": lambda b: isinstance(b, list) and "label" in b[0],
    "token-classification": lambda b: isinstance(b, list) and {"word", "score", "start", "end"} <= set(b[0]),
    "zero-shot-classification": lambda b: b[0]["label"] in {"sports", "politics"},
    "fill-mask": lambda b: "token_str" in b[0] and "sequence" in b[0],
    "question-answering": lambda b: b["answer"] == "Ada" and 0 <= b["start"] < b["end"] and 0 < b["score"] <= 1,
    "summarization": lambda b: isinstance(b[0]["summary_text"], str) and b[0]["summary_text"],
    "image-classification": lambda b: "label" in b[0],
    "zero-shot-image-classification": lambda b: b[0]["label"] == "a red square",
    "image-feature-extraction": lambda b: len(b) == 1 and all(isinstance(v, float) for v in b[0]) and len(b[0]) > 8,
    "object-detection": detections,
    "zero-shot-object-detection": lambda b: detections(b) and b and b[0]["label"] == "a red square",
    "image-segmentation": lambda b: b and all(isinstance(m["mask"], str) and m["label"] for m in b),
    "image-to-text": lambda b: isinstance(b[0]["generated_text"], str) and b[0]["generated_text"],
    "automatic-speech-recognition": lambda b: isinstance(b["text"], str),
    "audio-classification": lambda b: "label" in b[0] and abs(sum(p["score"] for p in b) - 1) < 1e-3,
}
MEDIA = {".png": "image/png", ".wav": "audio/wav", ".multipart": catalog.MULTIPART_CONTENT_TYPE}
OPEN: list[Runtime] = []


@pytest.fixture(autouse=True)
def closed():
    """Every runtime a test made is closed when it ends: one model in memory at a time."""
    yield
    while OPEN:
        OPEN.pop().close()


def ray_fixtures():
    out = []
    for repo, f in sorted(FIXTURES.items()):
        task = f["task"]
        if "t1" in f["use"] and not task.startswith("refused") and "ray" in CAT.tasks[task].engines:
            out.append(repo)
    return out


def asgi(handle) -> Starlette:
    return Starlette(routes=[Route("/{p:path}", handle, methods=["POST"])])


def rendered(task: str, tmp_path: Path, mask: str = "[MASK]") -> Path:
    render_task_app(tmp_path, task=task, deployment=DEP, mask=mask)
    (tmp_path / "app" / "contract.json").write_bytes(dumps(CAT.contract(task, "ray", deployment=DEP).to_dict()))
    return tmp_path / "app"


def weights(repo: str) -> Path:
    return engines_local.weights_dir(repo, FIXTURES[repo]["sha"])


def served_app(repo: str, task: str, tmp_path: Path, files: Path | None = None):
    """The task's stub from gpubox.serve_runtime, on the runtime, over the app init renders for the fixture (its
    staged files, or `files`: a copy of them with a change)."""
    meta = read(fetch(repo, FIXTURES[repo]["sha"]))
    mask = meta.tokenizer_config.get("mask_token")
    app = rendered(task, tmp_path, mask if isinstance(mask, str) else "[MASK]")
    stub = importlib.import_module(f"gpubox.serve_runtime.{stub_module(task)}")
    settings = task_settings(task, DEP)
    rt = Runtime.from_app(
        app,
        load=lambda w: stub.load(w, settings),
        predict=lambda m, c: stub.predict(m, c, settings),
        weights=str(files or weights(repo)),
        threads=2,
    )
    OPEN.append(rt)
    return rt, TestClient(asgi(rt.handle)), stub, settings


def at(route: str, ctype: str = "application/json") -> dict:
    return {"content-type": ctype, "x-amzn-sagemaker-custom-attributes": f"route={route}"}


def multipart(fields: dict[str, str], audio: bytes) -> tuple[bytes, str]:
    b = "gpuboxtest"
    head = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n' for k, v in fields.items())
    head += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    return head.encode() + audio + f"\r\n--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def cut(src: Path, tmp_path: Path, drop) -> tuple[Path, int]:
    """A model's files (a fixture's staged files, or a model saved whole) with the weights `drop(name)` picks removed
    (a checkpoint that lacks them), and how many tensors it removed."""
    from safetensors.torch import load_file, save_file

    out = tmp_path / "cut"
    out.mkdir()
    for f in src.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy(f, out / f.name)
    state = load_file(src / "model.safetensors")
    kept = {k: v for k, v in state.items() if not drop(k)}
    save_file(kept, out / "model.safetensors", metadata={"format": "pt"})
    return out, len(state) - len(kept)


def wav(samples, rate: int) -> bytes:
    buf = io.BytesIO()
    soundfile.write(buf, np.asarray(samples, dtype="float32"), rate, format="WAV")
    return buf.getvalue()


# M8's oracle: a known sentence the TTS fixture says, transcribed by the ASR fixture. A small model mishears a word
# now and then, so it holds when at least two of its three content words are heard (whole words, any case).
SENTENCE = "The farmer carried fresh bread to the village market."
WORDS = ("farmer", "bread", "market")


def heard(text: str) -> bool:
    found = set(re.findall(r"[a-z]+", text.lower()))
    return sum(w in found for w in WORDS) >= 2


@functools.cache
def spoken() -> tuple[np.ndarray, int]:
    """SENTENCE as the TTS fixture's own stub says it, at its native rate (seeded: VITS samples its durations)."""
    import torch

    from gpubox.serve_runtime import stub_speech

    settings = task_settings("text-to-speech", DEP)
    pipe = stub_speech.load(str(weights("facebook/mms-tts-eng")), settings)
    route = CAT.contract("text-to-speech", "ray", deployment=DEP).route("/v1/audio/speech")
    assert route is not None
    torch.manual_seed(0)
    reply = stub_speech.predict(
        pipe, Call(route, b"", "application/json", doc={"input": SENTENCE, "voice": "default"}), settings
    )
    samples, rate = soundfile.read(io.BytesIO(reply.body), dtype="float32", always_2d=False)
    return samples, rate


def tiled(samples, rate: int, seconds: int) -> np.ndarray:
    """`samples` again and again, half a second apart, `seconds` long."""
    one = np.concatenate([samples, np.zeros(rate // 2, dtype="float32")])
    return np.tile(one, int(np.ceil(seconds * rate / len(one))))[: seconds * rate]


@pytest.mark.network
@pytest.mark.parametrize("repo", ray_fixtures())
def test_the_tasks_default_stub_serves_every_route(repo, tmp_path):
    sha = FIXTURES[repo]["sha"]
    meta = fetch(repo, sha)
    files = read(meta)
    sel = select(meta, files, choice=choose_task(meta, files), weights_bytes=staged_bytes(meta))
    if sel.engine != "ray":
        pytest.skip(f"{repo} runs on {sel.engine} (Task 13 covers it)")
    rt, client, _stub, _settings = served_app(repo, sel.task, tmp_path)
    assert rt.loaded.error is None and rt.loaded.unwritten is None, rt.loaded.error
    for r in CAT.contract(sel.task, "ray", deployment=DEP).routes:
        if not r.example:
            continue
        body = (tmp_path / "examples" / r.example).read_bytes()
        got = client.post(
            "/invocations", content=body, headers=at(r.path, MEDIA.get(Path(r.example).suffix, "application/json"))
        )
        assert got.status_code == 200, (r.path, got.text[:500])
        if r.accept.startswith("audio/"):
            assert got.headers["content-type"] == r.accept, r.path  # the route's reply type, as the contract says
            assert got.content[:4] == b"RIFF" and soundfile.info(io.BytesIO(got.content)).frames > 0
        elif sel.task in SHAPES and r.shape.startswith("hf."):
            assert SHAPES[sel.task](got.json()), (r.path, got.text[:300])
        else:
            assert isinstance(got.json()["text"], str), (r.path, got.text[:300])  # OpenAI's transcription


@pytest.mark.network
def test_the_rendered_app_serves_with_its_own_copy_of_the_runtime(tmp_path, monkeypatch):
    """The app as the container imports it (its deployment.py, its gpubox_serve/ copy) answers as the package does."""
    _rt, client, _stub, _settings = served_app("dslim/distilbert-NER", "token-classification", tmp_path)
    monkeypatch.setenv("GPUBOX_WEIGHTS", str(weights("dslim/distilbert-NER")))
    module = app_module(tmp_path)
    replica = module["App"]()
    OPEN.append(replica.runtime)
    assert module["stub"].__name__ == "gpubox_serve.stub_pipeline"  # the copy, not gpubox.serve_runtime
    copy = TestClient(asgi(replica.__call__))
    body = {"inputs": "Ada Lovelace lived in London.", "parameters": {"aggregation_strategy": "simple"}}
    mine = copy.post("/predict", json=body).json()
    assert mine == client.post("/predict", json=body).json()
    assert {e["entity_group"] for e in mine} >= {"PER", "LOC"}


@pytest.mark.network
def test_32_parallel_requests_match_the_sequential_answers(tmp_path):
    """PS4 on a real model: 32 requests at once through the one model thread each get the answer they get alone,
    and the dynamic batch (predict_batch, what @serve.batch calls in the container) gives the same answers; a call's
    own refusal, or its group's failure, is that call's item only."""
    rt, client, stub, settings = served_app(
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "text-classification", tmp_path
    )
    texts = [f"review {i}: an {'excellent' if i % 2 else 'awful'} film" for i in range(32)]
    alone = [client.post("/predict", json={"inputs": t}).json() for t in texts]
    assert {a[0]["label"] for a in alone} == {"POSITIVE", "NEGATIVE"}

    async def burst():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi(rt.handle)), base_url="http://t") as c:
            return await asyncio.gather(*(c.post("/predict", json={"inputs": t}) for t in texts))

    assert [r.json() for r in asyncio.run(burst())] == alone
    route = CAT.contract("text-classification", "ray", deployment=DEP).primary
    calls = [Call(route, b"", "application/json", doc={"inputs": t}) for t in texts]
    batched = asyncio.run(rt.run(stub.predict_batch, rt.loaded.model, calls, settings))
    for got, want in zip(batched, alone, strict=True):
        assert [p["label"] for p in got] == [p["label"] for p in want]
        assert all(abs(g["score"] - w["score"]) < 1e-4 for g, w in zip(got, want, strict=True))  # padding's float noise
    mixed = [
        Call(route, b"", "application/json", doc={"inputs": "a fine film", "parameters": {"top_k": 2}}),
        Call(route, b"", "application/json", doc={"inputs": "x", "parameters": {"stride": 2}}),  # not this task's
        Call(route, b"", "application/json", doc={"inputs": 5, "parameters": {"function_to_apply": "none"}}),
    ]
    two, refused, broken = asyncio.run(rt.run(stub.predict_batch, rt.loaded.model, mixed, settings))
    assert len(two) == 2 and isinstance(refused, ContractError) and refused.code == "unsupported-parameter"
    assert isinstance(broken, Exception) and not isinstance(broken, ContractError)  # its own group's failure


@pytest.mark.network
def test_a_regression_head_answers_its_raw_score(tmp_path):
    """A regression scorer (problem_type regression) answers its own number, never squashed into 0..1: the score is
    the head's raw output."""
    import torch

    rt, client, _stub, _settings = served_app("HuggingFaceFW/fineweb-edu-classifier", "text-classification", tmp_path)
    text = "Photosynthesis converts light energy into chemical energy stored in glucose."
    got = client.post("/predict", json={"inputs": text}).json()
    pipe = rt.loaded.model
    with torch.inference_mode():
        raw = pipe.model(**pipe.tokenizer(text, return_tensors="pt")).logits[0, 0].item()
    assert abs(got[0]["score"] - raw) < 1e-4 and pipe.model.config.problem_type == "regression"


@pytest.mark.network
def test_extractive_qa_windows_a_long_context_and_bounds_it(tmp_path):
    _rt, client, _stub, _settings = served_app(
        "distilbert/distilbert-base-cased-distilled-squad", "question-answering", tmp_path
    )
    filler = "The weather was mild and the river ran slowly past the old mill. " * 40
    ctx = filler + "Ada joined Acme in London in 1843. " + filler
    got = client.post("/predict", json={"inputs": {"question": "Who joined Acme?", "context": ctx}}).json()
    assert got["answer"] == "Ada" and ctx[got["start"] : got["end"]] == "Ada"  # found in a middle window
    small = {"inputs": {"question": "Who joined Acme?", "context": ctx}, "parameters": {"max_seq_len": 64}}
    r = client.post("/predict", json=small)
    assert r.status_code == 400 and r.json()["error_type"] == "input-too-long"  # past max_windows
    long_q = {"inputs": {"question": "who " * 40, "context": "Ada"}, "parameters": {"max_seq_len": 32}}
    assert client.post("/predict", json=long_q).json()["error_type"] == "input-too-long"
    other = {"inputs": {"question": "Who?", "context": "Ada"}, "parameters": {"top_k": 3}}
    assert client.post("/predict", json=other).json()["error_type"] == "unsupported-parameter"
    assert 0 < got["score"] <= 1  # the best span's own probability (M6: v4 summed same-text duplicates)
    empty = client.post("/predict", json={"inputs": {"question": "Who joined Acme?", "context": ""}}).json()
    assert empty == {"answer": "", "score": 0.0, "start": 0, "end": 0}  # no context token: no span
    tokens = {"inputs": {"question": "Who joined Acme?", "context": ctx}, "parameters": {"align_to_words": False}}
    assert client.post("/predict", json=tokens).json()["answer"] == "Ada"  # the span's own tokens, unwidened


@pytest.mark.network
def test_fill_mask_needs_the_mask_token_once(tmp_path):
    _rt, client, _stub, _settings = served_app("distilbert/distilbert-base-uncased", "fill-mask", tmp_path)
    assert client.post("/predict", json={"inputs": "Paris is the [MASK] of France"}).status_code == 200
    for text in ("Paris is the capital of France", "[MASK] is the [MASK] of France"):
        r = client.post("/predict", json={"inputs": text})
        assert r.status_code == 400 and "[MASK]" in r.json()["error"], text


LONG = "This film was " + "truly " * 600 + "awful."  # past every text fixture's 512 tokens, under the route's 20,000
LABELS = {"candidate_labels": ["sports", "politics"]}
PNG = base64.b64encode((Path(catalog.__file__).parent / "examples" / "image.png").read_bytes()).decode()


def _closed(rt) -> None:
    OPEN.remove(rt)
    rt.close()


@pytest.mark.network
@pytest.mark.parametrize(
    ("repo", "task", "doc"),
    [
        ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "text-classification", {"inputs": LONG}),
        ("SamLowe/roberta-base-go_emotions", "text-classification", {"inputs": LONG}),
        ("dslim/distilbert-NER", "token-classification", {"inputs": LONG}),
        ("typeform/distilbert-base-uncased-mnli", "zero-shot-classification", {"inputs": LONG, "parameters": LABELS}),
        ("distilbert/distilbert-base-uncased", "fill-mask", {"inputs": "Paris is the [MASK] of France. " + LONG}),
    ],
)
def test_every_text_task_cuts_a_long_input_by_default_and_refuses_it_when_asked(repo, task, doc, tmp_path):
    """Final review RT-2, RT-5: one rule for every text task. An input past the model's length is cut to it by
    default (documented in the app's README), never a 500 (text-classification and fill-mask failed on positions
    past the model's table); `"truncation": "do_not_truncate"` gets a 400 input-too-long instead. In a dynamic batch,
    a long input beside a short one leaves each call its own answer."""
    rt, client, stub, settings = served_app(repo, task, tmp_path)
    r = client.post("/predict", json=doc)
    assert r.status_code == 200, r.text[:300]
    strict = {**doc, "parameters": {**doc.get("parameters", {}), "truncation": "do_not_truncate"}}
    r = client.post("/predict", json=strict)
    assert r.status_code == 400 and r.json()["error_type"] == "input-too-long", r.text[:300]
    short = {**doc, "inputs": "Paris is the [MASK] of France." if task == "fill-mask" else "A fine film."}
    route = CAT.contract(task, "ray", deployment=DEP).primary
    calls = [Call(route, b"", "application/json", doc=d) for d in (short, doc)]
    answers = asyncio.run(rt.run(stub.predict_batch, rt.loaded.model, calls, settings))
    assert not any(isinstance(a, BaseException) for a in answers), answers
    _closed(rt)


@pytest.mark.network
def test_a_mask_past_the_cut_and_the_librarys_own_refusals_are_400s(tmp_path):
    """RT-2: fill-mask cuts like every text task, but a mask past the cut can't be answered: 400 input-too-long,
    never the library's 500. RT-6: a stride without an aggregation, or not under the model's length, and a
    segmentation subtask the model's processor lacks, are the caller's to fix: 400 invalid-request. RT-5: stride with
    an aggregation reads the whole text in windows, so nothing is cut and do_not_truncate takes it."""
    rt, client, _stub, _settings = served_app("distilbert/distilbert-base-uncased", "fill-mask", tmp_path / "mask")
    r = client.post("/predict", json={"inputs": LONG + " Paris is the [MASK] of France."})
    assert r.status_code == 400 and r.json()["error_type"] == "input-too-long" and "mask" in r.json()["error"]
    _closed(rt)
    rt, client, _stub, _settings = served_app("dslim/distilbert-NER", "token-classification", tmp_path / "ner")
    whole = {
        "inputs": "Angela Merkel visited Paris. " + LONG + " Barack Obama visited Berlin.",
        "parameters": {"stride": 64, "aggregation_strategy": "simple", "truncation": "do_not_truncate"},
    }
    got = client.post("/predict", json=whole)
    assert got.status_code == 200 and max(e["end"] for e in got.json()) > len(whole["inputs"]) - 40, got.text[-300:]
    for p in (
        {"stride": 64},
        {"stride": 512, "aggregation_strategy": "simple"},
        {"stride": 511, "aggregation_strategy": "simple"},
    ):  # RT6-A: a window holds 512 less 2 special tokens
        r = client.post("/predict", json={"inputs": "Ada", "parameters": p})
        assert r.status_code == 400 and r.json()["error_type"] == "invalid-request", (p, r.text[:300])
        assert "510" in r.json()["error"] or p["stride"] == 64, r.text[:300]
    near = {"inputs": "Ada", "parameters": {"stride": 509, "aggregation_strategy": "simple"}}
    assert client.post("/predict", json=near).status_code == 200
    _closed(rt)
    rt, client, _stub, _settings = served_app(
        "nvidia/segformer-b0-finetuned-ade-512-512", "image-segmentation", tmp_path / "seg"
    )
    r = client.post("/predict", json={"inputs": PNG, "parameters": {"subtask": "panoptic"}})
    assert r.status_code == 400 and r.json()["error_type"] == "invalid-request", r.text[:300]
    assert client.post("/predict", json={"inputs": PNG, "parameters": {"subtask": "semantic"}}).status_code == 200


def unrecorded(repo: str, tmp_path: Path) -> Path:
    """A copy of a fixture's staged files whose tokenizer records no length (model_max_length removed from
    tokenizer_config.json, as a repo with no tokenizer_config.json has it): the weights are linked, not copied."""
    src, out = weights(repo), tmp_path / "unrecorded"
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.name == "tokenizer_config.json":
            cfg = json.loads(f.read_text())
            assert cfg.pop("model_max_length", None) is not None  # the fixture records one: the test removes it
            (out / f.name).write_text(json.dumps(cfg))
        elif f.is_file():
            (out / f.name).symlink_to(f.resolve())
    return out


@pytest.mark.network
def test_a_tokenizer_that_records_no_length_cuts_where_the_position_table_ends(tmp_path):
    """Final re-review RT2-A: a roberta-type checkpoint's position table has 514 rows and padding index 1, so it
    reads 512 tokens, two fewer than config.json's max_position_embeddings. With no length in its tokenizer, the
    default cut still answers (never the 500 'index 514 is out of bounds'), and do_not_truncate's 400 names 512, so a
    513-token input is refused, not run."""
    repo = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
    files = unrecorded(repo, tmp_path / "files")
    rt, client, _stub, _settings = served_app(repo, "text-classification", tmp_path / "app", files=files)
    tok = rt.loaded.model.tokenizer
    assert tok.model_max_length == 512 and rt.loaded.model.model.config.max_position_embeddings == 514
    r = client.post("/predict", json={"inputs": LONG})
    assert r.status_code == 200, r.text[:300]
    for n in (513, 600):
        words = " ".join(["word"] * (n - 2))  # one token each, plus the two special tokens
        assert len(tok(words)["input_ids"]) == n
        r = client.post("/predict", json={"inputs": words, "parameters": {"truncation": "do_not_truncate"}})
        assert r.status_code == 400 and r.json()["error_type"] == "input-too-long", r.text[:300]
        assert "at most 512" in r.json()["error"], r.text[:300]
    words = " ".join(["word"] * 510)
    assert len(tok(words)["input_ids"]) == 512
    ok = client.post("/predict", json={"inputs": words, "parameters": {"truncation": "do_not_truncate"}})
    assert ok.status_code == 200, ok.text[:300]  # 512 tokens: the most the table reads


@pytest.mark.network
def test_question_answering_windows_at_the_models_length_when_its_tokenizer_records_none(tmp_path):
    """Final re-review RT2-B: extractive QA takes its window from the one helper (stubs.model_length), so a
    max_seq_len past the model's positions on a tokenizer that records no length is cut to the model's, never a 500
    ('size of tensor a (850) must match ... (512)')."""
    repo = "distilbert/distilbert-base-cased-distilled-squad"
    files = unrecorded(repo, tmp_path / "files")
    _rt, client, _stub, _settings = served_app(repo, "question-answering", tmp_path / "app", files=files)
    filler = "The weather was mild and the river ran slowly past the old mill. " * 40
    ctx = filler + "Ada joined Acme in London in 1843. " + filler
    doc = {"inputs": {"question": "Who joined Acme?", "context": ctx}, "parameters": {"max_seq_len": 1024}}
    r = client.post("/predict", json=doc)
    assert r.status_code == 200 and r.json()["answer"] == "Ada", r.text[:300]


@pytest.mark.network
def test_a_hypothesis_longer_than_the_model_reads_is_a_400_naming_its_parameter(tmp_path):
    """Final re-review RT5-B: zero-shot cuts the text, never a label's hypothesis, so the longest hypothesis alone
    (with the pair's special tokens and one text token) is checked against the model's length in both modes: a long
    label or a long template is a 400 input-too-long naming its parameter, never the library's 500 (it retries the
    pair untruncated). N-4: a label that is the template's own field under the default template is a 400 too."""
    task = "zero-shot-classification"
    rt, client, stub, settings = served_app("typeform/distilbert-base-uncased-mnli", task, tmp_path)
    route = CAT.contract(task, "ray", deployment=DEP).primary

    def refused(p: dict) -> ContractError:
        r = client.post("/predict", json={"inputs": "A goal!", "parameters": p})
        assert r.status_code == 400, r.text[:300]
        with pytest.raises(ContractError) as e:  # the same refusal, for its param (TEI's body carries none)
            stub.predict(
                rt.loaded.model,
                Call(route, b"", "application/json", doc={"inputs": "A goal!", "parameters": p}),
                settings,
            )
        assert e.value.code == r.json()["error_type"]
        return e.value

    cases = [
        ({"candidate_labels": ["sports", "word " * 840]}, "/parameters/candidate_labels"),
        ({**LABELS, "hypothesis_template": "!" * 900 + " {}"}, "/parameters/hypothesis_template"),
    ]
    for p, param in cases:
        for strict in ({}, {"truncation": "do_not_truncate"}):
            err = refused({**p, **strict})
            assert (err.code, err.param) == ("input-too-long", param), err.message
    assert refused({"candidate_labels": ["{}", "sports"]}).param == "/parameters/candidate_labels"
    fits = {"inputs": LONG, "parameters": {**LABELS, "hypothesis_template": "!" * 400 + " {}"}}
    assert client.post("/predict", json=fits).status_code == 200  # the text is cut to make room for it


@pytest.mark.network
def test_a_batch_that_fails_reruns_each_call_alone(tmp_path):
    """Final re-review RR-3, RT2-C: in a dynamic batch, a group of calls with the same parameters whose batched run
    fails (one input the pipeline can't take) runs each call alone: the good call gets the answer predict gives it,
    and only the bad call gets its own exception."""
    rt, client, stub, settings = served_app(
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "text-classification", tmp_path
    )
    alone = client.post("/predict", json={"inputs": "a fine film"}).json()
    route = CAT.contract("text-classification", "ray", deployment=DEP).primary
    calls = [
        Call(route, b"", "application/json", doc={"inputs": "a fine film"}),
        Call(route, b"", "application/json", doc={"inputs": 5}),
    ]
    with pytest.raises(Exception):  # the library's own error for the bad input: what the group's batched run hits
        rt.loaded.model(["a fine film", 5], batch_size=2, truncation=True, max_length=512)
    good, bad = asyncio.run(rt.run(stub.predict_batch, rt.loaded.model, calls, settings))
    assert [p["label"] for p in good] == [p["label"] for p in alone]
    assert all(abs(g["score"] - w["score"]) < 1e-4 for g, w in zip(good, alone, strict=True))
    assert isinstance(bad, Exception) and not isinstance(bad, ContractError)


@pytest.mark.network
@pytest.mark.parametrize(
    ("repo", "task", "image"),
    [
        ("typeform/distilbert-base-uncased-mnli", "zero-shot-classification", False),
        ("openai/clip-vit-base-patch32", "zero-shot-image-classification", True),
    ],
)
def test_a_good_hypothesis_template_serves_on_both_zero_shot_routes(repo, task, image, tmp_path):
    """RT-1: the templates the check takes, {} and {0} with literal braces, serve on the real models; one without a
    field (the image route would score every label the same, the text route raised a 500) is a 400."""
    _rt, client, _stub, _settings = served_app(repo, task, tmp_path)
    inputs = PNG if image else "A goal!"
    for template in ("A {} story.", "{{x}} {0}"):
        doc = {"inputs": inputs, "parameters": {**LABELS, "hypothesis_template": template}}
        assert client.post("/predict", json=doc).status_code == 200, template
    r = client.post("/predict", json={"inputs": inputs, "parameters": {**LABELS, "hypothesis_template": "photo"}})
    assert r.status_code == 400 and r.json()["error_type"] == "invalid-request"


@pytest.mark.network
def test_image_features_pool_as_the_weights_allow_and_never_with_random_layers(tmp_path):
    """A backbone whose weights lack its pooler (a detector's, loaded with no head) answers the mean of its last
    hidden states, never a randomly initialised pooler; weights that lack a backbone layer fail the load."""
    import shutil

    from safetensors.torch import load_file, save_file

    from gpubox.serve_runtime import stub_image_features as stub

    settings = task_settings("image-feature-extraction", DEP)
    loaded = stub.load(str(weights("hustvl/yolos-tiny")), settings)
    assert loaded[2] is False  # the detector's checkpoint has no pooler for the bare backbone
    route = CAT.contract("image-feature-extraction", "ray", deployment=DEP).primary
    vec = stub.predict(loaded, Call(route, CAT.example("image.png"), "image/png"), settings)
    assert len(vec) == 1 and len(vec[0]) == loaded[0].config.hidden_size
    dino = weights("facebook/dinov2-small")
    cut = tmp_path / "cut"
    cut.mkdir()
    for name in ("config.json", "preprocessor_config.json"):
        shutil.copy(dino / name, cut / name)
    state = load_file(dino / "model.safetensors")
    save_file({k: v for k, v in state.items() if ".layer.0." not in k}, cut / "model.safetensors")
    with pytest.raises(PermanentLoadError, match="randomly initialised layers"):
        stub.load(str(cut), settings)


@pytest.mark.network
def test_a_backbone_with_a_feature_map_answers_its_mean_over_the_map():
    """M3: a backbone with no pooler whose last hidden state is a (batch, channels, height, width) map (a
    segmentation encoder's) answers one value per channel, the map's mean, never a channel-averaged map."""
    import torch

    from gpubox.serve_runtime import stub_image_features as stub

    settings = task_settings("image-feature-extraction", DEP)
    loaded = stub.load(str(weights("nvidia/segformer-b0-finetuned-ade-512-512")), settings)
    model, images, _pooled = loaded
    route = CAT.contract("image-feature-extraction", "ray", deployment=DEP).primary
    call = Call(route, CAT.example("image.png"), "image/png")
    vec = stub.predict(loaded, call, settings)
    with torch.inference_mode():
        h = model(**images(images=call.image(), return_tensors="pt")).last_hidden_state
    assert h.ndim == 4 and len(vec) == 1 and len(vec[0]) == h.shape[1]
    assert np.allclose(vec[0], h.mean(dim=(-2, -1))[0].tolist(), atol=1e-5)


@pytest.mark.network
def test_summarization_takes_the_models_own_settings_and_checks_the_callers(tmp_path):
    rt, client, stub, _settings = served_app("Falconsai/text_summarization", "summarization", tmp_path)
    model = rt.loaded.model[0]
    prefix, gen = stub.generation(model, "summarization", {})
    own = (model.config.task_specific_params or {}).get("summarization", {})
    assert prefix == own.get("prefix", "") and gen["max_new_tokens"] <= stub.MAX_NEW_TOKENS
    assert "max_length" not in gen and all(gen[k] == own[k] for k in ("num_beams", "no_repeat_ngram_size") if k in own)
    text = json.loads(CAT.example("summarization.json"))["inputs"]
    short = {"inputs": text, "parameters": {"generate_parameters": {"max_new_tokens": 8, "num_beams": 1}}}
    assert client.post("/predict", json=short).status_code == 200
    assert "min_length" not in stub.generation(model, "summarization", {"max_new_tokens": 8})[1]  # the caller's wins
    for bad, code in (
        ({"num_beams": 99}, "invalid-request"),
        ({"penalty_alpha": 0.5}, "unsupported-parameter"),
        ({"do_sample": "yes"}, "invalid-request"),
        ({"min_new_tokens": 20, "max_new_tokens": 8}, "invalid-request"),
    ):
        r = client.post("/predict", json={"inputs": text, "parameters": {"generate_parameters": bad}})
        assert (r.status_code, r.json()["error_type"]) == (400, code), bad
    cut = client.post("/predict", json={"inputs": "word " * 2000, "parameters": {"truncation": "do_not_truncate"}})
    assert cut.status_code == 400 and cut.json()["error_type"] == "input-too-long"
    second = client.post("/predict", json={"inputs": text, "parameters": {"truncation": "only_second"}})
    assert second.json()["error_type"] == "unsupported-parameter"


@pytest.mark.network
def test_the_default_length_is_the_checkpoints_own_when_it_sets_one():
    """M5: with no length from the caller or the task's settings, generation stops at the checkpoint's own
    generation_config max_length (at most MAX_NEW_TOKENS), and only then at the stub's default; the captioner too."""
    from gpubox.serve_runtime import stub_caption, stub_seq2seq

    seq2seq = stub_seq2seq.load(
        str(weights("Falconsai/text_summarization")), task_settings("text2text-generation", DEP)
    )[0]
    assert seq2seq.generation_config.max_length is None  # its generation_config.json sets none
    assert stub_seq2seq.generation(seq2seq, "text2text-generation", {})[1]["max_new_tokens"] == 256
    for own, want in ((37, 37), (stub_seq2seq.MAX_NEW_TOKENS + 1, stub_seq2seq.MAX_NEW_TOKENS)):
        seq2seq.generation_config.max_length = own  # as a checkpoint's generation_config.json would set it
        assert stub_seq2seq.generation(seq2seq, "text2text-generation", {})[1]["max_new_tokens"] == want
    assert stub_seq2seq.generation(seq2seq, "text2text-generation", {"max_new_tokens": 9})[1]["max_new_tokens"] == 9
    del seq2seq
    captioner = stub_caption.load(
        str(weights("nlpconnect/vit-gpt2-image-captioning")), task_settings("image-to-text", DEP)
    )[0]
    own = captioner.generation_config.max_length
    assert isinstance(own, int) and own != stub_caption.DEFAULT_NEW_TOKENS  # its config.json's, the decoder's length
    assert stub_caption.length(captioner, {}) == min(own, stub_caption.MAX_NEW_TOKENS)
    assert stub_caption.length(captioner, {"max_new_tokens": 5}) == 5
    captioner.generation_config.max_length = None
    assert stub_caption.length(captioner, {}) == stub_caption.DEFAULT_NEW_TOKENS


@pytest.mark.network
def test_transcription_takes_openais_multipart_as_json_or_text(tmp_path):
    _rt, client, _stub, _settings = served_app("openai/whisper-tiny", "automatic-speech-recognition", tmp_path)
    clip = wav(*spoken())
    assert CAT.contract("automatic-speech-recognition", "ray", deployment=DEP).route("/v1/audio/transcriptions")
    as_json, ctype = multipart({"model": DEP, "response_format": "json"}, clip)
    r = client.post("/invocations", content=as_json, headers=at("/v1/audio/transcriptions", ctype))
    assert r.status_code == 200 and heard(r.json()["text"]), r.text[:300]
    as_text, ctype = multipart({"model": DEP, "response_format": "text"}, clip)
    r = client.post("/invocations", content=as_text, headers=at("/v1/audio/transcriptions", ctype))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain") and heard(r.text), r.text[:300]
    srt, ctype = multipart({"model": DEP, "response_format": "srt"}, clip)
    r = client.post("/invocations", content=srt, headers=at("/v1/audio/transcriptions", ctype))
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported-parameter"
    hf = at("/pipeline/automatic-speech-recognition")
    path = client.post("/invocations", json={"inputs": "/dev/zero"}, headers=hf)
    assert path.status_code == 400 and path.json()["error_type"] == "bad-media"  # never opened as a file


@pytest.mark.network
def test_transcription_hears_a_known_sentence_at_its_own_rate_resampled_and_past_30_s(tmp_path):
    """M8 and I2: the TTS fixture's sentence, transcribed at its native 16 kHz, at 44.1 kHz (handed over at its own
    rate: the pipeline resamples it, Task 14's carry) and as a 31 s clip, which the decoder takes in its own long-form
    way (Whisper's sequential windows, under one deadline for the call), well inside max_time_s."""
    samples, rate = spoken()
    _rt, client, _stub, settings = served_app("openai/whisper-tiny", "automatic-speech-recognition", tmp_path)
    hf = at("/pipeline/automatic-speech-recognition", "audio/wav")
    native = client.post("/invocations", content=wav(samples, rate), headers=hf)
    assert native.status_code == 200 and heard(native.json()["text"]), native.text[:300]
    at44 = np.interp(np.arange(0, len(samples), rate / 44100), np.arange(len(samples)), samples)
    resampled = client.post("/invocations", content=wav(at44, 44100), headers=hf)
    assert resampled.status_code == 200 and heard(resampled.json()["text"]), resampled.text[:300]
    t0 = time.monotonic()
    long = client.post("/invocations", content=wav(tiled(samples, rate, 31), rate), headers=hf)
    took = time.monotonic() - t0
    assert long.status_code == 200 and heard(long.json()["text"]), long.text[:300]
    assert took < settings["max_time_s"], took


@pytest.mark.network
def test_one_deadline_bounds_a_whole_long_transcription(tmp_path):
    """I2 and M-c: a clip the decoder can't stop on (the catalog's tone) for 61 s, two full Whisper windows and a
    1 s tail, ends at one deadline for the whole call. A deadline per window decodes a whole max_time_s in each full
    window, so it can't finish inside 2 x max_time_s (probe: 7.6 s at 3 s); one deadline takes about max_time_s plus
    each later window's encoder pass and first step (3.9 s), room for a loaded host. At 31 s the second window is
    the 1 s tail, which ends early either way: a per-window deadline took 4.3 s there, so 61 s it is."""
    rt, _client, stub, settings = served_app("openai/whisper-tiny", "automatic-speech-recognition", tmp_path)
    samples, rate = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    route = CAT.contract("automatic-speech-recognition", "ray", deployment=DEP).route(
        "/pipeline/automatic-speech-recognition"
    )
    assert route is not None
    call = Call(route, wav(tiled(samples, rate, 61), rate), "audio/wav")
    quick = {**settings, "max_time_s": 3}
    t0 = time.monotonic()
    out = asyncio.run(rt.run(stub.predict, rt.loaded.model, call, quick))
    took = time.monotonic() - t0
    # final review RT-4: the deadline cut it, so the 200 is marked where a SageMaker caller sees it
    assert isinstance(out, Reply) and out.headers == {"X-Amzn-SageMaker-Custom-Attributes": "gpubox-cut=max_time"}
    assert isinstance(out.body["text"], str) and took < 2 * quick["max_time_s"], took
    # RT-3: a call that waited past its deadline for the model thread is a 504 before it runs
    late = Call(route, call.body, "audio/wav", arrived=time.time() - quick["max_time_s"])
    with pytest.raises(ContractError) as e:
        asyncio.run(rt.run(stub.predict, rt.loaded.model, late, quick))
    assert (e.value.status, e.value.code) == (504, "timeout")
    # M-a: room in the window for the previous window's text (at most half the positions, less one, plus its own
    # start token) and the longest start sequence (start, language, task, no timestamps): 220 of Whisper's 448
    positions = rt.loaded.model.model.config.max_target_positions
    cap = stub.deadline(rt.loaded.model.model, settings, time.time())["max_new_tokens"]
    assert cap == positions - positions // 2 - 4 and (positions // 2 - 1) + 1 + 3 + cap <= positions


@pytest.mark.network
def test_a_checkpoint_that_conditions_on_the_previous_window_transcribes_long_audio(tmp_path):
    """M-a: a checkpoint whose generation_config conditions each window on the previous one's text (its
    condition_on_prev_tokens) prepends up to half its positions to the next window: the per-window cap leaves room for
    it, so the library never refuses the call (max_new_tokens + the window's prompt over its 448 positions). The
    smallest clip on that path: the tone past 30 s, whose first window decodes to the cap, its second window
    conditioned on it."""
    src, files = weights("openai/whisper-tiny"), tmp_path / "conditioned"
    files.mkdir()
    for f in src.iterdir():
        if f.is_file() and f.name != "generation_config.json":
            (files / f.name).symlink_to(f)
    gen = json.loads((src / "generation_config.json").read_text())
    gen["condition_on_prev_tokens"] = True
    (files / "generation_config.json").write_text(json.dumps(gen))
    rt, client, _stub, _settings = served_app("openai/whisper-tiny", "automatic-speech-recognition", tmp_path, files)
    assert rt.loaded.model.model.generation_config.condition_on_prev_tokens is True
    samples, rate = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    r = client.post(
        "/invocations",
        content=wav(tiled(samples, rate, 31), rate),
        headers=at("/pipeline/automatic-speech-recognition", "audio/wav"),
    )
    assert r.status_code == 200 and isinstance(r.json()["text"], str), r.text[:500]


@pytest.mark.network
def test_speech_options_it_cant_honour_are_refused(tmp_path):
    """Task 7 review M7, on the real model: another voice is a 400; the route answers WAV, its reply type, when the
    request names no format; any other format is a 400 naming wav."""
    _rt, client, _stub, _settings = served_app("facebook/mms-tts-eng", "text-to-speech", tmp_path)
    voice = client.post("/v1/audio/speech", json={"input": "hi", "voice": "alloy", "response_format": "wav"})
    assert voice.status_code == 400 and voice.json()["error"]["code"] == "unsupported-parameter"
    plain = client.post("/v1/audio/speech", json={"input": "hi", "voice": "default"})
    assert plain.status_code == 200 and plain.headers["content-type"] == "audio/wav" and plain.content[:4] == b"RIFF"
    mp3 = client.post("/v1/audio/speech", json={"input": "hi", "voice": "default", "response_format": "mp3"})
    assert mp3.status_code == 400 and "wav" in mp3.json()["error"]["message"]


@pytest.mark.network
def test_detection_with_a_low_threshold_returns_boxes_in_the_specs_shape(tmp_path):
    """R40 with detections to check: the stub at threshold 0 on the real model (the object-detection route takes the
    raw image only, so the parameter reaches the stub directly here), each in HF's output shape."""
    rt, _client, stub, settings = served_app("hustvl/yolos-tiny", "object-detection", tmp_path)
    route = CAT.contract("object-detection", "ray", deployment=DEP).primary
    call = Call(route, CAT.example("image.png"), "image/png", doc={"parameters": {"threshold": 0.0}})
    out = asyncio.run(rt.run(stub.predict, rt.loaded.model, call, settings))
    assert out and detections(out)
    bad = Call(route, CAT.example("image.png"), "image/png", doc={"parameters": {"threshold": 2}})
    with pytest.raises(ContractError, match="threshold"):
        asyncio.run(rt.run(stub.predict, rt.loaded.model, bad, settings))


@pytest.mark.network
def test_a_head_the_weights_lack_is_load_failed_at_once(tmp_path):
    rt, client, _stub, _settings = served_app("distilbert/distilbert-base-uncased", "text-classification", tmp_path)
    assert "randomly initialised head" in (rt.loaded.error or "") and rt.loaded.attempts == 1  # permanent: no retry
    r = client.post("/invocations", json={"inputs": "hi"})
    assert r.status_code == 500 and r.json()["error_type"] == "load-failed"


@pytest.mark.network
@pytest.mark.parametrize(
    ("repo", "task", "head"),
    [
        ("nvidia/segformer-b0-finetuned-ade-512-512", "image-segmentation", "decode_head."),
        ("facebook/mms-tts-eng", "text-to-speech", "decoder."),  # the vocoder: without it, noise as audio/wav
    ],
)
def test_a_pipeline_task_loads_the_head_its_pipeline_would_and_checks_it(repo, task, head, tmp_path):
    """I1: a task the library's pipeline serves loads the Auto class that pipeline would pick for the model, and
    checks it (checked_load): weights cut of their head fail the load, never a random head answering."""
    stub = importlib.import_module(f"gpubox.serve_runtime.{stub_module(task)}")
    files, n = cut(weights(repo), tmp_path, lambda k: k.startswith(head))
    assert n > 0
    with pytest.raises(PermanentLoadError, match="randomly initialised head"):
        stub.load(str(files), task_settings(task, DEP))


@pytest.mark.network
def test_a_model_the_tasks_pipeline_has_no_head_for_fails_the_load(tmp_path):
    """Neither of the pipeline's own ways to a class finds one: the task's Auto classes don't map the model's type,
    and its config's architectures name no class the library has."""
    from gpubox.serve_runtime import stubs

    src, files = weights("nvidia/segformer-b0-finetuned-ade-512-512"), tmp_path / "unknown"
    files.mkdir()
    for f in src.iterdir():
        if f.is_file() and f.name != "config.json":
            (files / f.name).symlink_to(f)
    config = json.loads((src / "config.json").read_text())
    (files / "config.json").write_text(json.dumps({**config, "architectures": ["NoSuchLibraryClass"]}))
    with pytest.raises(PermanentLoadError, match="text-to-audio pipeline has no head for model type 'segformer'"):
        stubs.checked_pipeline("text-to-audio", str(files), 0)


def tiny_segmenter(kind: str, out: Path) -> str:
    """A tiny universal (Mask2Former) or instance (MaskFormer) segmentation model built from its config and saved
    whole with its image processor: real library classes at small sizes (random weights), no download. Returns its
    architecture, the class the library names in its config.json."""
    import torch
    from transformers import (
        DetrConfig,
        Mask2FormerConfig,
        Mask2FormerForUniversalSegmentation,
        Mask2FormerImageProcessor,
        MaskFormerConfig,
        MaskFormerForInstanceSegmentation,
        MaskFormerImageProcessor,
        SwinConfig,
    )

    swin = SwinConfig(embed_dim=8, depths=[1, 1, 1, 1], num_heads=[1, 1, 1, 1], window_size=4, image_size=64)
    swin.out_features = ["stage1", "stage2", "stage3", "stage4"]  # every stage, for the pixel decoder
    torch.manual_seed(0)
    if kind == "mask2former":  # widths of 32: its norms are GroupNorm(32)
        config = Mask2FormerConfig(
            backbone_config=swin,
            feature_size=32,
            mask_feature_size=32,
            hidden_dim=32,
            encoder_feedforward_dim=32,
            encoder_layers=1,
            decoder_layers=2,
            num_attention_heads=2,
            dim_feedforward=32,
            num_queries=4,
        )
        config.num_labels = 3
        model, images = Mask2FormerForUniversalSegmentation(config), Mask2FormerImageProcessor
    else:
        detr = DetrConfig(
            d_model=32,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            num_queries=4,
        )
        config = MaskFormerConfig(backbone_config=swin, decoder_config=detr, fpn_feature_size=32, mask_feature_size=32)
        config.num_labels = 3
        model, images = MaskFormerForInstanceSegmentation(config), MaskFormerImageProcessor
    model.save_pretrained(out)
    images(size={"shortest_edge": 64, "longest_edge": 96}).save_pretrained(out)
    return type(model).__name__


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
@pytest.mark.parametrize(
    ("kind", "parameters"),
    [
        ("mask2former", {"subtask": "semantic"}),  # random weights: its panoptic answer may hold no mask
        ("maskformer", {"threshold": 0.0, "mask_threshold": 0.0, "overlap_mask_area_threshold": 0.0}),
    ],
)
def test_a_segmenter_the_library_reaches_by_its_architectures_serves_and_is_checked(kind, parameters, tmp_path):
    """I-a: the universal and instance segmenters aren't in image-segmentation's Auto classes; the library's pipeline
    loads them by the class their config names (architectures), and so does checked_pipeline, through checked_load:
    the model serves the task, and a copy cut of its class head fails the load."""
    from gpubox.serve_runtime import stub_pipeline

    files = tmp_path / kind
    architecture = tiny_segmenter(kind, files)
    settings = task_settings("image-segmentation", DEP)
    pipe = stub_pipeline.load(str(files), settings)
    assert type(pipe.model).__name__ == architecture
    route = CAT.contract("image-segmentation", "ray", deployment=DEP).primary
    out = stub_pipeline.predict(
        pipe, Call(route, CAT.example("image.png"), "image/png", doc={"parameters": parameters}), settings
    )
    assert out and all(isinstance(m["mask"], str) and m["label"] for m in out), out
    headless, n = cut(files, tmp_path, lambda k: k.startswith("class_predictor."))
    assert n > 0
    with pytest.raises(PermanentLoadError, match=f"{architecture} needs .*randomly initialised head"):
        stub_pipeline.load(str(headless), settings)


def with_a_tokenizer(out: Path) -> int:
    """A real tokenizer's files (the cached distilbert fixture's, [MASK] included) copied into `out`, for a tiny model
    built beside them, its class named (the model's own type has another tokenizer); its vocabulary size."""
    src = weights("distilbert/distilbert-base-uncased")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "vocab.txt"):
        shutil.copy(src / name, out / name)
    own = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    (out / "tokenizer_config.json").write_text(json.dumps({**own, "tokenizer_class": "BertTokenizer"}))
    return len((src / "vocab.txt").read_text(encoding="utf-8").splitlines())


REMOTE_CONFIG = """from transformers import BertConfig


class TinyRemoteConfig(BertConfig):
    model_type = "tiny-remote"
"""
REMOTE_MODEL = """from transformers import BertForSequenceClassification

from .configuration_tiny import TinyRemoteConfig


class TinyRemoteForSequenceClassification(BertForSequenceClassification):
    config_class = TinyRemoteConfig
"""


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
def test_trust_remote_code_loads_a_pipeline_whose_repo_brings_its_own_config_class(tmp_path):
    """Part B: with GPUBOX_TRUST_REMOTE_CODE=1, a repo whose auto_map names its own config and model classes (in no
    library mapping) loads through checked_pipeline by the Auto class auto_map names. A tiny real repo built here,
    loaded in a process of its own (TRUST is read at import)."""
    import subprocess
    import sys

    import torch
    from transformers import BertConfig, BertForSequenceClassification

    repo = tmp_path / "repo"
    vocab = with_a_tokenizer(repo)
    torch.manual_seed(0)
    BertForSequenceClassification(
        BertConfig(vocab_size=vocab, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    ).save_pretrained(repo)
    (repo / "configuration_tiny.py").write_text(REMOTE_CONFIG)
    (repo / "modeling_tiny.py").write_text(REMOTE_MODEL)
    config = json.loads((repo / "config.json").read_text())
    (repo / "config.json").write_text(
        json.dumps(
            {
                **config,
                "model_type": "tiny-remote",
                "architectures": ["TinyRemoteForSequenceClassification"],
                "auto_map": {
                    "AutoConfig": "configuration_tiny.TinyRemoteConfig",
                    "AutoModelForSequenceClassification": "modeling_tiny.TinyRemoteForSequenceClassification",
                },
            }
        )
    )
    code = (
        "import sys; from gpubox.serve_runtime import stubs; "
        "print(type(stubs.checked_pipeline('text-classification', sys.argv[1], 0).model).__name__)"
    )
    env = {
        **os.environ,
        "GPUBOX_TRUST_REMOTE_CODE": "1",
        "HF_MODULES_CACHE": str(tmp_path / "modules"),
        "HF_HUB_OFFLINE": "1",
    }
    r = subprocess.run([sys.executable, "-c", code, str(repo)], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0 and r.stdout.strip() == "TinyRemoteForSequenceClassification", r.stderr[-2000:]


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
def test_code_in_another_repo_loads_offline_through_the_local_folder(tmp_path):
    """Spec E2: a repo whose auto_map names its classes in a second repo (org/code--module.Class) loads offline
    through remote_code.local_weights' folder (the code copied in, auto_map rewritten), which Runtime.from_app hands
    to every load; the same load from the repo as staged fails, since transformers would fetch the second repo. Two
    tiny real repos built here, loaded in processes of their own (TRUST is read at import)."""
    import subprocess
    import sys

    import torch
    from transformers import BertConfig, BertForSequenceClassification

    repo, code = tmp_path / "repo", tmp_path / "code"
    vocab = with_a_tokenizer(repo)
    torch.manual_seed(0)
    BertForSequenceClassification(
        BertConfig(vocab_size=vocab, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    ).save_pretrained(repo)
    code.mkdir()
    (code / "configuration_tiny.py").write_text(REMOTE_CONFIG)
    (code / "modeling_tiny.py").write_text(REMOTE_MODEL)
    config = json.loads((repo / "config.json").read_text())
    (repo / "config.json").write_text(
        json.dumps(
            {
                **config,
                "model_type": "tiny-remote",
                "architectures": ["TinyRemoteForSequenceClassification"],
                "auto_map": {
                    "AutoConfig": "org/code--configuration_tiny.TinyRemoteConfig",
                    "AutoModelForSequenceClassification": "org/code--modeling_tiny.TinyRemoteForSequenceClassification",
                },
            }
        )
    )
    (tmp_path / "cache").mkdir()
    env = {
        **os.environ,
        "GPUBOX_TRUST_REMOTE_CODE": "1",
        "HF_MODULES_CACHE": str(tmp_path / "cache" / "modules"),
        "HF_HUB_OFFLINE": "1",
        "GPUBOX_CODE_OF": json.dumps({"org/code": str(code)}),
    }
    for weights, ok in (("remote_code.local_weights(sys.argv[1])", True), ("sys.argv[1]", False)):
        run = (
            "import sys; from gpubox.serve_runtime import remote_code, stubs; "
            f"print(type(stubs.checked_pipeline('text-classification', {weights}, 0).model).__name__)"
        )
        r = subprocess.run([sys.executable, "-c", run, str(repo)], env=env, capture_output=True, text=True, check=False)
        assert (r.returncode == 0 and r.stdout.strip() == "TinyRemoteForSequenceClassification") == ok, r.stderr[-2000:]
    assert not (repo / "modeling_tiny.py").exists()  # the repo as staged is never written


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
def test_a_causal_lm_tagged_text_classification_is_refused_at_load(tmp_path):
    """M-d: no Auto class of text-classification maps a state-space causal LM's type, and the class its config names
    isn't one the task's pipeline checks models against (its sequence-classification mapping): the load is refused
    (load-failed, which the deploy smoke sees), never a copy that reports healthy and fails each request. A tiny real
    model built from its config, saved whole."""
    import torch
    from transformers import MambaConfig, MambaForCausalLM

    from gpubox.serve_runtime import stub_pipeline

    vocab = with_a_tokenizer(tmp_path)
    torch.manual_seed(0)
    config = MambaConfig(vocab_size=vocab, hidden_size=16, num_hidden_layers=1, state_size=4)
    MambaForCausalLM(config).save_pretrained(tmp_path)
    with pytest.raises(PermanentLoadError, match=r"no head for model type 'mamba'.*app/deployment\.py"):
        stub_pipeline.load(str(tmp_path), task_settings("text-classification", DEP))


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
def test_a_pipeline_that_declares_no_classes_gets_no_fallback(tmp_path):
    """M-d: fill-mask's pipeline checks the model against no mapping, so only its Auto class can name the head: a
    causal LM head (an XLNet-type LM head, not a masked LM) is refused at load, never a 200 in the spec's shape from
    a head that doesn't fill masks."""
    import torch
    from transformers import XLNetConfig, XLNetLMHeadModel

    from gpubox.serve_runtime import stub_pipeline

    vocab = with_a_tokenizer(tmp_path)
    torch.manual_seed(0)
    config = XLNetConfig(vocab_size=vocab, d_model=16, n_layer=1, n_head=2, d_inner=32)
    XLNetLMHeadModel(config).save_pretrained(tmp_path)
    with pytest.raises(PermanentLoadError, match=r"no head for model type 'xlnet'.*app/deployment\.py"):
        stub_pipeline.load(str(tmp_path), task_settings("fill-mask", DEP))


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
def test_a_ctc_model_transcribes_plainly_and_chunks_past_30_s(tmp_path):
    """I2: a CTC model (no decoder, so nothing to bound) takes the plain path up to 30 s and chunks past it, the
    standard path for CTC; a decoder whose config gives no positions gets the deadline alone. A tiny real model built
    from its config (random weights: its text is noise; the path it takes is what is tested)."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    from gpubox.serve_runtime import stub_speech

    vocab = {"<pad>": 0, "<unk>": 1, "|": 2, **{c: i + 3 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    Wav2Vec2CTCTokenizer(str(tmp_path / "vocab.json")).save_pretrained(tmp_path)
    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        vocab_size=len(vocab),
    )
    torch.manual_seed(0)
    Wav2Vec2ForCTC(config).save_pretrained(tmp_path)
    Wav2Vec2FeatureExtractor().save_pretrained(tmp_path)
    settings = task_settings("automatic-speech-recognition", DEP)
    pipe = stub_speech.load(str(tmp_path), settings)
    assert pipe.type == "ctc"
    route = CAT.contract("automatic-speech-recognition", "ray", deployment=DEP).route(
        "/pipeline/automatic-speech-recognition"
    )
    assert route is not None
    samples, rate = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    for seconds in (1, 31):
        out = stub_speech.predict(pipe, Call(route, wav(tiled(samples, rate, seconds), rate), "audio/wav"), settings)
        assert isinstance(out["text"], str), seconds
    bound = stub_speech.deadline(pipe.model, settings, time.time())
    assert set(bound) == {"stopping_criteria"}  # no max_target_positions in its config: no per-window cap


@pytest.mark.network
@pytest.mark.parametrize(
    ("repo", "task"),
    [
        ("nvidia/segformer-b0-finetuned-ade-512-512", "image-segmentation"),  # its head's BatchNorm (checked_load)
        ("microsoft/resnet-18", "image-feature-extraction"),  # a backbone of BatchNorms (stub_image_features)
    ],
)
def test_weights_that_lack_only_batch_norms_step_counters_load(repo, task, tmp_path):
    """N3: BatchNorm's num_batches_tracked counts training steps, and eval never reads it: weights without those
    buffers load, as the task's head and as a backbone."""
    stub = importlib.import_module(f"gpubox.serve_runtime.{stub_module(task)}")
    files, n = cut(weights(repo), tmp_path, lambda k: k.endswith(".num_batches_tracked"))
    assert n > 0
    assert stub.load(str(files), task_settings(task, DEP)) is not None


@pytest.mark.network
def test_zero_shot_needs_the_models_entailment_label(tmp_path):
    """M2: zero-shot classification scores each label by the model's entailment logit; a model whose labels name no
    entailment (LABEL_0..2) would be scored by its last logit, often contradiction: the load fails instead."""
    from gpubox.serve_runtime import stub_pipeline

    src, out = weights("typeform/distilbert-base-uncased-mnli"), tmp_path / "labels"
    out.mkdir()
    for f in src.iterdir():
        if f.is_file() and f.name != "config.json":
            (out / f.name).symlink_to(f)
    config = json.loads((src / "config.json").read_text())
    assert any(label.lower().startswith("entail") for label in config["label2id"])  # the fixture as published
    config["id2label"] = {str(i): f"LABEL_{i}" for i in range(3)}
    config["label2id"] = {f"LABEL_{i}": i for i in range(3)}
    (out / "config.json").write_text(json.dumps(config))
    with pytest.raises(PermanentLoadError, match="entail"):
        stub_pipeline.load(str(out), task_settings("zero-shot-classification", DEP))


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
@pytest.mark.parametrize(
    ("problem", "labels", "squash"),
    [
        (None, 1, "sigmoid"),
        ("regression", 1, "none"),
        ("multi_label_classification", 3, "sigmoid"),
        (None, 3, "softmax"),
    ],
)
def test_audio_classification_scores_as_its_head_was_trained(tmp_path, problem, labels, squash):
    """M1: the audio pipeline softmaxes whatever the head; the stub picks the function from the model's config as the
    text pipeline does: a regression head's raw value, a one-logit or multi-label head's sigmoid, else softmax. A tiny
    real model, built from its config (random weights, saved whole: nothing is missing)."""
    import torch
    from transformers import AutoModelForAudioClassification, Wav2Vec2Config, Wav2Vec2FeatureExtractor

    from gpubox.serve_runtime import stub_pipeline, stubs

    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(8, 8),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        classifier_proj_size=8,
        problem_type=problem,
    )
    config.num_labels = labels  # the head's size (its id2label follows)
    torch.manual_seed(0)
    AutoModelForAudioClassification.from_config(config).save_pretrained(tmp_path)
    Wav2Vec2FeatureExtractor().save_pretrained(tmp_path)
    settings = task_settings("audio-classification", DEP)
    pipe = stub_pipeline.load(str(tmp_path), settings)
    route = CAT.contract("audio-classification", "ray", deployment=DEP).primary
    call = Call(route, CAT.example("audio.wav"), "audio/wav")
    got = stub_pipeline.predict(pipe, call, settings)
    with torch.inference_mode():
        audio = stubs.audio_input(call, pipe.feature_extractor.sampling_rate)
        x = pipe.feature_extractor(audio["raw"], sampling_rate=audio["sampling_rate"], return_tensors="pt")
        logits = pipe.model(**x).logits[0]
    want = {"sigmoid": logits.sigmoid(), "none": logits, "softmax": logits.softmax(-1)}[squash]
    assert sorted(p["score"] for p in got) == pytest.approx(sorted(want.tolist()), abs=1e-5)
    asked = Call(route, CAT.example("audio.wav"), "audio/wav", doc={"parameters": {"function_to_apply": "softmax"}})
    assert sum(p["score"] for p in stub_pipeline.predict(pipe, asked, settings)) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.network
def test_tts_bounds_generation_only_for_a_model_that_generates():
    """M4: a non-autoregressive TTS model (VITS) answers in one pass, with nothing to bound; a model that generates
    (as an autoregressive codec model, or a spectrogram decoder, does) stops at max_time. Whisper stands in for one."""
    from gpubox.serve_runtime import stub_speech

    tts = task_settings("text-to-speech", DEP)
    vits = stub_speech.load(str(weights("facebook/mms-tts-eng")), tts)
    assert not vits.model.can_generate() and stub_speech.generation_bound(vits.model, tts, time.time()) == {}
    del vits
    asr = stub_speech.load(str(weights("openai/whisper-tiny")), task_settings("automatic-speech-recognition", DEP))
    arrived = time.time() - 10  # final review RT-3: the bound counts from the call's arrival
    (criteria,) = stub_speech.generation_bound(asr.model, tts, arrived)["generate_kwargs"]["stopping_criteria"]
    assert asr.model.can_generate() and (criteria.max_time, criteria.initial_timestamp) == (tts["max_time_s"], arrived)


# ---- E1: the embeddings and rerank Ray apps, on tiny models built here (nothing downloaded) ------------------------

WORDS_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "passage", ":", *"abcdefghijklmnopqrstuvwxyz"]
TINY = {
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "max_position_embeddings": 64,
}
TEXTS = ["a b c", "d e f g h i j", "k"]


def tiny_tokenizer(out: Path, **kw) -> int:
    from transformers import BertTokenizer

    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.txt").write_text("\n".join(WORDS_VOCAB))
    BertTokenizer(str(out / "vocab.txt"), **kw).save_pretrained(out)
    return len(WORDS_VOCAB)


def tiny_encoder(out: Path, **kw) -> Path:
    import torch
    from transformers import BertConfig, BertModel

    vocab = tiny_tokenizer(out, **kw)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=vocab, **TINY)).save_pretrained(out)
    return out


def tiny_embedder(tmp_path: Path, mode: str, include_prompt: bool = True, **kw):
    """A sentence-encoder repo as the library saves it (modules.json, its Pooling and Normalize folders, prompts),
    and the library's own model of it: the oracle."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules

    base = tiny_encoder(tmp_path / "base", **kw)
    parts = [
        modules.Transformer(str(base), max_seq_length=12),
        modules.Pooling(16, mode, include_prompt=include_prompt),
        modules.Normalize(),
    ]
    st = SentenceTransformer(modules=parts, prompts={"query": "query : "}, device="cpu")
    st.save(str(tmp_path / "st"))
    return st, tmp_path / "st"


def local_app(task: str, tmp_path: Path, files: Path):
    """The task's stub on the runtime, over the app init renders, loading the local repo `files`."""
    app = rendered(task, tmp_path / "dir")
    stub = importlib.import_module(f"gpubox.serve_runtime.{stub_module(task)}")
    settings = task_settings(task, DEP)
    rt = Runtime.from_app(
        app,
        load=lambda w: stub.load(w, settings),
        predict=lambda m, c: stub.predict(m, c, settings),
        weights=str(files),
        threads=2,
    )
    OPEN.append(rt)
    assert rt.loaded is not None and rt.loaded.error is None, rt.loaded and rt.loaded.error
    return TestClient(asgi(rt.handle)), app.parent


@pytest.mark.network  # the models group's suite (the unit suite has no torch); it downloads nothing
@pytest.mark.parametrize(
    ("mode", "include_prompt"),
    [
        ("mean", True),
        ("mean", False),
        ("cls", False),
        ("max", True),
        ("lasttoken", True),
        ("weightedmean", False),
        ("mean_sqrt_len_tokens", True),
    ],
)
def test_the_embeddings_app_pools_as_the_sentence_encoder_library_does(mode, include_prompt, tmp_path):
    """E1: /embed answers TEI's shape with the vectors the library's own model makes from the same repo files: its
    Pooling mode, include_prompt, prompts (prompt_name) and Normalize, a long input cut at its max_seq_length."""
    import numpy as np

    st, files = tiny_embedder(tmp_path, mode, include_prompt)
    client, _ = local_app("embeddings", tmp_path, files)
    long = " ".join("abcdefghijklmnopqrstuvwxyz")
    for body, want in (
        ({"inputs": TEXTS}, st.encode(TEXTS)),
        ({"inputs": TEXTS, "prompt_name": "query"}, st.encode(TEXTS, prompt_name="query")),
        ({"inputs": long}, st.encode([long])),
    ):
        got = client.post("/invocations", json=body, headers=at("/embed"))
        assert got.status_code == 200, got.text[:300]
        assert np.allclose(np.array(got.json()), want, atol=1e-5), (mode, body)


@pytest.mark.network  # downloads nothing
def test_the_embeddings_app_takes_teis_fields_and_refuses_what_tei_does(tmp_path):
    """E1: TEI's request fields with TEI's meaning (normalize, prompt_name, truncate, truncation_direction, the
    32-input cap), the catalog's example and the OpenAI route kept for the proxy, refused here."""
    import numpy as np

    st, files = tiny_embedder(tmp_path, "mean")
    client, root = local_app("embeddings", tmp_path, files)
    example = client.post("/invocations", content=(root / "examples" / "embed.json").read_bytes(), headers=at("/embed"))
    assert example.status_code == 200 and len(example.json()) == 1
    raw = np.array(client.post("/embed", json={"inputs": TEXTS, "normalize": False}).json())
    assert not np.allclose(np.linalg.norm(raw, axis=1), 1) and np.allclose(
        raw / np.linalg.norm(raw, axis=1)[:, None], st.encode(TEXTS), atol=1e-5
    )
    long = " ".join("abcdefghijklmnopqrstuvwxyz")
    left = client.post("/embed", json={"inputs": long, "truncation_direction": "left"}).json()
    assert not np.allclose(left, st.encode([long]), atol=1e-3)  # the text's end, not its start
    for body, status, code in (
        ({"inputs": long, "truncate": False}, 400, "input-too-long"),
        ({"inputs": ["x"] * 33}, 413, "too-many-inputs"),
        ({"inputs": []}, 400, "invalid-request"),
        ({"inputs": "x", "prompt_name": "nope"}, 400, "invalid-request"),
        ({"inputs": "x", "truncation_direction": "up"}, 400, "invalid-request"),
        ({"inputs": [1, 2]}, 400, "invalid-request"),
    ):
        got = client.post("/embed", json=body)
        assert (got.status_code, got.json()["error_type"]) == (status, code), (body, got.text[:300])
    assert client.post("/v1/embeddings", json={"input": "x"}).status_code == 404  # the proxy's to translate


@pytest.mark.network  # downloads nothing
def test_the_embeddings_app_guesses_mean_without_pooling_files_and_pads_on_either_side(tmp_path):
    """E1: a repo with no modules.json or Pooling config pools by mean, normalized (plan warns
    embeddings-pooling-guessed); last-token pooling of a left-padding tokenizer takes each row's own last token, as
    the library does; modules the app doesn't run fail the load."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules

    from gpubox.serve_runtime import stub_embed

    base = tiny_encoder(tmp_path / "bare")
    client, _ = local_app("embeddings", tmp_path / "a", base)
    mean = SentenceTransformer(
        modules=[modules.Transformer(str(base)), modules.Pooling(16, "mean"), modules.Normalize()], device="cpu"
    )
    assert np.allclose(client.post("/embed", json={"inputs": TEXTS}).json(), mean.encode(TEXTS), atol=1e-5)
    st, files = tiny_embedder(tmp_path / "left", "lasttoken", padding_side="left")
    client, _ = local_app("embeddings", tmp_path / "b", files)
    assert np.allclose(client.post("/embed", json={"inputs": TEXTS}).json(), st.encode(TEXTS), atol=1e-5)
    mods = json.loads((files / "modules.json").read_text())
    (files / "modules.json").write_text(
        json.dumps([*mods, {"idx": 3, "name": "3", "path": "3_Dense", "type": "x.Dense"}])
    )
    with pytest.raises(PermanentLoadError, match=r"x\.Dense"):
        stub_embed.load(str(files), task_settings("embeddings", DEP))
    (files / "modules.json").write_text(json.dumps(mods))
    (files / "1_Pooling" / "config.json").write_text(json.dumps({"pooling_mode": ["cls", "max"]}))
    with pytest.raises(PermanentLoadError, match="pooling can't be run"):
        stub_embed.load(str(files), task_settings("embeddings", DEP))


def tiny_cross_encoder(out: Path, labels: int = 1) -> Path:
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    vocab = tiny_tokenizer(out)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=vocab, **TINY)
    config.num_labels = labels
    BertForSequenceClassification(config).save_pretrained(out)
    return out


@pytest.mark.network  # downloads nothing
def test_the_rerank_app_scores_pairs_as_teis_rerank(tmp_path):
    """E1: /rerank answers TEI's shape, best first, with the sigmoid of the one-label head's logit on each (query,
    text) pair (the library's cross-encoder's scores), raw_scores the logit, return_text the text; a head of two
    labels fails the load."""
    import math

    from sentence_transformers import CrossEncoder

    from gpubox.serve_runtime import stub_rerank

    files = tiny_cross_encoder(tmp_path / "ce")
    client, root = local_app("text-ranking", tmp_path, files)
    query, texts = "a b", ["a b c", "x y z", "q"]
    pairs: list = [(query, t) for t in texts]
    want = CrossEncoder(str(files), device="cpu").predict(pairs)
    got = client.post("/invocations", json={"query": query, "texts": texts}, headers=at("/rerank"))
    assert got.status_code == 200, got.text[:300]
    ranked = got.json()
    assert [r["index"] for r in ranked] == sorted(range(3), key=lambda i: -want[i])
    assert all(abs(r["score"] - float(want[r["index"]])) < 1e-5 and "text" not in r for r in ranked)
    raw = client.post("/rerank", json={"query": query, "texts": texts, "raw_scores": True, "return_text": True}).json()
    assert all(abs(1 / (1 + math.exp(-r["score"])) - float(want[r["index"]])) < 1e-5 for r in raw)
    assert [r["text"] for r in raw] == [texts[r["index"]] for r in raw]
    example = client.post("/rerank", content=(root / "examples" / "rerank-tei.json").read_bytes())
    assert example.status_code == 200 and len(example.json()) == 2
    long = " ".join("abcdefghijklmnopqrstuvwxyz" * 3)
    assert client.post("/rerank", json={"query": query, "texts": [long]}).status_code == 200  # cut by default
    for body, status, code in (
        ({"query": query, "texts": [long], "truncate": False}, 400, "input-too-long"),
        ({"query": query, "texts": ["x"] * 33}, 413, "too-many-inputs"),
        ({"query": 3, "texts": ["x"]}, 400, "invalid-request"),
        ({"query": query, "texts": "x"}, 400, "invalid-request"),
        ({"query": query, "texts": ["x"], "raw_scores": "yes"}, 400, "invalid-request"),
    ):
        got = client.post("/rerank", json=body)
        assert (got.status_code, got.json()["error_type"]) == (status, code), (body, got.text[:300])
    with pytest.raises(PermanentLoadError, match="2 labels"):
        stub_rerank.load(str(tiny_cross_encoder(tmp_path / "two", labels=2)), task_settings("text-ranking", DEP))


def test_the_rerank_app_joins_each_pair_by_the_rerank_template(tmp_path, monkeypatch):
    """rerank_template (gpubox.toml, from the model card): each (query, text) becomes one string, scored alone."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from gpubox.serve_runtime import stub_rerank

    files = tiny_cross_encoder(tmp_path / "ce")
    monkeypatch.setattr(stub_rerank, "TEMPLATE", "question:{query} passage:{text}")
    client, _ = local_app("text-ranking", tmp_path, files)
    got = client.post("/rerank", json={"query": "a b", "texts": ["a b c", "x y z"], "raw_scores": True}).json()
    tok, model = AutoTokenizer.from_pretrained(files), AutoModelForSequenceClassification.from_pretrained(files)
    assert tok is not None
    with torch.inference_mode():
        want = [
            float(model(**tok(f"question:a b passage:{t}", return_tensors="pt")).logits[0, 0])
            for t in ("a b c", "x y z")
        ]
    assert all(abs(r["score"] - want[r["index"]]) < 1e-4 for r in got), (got, want)


REMOTE_ENCODERS = """from transformers import BertModel, BertForSequenceClassification

from .configuration_tiny import TinyRemoteConfig


class TinyRemoteModel(BertModel):
    config_class = TinyRemoteConfig


class TinyRemoteForSequenceClassification(BertForSequenceClassification):
    config_class = TinyRemoteConfig
"""


@pytest.mark.network  # downloads nothing
def test_trust_remote_code_loads_the_embeddings_and_rerank_apps_through_the_repos_auto_map(tmp_path):
    """E1 with part B: under GPUBOX_TRUST_REMOTE_CODE=1, a repo whose auto_map names its own config, base model and
    sequence head (classes in no library mapping) embeds and reranks through its Auto classes. Its own process: TRUST
    is read at import."""
    import subprocess
    import sys

    files = tiny_cross_encoder(tmp_path / "repo")
    (files / "configuration_tiny.py").write_text(REMOTE_CONFIG)
    (files / "modeling_tiny.py").write_text(REMOTE_ENCODERS)
    config = json.loads((files / "config.json").read_text())
    (files / "config.json").write_text(
        json.dumps(
            {
                **config,
                "model_type": "tiny-remote",
                "architectures": ["TinyRemoteForSequenceClassification"],
                "auto_map": {
                    "AutoConfig": "configuration_tiny.TinyRemoteConfig",
                    "AutoModel": "modeling_tiny.TinyRemoteModel",
                    "AutoModelForSequenceClassification": "modeling_tiny.TinyRemoteForSequenceClassification",
                },
            }
        )
    )
    code = """import json, sys
from gpubox.contracts import catalog
from gpubox.serve_runtime import stub_embed, stub_rerank
from gpubox.serve_runtime.ingress import Call
cat, out = catalog.load(), {}
for stub, task, doc in ((stub_embed, "embeddings", {"inputs": ["a b"]}),
                        (stub_rerank, "text-ranking", {"query": "a", "texts": ["a b", "c"]})):
    m = stub.load(sys.argv[1], {})
    route = cat.contract(task, "ray", deployment="d").primary
    out[task] = [type(m["model"] if isinstance(m, dict) else m[0]).__name__,
                 stub.predict(m, Call(route, b"", "application/json", doc=doc), {})]
print(json.dumps(out))"""
    env = {
        **os.environ,
        "GPUBOX_TRUST_REMOTE_CODE": "1",
        "HF_MODULES_CACHE": str(tmp_path / "modules"),
        "HF_HUB_OFFLINE": "1",
    }
    r = subprocess.run([sys.executable, "-c", code, str(files)], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["embeddings"][0] == "TinyRemoteModel" and len(out["embeddings"][1][0]) == 16
    assert out["text-ranking"][0] == "TinyRemoteForSequenceClassification" and len(out["text-ranking"][1]) == 2

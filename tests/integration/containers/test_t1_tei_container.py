"""TEI's pinned CPU image locally (task-endpoints plan Task 13, T1, $0): plan's own selection (select_engine), the env
plan renders for it on the CPU IC (engine_render) and the files plan stages, on the IC's 2-vCPU reservation (--cpus 2,
a CFS quota, as the IC enforces it, unpinned: an IC reserves CPU by quota, not cpuset, so this is what a real copy
runs); every TEI route's catalog example; parity with the reference libraries for dense
(direction and length) and sparse embeddings, reranking (scores and logits) and classification; the engine's own 422
over its batch limit (Review Focus 3) and 429 past its in-flight cap; and a first rate for engine_env.REF_IPS
("cpu_local": T2 measures the "cpu" one it is pinned to at the end run), written to tei-throughput.json only with
GPUBOX_RECORD_RATES=1. Read-only AWS: at most one ecr:GetAuthorizationToken, none once Docker has the image
(engines_local.pull). The models' staged files are cached between runs (engines_local.weights_dir); each test keeps its
container's own output in its tmp_path (engine.log)."""

import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import httpx
import pytest

from gpubox import instances
from gpubox.config import AppConfig, TargetName
from gpubox.contracts import catalog
from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect.configs import read
from gpubox.detect.hub import HubMeta, fetch
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.ship import weights as staging
from gpubox.targets.prepare import select_engine
from gpubox.targets.sagemaker import render
from tests.harness import engines_local

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]
# Review M1: a paragraph, so both sparse vectors have more than 20 terms and the top-20 check compares their tails
PARAGRAPH = (
    " ".join(TEXTS) + ". The analytical engine computed Bernoulli numbers from punched cards, and a quiet "
    "harbour town now ships fresh fruit to markets across the northern coast every morning."
)
QUERY = "what is gpubox"
CAT = catalog.load()
CPU_TYPE = instances.picks("cpu")[0]  # plan's first CPU candidate; TEI's env is the same on each CPU type
CPUS = render.CPU_IC["NumberOfCpuCoresRequired"]  # the IC's reservation, a hard CFS quota (PS3)
PORT = 8080  # the port SageMaker sends /ping and /invocations to
IMAGE = images.engine("tei-cpu").uri  # the shared docker_config fixture (conftest) pulls it


def staged(meta: HubMeta) -> int:
    """The bytes plan stages for an engine deployment (prepare.prepare's size, code=False)."""
    return sum(n for _, n in staging.select(meta.files, code=False))


def run_bytes(meta: HubMeta) -> int:
    """The bytes TEI's CPU image computes with, float32 (sizing.cpu_bytes, as plan_deploy passes them: Task 16 review
    I1): what tei_env sizes its CPU queue by, and what a CPU rate is recorded against."""
    return cpu_bytes(dict(meta.dtypes), read(meta).config, staged(meta))


def served(repo: str, docker_config: Path, log: Path):
    """The fixture's selection, the env plan renders for it, its staged files, and the container serving them."""
    sha = FIXTURES[repo]["sha"]
    meta = fetch(repo, sha)
    files = read(meta)
    cfg = AppConfig(
        deployment="gpubox-t1", app="t1", model=repo, revision=sha, template="", target=TargetName.SAGEMAKER
    )
    sel = select_engine(cfg, meta, files, sum(n for _, n in staging.select(meta.files)), False)  # as prepare does
    assert (sel.engine, sel.accelerator) == ("tei", "cpu"), sel
    eng = engine_render(sel, cfg, files, instance=CPU_TYPE, weights_bytes=staged(meta), cpu_size=run_bytes(meta))
    assert eng.engine.key == "tei-cpu", eng.engine
    weights = engines_local.weights_dir(repo, sha)
    ctx = engines_local.serve(
        eng.engine.uri, eng.env, weights, port=PORT, docker_config=docker_config, cpus=CPUS, log=log
    )
    return sel, eng.env, weights, ctx


def example_ok(base: str, sel) -> None:
    """The route's catalog example, as the snippets and the UI send it, answers 200."""
    example = json.loads(CAT.filled(CAT.contract(sel.task, "tei", deployment="d").primary.example))
    r = httpx.post(base + "/invocations", json=example, timeout=60, trust_env=False)
    assert r.status_code == 200, r.text


def post(base: str, body: dict) -> httpx.Response:
    return httpx.post(base + "/invocations", json=body, timeout=60, trust_env=False)


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


@pytest.mark.parametrize("repo", ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2"])
def test_dense_embeddings_match_the_reference(repo, tmp_path, docker_config):
    """The direction (cosine) and, since cosine can't see a wrong normalization (review M2), the length: both models
    end in a Normalize module, which TEI's default normalize: true matches."""
    from sentence_transformers import SentenceTransformer

    sel, _env, weights, ctx = served(repo, docker_config, tmp_path / "engine.log")
    with ctx as base:
        example_ok(base, sel)
        got = post(base, {"inputs": TEXTS}).json()
    want = SentenceTransformer(str(weights), device="cpu").encode(TEXTS).tolist()
    sims = [cosine(g, w) for g, w in zip(got, want, strict=True)]
    norms = [abs(math.hypot(*g) - math.hypot(*w)) for g, w in zip(got, want, strict=True)]
    print(f"\nMEASURED {repo} dense cosine to the reference, min {min(sims):.6f}; max length gap {max(norms):.2e}")
    assert min(sims) >= 0.999, sims
    assert max(norms) <= 1e-3, norms


def test_sparse_embeddings_match_the_reference(tmp_path, docker_config):
    from sentence_transformers import SparseEncoder

    sel, _env, weights, ctx = served("prithivida/Splade_PP_en_v1", docker_config, tmp_path / "engine.log")
    assert sel.pooling == "splade"
    with ctx as base:
        example_ok(base, sel)
        got = post(base, {"inputs": [PARAGRAPH]}).json()[0]
    ref = SparseEncoder(str(weights), device="cpu").encode([PARAGRAPH], convert_to_sparse_tensor=False)[0]
    top = lambda pairs: {i for i, _ in sorted(pairs, key=lambda p: -p[1])[:20]}  # noqa: E731
    got_pairs = [(t["index"], t["value"]) for t in got]
    ref_pairs = [(i, float(v)) for i, v in enumerate(ref.tolist()) if v]
    shared = top(got_pairs) & top(ref_pairs)
    print(f"\nMEASURED sparse top-20 overlap {len(shared)}/20, {len(got_pairs)} vs {len(ref_pairs)} nonzero terms")
    assert len(got_pairs) > 20 and len(ref_pairs) > 20, (len(got_pairs), len(ref_pairs))  # never a degenerate top-20
    assert len(shared) >= 18, (sorted(got_pairs, key=lambda p: -p[1])[:20], sorted(ref_pairs, key=lambda p: -p[1])[:20])


def test_rerank_scores_match_the_reference_cross_encoder(tmp_path, docker_config):
    """TEI's /rerank answers sigmoid(logit) by default (raw_scores false): the contract's scores, against the
    reference with a sigmoid. The model's own library returns the logit (its config's default activation is
    Identity), and a sigmoid's flat tails would hide a logit off by units (review M3), so the logits (raw_scores true)
    are compared too, on the same bound."""
    import torch
    from sentence_transformers import CrossEncoder

    repo = "cross-encoder/ms-marco-MiniLM-L6-v2"
    sel, _env, weights, ctx = served(repo, docker_config, tmp_path / "engine.log")
    with ctx as base:
        example_ok(base, sel)
        got = post(base, {"query": QUERY, "texts": TEXTS}).json()
        raw = post(base, {"query": QUERY, "texts": TEXTS, "raw_scores": True}).json()
    pairs: list = [(QUERY, t) for t in TEXTS]
    ref = CrossEncoder(str(weights), device="cpu", activation_fn=torch.nn.Sigmoid()).predict(pairs)
    logits = CrossEncoder(str(weights), device="cpu", activation_fn=torch.nn.Identity()).predict(pairs)
    assert sorted(item["index"] for item in got) == sorted(item["index"] for item in raw) == list(range(len(TEXTS)))
    gap = max(abs(i["score"] - float(ref[i["index"]])) for i in got)
    raw_gap = max(abs(i["score"] - float(logits[i["index"]])) for i in raw)
    print(
        f"\nMEASURED rerank max |score - reference| {gap:.2e}; max |logit - reference| {raw_gap:.2e}, logits "
        f"{sorted(round(float(x), 3) for x in logits)}"
    )
    assert gap < 1e-3, (got, ref)
    assert raw_gap < 1e-3, (raw, logits)


def test_classifier_scores_match_the_hub_pipeline(tmp_path, docker_config):
    """TEI's /predict softmaxes a single-label classifier (core/src/infer.rs), as the Hub library's pipeline does with
    top_k=None: the same labels, the same scores (a multi-label model never reaches TEI: Task 9's select). A roberta
    model, whose position ids start past the padding index. The brief's distilbert SST-2 fixture has no
    tokenizer.json, which TEI needs (its router panicked at start in this test's first run:
    docs/spikes/te/tei-panic-cpu.log): select now sends it to Ray (tests/integration/hub/test_select_hub.py)."""
    from transformers import pipeline

    repo = "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis"
    sel, _env, weights, ctx = served(repo, docker_config, tmp_path / "engine.log")
    assert sel.task == "text-classification"
    with ctx as base:
        example_ok(base, sel)
        got = [post(base, {"inputs": t}).json() for t in TEXTS]
    ref = cast("list[list[dict]]", pipeline("text-classification", model=str(weights), device="cpu", top_k=None)(TEXTS))
    gap = max(
        abs(p["score"] - q["score"])
        for g, r in zip(got, ref, strict=True)
        for p in g
        for q in r
        if p["label"] == q["label"]
    )
    print(f"\nMEASURED classifier max |score - pipeline| {gap:.2e}, labels {sorted(p['label'] for p in got[0])}")
    for g, r in zip(got, ref, strict=True):
        want = {p["label"]: p["score"] for p in r}
        assert {p["label"] for p in g} == set(want), (g, r)
        assert all(abs(p["score"] - want[p["label"]]) < 1e-3 for p in g), (g, r)


def test_over_the_batch_limit_is_the_engines_own_422(tmp_path, docker_config):
    """TEI 1.9.4 maps a batch over MAX_CLIENT_BATCH_SIZE to Validation, which it answers as 422
    (router/src/http/server.rs), with its own message. That is what a direct boto3 caller (or gpubox invoke) gets
    back, restored from SageMaker's ModelError; a gpubox ui /r/ caller gets gpubox's own 413 too-many-inputs from the
    deployed contract before any paid call (Review Focus 3, as ruled in Task 13 fix round 1)."""
    _sel, env, _weights, ctx = served("BAAI/bge-small-en-v1.5", docker_config, tmp_path / "engine.log")
    limit = int(env["MAX_CLIENT_BATCH_SIZE"])
    with ctx as base:
        r = post(base, {"inputs": ["x"] * (limit + 1)})
        assert post(base, {"inputs": ["x"] * limit}).status_code == 200  # the limit itself is served
    print(f"\nMEASURED over the batch limit {limit}: {r.status_code} {r.text}")
    assert r.status_code == 422 and r.json()["error_type"] == "Validation", r.text
    assert f"maximum allowed batch size {limit}" in r.json()["error"], r.text


def test_a_first_rate_and_a_burst_past_the_cap_is_429_at_once(tmp_path, docker_config):
    """Inputs per second at the maximum length on the IC's 2-vCPU quota, unpinned as on an IC ("cpu_local" in
    docs/spikes/te/tei-throughput.json, written with GPUBOX_RECORD_RATES=1: the first value for REF_IPS; T2 measures
    "cpu" on the IC). Then 1.5x MAX_CONCURRENT_REQUESTS inputs at once: TEI takes a permit per input, so the excess is
    its own 429 Overloaded within seconds, and an accepted request waits about the queued inputs over the rate (the
    model engine_env.tei_sizes sizes by)."""
    repo = "BAAI/bge-small-en-v1.5"
    _sel, env, _weights, ctx = served(repo, docker_config, tmp_path / "engine.log")
    batch, cap = int(env["MAX_CLIENT_BATCH_SIZE"]), int(env["MAX_CONCURRENT_REQUESTS"])
    body = {"inputs": [engines_local.LONG_TEXT] * batch}
    with ctx as base, httpx.Client(timeout=900, trust_env=False) as c:
        url = base + "/invocations"
        assert c.post(url, json=body).status_code == 200  # warm
        rate, failed = engines_local.inputs_per_second(
            lambda: c.post(url, json=body).status_code, batch, seconds=30, workers=max(1, min(4, cap // batch))
        )
        k = -(-cap * 3 // (2 * batch))
        with ThreadPoolExecutor(k) as pool:
            results = list(pool.map(lambda _: engines_local.timed(lambda: c.post(url, json=body)), range(k)))
    assert failed == [], failed  # a failed call counts no inputs but its time: the rate would mean nothing
    measured_on = engines_local.where(CPUS)
    size = run_bytes(fetch(repo, FIXTURES[repo]["sha"]))
    if engines_local.recording():
        engines_local.record_throughput("cpu_local", repo, size, rate, measured_on)
    seen = [(r.status_code, r.text[:200], round(s, 2)) for r, s in results]
    busy = [(r, s) for r, s in results if r.status_code == 429]
    accepted = [s for r, s in results if r.status_code == 200]
    print(
        f"\nMEASURED rate {rate:.3f} inputs/s (batch {batch}, cap {cap}) on {measured_on}"
        f"{'' if engines_local.recording() else ' (not recorded: GPUBOX_RECORD_RATES=1 writes it)'}; "
        f"burst of {k}: {seen}"
    )
    assert busy and all(r.json()["error_type"] == "Overloaded" and s < 5 for r, s in busy), seen
    assert accepted and len(accepted) + len(busy) == k, seen
    assert max(accepted) <= 1.3 * cap / rate + 5, (seen, cap, rate)

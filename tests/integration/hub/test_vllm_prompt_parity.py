"""Spike V's vLLM embeddings against the reference library (Task 3, run after it): the LLM embedder's query with its
prompt prepended by the caller (vLLM's OpenAI route doesn't apply prompts), and the encoder on vLLM's pooling runner.
bf16 on the GPU against fp32 here: cosine at least 0.999. It needs spike V's docs/spikes/te/v.json and Task 7's
tests/fixtures/models.json (the pinned shas), so it skips, naming the missing file, until both exist."""

import json
import math
from pathlib import Path

import pytest

V = Path(__file__).resolve().parents[3] / "docs/spikes/te/v.json"
MODELS = Path(__file__).resolve().parents[2] / "fixtures/models.json"
QUERY = "what does gpubox deploy?"
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def evidence() -> tuple[dict, dict]:
    """(v.json, models.json); skip with the reason when either isn't there yet."""
    for path, who in ((V, "spike V (Task 3)"), (MODELS, "Task 7")):
        if not path.exists():
            pytest.skip(f"{path.name} is written by {who}")
    return json.loads(V.read_text(encoding="utf-8")), json.loads(MODELS.read_text(encoding="utf-8"))


@pytest.mark.network
@pytest.mark.parity
def test_a_prompted_query_on_vllm_matches_the_reference():
    from sentence_transformers import SentenceTransformer

    v, fixtures = evidence()
    b = v["b"]
    repo = "Qwen/Qwen3-Embedding-0.6B"
    ref = SentenceTransformer(repo, revision=fixtures[repo]["sha"], device="cpu").encode(QUERY, prompt_name="query")
    assert b["prompt"] and cosine(b["query_with_prompt"], ref.tolist()) >= 0.999


@pytest.mark.network
@pytest.mark.parity
def test_an_encoder_on_vllm_pooling_matches_the_reference():
    from sentence_transformers import SentenceTransformer

    v, fixtures = evidence()
    b2 = v["b2"]
    repo = "BAAI/bge-small-en-v1.5"
    ref = SentenceTransformer(repo, revision=fixtures[repo]["sha"], device="cpu").encode(TEXTS)
    assert all(cosine(g, w) >= 0.999 for g, w in zip(b2["vectors"], ref.tolist(), strict=True))

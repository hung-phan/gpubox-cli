"""T2: the three models of examples/sagemaker-nemotron-retrieval, each deployed, invoked and downed exactly as that
example tells a person to. One GPU endpoint at a time, in sequence, so the run holds one instance slot and the GPU
lock once: about 3 x 25 min on GPUBOX_AWS_LLM_INSTANCE (ml.p4d.24xlarge, $25.2513/h 2026-10-31, so about $32).

Each leg proves what the example claims, and nothing else:
- rerank: gpubox's own Ray text-ranking app runs a repo that brings its own model code (trust_remote_code), and
  `rerank_template` puts the pair in the format the model's chat template renders. The ranking is asserted, not only
  the shape: the document that answers the query must outrank the one that does not, which is what a wrong pair
  format quietly breaks.
- parse: the example's app runs the repo's own model code (trust_remote_code) on the Ray path, which is the only path
  that stages a .py, and the control-token task prompt returns the page's own words. Measured 2026-11-22: vLLM, whose
  multimodal table does list this architecture, cannot serve it at all, because an engine deployment stages no .py and
  so can't read a config.json whose auto_map names its own config class.
- embed: the example's app (app/deployment.py, copied here as the example ships it) embeds text and a page image, and
  the query is closer to the passage that answers it than to the one that does not.

Why one test and not three: each leg is a separate endpoint on the same instance type, so three tests would serialise
on the GPU lock anyway and pay three lock waits. A leg that fails leaves the others' evidence, because every leg
downs in its own finally and the reaper verifies it.
"""

import json
import math
import os
import time
from pathlib import Path

import pytest

from gpubox.config import APP_FILE, load_app
from tests.harness.helpers import use_example_app
from tests.integration.aws import t2 as harness

# Test fixtures, never product code (gpubox has no model-specific code; the guard scans src/, skills/ and README.md)
EMBED = "nvidia/Nemotron-3.5-Embed-1B-BF16"
RERANK = "nvidia/Nemotron-3.5-Rerank-8B-BF16"
PARSE = "nvidia/Nemotron-3.5-Parse"
EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "sagemaker-nemotron-retrieval"
DIM = 2048  # the embedder's width, from its model card and its config's text_config.hidden_size
# The model card's own pair: the first answers the query, the second does not.
NEMO_PASSAGE = "NeMo Framework offers comprehensive functionalities for developing both LLMs and Multimodal Models."
BIO_PASSAGE = "A biological foundation model designed to analyze and generate DNA, RNA, and protein sequences."
# Which legs deploy. Every leg's init and its config assertions always run (they cost nothing); this skips the GPU
# endpoint of a leg already proven, so a second attempt at one model doesn't re-pay ~25 min of p4d for the others.
LEGS = frozenset((os.environ.get("GPUBOX_TEST_NEMOTRON_LEGS") or "rerank,parse,embed").split(","))


def _example(name: str) -> dict:
    """One of the example's own request bodies, so the test sends what the README tells a person to send."""
    folder = EXAMPLES / name / "examples"
    (one,) = sorted(folder.glob("*.json"))
    return json.loads(one.read_text())


def _invoke(t2, app_dir: Path, body: dict) -> dict:
    t0 = time.monotonic()
    r = t2.cli("invoke", "--dir", str(app_dir), "--data", json.dumps(body), "--json", timeout=600)
    # stdout, not stderr: gpubox prints its error document there, and an assert on stderr alone says nothing
    assert r.returncode == 0, r.stdout.decode()[-2000:] + r.stderr.decode()[-2000:]
    # the whole `gpubox invoke`, CLI start included: a person's wall clock, never the server's own latency
    harness.measured(f"{app_dir.name} invoke", seconds=round(time.monotonic() - t0, 1), sent=len(json.dumps(body)))
    return json.loads(r.stdout)["body"]


def _cosine(a: list[float], b: list[float]) -> float:
    """The embeddings are L2-normalised by the app, so this is their dot product; computed anyway, to catch an app
    that stops normalising."""
    return sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def _serve_and_down(t2, dep: str, app_dir: Path, check, leg: str) -> None:
    """Deploy, run `check(body_of_an_invoke)`, then down as the example says: an agent files it, a person approves."""
    if leg not in LEGS:
        return
    try:
        plan = harness.plan("deploy", app_dir)
        assert plan["instance_type"] == harness.llm_instance(), plan["instance_type"]
        t0 = time.monotonic()
        rc, out = t2.pty("deploy", "--dir", str(app_dir), timeout=3600)
        assert rc == 0, out[-3000:]
        # the whole deploy a person waits through: stage, container, model load, in-service and the smoke
        harness.measured(f"{leg} deploy", seconds=round(time.monotonic() - t0, 1), instance=plan["instance_type"])
        check()
        downed = t2.cli("down", "-d", dep, "--json")
        assert downed.returncode == 3, downed.stdout.decode()[-2000:]
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "down", timeout=1800)
        assert rc == 0, out[-3000:]
        assert t2.standing(dep) == []
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="three GPU endpoints in sequence, one at a time (GPUBOX_AWS_LLM_INSTANCE)")
@pytest.mark.aws_instances(1)
def test_the_nemotron_retrieval_examples_deploy_serve_and_down(t2):
    gpu = harness.llm_instance()
    findings: list[str] = []

    # 1. The reranker: gpubox's Ray text-ranking app, the repo's own code, the model's own pair format.
    rerank_dep = t2.init_app(
        t2.tmp / "rerank",
        "init",
        RERANK,
        "--on",
        "sagemaker",
        "--trust-remote-code",
        timeout=300,
        instance_type=gpu,
        rerank_template=load_app(EXAMPLES / "rerank" / APP_FILE).rerank_template,
    )
    rerank_dir = t2.tmp / "rerank"
    assert load_app(rerank_dir / APP_FILE).rerank_template == "query: {query}\n\npassage: {text}"

    def rerank_check():
        body = _invoke(t2, rerank_dir, _example("rerank"))
        assert isinstance(body, list) and len(body) == 2, body
        assert {"index", "score"} <= set(body[0]), body[0]
        # document 0 answers the query and document 1 does not: the model card ranks them that way, and a pair in the
        # wrong format is what makes this flip while every shape assertion still passes
        harness.measured("rerank scores", ranking=[(r["index"], round(r["score"], 6)) for r in body])
        if body[0]["index"] != 0:
            harness.finding(findings, "rerank ranked the unrelated document first", scores=body)

    _serve_and_down(t2, rerank_dep, rerank_dir, rerank_check, "rerank")

    # 2. The parser: the example's own app, the repo's own model code, the control-token task prompt.
    parse_dir = t2.tmp / "parse"
    parse_dep = t2.init_app(
        parse_dir,
        "init",
        PARSE,
        "--on",
        "sagemaker",
        "--custom",
        "--trust-remote-code",
        timeout=300,
        instance_type=gpu,
    )
    use_example_app(parse_dir, EXAMPLES / "parse")  # its app and its own request body: the smoke sends that body
    parse_cfg = load_app(parse_dir / APP_FILE)
    assert (parse_cfg.task, parse_cfg.trust_remote_code) == ("custom", True), parse_cfg.task

    def parse_check():
        body = _invoke(t2, parse_dir, _example("parse"))
        text = body["markdown"]
        assert text, body
        harness.measured("parse answer", markdown_chars=len(text), has_boxes="<bbox" in text or "bbox" in text)
        # the page the example's image renders says "Quarterly Report" and holds a two-column table
        if "Quarterly" not in text:
            harness.finding(findings, "parse did not return the page's heading", returned=text[:400])

    _serve_and_down(t2, parse_dep, parse_dir, parse_check, "parse")

    # 3. The embedder: the example's own app, text and a page image.
    embed_dir = t2.tmp / "embed"
    embed_dep = t2.init_app(embed_dir, "init", EMBED, "--on", "sagemaker", "--custom", timeout=300, instance_type=gpu)
    use_example_app(embed_dir, EXAMPLES / "embed")

    def embed_check():
        query = _invoke(t2, embed_dir, {"kind": "query", "texts": ["What is NVIDIA NeMo Framework?"]})
        assert query["dim"] == DIM and len(query["embeddings"]) == 1, query["dim"]
        docs = _invoke(
            t2,
            embed_dir,
            {
                "kind": "passage",
                "texts": [NEMO_PASSAGE, BIO_PASSAGE],
            },
        )
        near, far = (_cosine(query["embeddings"][0], d) for d in docs["embeddings"])
        harness.measured("embed similarity", dim=query["dim"], answers=round(near, 6), unrelated=round(far, 6))
        if not near > far:
            harness.finding(findings, "the embedder put the unrelated passage closer", near=near, far=far)
        # the image path, which is why this model needs an app of its own rather than TEI
        page = _example("parse")["image"]
        shot = _invoke(t2, embed_dir, {"kind": "passage", "items": [{"image": page}]})
        assert shot["dim"] == DIM and len(shot["embeddings"]) == 1, shot

    _serve_and_down(t2, embed_dep, embed_dir, embed_check, "embed")

    assert findings == [], findings

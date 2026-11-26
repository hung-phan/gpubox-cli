"""The three models of examples/eks-nemotron-retrieval, each deployed on the session's own gpubox-made Auto Mode
cluster exactly as that example tells a person to: the reranker on gpubox's Ray text-ranking app with the repo's own
code, the parser on its own app with that repo's code too, the embedder on the example's own app. One GPU node at a time, in sequence,
each downed before the next, so the namespace's quota holds one p4d.24xlarge. Run alone:

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_TEST_HYPERPOD_GPU=1 GPUBOX_AWS_REGION=us-east-1 \\
        AWS_REGION=us-east-1 uv run --group dev --group spike pytest -n 0 -m hyperpod \\
        tests/integration/hyperpod/test_eks_nemotron.py --cov --cov-fail-under=0

What each leg proves is the same claim the example makes, and the EKS half of it: that the same three configs run on a
cluster with no inference components and no TEI, where every model is its own RayService. Evidence goes to
docs/spikes/bench/eks-nemotron.json (scrubbed: no account, ARN or resource ID)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

from gpubox.config import APP_FILE, load_app
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.harness.helpers import use_example_app
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import _deploy, _down, _left, _plan
from tests.integration.hyperpod.test_hp_cpu import RULES, codes, drop_association, init, namespace, pod_identity

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]

NS = kh.NAMESPACE
BENCH = testenv.REPO / "docs" / "spikes" / "bench" / "eks-nemotron.json"
# Test fixtures, never product code (gpubox has no model-specific code; the guard scans src/, skills/ and README.md)
EMBED = "nvidia/Nemotron-3.5-Embed-1B-BF16"
RERANK = "nvidia/Nemotron-3.5-Rerank-8B-BF16"
PARSE = "nvidia/Nemotron-3.5-Parse"
EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "eks-nemotron-retrieval"
DIM = 2048
ON_GPU = {INSTANCE_LABEL: hf.AUTO_GPU, "topology.kubernetes.io/zone": hf.AUTO_GPU_ZONE}  # the reservation's zone
NEMO_PASSAGE = "NeMo Framework offers comprehensive functionalities for developing both LLMs and Multimodal Models."
BIO_PASSAGE = "A biological foundation model designed to analyze and generate DNA, RNA, and protein sequences."


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    if not auto_frame.gpu:
        pytest.skip("the Nemotron retrieval models need a GPU node: GPUBOX_TEST_HYPERPOD_GPU=1")
    gen = namespace(auto_frame, tmp_path_factory.mktemp("eks-nemotron"), 8, RULES)  # one p4d at a time
    a = next(gen)
    try:
        yield a
    finally:
        record("eks_nemotron", a.found, BENCH)
        gen.close()


def _example(name: str) -> dict:
    """One of the example's own request bodies, so the test sends what its README tells a person to send."""
    (one,) = sorted((EXAMPLES / name / "examples").glob("*.json"))
    return json.loads(one.read_text())


def _invoke(app, d: Path, body: dict) -> dict:
    r = app.g.cli("invoke", "--dir", str(d), "--data", json.dumps(body), "--json", timeout=900)
    assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
    return json.loads(r.stdout)["body"]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def _leg(app, name: str, d: Path, dep: str, check) -> dict:
    """One model: plan, deploy, `check(found)`, down, and nothing left behind."""
    found, deployed = app.found.setdefault(name, {}), False
    try:
        doc = _plan(app, d)
        found["warnings"] = codes(doc)
        found["kinds"] = [r["kind"] for r in doc["requests"] if r["api"] == "kubectl:apply"]
        t0, deployed = time.monotonic(), True
        _deploy(app, d, dep)
        found["deploy_s"] = round(time.monotonic() - t0, 1)
        check(found)
    except BaseException:
        found["failed"] = why(app, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        if deployed:
            _down(app, d, dep)
            found["left"] = _left(app.cluster, dep)
            assert found["left"] == [], found["left"]
            drop_association(app, dep)
    return found


def test_the_reranker_runs_its_own_model_code_on_eks(app):
    """gpubox's Ray text-ranking app, the repo's own code under trust_remote_code, and `rerank_template` putting the
    pair in the format the model's chat template renders. The ranking is asserted, which is what a wrong pair format
    quietly breaks while every shape check still passes."""
    template = load_app(EXAMPLES / "rerank" / APP_FILE).rerank_template
    d, dep = init(
        app,
        "rerank",
        RERANK,
        "--trust-remote-code",
        "--instance-type",
        hf.AUTO_GPU,
        top={"rerank_template": template},
        node_selector=ON_GPU,
    )
    assert load_app(d / APP_FILE).rerank_template == "query: {query}\n\npassage: {text}"
    pod_identity(app, d)

    def check(found):
        body = _invoke(app, d, _example("rerank"))
        assert isinstance(body, list) and len(body) == 2, body
        found["ranking"] = [(r["index"], round(r["score"], 6)) for r in body]
        assert body[0]["index"] == 0, found["ranking"]  # the document that answers the query must come first

    _leg(app, "rerank", d, dep, check)


def test_the_parser_runs_its_own_model_code_on_eks(app):
    """The example's app/deployment.py runs the repo's own modeling code (trust_remote_code) on the Ray path, which is
    the only path that stages a .py, and the control-token task prompt returns the page's own words. vLLM lists this
    architecture but can't serve it: an engine deployment stages no .py, so it can't read a config.json whose
    auto_map names its own config class (measured 2026-11-22 on SageMaker)."""
    d, dep = init(
        app,
        "parse",
        PARSE,
        "--custom",
        "--trust-remote-code",
        "--instance-type",
        hf.AUTO_GPU,
        node_selector=ON_GPU,
    )
    use_example_app(d, EXAMPLES / "parse")  # its app and its own request body: the smoke sends that body
    cfg = load_app(d / APP_FILE)
    assert (cfg.task, cfg.trust_remote_code) == ("custom", True), cfg.task
    pod_identity(app, d)

    def check(found):
        body = _invoke(app, d, _example("parse"))
        text = body["markdown"]
        found["parsed_chars"] = len(text)
        found["heading_found"] = "Quarterly" in text  # the page the example's image renders
        assert text, body

    _leg(app, "parse", d, dep, check)


def test_the_embedder_runs_the_examples_own_app_on_eks(app):
    """The example's app/deployment.py, copied as the example ships it: text and a page image, and the query closer
    to the passage that answers it than to the one that does not."""
    d, dep = init(app, "embed", EMBED, "--custom", "--instance-type", hf.AUTO_GPU, node_selector=ON_GPU)
    use_example_app(d, EXAMPLES / "embed")
    pod_identity(app, d)

    def check(found):
        query = _invoke(app, d, {"kind": "query", "texts": ["What is NVIDIA NeMo Framework?"]})
        assert query["dim"] == DIM, query["dim"]
        docs = _invoke(app, d, {"kind": "passage", "texts": [NEMO_PASSAGE, BIO_PASSAGE]})
        near, far = (_cosine(query["embeddings"][0], e) for e in docs["embeddings"])
        found["similarity"] = {"answers": round(near, 6), "unrelated": round(far, 6)}
        assert near > far, found["similarity"]
        page = _example("parse")["image"]
        shot = _invoke(app, d, {"kind": "passage", "items": [{"image": page}]})
        assert shot["dim"] == DIM and len(shot["embeddings"]) == 1, shot
        found["image_embedded"] = True

    _leg(app, "embed", d, dep, check)

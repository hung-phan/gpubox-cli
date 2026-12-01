"""Selection on the live Hub (study 6.5): each fixture model's real files at its pinned sha pick the engine the
production ruling says, or the refusal the study lists. Small files only, through Task 6's capped reader."""

import json
from pathlib import Path

import pytest

from gpubox import engines
from gpubox.contracts.select import select, unstaged_components
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task, staged_bytes
from gpubox.errors import GpuboxError
from tests.harness.helpers import WAN21, WAN22, WAN22_STAGED, ZIMAGE, ZIMAGE_STAGED, pipeline_files

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text(encoding="utf-8"))
RERANK_OVERRIDES = {
    "architectures": ["Qwen3ForSequenceClassification"],
    "classifier_from_token": ["no", "yes"],
    "is_original_qwen3_reranker": True,
}  # vLLM's documented hf_overrides for this family
WANT = {
    # Task 16 re-reviews I-1 and n-c: a quantized (compressed-tensors W8A8) speech checkpoint, 231 MB as its packed
    # weights count (sizing.cpu_bytes), under the bound, so vLLM only because it is quantized: never "a small speech
    # model on CPU: Ray serves it", which Ray refuses too (quantized-needs-vllm)
    "RedHatAI/whisper-tiny-quantized.w8a8": ("vllm", ""),
    "Qwen/Qwen3-0.6B": ("vllm", ""),
    "Qwen/Qwen3-14B": ("vllm", ""),  # test_t2_vllm_tp.py: 29.5 GB in bf16, two A100s at tensor parallel 2
    "Qwen/Qwen3-8B": ("vllm", ""),  # test_t2_vllm_layout.py: the dense fixture, 8.19 B in bf16
    "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8": ("vllm", ""),  # test_t2_vllm_layout.py: the 128-expert block-FP8 MoE
    "HuggingFaceTB/SmolVLM-256M-Instruct": ("vllm", ""),
    "HuggingFaceTB/SmolLM2-135M": ("vllm", ""),  # completion: no chat template
    "HuggingFaceTB/SmolLM2-135M-Instruct": ("vllm", ""),
    "BAAI/bge-small-en-v1.5": ("tei", "cls"),
    "sentence-transformers/all-MiniLM-L6-v2": ("tei", "mean"),
    "Qwen/Qwen3-Embedding-0.6B": ("vllm", ""),  # an LLM embedder: vLLM's pooling runner (D6)
    "prithivida/Splade_PP_en_v1": ("tei", "splade"),
    "cross-encoder/ms-marco-MiniLM-L6-v2": ("tei", ""),
    "BAAI/bge-reranker-base": ("ray", ""),  # tagged text-classification, 1 label: TEI would bind it to /rerank
    "HuggingFaceFW/fineweb-edu-classifier": ("ray", ""),  # a 1-label regression scorer
    # only vocab.txt, no tokenizer.json: TEI's router panics at start without the fast tokenizer (Task 13 T1)
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": ("ray", ""),
    "mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis": ("tei", ""),  # T1's TEI classifier
    "SamLowe/roberta-base-go_emotions": ("ray", ""),  # multi-label: TEI would softmax it
    "dslim/distilbert-NER": ("ray", ""),
    "typeform/distilbert-base-uncased-mnli": ("ray", ""),
    "distilbert/distilbert-base-uncased": ("ray", ""),
    "distilbert/distilbert-base-cased-distilled-squad": ("ray", ""),
    "Falconsai/text_summarization": ("ray", ""),
    "microsoft/resnet-18": ("ray", ""),
    "facebook/dinov2-small": ("ray", ""),
    "hustvl/yolos-tiny": ("ray", ""),
    "nvidia/segformer-b0-finetuned-ade-512-512": ("ray", ""),
    "openai/clip-vit-base-patch32": ("ray", ""),
    "google/owlvit-base-patch32": ("ray", ""),
    "nlpconnect/vit-gpt2-image-captioning": ("ray", ""),
    "superb/wav2vec2-base-superb-ks": ("ray", ""),
    "openai/whisper-tiny": ("ray", ""),
    "openai/whisper-large-v3-turbo": ("vllm", ""),  # over ASR_GPU_BYTES: vLLM transcription on a GPU
    "facebook/mms-tts-eng": ("ray", ""),
    "hexgrad/Kokoro-82M": ("ray", ""),  # warned default-load-unfit (below)
    "fastino/gliner2-base-v1": ("ray", ""),
    "Qwen/Qwen2.5-0.5B-Instruct-AWQ": ("vllm", ""),
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ("sglang", ""),  # WanPipeline, registered by name (plan Task 2)
    "Tongyi-MAI/Z-Image-Turbo": ("sglang", ""),  # ZImagePipeline
}
REFUSED = {
    "Qwen/Qwen3-Reranker-0.6B": "engine-args-required",
    "Helsinki-NLP/opus-mt-en-de": "task-refused",
    "hf-internal-testing/tiny-stable-diffusion-torch": "engine-not-for-model",  # a pipeline SGLang lacks natively
}
WARNED = {
    "hexgrad/Kokoro-82M": "default-load-unfit",
    "Qwen/Qwen3-Embedding-0.6B": "embedding-prompts",
    "Qwen/Qwen3-0.6B": "reasoning-max-len",
}


def run(repo: str, **kw):
    meta = fetch(repo, FIXTURES[repo]["sha"])
    files = read(meta)
    return select(meta, files, choice=choose_task(meta, files), weights_bytes=staged_bytes(meta), **kw)


@pytest.mark.network  # offline itself, but the hub tier is where this file runs
def test_every_fixture_is_covered():
    """Every fixture but the one detection refuses for its weights (no-weights) has an expectation here."""
    stageable = {r for r, f in FIXTURES.items() if f["task"] != "refused:no-weights"}
    assert stageable == set(WANT) | set(REFUSED)


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(WANT))
def test_each_fixture_gets_its_engine(repo):
    sel = run(repo)
    assert (sel.engine, sel.pooling) == WANT[repo], (repo, sel)


@pytest.mark.network
def test_a_quantized_speech_checkpoint_under_the_bound_goes_to_vllm_because_it_is_quantized():
    """Task 16 re-review n-c: the fixture's float32 run bytes are under ASR_GPU_BYTES, so the size rule alone would
    leave it to Ray, which refuses quantized checkpoints; only select's quantized branch (vLLM decides) serves it."""
    from gpubox.contracts.select import ASR_GPU_BYTES, quant_method
    from gpubox.contracts.sizing import cpu_bytes

    repo = "RedHatAI/whisper-tiny-quantized.w8a8"
    meta = fetch(repo, FIXTURES[repo]["sha"])
    files = read(meta)
    assert cpu_bytes(dict(meta.dtypes), files.config, staged_bytes(meta)) <= ASR_GPU_BYTES and quant_method(files)
    sel = run(repo)
    assert (sel.task, sel.engine, sel.accelerator) == ("automatic-speech-recognition", "vllm", "gpu"), sel


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(REFUSED))
def test_each_refused_fixture_says_why(repo):
    with pytest.raises(GpuboxError) as e:
        run(repo)
    assert e.value.code == REFUSED[repo] and len(e.value.fix) > 10


@pytest.mark.network
def test_the_llm_reranker_runs_on_vllm_with_its_overrides():
    """hf_overrides change the outputs (I3): plan takes them with the risk accepted. The family's flag sets the
    method vLLM converts the two tokens with, which plan can't read, so it says so (M6)."""
    with pytest.raises(GpuboxError) as e:
        run("Qwen/Qwen3-Reranker-0.6B", engine_args={"hf_overrides": RERANK_OVERRIDES})
    assert e.value.code == "eval-gate-required"
    sel = run("Qwen/Qwen3-Reranker-0.6B", engine_args={"hf_overrides": RERANK_OVERRIDES}, accept_quality_risk=True)
    assert (sel.engine, sel.runner) == ("vllm", "pooling")
    assert "reranker-method" in {w["code"] for w in sel.warnings}
    stated = {**RERANK_OVERRIDES, "method": "from_2_way_softmax"}
    explicit = run("Qwen/Qwen3-Reranker-0.6B", engine_args={"hf_overrides": stated}, accept_quality_risk=True)
    assert explicit.warnings == ()


@pytest.mark.network
def test_the_llm_embedder_carries_the_cheaper_option():
    """I5: D6 puts it on vLLM; TEI on CPU also serves its model type, so plan recommends it, priced from the
    allowlist; goal cost picks it."""
    sel = run("Qwen/Qwen3-Embedding-0.6B")
    assert any("TEI on CPU" in n and 'goal = "cost"' in n for n in sel.notes)
    cheap = run("Qwen/Qwen3-Embedding-0.6B", goal="cost")
    assert (cheap.engine, cheap.accelerator, cheap.pooling) == ("tei", "cpu", "last-token")


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(WARNED))
def test_each_warned_fixture_says_so(repo):
    assert WARNED[repo] in {w["code"] for w in run(repo).warnings}


@pytest.mark.network
def test_the_chat_fixture_gets_its_reasoning_parser_proposed():
    sel = run("Qwen/Qwen3-0.6B")
    assert dict(sel.proposed_args).get("reasoning_parser") in engines.VllmCaps.load().reasoning_parsers


DIFFUSION = {  # tests/harness/helpers.py's Hub-copied fixtures: (the sha, the fixture, its staged list)
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": ("b8fff7315c768468a5333511427288870b2e9635", WAN22, WAN22_STAGED),
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": ("0fad780a534b6463e45facd96134c9f345acfa5b", WAN21, None),
    "Tongyi-MAI/Z-Image-Turbo": ("f332072aa78be7aecdf3ee76d5c247082da564a6", ZIMAGE, ZIMAGE_STAGED),
}


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(DIFFUSION))
def test_the_diffusion_fixtures_are_the_hubs_files(repo, tmp_path):
    """The committed model_index.json and transformer/config.json are the Hub's bytes at the sha in the folder's
    name, the staged lists are what plan stages there, and detection reads both files with the small files."""
    from huggingface_hub import hf_hub_download

    from gpubox.ship.weights import select as staged

    sha, name, files = DIFFUSION[repo]
    assert name.endswith("@" + sha[:7]) and FIXTURES.get(repo, {"sha": sha})["sha"] == sha
    meta = fetch(repo, sha)
    for path, raw in pipeline_files(name).items():
        assert Path(hf_hub_download(repo, path, revision=sha, local_dir=tmp_path)).read_bytes() == raw, (repo, path)
    assert files is None or tuple(staged(meta.files, code=False)) == files, repo
    got = read(meta)
    assert got.model_index == json.loads(pipeline_files(name)["model_index.json"]) and got.dit_config, repo


def declared(repo: str, sha: str, task: str):
    """select on a repo at `sha` with gpubox.toml's task (these repos have no Hub tag)."""
    meta = fetch(repo, sha)
    files = read(meta)
    return select(meta, files, choice=choose_task(meta, files, task), weights_bytes=staged_bytes(meta))


@pytest.mark.network
def test_a_direct_overlay_repo_is_refused():
    """I6: a repo holding SGLang's _overlay/overlay_manifest.json is an overlay SGLang completes at start by fetching
    the manifest's source model (model_overlay.py), which a network-isolated copy can't."""
    with pytest.raises(GpuboxError) as e:
        declared("MickJ/LTX-2.3-overlay", "0746ea84e3b20d3a69b49662c76797ba2062718f", "text-to-video")
    assert e.value.code == "sglang-needs-overlay"


@pytest.mark.network
def test_a_modular_pipeline_repo_selects_sglang():
    """No model_index.json: SGLang reads the class from modular_model_index.json, and so does plan."""
    repo, sha = "circlestone-labs/anima-base-v1.0-diffusers", "073c3a9db359c31ad0e8aa268d15775473c2176c"
    sel = declared(repo, sha, "text-to-image")
    assert sel.engine == "sglang" and "AnimaModularPipeline" in sel.reason and sel.warnings == ()
    from gpubox.ship.weights import select as staged

    meta = fetch(repo, sha)  # and plan stages a folder for every component its modular index names
    assert unstaged_components(read(meta), staged(meta.files, code=False)) == []

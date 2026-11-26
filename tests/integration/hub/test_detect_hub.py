"""T1: the real Hugging Face Hub, with each fixture model pinned to the commit sha read on 2026-10-11. Every model
gets the same generic app: detection reads its task kind (the Hub's pipeline_tag) and a hardware hint, and refuses
only on real constraints."""

import pytest

from gpubox.detect import detect
from gpubox.detect.hub import fetch
from gpubox.detect.rules import staged_bytes
from gpubox.errors import GpuboxError

pytestmark = pytest.mark.network

FIXTURES = [
    ("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e", None, "cpu"),  # no pipeline_tag
    ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "sentence-similarity", "cpu"),
    ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "text-classification", "cpu"),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "text-generation", "gpu"),
    ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473", "text-ranking", "cpu"),
    ("dslim/bert-base-NER", "d1a3e8f13f8c3566299d95fcfc9a8d2382a9affc", "token-classification", "cpu"),
    ("SamLowe/roberta-base-go_emotions", "d75048347613a25d77de8cf6412eaae9fa7b26be", "text-classification", "cpu"),
    ("riffusion/riffusion-model-v1", "8f2e752c74e8316c6eb4fdaa6598a46ce1d88af5", "text-to-audio", "gpu"),
    ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "feature-extraction", "cpu"),
    # M10, read 2026-10-13: a vision model and a speech one.
    ("google/vit-base-patch16-224", "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3", "image-classification", "cpu"),
    ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", "automatic-speech-recognition", "cpu"),
]
# Repos with no weights gpubox can stage (M10, read 2026-10-13): GGUF only, and ONNX only.
NO_WEIGHTS = [
    ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67", ".gguf"),
    ("Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", ".onnx"),
]


@pytest.mark.parametrize("repo,sha,task,accelerator", FIXTURES)
def test_detect_pinned_models(repo, sha, task, accelerator):
    d = detect(repo, sha)
    assert (d.meta.sha, d.task, d.accelerator, d.meta.gated) == (sha, task, accelerator, False)


@pytest.mark.parametrize(
    "repo,sha,need",
    [
        # every safetensors file, the root checkpoints included: 23.6 GB staged, 35.4 GB with headroom
        ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14", "35.44"),
        # a root .ckpt (14.6 GB) beside the diffusers folders' .bin files: 20.06 GB staged, 30.1 with headroom
        ("riffusion/riffusion-model-v1", "8f2e752c74e8316c6eb4fdaa6598a46ce1d88af5", "30.1"),
    ],
)
def test_staged_weight_variants_exceed_the_l4_and_plan_on_it_names_the_cheapest_types_that_fit(repo, sha, need):
    """The sizing stages every weight file at the revision (the default selection; model_files chooses fewer), so these
    two exceed ml.g6.xlarge's 24 GB. Before 2026-10-15 nothing on the allowlist held them, and the riffusion fixture
    above, read on 2026-10-11 before that sizing, was the wrong one; the catalog's bigger types hold each, so
    detection passes and plan's own fit check on the L4 refuses, naming the 3 cheapest types that fit (a Ray app runs
    on one GPU: instances.max_gpus), with no admin step (decision B: nothing is named-only)."""
    from gpubox.contracts.sizing import cpu_bytes
    from gpubox.targets.sagemaker.instance_walk import check_fit

    d = detect(repo, sha)
    assert d.accelerator == "gpu"
    size = staged_bytes(d.meta)
    with pytest.raises(GpuboxError) as e:
        check_fit(repo, size, "ml.g6.xlarge", cpu_size=cpu_bytes(dict(d.meta.dtypes), {}, size), family="ray")
    assert e.value.code == "model-too-large" and f"needs about {need} GB" in e.value.cause, e.value.cause
    named = e.value.fix.split("fits: ", 1)[1].split(", ")
    assert len(named) == 3 and "AllowedInstanceTypes" not in e.value.fix, e.value.fix


@pytest.mark.parametrize("repo,sha,fmt", NO_WEIGHTS)
def test_a_repo_of_only_dropped_formats_is_refused_naming_its_formats(repo, sha, fmt):
    with pytest.raises(GpuboxError) as e:
        detect(repo, sha)
    assert e.value.code == "weights-format-dropped" and fmt in e.value.cause, e.value.cause


def test_a_model_far_larger_than_any_instance_type_is_refused_for_sagemaker_only():
    """Ling-1T stages about 2 TB (2999.15 GB with headroom), past ml.p6-b300.48xlarge's 2307.2 GB (DeepSeek-V3's
    1032.91 GB fits the 8-GPU H200 and Blackwell types). M1: only SageMaker's sizes refuse it."""
    repo, sha = "inclusionAI/Ling-1T", "9fd8c406bbd60bdad34dcd8be6af6f1896d7e8da"
    with pytest.raises(GpuboxError) as e:
        detect(repo, sha)
    assert e.value.code == "model-too-large" and "needs about 2999.15 GB" in e.value.cause, e.value.cause
    assert detect(repo, sha, target="bedrock").task == "text-generation"


def test_main_resolves_to_a_commit_sha():
    m = fetch("BAAI/bge-small-en-v1.5", "main")
    assert len(m.sha) == 40 and staged_bytes(m) > 0


def test_missing_repo_and_revision():
    with pytest.raises(GpuboxError) as e:
        fetch("does-not-exist-zz/nope-zz")
    assert e.value.code == "model-not-found" and "private" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        fetch("BAAI/bge-small-en-v1.5", "not-a-branch-zz")
    assert e.value.code == "revision-not-found"

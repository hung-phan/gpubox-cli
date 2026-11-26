"""Rules on metadata read from the real Hub on 2026-10-11 (the T1 test re-reads it live). No model and no model
library gets a path of its own (human, 2026-10-13): detection finds a generic task kind and a hardware hint, and
refuses only on real constraints."""

import pytest

from gpubox import instances
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import GPU_TASKS, LLM_TASKS, accelerator, check, task_of
from gpubox.errors import GpuboxError


def meta(lib, tag, arch=(), tags=(), files=(("model.safetensors", 100_000_000), ("config.json", 1_000))):
    return HubMeta(
        repo="o/m",
        sha="0" * 40,
        library_name=lib,
        pipeline_tag=tag,
        architectures=tuple(arch),
        tags=tuple(tags),
        gated=False,
        files=tuple(files),
    )


@pytest.mark.parametrize(
    "m,expected",
    [
        (meta("gliner2", None, tags=["gliner2"]), None),  # fastino/gliner2-base-v1: its library gets no path
        (meta("gliner", "token-classification"), "token-classification"),  # refused before: an unknown library
        (meta("sentence-transformers", "sentence-similarity", ["XLMRobertaModel"]), "sentence-similarity"),  # bge-m3
        (
            meta("sentence-transformers", "text-classification", ["XLMRobertaForSequenceClassification"]),
            "text-classification",
        ),  # bge-reranker-v2-m3
        (meta("transformers", "text-generation", ["Qwen3ForCausalLM"]), "text-generation"),  # Qwen/Qwen3-0.6B
        (meta("transformers", "text-ranking", ["Qwen3ForCausalLM"], ["sentence-transformers"]), "text-ranking"),
        (meta("transformers", "token-classification", ["BertForTokenClassification"]), "token-classification"),
        (meta("diffusers", "text-to-image"), "text-to-image"),  # stable-diffusion-v1-5
        (meta("diffusers", "image-to-image"), "image-to-image"),  # refused before: a diffusers pipeline
        (meta("transformers", "automatic-speech-recognition"), "automatic-speech-recognition"),  # refused before
        (meta("a-library-nobody-knows", "any-to-any"), "any-to-any"),
        (meta(None, None, tags=["sentence-transformers"]), "feature-extraction"),  # the family decides the task
        (meta("sentence-transformers", None), "feature-extraction"),
        (meta(None, None, ["Qwen3ForCausalLM"]), None),  # no pipeline_tag: architectures never pick one
        (meta(None, None), None),
    ],
)
def test_the_task_is_the_hubs_pipeline_tag_whatever_the_library(m, expected):
    assert task_of(m) == expected


@pytest.mark.parametrize(
    "task,size,expected",
    [
        ("text-generation", 1_000, "gpu"),
        ("text-to-image", 1_000, "gpu"),
        ("token-classification", 833_938_108, "cpu"),  # the GLiNER2 weights: CPU
        (None, 833_938_108, "cpu"),
        ("token-classification", 5 * 10**9, "gpu"),  # 7.5 GB with headroom: over a CPU type's 6.4 GB, under 24 GB
        (None, 5 * 10**9, "gpu"),
    ],
)
def test_the_hardware_hint_comes_from_the_task_and_the_size(task, size, expected):
    assert accelerator(task, size, size) == expected  # a float32 checkpoint: it runs as staged


def test_a_cpu_type_holds_the_float32_weights_and_every_staged_file():
    """Task 16 review I1: a CPU copy runs float32 (sizing.cpu_bytes), so a CPU type's fit (instances.run_bytes) is
    that size, and never less than the staged bytes, since the copy stages every file; a GPU type's is the staged
    bytes. 3 GB of half-precision weights stage under a CPU type's memory but run as 6 GB; 2 TB of staged weight
    variants stay too large for every type, even when the float32 weights the runtime loads are 2 GB
    (stable-diffusion-v1-5's case: tests/integration/hub/test_detect_hub.py)."""
    from dataclasses import replace

    from gpubox.instances import run_bytes

    assert run_bytes("ml.c6i.xlarge", 3 * 10**9, 6 * 10**9) == 6 * 10**9
    assert run_bytes("ml.c6i.xlarge", 6 * 10**9, 2 * 10**9) == 6 * 10**9
    assert run_bytes("ml.g6.xlarge", 3 * 10**9, 6 * 10**9) == 3 * 10**9
    assert accelerator("token-classification", 3 * 10**9, 3 * 10**9) == "cpu"
    assert accelerator("token-classification", 3 * 10**9, 6 * 10**9) == "gpu"
    staged = meta("a-library", "feature-extraction", files=[("model.safetensors", 2000 * 10**9)])
    for m in (staged, replace(staged, dtypes=(("F32", 500_000_000),))):
        with pytest.raises(GpuboxError) as e:
            check(m, config={})
        assert e.value.code == "model-too-large"


def test_the_gpu_tasks_are_hub_task_names():
    assert {"text-generation", "image-text-to-text", "text-to-image"} <= GPU_TASKS
    assert not {"token-classification", "feature-extraction", "text-classification"} & GPU_TASKS


def test_a_repo_with_no_weights_gpubox_can_stage_is_refused_with_the_formats_found():
    with pytest.raises(GpuboxError) as e:
        check(meta("a-library", "text-generation", files=[("model-Q4_K_M.gguf", 10**9), ("config.json", 1)]))
    assert (e.value.cls, e.value.code) == ("preflight", "weights-format-dropped")  # model_files can choose them
    assert ".gguf" in e.value.cause and "model_files" in e.value.fix
    with pytest.raises(GpuboxError) as e:
        check(meta(None, None, files=[("README.md", 10)]))
    assert e.value.code == "no-weights" and "none" in e.value.cause


def test_a_model_too_large_for_every_allowed_instance_type_is_refused():
    """Every catalog type counts, across all of its GPUs (vLLM's tensor parallel: instances.max_gpus); plan's own fit
    check then holds the engine and the type the plan picks to its own. The refusal names the largest."""
    have = {t: instances.fit(0, t, gpus=instances.gpu_count(t))["have_gb"] for t in instances.load()}
    largest = max(have, key=lambda t: have[t])
    with pytest.raises(GpuboxError) as e:
        check(meta("a-library", "text-generation", files=[("model.safetensors", 2000 * 10**9)]))
    assert (e.value.cls, e.value.code) == ("preflight", "model-too-large")
    assert "3000.0 GB" in e.value.cause and f"the largest, {largest}, has {have[largest]} GB" in e.value.cause
    assert e.value.fix
    check(meta("a-library", "text-generation", files=[("model.safetensors", 20 * 10**9)]))  # one A100 holds it


def test_only_the_sagemaker_allowlist_refuses_on_size():
    """M1: SageMaker's instance sizes refuse nothing on another target (Bedrock and the providers host such models,
    EKS has its own nodes); no weights to stage is a refusal everywhere."""
    huge = meta("a-library", "text-generation", files=[("model.safetensors", 2 * 10**12)])
    check(huge, sized=False)
    with pytest.raises(GpuboxError) as e:
        check(huge)
    assert e.value.code == "model-too-large"
    with pytest.raises(GpuboxError) as e:
        check(meta(None, None, files=[("model.gguf", 10)]), sized=False)
    assert e.value.code == "weights-format-dropped"


def test_the_llm_tasks_are_gpu_tasks_with_a_generic_app_warning():
    assert {"text-generation", "image-text-to-text"} <= LLM_TASKS <= GPU_TASKS
    assert not {"text-to-image", "feature-extraction"} & LLM_TASKS


@pytest.mark.parametrize("lib", ["gliner2", "diffusers", "a-library-nobody-knows", None])
def test_no_library_is_refused_or_special(lib):
    check(meta(lib, None))  # a model that fits, with weights: no refusal, whatever its library


def test_the_cpu_limit_is_frozen_at_the_c6i_xlarge_and_a_model_just_above_goes_to_the_gpu():
    """CPU_AUTO_BYTES (8 GiB x CPU_USABLE) is the bytes a copy may take with FIT_HEADROOM, whatever CPU rows the catalog
    holds (Task 4)."""
    from gpubox import instances

    assert abs(instances.CPU_AUTO_BYTES - 8 * 2**30 * 0.75) < 1
    edge = int(instances.CPU_AUTO_BYTES / instances.FIT_HEADROOM)
    assert accelerator("token-classification", edge, edge) == "cpu"
    assert accelerator("token-classification", edge + 10**6, edge + 10**6) == "gpu"

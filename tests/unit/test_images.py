import json
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.engines import images
from gpubox.errors import GpuboxError

REPO = Path(__file__).resolve().parents[2]
# Research changes 5 and 15: cu130 vLLM only on gpu-4-1 (M0 (c)); Ray CUDA on gpu-3-1 (M0 (e)).
# The AL2023 vLLM image and the TEI CUDA image share gpu-4-1, so spike V's one endpoint config holds both (Task 2).
AMIS = {
    "ray-cpu": None,
    "ray-cuda": "al2-ami-sagemaker-inference-gpu-3-1",
    "vllm": "al2023-ami-sagemaker-inference-gpu-4-1",
    "vllm-cpu": None,  # a CPU image: SageMaker's examples for it omit InferenceAmiVersion
    "huggingface-vllm": "al2023-ami-sagemaker-inference-gpu-4-1",
    "tei-cpu": None,
    "tei-cuda": "al2023-ami-sagemaker-inference-gpu-4-1",
    "sglang": "al2023-ami-sagemaker-inference-gpu-4-1",  # cu130
    "ray-llm": None,  # EKS's LLM image (M4b ruling 35): no SageMaker AMI; its nodes need an NVIDIA driver of 580+
}


def test_every_engine_is_digest_pinned_from_the_m0_images():
    m0 = json.loads((REPO / "tests/spike/images.json").read_text())
    by_key = {  # the Ray images (v1.5.2) and vllm (v2.7) left M0's digests at their bumps (2026-10-21, scripts/bump_engines.py propose)
        "huggingface-vllm": "vllm",
        "tei-cpu": "tei-cpu",
    }
    for key, spike_key in by_key.items():
        e = images.engine(key)
        assert images.DIGEST_URI.match(e.uri), e.uri
        assert e.uri == m0[spike_key]["uri"]  # the digest M0 ran, byte for byte
        assert e.tag == m0[spike_key]["tag"], (key, e.tag)


def test_gpu_engines_record_an_ami_and_cpu_engines_none():
    assert {k: images.engine(k).ami for k in images.lock()["sagemaker"]} == AMIS
    for key in images.lock()["sagemaker"]:
        e = images.engine(key)
        assert (e.ami is not None) == (e.accelerator == "gpu" and e.family in images.FAMILIES), key  # ray-llm: EKS
        if "cu130" in e.tag:  # no gpu-3-1 fallback for a cu130 image
            assert e.ami == "al2023-ami-sagemaker-inference-gpu-4-1", key


@pytest.mark.parametrize(
    "instance,key,ami",
    [
        ("ml.c6i.xlarge", "ray-cpu", None),
        ("ml.g6.xlarge", "ray-cuda", "al2-ami-sagemaker-inference-gpu-3-1"),
    ],
)
def test_every_app_runs_on_ray_by_instance_family(instance, key, ami):
    """One generic app for every model (human, 2026-10-13): the instance's family picks Ray CPU or Ray CUDA (and its
    AMI); no model or template does."""
    e = images.for_instance(instance)
    assert (e.key, e.ami, e.accelerator) == (key, ami, "gpu" if ami else "cpu")
    assert e.key in images.FAMILIES["ray"].values()


def test_a_family_picks_its_variant_by_the_instance_family():
    assert images.for_instance("ml.g6.xlarge", "tei").key == "tei-cuda"
    assert images.for_instance("ml.c6i.xlarge", "tei").key == "tei-cpu"
    assert images.for_instance("ml.g6.xlarge", "vllm").key == "vllm"


def test_vllm_cpu_is_the_one_arm64_image_and_is_untested():
    """Decision C: AWS's arm64 vLLM SageMaker CPU image, for Graviton; an entry without `arch` is amd64."""
    lock = images.lock()["sagemaker"]
    assert {k: images.engine(k).arch for k in lock} == {k: "arm64" if k == "vllm-cpu" else "amd64" for k in lock}
    e = images.engine("vllm-cpu")
    assert (e.family, e.version, e.accelerator, e.ami, e.tag) == (
        "vllm",
        "0.30.0",
        "cpu",
        None,
        "server-sagemaker-cpu-v1.0",
    )
    assert images.DIGEST_URI.match(e.uri) and "/vllm-arm64@sha256:" in e.uri
    assert images.FAMILIES["vllm"]["cpu-arm64"] == "vllm-cpu" and "cpu-arm64" not in images.FAMILIES["ray"]
    assert not any("vllm-cpu" in r.tested for r in instances.load().values())  # gpubox has never run it


def test_the_host_cpu_arch_picks_the_image():
    """for_instance on the catalog's rows: Graviton takes vLLM's arm64 image, and refuses Ray's and TEI's x86 ones;
    an x86 CPU type keeps the x86 images and still has no vLLM one."""
    assert images.for_instance("ml.c8g.xlarge", "vllm").key == "vllm-cpu"
    for family in ("ray", "tei"):
        with pytest.raises(GpuboxError) as e:
            images.for_instance("ml.c8g.xlarge", family)
        assert (e.value.code, e.value.cause) == (
            "engine-unavailable",
            f"{family}-cpu's pinned image is x86 only (linux/amd64); ml.c8g.xlarge has an arm64 host",
        )
        assert e.value.fix.startswith("pick an x86 CPU type: set instance_type")
    assert (images.for_instance("ml.c6i.xlarge").key, images.for_instance("ml.c6i.xlarge", "tei").key) == (
        "ray-cpu",
        "tei-cpu",
    )
    with pytest.raises(GpuboxError) as e:
        images.for_instance("ml.c6i.xlarge", "vllm")
    assert e.value.code == "engine-needs-gpu" and e.value.fix.endswith("or a Graviton type for a small LLM")
    assert images.vllm_key("ml.c8g.xlarge") == "vllm-cpu"
    assert {images.vllm_key(t) for t in ("ml.c6i.xlarge", "ml.g6.xlarge", "")} == {"vllm"}


def test_the_lock_maps_no_template_or_model():
    assert set(images.lock()) == {"v", "as_of", "region", "regions", "checked", "regions_source", "source", "sagemaker"}


def test_quota_codes_match_m0_step0():
    """M0 step 0 read its types' codes from Service Quotas (ml.c7i.xlarge's too, a type since left out); the 8-GPU
    type's ("ml.p4d.24xlarge for endpoint usage") is the human's, 2026-10-15. The generated catalog has the same."""
    q = json.loads((REPO / "docs/spikes/m0/step0-quotas.json").read_text())["quotas"]
    codes = {t: i.quota_code for t, i in instances.load().items()}
    kept = [t for t in q if t in codes]
    assert kept and {t: codes[t] for t in kept} == {t: q[t]["quota_code"] for t in kept}
    assert codes["ml.p4d.24xlarge"] == "L-09F79647"


def test_accelerator_order_is_price_order_and_plan_starts_at_todays_types():
    for accelerator in ("cpu", "gpu"):
        usd = [instances.rates("us-east-1")[t] for t in instances.of_accelerator(accelerator)]
        assert usd == sorted(usd), accelerator
    assert (instances.picks("cpu")[0], instances.picks("gpu")[0]) == ("ml.c6i.xlarge", "ml.g6.xlarge")


@pytest.mark.parametrize(
    "weights,instance,ok",
    [
        (833_938_108, "ml.c6i.xlarge", True),  # fastino/gliner2-base-v1 model.safetensors at the pinned sha
        (14 * 10**9, "ml.c6i.xlarge", False),
        (1_503_300_328, "ml.g6.xlarge", True),  # Qwen/Qwen3-0.6B
        (20 * 10**9, "ml.g6.xlarge", False),
    ],
)
def test_fit_check(weights, instance, ok):
    assert instances.fit(weights, instance)["ok"] is ok

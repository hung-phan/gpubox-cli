import json
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path(__file__).with_name("images.json")
DLC, TEI = "763104351884", "683313688378"
WANT = {
    "ray-cpu": (DLC, "ray", "serve-ml-sagemaker-cpu-v1", "ray/2.59-cpu-sagemaker.yml"),
    "ray-cuda": (DLC, "ray", "serve-ml-sagemaker-cuda-v1", "ray/2.59-gpu-sagemaker.yml"),
    "vllm": (
        DLC,
        "huggingface-vllm",
        "0.30.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04",
        "huggingface-vllm/0.30.0-gpu-sagemaker.yml",
    ),
    "tei-cpu": (TEI, "tei-cpu", "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04", "huggingface-tei/1.9.4-cpu-sagemaker.yml"),
    # AWS's AL2023 vLLM line (hosting research change 1; human chose to spike it, 2026-10-11).
    "vllm-al2023": (DLC, "vllm", "server-sagemaker-cuda-v2.6", "vllm-server (AL2023 v2.6)"),
}
MEDIA = [
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
]


@pytest.mark.aws
def test_resolve_images_to_digests():
    ecr = sm.session().client("ecr")
    out = {}
    for key, (registry, repo, tag, catalog) in WANT.items():
        r = ecr.batch_get_image(
            registryId=registry, repositoryName=repo, imageIds=[{"imageTag": tag}], acceptedMediaTypes=MEDIA
        )
        assert r["images"], (key, r.get("failures"))
        digest = r["images"][0]["imageId"]["imageDigest"]
        out[key] = {
            "uri": f"{registry}.dkr.ecr.{sm.REGION}.amazonaws.com/{repo}@{digest}",
            "digest": digest,
            "tag": tag,
            "catalog": catalog,
        }
    OUT.write_text(json.dumps(out, indent=2) + "\n")

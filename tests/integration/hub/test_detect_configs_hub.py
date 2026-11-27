"""The real Hub: the small files at a pinned sha (Task 6). Fixture models are named only in tests."""

import pytest

from gpubox.detect.configs import read
from gpubox.detect.hub import fetch


@pytest.mark.network
def test_a_sentence_transformers_repo_gives_its_modules_and_pooling():
    files = read(fetch("BAAI/bge-small-en-v1.5", "main"))
    assert [m["type"].rsplit(".", 1)[-1] for m in files.modules] == ["Transformer", "Pooling", "Normalize"]
    assert files.module_config("Pooling")["pooling_mode_cls_token"] is True


@pytest.mark.network
def test_a_processor_chat_template_is_found():
    assert "image" in read(fetch("HuggingFaceTB/SmolVLM-256M-Instruct", "main")).chat_template.lower()


@pytest.mark.network
def test_a_repo_without_the_files_is_empty_not_an_error():
    files = read(fetch("microsoft/resnet-18", "main"))
    assert files.config["architectures"] == ["ResNetForImageClassification"] and files.modules == []


CHILD = (
    "import time\n"
    "from gpubox.detect.configs import _download\n"
    "from gpubox.detect.hub import HubMeta\n"
    "from gpubox.errors import GpuboxError\n"
    "m = HubMeta(repo={repo!r}, sha={sha!r}, library_name=None, pipeline_tag=None, architectures=(), tags=(),"
    " gated=False, files=(('config.json', 10),))\n"
    "t = time.monotonic()\n"
    "try:\n    _download(m, 'config.json')\nexcept GpuboxError as e:\n    print(e.code, round(time.monotonic() - t, 1))\n"
)


def _refused(repo: str, sha: str, tmp_path) -> tuple[str, float]:
    """_download in a child with no login (login.hub_env: no token anywhere, an HF_HOME of its own), on the real Hub."""
    import subprocess
    import sys

    from tests.integration.hub.login import hub_env

    r = subprocess.run(
        [sys.executable, "-c", CHILD.format(repo=repo, sha=sha)],
        capture_output=True,
        text=True,
        env=hub_env(tmp_path),
        timeout=120,
        check=True,
    )
    code, seconds = r.stdout.split()
    return code, float(seconds)


@pytest.mark.network
def test_a_missing_repo_is_refused_once_as_model_not_found(tmp_path):
    code, seconds = _refused("does-not-exist-zz/nope-zz", "0" * 40, tmp_path)
    assert code == "model-not-found" and seconds < 3.0  # three tries would sleep 1 s, then 2 s


@pytest.mark.network
def test_a_gated_repo_without_a_token_is_refused_once_as_gated(tmp_path):
    code, seconds = _refused("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08", tmp_path)
    assert code == "gated-repo" and seconds < 3.0

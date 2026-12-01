"""model_files on a real GGUF-only repo (deployment spec 2.2, 2.3): the globs choose what the default selection drops."""

import json

import pytest
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.detect import detect
from gpubox.detect.rules import staged_bytes
from gpubox.errors import GpuboxError
from gpubox.ship.weights import select

REPO = "Qwen/Qwen3-0.6B-GGUF"  # one small Q8_0 file and no safetensors, read 2026-10-16
GLOB = ("*Q8_0.gguf",)


@pytest.mark.network
def test_the_globs_choose_the_gguf_and_detect_sizes_that_selection(gpubox_home):
    d = detect(REPO, patterns=GLOB)
    chosen = select(d.meta.files, patterns=GLOB)
    assert len(chosen) == 1 and chosen[0][0].endswith(".gguf")
    assert chosen[0][1] == staged_bytes(d.meta, GLOB) > 0


@pytest.mark.network
def test_without_globs_plan_refuses_and_init_reads(gpubox_home):
    with pytest.raises(GpuboxError) as e:
        detect(REPO)
    assert e.value.code == "weights-format-dropped"
    assert detect(REPO, init=True).meta.repo == REPO


@pytest.mark.network
def test_init_writes_gpubox_toml_and_warns_the_format_is_dropped(gpubox_home, tmp_path):
    r = CliRunner().invoke(app, ["--json", "--dir", str(tmp_path / "out"), "init", REPO])
    doc = json.loads(r.stdout.splitlines()[-1])
    assert r.exit_code == 0, r.stdout
    assert (tmp_path / "out" / "gpubox.toml").is_file()
    assert "weights-format-dropped" in json.dumps(doc.get("warnings"))

"""Detection on the live Hub at pinned shas (study 6.5): every fixture model's task, from its real small files (never
its weights)."""

import json
from pathlib import Path

import pytest

from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import choose_task
from gpubox.errors import GpuboxError

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text(encoding="utf-8"))


@pytest.mark.network
@pytest.mark.parametrize("repo", sorted(FIXTURES))
def test_each_fixture_detects_its_task(repo):
    want = FIXTURES[repo]["task"]
    if want == "refused:no-weights":
        from gpubox.detect import detect

        with pytest.raises(GpuboxError) as e:
            detect(repo, FIXTURES[repo]["sha"])
        assert e.value.code == "weights-format-dropped"  # a GGUF-only repo: model_files chooses its files
        return
    meta = fetch(repo, FIXTURES[repo]["sha"])
    assert meta.sha == FIXTURES[repo]["sha"] and not meta.gated, repo
    got = choose_task(meta, read(meta))
    assert got.task == want.removeprefix("refused:"), (repo, got)

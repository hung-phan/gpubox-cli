"""[code_repos] on the real Hub (2026-11-04 spec, part E2): init --trust-remote-code pins each repo a model's auto_map
names code in, and plan reads that repo and refuses it unpinned, naming the sha to pin, before any AWS call."""

import dataclasses

import pytest

from gpubox import targets
from gpubox.config import UserConfig, load_app
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from tests.integration.local.test_cli_core import run

MODEL, CODE = "Alibaba-NLP/gte-base-en-v1.5", "Alibaba-NLP/new-impl"  # its config's auto_map names CODE's modules


@pytest.mark.network
def test_init_pins_the_code_repo_and_plan_refuses_it_unpinned(gpubox_home, tmp_path):
    d = tmp_path / "gte"
    r = run(gpubox_home, "init", MODEL, "--custom", "--trust-remote-code", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    sha = fetch(CODE, "main").sha
    cfg = load_app(d / "gpubox.toml")
    assert cfg.trust_remote_code and cfg.code_repos == {CODE: sha}
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("deploy", dataclasses.replace(cfg, code_repos={}), UserConfig(), region="us-east-1")
    assert e.value.code == "code-repo-unpinned" and f'"{CODE}" = "{sha}"' in e.value.fix
    plain = run(gpubox_home, "init", MODEL, "--custom", "--dir", str(tmp_path / "plain"), "--json")
    assert plain.exit_code == 0 and not load_app(tmp_path / "plain" / "gpubox.toml").code_repos  # no opt-in: no pin
    tei = run(gpubox_home, "init", MODEL, "--trust-remote-code", "--dir", str(tmp_path / "tei"), "--json")
    assert tei.exit_code == 0, tei.stderr  # TEI implements the type: the opt-in would run nothing, so it's left out
    assert "trust-remote-code-unused" in tei.stdout
    left = load_app(tmp_path / "tei" / "gpubox.toml")
    assert not left.trust_remote_code and not left.code_repos

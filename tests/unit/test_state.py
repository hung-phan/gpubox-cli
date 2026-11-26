import os
import stat
import subprocess
import sys

import pytest

from gpubox import state
from gpubox.config import AppConfig, TargetName, write_app
from gpubox.errors import UsageError

DEP = "gliner2-base-v1-3fa9c2"


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def _seed(*deps):
    for d in deps:
        state.put_deployment(d, {"target": "sagemaker", "state": "initialized", "app_dir": ""})


def test_the_last_plan_is_read_capped_and_through_no_link(gpubox_home, tmp_path):
    """M9: plan.json is read the way gpubox reads every file it parses (capped.read_small): through no link, never
    waiting on a FIFO, a regular file only, at most the cap; one over the cap is refused from its size, unread."""
    from gpubox.errors import GpuboxError

    assert state.last_plan(DEP) is None
    state.atomic_write_json(state.plan_path(DEP), {"model": "m"})
    assert state.last_plan(DEP) == {"model": "m"}
    size = state.plan_path(DEP).stat().st_size
    assert state.last_plan(DEP, cap=size) == {"model": "m"}
    with pytest.raises(GpuboxError) as e:
        state.last_plan(DEP, cap=size - 1)
    assert e.value.code == "file-too-large"
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("{}")
    state.plan_path(DEP).unlink()
    state.plan_path(DEP).symlink_to(elsewhere)
    with pytest.raises(GpuboxError) as e:
        state.last_plan(DEP)
    assert e.value.code == "bad-config" and "symlink" in e.value.cause
    assert state.PLAN_CAP >= 16 << 20  # a smoke body of 6 MiB, base64 in plan.json, fits


def test_the_index_is_read_capped_and_through_no_link(gpubox_home, tmp_path):
    """audit 2026-11-17: every command loads the index, so it is read the way gpubox reads every file it parses
    (capped.read_small): through no link, at most the cap, a file over it refused from its size, unread."""
    from gpubox.errors import GpuboxError

    assert state.load_index() == {"v": 1, "deployments": {}}
    _seed(DEP)
    index = state.root() / "index.json"
    assert state.load_index()["deployments"][DEP]["target"] == "sagemaker"
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text('{"v": 1, "deployments": {}}')
    index.unlink()
    index.symlink_to(elsewhere)
    with pytest.raises(GpuboxError) as e:
        state.load_index()
    assert e.value.code == "bad-config" and "symlink" in e.value.cause and str(index) in e.value.cause
    index.unlink()
    with index.open("wb") as fh:
        fh.truncate(state.PLAN_CAP + 1)  # sparse: the cap is checked from the size, so nothing is read or parsed
    with pytest.raises(GpuboxError) as e:
        state.load_index()
    assert e.value.code == "file-too-large" and str(index) in e.value.cause


def test_an_index_that_is_not_an_index_is_refused_rather_than_emptied(gpubox_home):
    """update_index writes back what load_index returns, so reading an odd index as "none yet" would replace every
    deployment with the one being added -- losing the lot silently, and leaving ledgers that still bill with nothing
    watching them. Only a MISSING file is an empty index; `{}`, a list and a null are refused with the path."""
    from gpubox.errors import GpuboxError

    _seed(DEP, "other-0b2c3d")
    index = state.root() / "index.json"
    assert sorted(state.load_index()["deployments"]) == ["gliner2-base-v1-3fa9c2", "other-0b2c3d"]
    for text in ("{}", "[]", "null", '{"v": 1}', '{"v": 1, "deployments": []}'):
        index.write_text(text)
        with pytest.raises(GpuboxError) as e:
            state.load_index()
        assert e.value.code == "bad-config" and str(index) in e.value.cause, text
        # and the file is left alone for a person to look at, never rewritten with one entry
        assert index.read_text() == text
        with pytest.raises(GpuboxError):
            state.put_deployment("new-0c3d4e", {"target": "sagemaker", "state": "initialized"})
        assert index.read_text() == text
    index.unlink()  # no file at all is the first run, and that one is empty
    assert state.load_index() == {"v": 1, "deployments": {}}


def test_a_linked_state_root_is_followed_on_purpose(gpubox_home, tmp_path):
    """The audit asked for a refusal here and that was wrong: a person may link ~/.gpubox, or the cache and staging
    folders, onto a bigger disk, and consent._deployments() follows the links above `deployments` on purpose. So the
    link is followed and its target becomes private; what must never be followed is a link BELOW the root, and
    safe_read.open_dir (what consent.py uses) is where that is enforced. This pins the policy so the next audit
    does not re-open it."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    elsewhere.chmod(0o755)
    (gpubox_home / ".gpubox").symlink_to(elsewhere)
    assert state.ensure_root() == gpubox_home / ".gpubox"
    assert _mode(elsewhere) == 0o700  # followed, and made private: gpubox's own root, wherever the person put it


def test_state_dirs_are_private(gpubox_home):
    d = state.dep_dir(DEP)
    assert _mode(gpubox_home / ".gpubox") == 0o700
    assert _mode(gpubox_home / ".gpubox" / "deployments") == 0o700
    assert _mode(d) == 0o700 and _mode(state.pending_dir(DEP)) == 0o700


def test_atomic_write_is_0600(gpubox_home):
    p = state.ensure_root() / "x.json"
    state.atomic_write_json(p, {"a": 1})
    assert _mode(p) == 0o600 and p.read_text().strip() == '{\n  "a": 1\n}'


def test_concurrent_index_updates_keep_every_entry(gpubox_home):
    code = (
        "import sys; from gpubox import state; "
        "state.put_deployment(sys.argv[1], {'target': 'sagemaker', 'state': 'initialized'})"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code, f"app{i}-00000{i}"], env={**os.environ, "HOME": str(gpubox_home)})
        for i in range(8)
    ]
    assert all(p.wait(60) == 0 for p in procs)
    assert sorted(state.load_index()["deployments"]) == [f"app{i}-00000{i}" for i in range(8)]


def test_resolution_rules(gpubox_home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(UsageError, match="no deployments"):
        state.resolve_deployment(None, None, gated=False)
    _seed("a-111111")
    assert state.resolve_deployment(None, None, gated=False).deployment == "a-111111"
    with pytest.raises(UsageError, match="consent-gated"):
        state.resolve_deployment(None, None, gated=True)  # gated commands never guess
    _seed("b-222222")
    with pytest.raises(UsageError, match="a-111111, b-222222"):
        state.resolve_deployment(None, None, gated=False)
    assert state.resolve_deployment("b-222222", None, gated=True).deployment == "b-222222"
    with pytest.raises(UsageError, match="unknown deployment"):
        state.resolve_deployment("c-333333", None, gated=False)


def test_a_named_dir_with_no_app_is_refused_rather_than_guessed(gpubox_home, tmp_path):
    """Measured 2026-11-22: `gpubox plan --dir <a path that isn't there>` planned the index's only deployment
    instead, and named the path it was given nowhere except inside the other app's file paths. --dir names a
    location, so it is that location's problem; the guess stays for a bare command, which is what the contract
    (interfaces section 1) means by "then the only deployment"."""
    gone = tmp_path / "no-such-dir"
    with pytest.raises(UsageError, match="no deployments yet"):  # nothing to confuse it with: say that instead
        state.resolve_deployment(None, gone, gated=False)
    _seed("a-111111")
    assert state.resolve_deployment(None, None, gated=False).deployment == "a-111111"  # bare: still guesses
    with pytest.raises(UsageError, match="isn't there") as e:
        state.resolve_deployment(None, gone, gated=False)
    assert "no-such-dir" in str(e.value) and "a-111111" not in str(e.value)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(UsageError, match=r"has no gpubox\.toml") as e:
        state.resolve_deployment(None, empty, gated=False)
    assert "empty" in str(e.value)
    with pytest.raises(UsageError, match="isn't there"):  # gated too: the directory is the clearer answer
        state.resolve_deployment(None, gone, gated=True)


def test_gpubox_toml_wins(gpubox_home, tmp_path):
    _seed("a-111111", "b-222222")
    write_app(
        tmp_path / "gpubox.toml",
        AppConfig(
            deployment="b-222222", app="b", model="", revision="", template="custom", target=TargetName.SAGEMAKER
        ),
    )
    r = state.resolve_deployment(None, tmp_path, gated=True)
    assert r.deployment == "b-222222" and r.app_dir == tmp_path

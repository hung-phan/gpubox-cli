"""`gpubox config show|set|unset`: real files in a tmp HOME, a real AWS config file, no mocks."""

import json
import os
import stat

import pytest
from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.config import AWS_KEYS, USER_EKS_KEYS


@pytest.fixture
def env(gpubox_home, tmp_path, monkeypatch):
    aws = tmp_path / "aws-config"
    aws.write_text("[default]\nregion = us-east-1\n\n[profile dev]\nregion = us-west-2\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    return gpubox_home


def run(*args):
    return CliRunner().invoke(app, ["config", *args])


def cfg(home):
    return home / ".gpubox" / "config.toml"


def test_set_creates_private_file_and_prints_it(env):
    r = run("set", "aws.region", "us-west-2")
    assert r.exit_code == 0, r.output
    assert 'region = "us-west-2"' in r.output
    assert stat.S_IMODE(cfg(env).stat().st_mode) == 0o600
    assert stat.S_IMODE(cfg(env).parent.stat().st_mode) == 0o700
    assert not [p for p in cfg(env).parent.iterdir() if p.name != "config.toml"]


@pytest.mark.parametrize(
    ("key", "value"),
    [("aws.profile", "dev"), ("aws.region", "us-east-1"), ("aws.stack", "my-stack"), ("eks.context", "ctx-1")],
)
def test_set_unset_round_trip(env, key, value):
    assert run("set", key, value).exit_code == 0
    shown = json.loads(run("show", "--json").stdout)["values"][key]
    assert shown == {"value": value, "source": "file"}
    r = run("unset", key)
    assert r.exit_code == 0
    assert not cfg(env).read_text().strip()  # an empty table goes too
    assert json.loads(run("show", "--json").stdout)["values"][key]["source"] == "default"


def test_keys_are_the_ones_load_user_takes():
    from gpubox.userconfig import KEYS

    assert set(KEYS) == {f"aws.{k}" for k in AWS_KEYS} | {f"eks.{k}" for k in USER_EKS_KEYS}


def test_unknown_key_refused(env):
    r = run("set", "aws.mfa_serial", "x")
    assert r.exit_code == 2
    assert "aws.profile" in r.output
    assert "never holds keys or tokens" in r.output
    assert not cfg(env).exists()


def test_a_region_aws_doesnt_list_is_refused_and_any_it_lists_is_kept(env):
    r = run("set", "aws.region", "mars-north-1")
    assert r.exit_code == 2
    assert "isn't a commercial AWS region" in r.output
    assert run("set", "aws.region", "ap-southeast-4").exit_code == 0


def test_unknown_profile_lists_profiles(env):
    r = run("set", "aws.profile", "nope")
    assert r.exit_code == 2
    assert "default, dev" in r.output
    assert not cfg(env).exists()


@pytest.mark.parametrize(("key", "value"), [("aws.stack", "1bad"), ("aws.stack", "a_b"), ("eks.context", "has space")])
def test_bad_shapes_refused(env, key, value):
    assert run("set", key, value).exit_code == 2
    assert not cfg(env).exists()


def test_refused_file_is_left_untouched(env):
    cfg(env).parent.mkdir()
    cfg(env).write_text('[aws]\nmfa_serial = "x"\n')
    before = cfg(env).read_bytes()
    for args in (("set", "aws.region", "us-east-1"), ("unset", "aws.region"), ("show",)):
        r = run(*args)
        assert r.exit_code != 0
        assert "mfa_serial" in r.output
    assert cfg(env).read_bytes() == before


def test_a_file_the_check_refuses_keeps_old_bytes(env, tmp_path, monkeypatch):
    """A profile name so long the new file passes over the 1 MiB read cap: UserConfig.load refuses the temp file."""
    from gpubox.errors import GpuboxError

    big = "p" * 1_100_000
    (tmp_path / "aws-config").write_text(f"[profile {big}]\nregion = us-east-1\n")
    run("set", "aws.region", "us-east-1")
    before = cfg(env).read_bytes()
    r = run("set", "aws.profile", big)
    assert r.exit_code != 0
    assert isinstance(r.exception, GpuboxError) or "file-too-large" in r.output
    assert cfg(env).read_bytes() == before
    assert [p.name for p in cfg(env).parent.iterdir()] == ["config.toml"]  # no temp file left


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores folder modes")
def test_a_read_only_folder_fails_before_any_temp_file(env):
    run("set", "aws.region", "us-east-1")
    before = cfg(env).read_bytes()
    cfg(env).parent.chmod(0o500)
    try:
        assert run("set", "aws.stack", "s3").exit_code != 0
    finally:
        cfg(env).parent.chmod(0o700)
    assert cfg(env).read_bytes() == before
    assert [p.name for p in cfg(env).parent.iterdir()] == ["config.toml"]


def test_a_refused_file_shows_load_users_error_before_the_value_error(env):
    cfg(env).parent.mkdir()
    cfg(env).write_text('[aws]\nmfa_serial = "x"\n')
    assert "mfa_serial" in run("set", "aws.region", "eu-west-1").output


def test_the_file_prints_line_by_line(env):
    run("set", "aws.region", "us-east-1")
    out = run("set", "aws.stack", "s1").output
    assert '[aws]\nregion = "us-east-1"\nstack = "s1"\n' in out


def test_unset_keeps_the_other_keys_of_the_table(env):
    run("set", "aws.region", "us-east-1")
    run("set", "aws.stack", "s1")
    run("unset", "aws.region")
    assert cfg(env).read_text() == '[aws]\nstack = "s1"\n'


def test_unset_missing_key_is_a_no_op(env):
    r = run("unset", "aws.region")
    assert r.exit_code == 0
    assert "nothing changed" in r.output
    assert not cfg(env).exists()


def test_comments_note_and_link_kept(env):
    cfg(env).parent.mkdir()
    real = env / "dotfiles-config.toml"
    real.write_text('# mine\n[aws]\nregion = "us-east-1"\n')
    cfg(env).symlink_to(real)
    r = run("set", "aws.stack", "s1")
    assert "had comments" in r.output
    assert cfg(env).is_symlink()
    assert "stack" in real.read_text()


def test_show_default_and_json_shape(env):
    doc = json.loads(run("show", "--json").stdout)
    assert doc["exists"] is False
    assert doc["path"] == str(cfg(env))
    assert doc["values"] == {
        "aws.profile": {"value": None, "source": "default"},
        "aws.region": {"value": None, "source": "default"},
        "aws.stack": {"value": "gpubox", "source": "default"},
        "eks.context": {"value": None, "source": "default"},
    }
    run("set", "aws.region", "us-west-2")
    out = run("show").output
    assert "aws.region = us-west-2  [file]" in out
    assert "aws.stack = gpubox  [default]" in out
    assert os.fspath(cfg(env)) in out


def test_set_json(env):
    doc = json.loads(run("set", "aws.stack", "s2", "--json").stdout)
    assert doc["changed"] is True
    assert 'stack = "s2"' in doc["content"]
    again = json.loads(run("set", "aws.stack", "s2", "--json").stdout)
    assert again["changed"] is False

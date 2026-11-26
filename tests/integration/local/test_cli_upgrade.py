"""gpubox init --upgrade (deployment spec 2.7): local only, no cloud effect. Review Focus 3."""

import json
import pathlib

from gpubox.config import load_app
from tests.integration.local.test_cli_core import run


def blank(gpubox_home, tmp_path):
    d = tmp_path / "app"
    r = run(gpubox_home, "init", "--blank", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    return d, json.loads(r.stdout)["deployment"]


def as_v2_with_online_pip(d):
    """The app as a v2 init left it: v = 2, `warm`, and requirements in app/code/ (online pip at start)."""
    text = (d / "gpubox.toml").read_text().replace("v = 3", "v = 2").replace("warm_window =", "warm =")
    (d / "gpubox.toml").write_text(text)
    (d / "requirements.txt").unlink(missing_ok=True)  # Task 6's init writes one beside gpubox.toml; a v2 init never did
    (d / "app" / "code").mkdir(parents=True, exist_ok=True)
    (d / "app" / "code" / "requirements.txt").write_text("tabulate==0.9.0\n")


def test_upgrade_moves_requirements_and_writes_v3_once(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    first = json.loads(run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json").stdout)
    assert (first["from_v"], first["to_v"], first["moved"]) == (2, 3, ["app/code/requirements.txt -> requirements.txt"])
    assert (d / "requirements.txt").read_text() == "tabulate==0.9.0\n"
    assert not (d / "app" / "code" / "requirements.txt").exists()
    assert (d / "gpubox.toml").read_text().startswith("v = 3\n")
    again = json.loads(run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json").stdout)
    assert (again["from_v"], again["to_v"], again["moved"]) == (3, 3, [])


def test_upgrade_refuses_a_deployment_or_a_target_it_would_not_honour(gpubox_home, tmp_path):
    """Final review surface.8: --upgrade rewrites the gpubox.toml in --dir or the cwd, so -d (another deployment's
    name) or another --on target is refused as a usage error, never ignored, and nothing is rewritten."""
    d, dep = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    for extra in (["-d", dep], ["--on", "eks"]):
        r = run(gpubox_home, "init", "--upgrade", *extra, "--dir", str(d), "--json")
        assert r.exit_code == 2 and extra[0] in r.output, (extra, r.output)
    assert (d / "gpubox.toml").read_text().startswith("v = 2\n")


def test_upgrade_takes_a_v2_file_that_already_has_env(gpubox_home, tmp_path):
    """An agent added [env] to a v2 file first: load refuses it with "run gpubox init --upgrade", which works."""
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    with (d / "gpubox.toml").open("a") as f:
        f.write('\n[env]\nLOG_LEVEL = "info"\n')
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stdout
    assert json.loads(r.stdout)["from_v"] == 2
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.v, cfg.env) == (3, {"LOG_LEVEL": "info"})
    assert (d / "requirements.txt").read_text() == "tabulate==0.9.0\n"


def test_upgrade_refuses_to_overwrite_a_top_level_requirements(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    (d / "requirements.txt").write_text("other==1\n")
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    assert r.exit_code == 10
    err = json.loads(r.stdout.splitlines()[-1])["error"]
    assert err["code"] == "file-exists" and "merge app/code/requirements.txt into requirements.txt" in err["fix"]
    assert (d / "gpubox.toml").read_text().startswith("v = 2\n")  # nothing changed: both files as they were
    assert (d / "requirements.txt").read_text() == "other==1\n"
    assert (d / "app" / "code" / "requirements.txt").read_text() == "tabulate==0.9.0\n"


def test_upgrade_never_follows_a_linked_gpubox_toml(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)  # the link's target is a v2 file, which an upgrade that followed the link would rewrite
    real = tmp_path / "elsewhere.toml"
    real.write_text((d / "gpubox.toml").read_text())
    pathlib.Path(d / "gpubox.toml").unlink()
    (d / "gpubox.toml").symlink_to(real)
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    assert r.exit_code == 10
    assert json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "bundle-symlink"
    assert real.read_text().startswith("v = 2\n")  # untouched
    assert (d / "app" / "code" / "requirements.txt").exists() and not (d / "requirements.txt").exists()


def test_upgrade_never_moves_a_linked_requirements_file(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    elsewhere = tmp_path / "elsewhere.txt"
    elsewhere.write_text("other==1\n")
    pathlib.Path(d / "app" / "code" / "requirements.txt").unlink()
    (d / "app" / "code" / "requirements.txt").symlink_to(elsewhere)
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    assert r.exit_code == 10
    assert json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "bundle-symlink"
    assert (d / "gpubox.toml").read_text().startswith("v = 2\n") and not (d / "requirements.txt").exists()
    assert (d / "app" / "code" / "requirements.txt").is_symlink() and elsewhere.read_text() == "other==1\n"


def test_upgrade_refuses_a_dangling_link_where_requirements_goes(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    aim = tmp_path / "planted.txt"
    (d / "requirements.txt").symlink_to(aim)  # dangling: a write through it would create planted.txt
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    assert r.exit_code == 10
    assert json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "bundle-symlink"
    assert (d / "gpubox.toml").read_text().startswith("v = 2\n") and not aim.exists()
    assert (d / "app" / "code" / "requirements.txt").read_text() == "tabulate==0.9.0\n"


def test_text_output_says_what_was_done_and_that_comments_are_not_kept(gpubox_home, tmp_path):
    d, _ = blank(gpubox_home, tmp_path)
    as_v2_with_online_pip(d)
    out = run(gpubox_home, "init", "--upgrade", "--dir", str(d)).stdout
    assert "upgraded" in out and "v 2 to v 3" in out and "comments" in out
    # a v 3 file with only a requirements file to move: the version doesn't change, so say the move
    (d / "app" / "code").mkdir(parents=True, exist_ok=True)
    (d / "requirements.txt").unlink()
    (d / "app" / "code" / "requirements.txt").write_text("tabulate==0.9.0\n")
    out = run(gpubox_home, "init", "--upgrade", "--dir", str(d)).stdout
    assert "v 3 to v 3" not in out
    assert "moved app/code/requirements.txt beside gpubox.toml" in out and "comments" not in out
    assert "already v 3" in run(gpubox_home, "init", "--upgrade", "--dir", str(d)).stdout


def test_upgrade_of_a_dir_with_no_gpubox_toml_is_bad_config(gpubox_home, tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    r = run(gpubox_home, "init", "--upgrade", "--dir", str(d), "--json")
    err = json.loads(r.stdout)["error"]
    assert (r.exit_code, err["code"], err["fix"]) == (10, "bad-config", "pass --dir with the app's directory"), r.stdout
    assert "gpubox.toml not found" in err["cause"] and not list(d.iterdir())  # nothing written

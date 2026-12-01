"""gpubox init on a model folder on disk, and its plan offline (ship.sources): the folder is read as a Hub repo is,
gpubox.toml records it relative to the app dir, and plan's detection and refusals run before any AWS call."""

import json

from typer.testing import CliRunner

from gpubox.cli import app
from gpubox.config import APP_FILE, load_app
from tests.harness.helpers import NO_AWS, model_folder

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def offline(home, tmp_path, monkeypatch):
    """No AWS credentials or config anywhere, so the first AWS call fails locally with no-credentials."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    for name, var in (("aws-config", "AWS_CONFIG_FILE"), ("aws-credentials", "AWS_SHARED_CREDENTIALS_FILE")):
        (tmp_path / name).write_text("")
        monkeypatch.setenv(var, str(tmp_path / name))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    (home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')


def test_init_reads_a_folder_and_plan_detects_it_before_any_aws_call(gpubox_home, tmp_path, monkeypatch):
    offline(gpubox_home, tmp_path, monkeypatch)
    root = model_folder(tmp_path / "my-model")
    monkeypatch.chdir(tmp_path)
    r = run(gpubox_home, "init", "./my-model", "--json")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert (doc["model"], doc["revision"], doc["task"], doc["engine"]) == ("local/my-model", "", "embeddings", "tei")
    app_dir = tmp_path / "local--my-model"
    cfg = load_app(app_dir / APP_FILE)
    assert (cfg.source, cfg.model) == ("../my-model", "local/my-model")
    r = run(gpubox_home, "plan", "--dir", str(app_dir), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.output
    for f in root.iterdir():  # plan reads the folder first: one that is no model any more stops there
        if f.is_file():
            f.unlink()
    (root / "1_Pooling" / "config.json").unlink()
    r = run(gpubox_home, "plan", "--dir", str(app_dir), "--json")
    assert json.loads(r.stdout)["error"]["code"] == "not-a-model", r.output


def test_init_refuses_a_folder_that_isnt_a_model_and_bedrock(gpubox_home, tmp_path, monkeypatch):
    offline(gpubox_home, tmp_path, monkeypatch)
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.txt").write_text("hi")
    r = run(gpubox_home, "init", str(tmp_path / "notes"), "--dir", str(tmp_path / "app"), "--json")
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "not-a-model" and "config.json" in err["fix"], r.output
    model_folder(tmp_path / "m")
    r = run(gpubox_home, "init", str(tmp_path / "m"), "--on", "bedrock", "--dir", str(tmp_path / "b"), "--json")
    assert json.loads(r.stdout)["error"]["code"] == "bad-config", r.output
    assert not (tmp_path / "app").exists() and not (tmp_path / "b").exists()


def test_init_of_an_s3_prefix_reads_it_as_the_operator_role(gpubox_home, tmp_path, monkeypatch):
    """An s3:// source is read through AWS at init, as plan reads it: offline that is no-credentials, never a Hub
    read of a repo named s3/..."""
    offline(gpubox_home, tmp_path, monkeypatch)
    r = run(gpubox_home, "init", "s3://my-bucket/models/m1", "--dir", str(tmp_path / "app"), "--json")
    assert json.loads(r.stdout)["error"]["code"] == "no-credentials", r.output

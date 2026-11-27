"""init --image (spec 2.4, 12.1: one CLI argument for own containers)."""

import json

from gpubox.config import load_app
from gpubox.events import validate_doc
from tests.integration.local.test_cli_core import run

URI = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3"


def test_init_image_writes_a_v3_file_and_no_app(gpubox_home, tmp_path):
    d = tmp_path / "srv"
    r = run(gpubox_home, "init", "--image", URI, "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    cfg = load_app(d / "gpubox.toml")
    assert (cfg.v, cfg.image, cfg.model, cfg.engine) == (3, URI, "", "")
    assert not (d / "app").exists() and (d / "examples" / "request.json").exists()
    doc = json.loads(r.stdout)
    validate_doc("init", doc)  # every key INIT_DOC_SCHEMA requires, for an image too
    assert (doc["image"], doc["engine"], doc["edit"], doc["files"], doc["task"]) == (URI, "image", [], [], None)


def test_init_image_refuses_a_non_ecr_uri_and_a_second_mode(gpubox_home, tmp_path):
    assert (
        run(gpubox_home, "init", "--image", "docker.io/library/python:3.13", "--dir", str(tmp_path / "a")).exit_code
        == 2
    )
    assert run(gpubox_home, "init", "--image", URI, "--blank", "--dir", str(tmp_path / "b")).exit_code == 2


def test_init_image_says_nothing_to_write_in_text(gpubox_home, tmp_path):
    d = tmp_path / "srv"
    r = run(gpubox_home, "init", "--image", URI, "--dir", str(d))
    assert r.exit_code == 0, r.stderr
    assert "Nothing to write: your image serves." in r.stdout and f"Next: gpubox plan --dir {d}" in r.stdout


def test_model_needs_image_and_deploy_image_refuses_a_second_mode(gpubox_home, tmp_path):
    assert run(gpubox_home, "init", "--blank", "--model", "a/b", "--dir", str(tmp_path / "a")).exit_code == 2
    assert run(gpubox_home, "deploy", "--model", "a/b").exit_code == 2
    assert run(gpubox_home, "deploy", "a/b", "--image", URI).exit_code == 2
    assert run(gpubox_home, "init", "--image", URI, "--on", "eks", "--dir", str(tmp_path / "c")).exit_code == 2


DLC = "763104351884.dkr.ecr.us-east-1.amazonaws.com/djl-inference@sha256:" + "3" * 64


def no_aws(monkeypatch, tmp_path):
    """Plan, once deploy reaches it, finds no credentials: these tests make no AWS call."""
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none-config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


def tree(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def error_code(r):
    return json.loads(r.stdout.strip().splitlines()[-1])["error"]["code"]


def test_deploy_image_reuses_the_app_dir_init_image_wrote(gpubox_home, tmp_path, monkeypatch):
    no_aws(monkeypatch, tmp_path)
    d = tmp_path / "srv"
    dep = json.loads(run(gpubox_home, "init", "--image", URI, "--dir", str(d), "--json").stdout)["deployment"]
    before = tree(d)
    r = run(gpubox_home, "deploy", "--image", URI, "--dir", str(d), "--json")
    assert f'"deployment":"{dep}"' in r.stdout  # planned the deployment init made, not a second one
    assert "app-dir-exists" not in r.stdout and tree(d) == before


def test_deploy_image_with_another_image_is_refused_and_writes_nothing(gpubox_home, tmp_path, monkeypatch):
    no_aws(monkeypatch, tmp_path)
    d = tmp_path / "srv"
    assert run(gpubox_home, "init", "--image", URI, "--dir", str(d)).exit_code == 0
    before = tree(d)
    for image in (DLC, URI.replace("v3", "v4").replace("my-server", "other")):
        r = run(gpubox_home, "deploy", "--image", image, "--dir", str(d), "--json")
        assert (r.exit_code, error_code(r)) == (10, "app-dir-exists")
        assert tree(d) == before  # gpubox.toml byte-identical, nothing else written


def test_deploy_image_refuses_a_non_ecr_uri(gpubox_home, tmp_path):
    r = run(gpubox_home, "deploy", "--image", "docker.io/library/python:3.13", "--dir", str(tmp_path / "a"))
    assert r.exit_code == 2 and not (tmp_path / "a").exists()


def test_init_image_with_an_instance_type_records_it(gpubox_home, tmp_path):
    d = tmp_path / "gpu"
    r = run(gpubox_home, "init", "--image", URI, "--instance-type", "ml.g6.xlarge", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    assert (doc["instance_type"], doc["accelerator"]) == ("ml.g6.xlarge", "gpu")
    assert load_app(d / "gpubox.toml").instance_type == "ml.g6.xlarge"
    bad = run(gpubox_home, "init", "--image", URI, "--instance-type", "ml.nope.xlarge", "--dir", str(tmp_path / "x"))
    assert bad.exit_code == 2 and not (tmp_path / "x").exists()


def test_init_image_is_sagemaker_only(gpubox_home, tmp_path):
    for target in ("bedrock", "eks"):
        r = run(gpubox_home, "init", "--image", URI, "--on", target, "--dir", str(tmp_path / target))
        assert r.exit_code == 2 and not (tmp_path / target).exists(), target


def test_init_image_checks_the_app_dir_before_any_hub_call(gpubox_home, tmp_path):
    d = tmp_path / "srv"
    assert run(gpubox_home, "init", "--image", URI, "--dir", str(d)).exit_code == 0
    before = tree(d)
    # a model that does not exist: a Hub call first would fail model-not-found, not app-dir-exists
    r = run(
        gpubox_home, "init", "--image", URI, "--model", "no-such-org/no-such-model-gpubox", "--dir", str(d), "--json"
    )
    assert (r.exit_code, error_code(r)) == (10, "app-dir-exists") and tree(d) == before

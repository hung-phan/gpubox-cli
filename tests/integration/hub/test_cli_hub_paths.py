"""The real Hugging Face Hub through the CLI's other paths: `deploy <model-id>` with no app dir yet runs init first
(the Hub read), then plans that app. No AWS: the deploy stops at the instance-type check, before any AWS session,
and the AWS config points at nothing anyway."""

import json
import shutil

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.config import APP_FILE, TargetName, load_app
from gpubox.events import read_events, validate_event
from tests.harness.helpers import NO_AWS

pytestmark = pytest.mark.network

runner = CliRunner()
HERO = "fastino/gliner2-base-v1"


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


@pytest.fixture
def no_aws(gpubox_home, tmp_path, monkeypatch):
    """The Hub tier keeps the shell's AWS settings (tests/conftest.py's offline_tier skips `network`): these tests
    need none, so every credential source points at nothing."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return gpubox_home


def test_deploy_of_a_model_with_no_app_dir_runs_init_first(no_aws, tmp_path):
    """`deploy <model-id>` where init never ran: it inits the model into --dir (reading the Hub), then plans that
    app, which stops here at the unwritten skeleton (--instance-type is validated and recorded by init, as for
    --image: an off-allowlist type is refused by init, a usage error). A re-run reuses the app dir instead of a second init."""
    d = tmp_path / "fresh"
    r = run(no_aws, "deploy", HERO, "--dir", str(d), "--instance-type", "ml.c6i.xlarge", "--json")
    assert r.exit_code == 10, r.stdout
    cfg = load_app(d / APP_FILE)
    assert (cfg.model, cfg.template, cfg.target) == (HERO, "", "sagemaker") and len(cfg.revision) == 40
    assert sorted(state.load_index()["deployments"]) == [cfg.deployment]
    lines = [json.loads(x) for x in r.stdout.splitlines()]
    for e in lines:
        validate_event(e)
    assert [(e["phase"], e["status"]) for e in lines] == [("plan", "started"), ("plan", "failed"), ("result", "failed")]
    assert (lines[-1]["deployment"], lines[-1]["error"]["code"]) == (cfg.deployment, "app-not-written")
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(cfg.deployment))] == [
        ("plan", "started"),
        ("plan", "failed"),
    ]
    again = run(no_aws, "deploy", HERO, "--dir", str(d), "--instance-type", "ml.c6i.xlarge", "--json")
    assert again.exit_code == 10
    assert json.loads(again.stdout.splitlines()[-1])["deployment"] == cfg.deployment
    assert sorted(state.load_index()["deployments"]) == [cfg.deployment]


def test_deploy_of_a_model_with_no_app_dir_stops_at_the_unwritten_skeleton(no_aws, tmp_path):
    """I1: `deploy <model-id>` inits the model, then plans the skeleton init just wrote, whose load() raises
    NotImplementedError: plan refuses it before any AWS session (the AWS config points at nothing, and the error
    isn't no-credentials), and the fix says which file to write. Once deployment.py is edited, plan goes on."""
    d = tmp_path / "fresh"
    r = run(no_aws, "deploy", HERO, "--dir", str(d), "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout.splitlines()[-1])["error"]
    assert err["code"] == "app-not-written" and str(d.resolve() / "app" / "deployment.py") in err["cause"]
    assert err["fix"].startswith(f"edit app/deployment.py to load and call {HERO}: write load(weights) and predict(")
    code = d / "app" / "deployment.py"
    text = code.read_text()
    code.write_text(text.replace("def load(weights: str):", "def load(weights: str):\n    return weights"))
    p = run(no_aws, "plan", "--dir", str(d), "--region", "us-east-1", "--json")  # load() written, predict() not
    assert p.exit_code == 10 and json.loads(p.stdout)["error"]["code"] == "app-not-written", p.stdout
    written = text.replace("def load(weights: str):", "def load(weights: str):\n    return weights")
    code.write_text(written.replace("def predict(model, call):", "def predict(model, call):\n    return call.doc"))
    p = run(no_aws, "plan", "--dir", str(d), "--region", "us-east-1", "--json")
    assert p.exit_code == 10 and json.loads(p.stdout)["error"]["code"] == "no-credentials", p.stdout


def test_an_app_from_the_old_gliner2_preset_still_plans(no_aws, tmp_path):
    """Back-compat (M3), in the shape the removed preset left: gpubox.toml with `template = "gliner2"`, `revision =
    "main"` and no `task` or `[invoke]`; the preset's playground.json beside it and no examples/; no skeleton record in
    the index. It loads, plan ignores the template, and the smoke request comes from the old playground.json (its route
    and first example); the plan goes through the Hub read, the bundle and the smoke request to the AWS session, which
    has no credentials here."""
    from gpubox.config import AppConfig, write_app
    from gpubox.invoke.defaults import Defaults, for_app, json_bytes, smoke_request
    from tests.harness.helpers import gliner2_view, use_gliner2_fixture

    d = tmp_path / "old"
    assert run(no_aws, "init", HERO, "--dir", str(d), "--json").exit_code == 0
    use_gliner2_fixture(d)
    new = load_app(d / APP_FILE)
    legacy = AppConfig(
        deployment=new.deployment,
        app=new.app,
        model=HERO,
        revision="main",
        template="gliner2",
        target=TargetName.SAGEMAKER,
        region=new.region,
    )
    (d / APP_FILE).unlink()  # write_app is create-only (R2): the legacy file is a new one
    write_app(d / APP_FILE, legacy)
    text = (d / APP_FILE).read_text()
    assert 'template = "gliner2"' in text and "[invoke]" not in text and "task" not in text
    shutil.rmtree(d / "examples")
    entry = state.get_deployment(new.deployment) or {}
    state.put_deployment(new.deployment, {k: v for k, v in entry.items() if k != "skeleton_sha256"})
    assert load_app(d / APP_FILE).template == "gliner2"
    old_view = Defaults(custom_attributes="route=/predict", example=json_bytes(gliner2_view()["examples"][0]))
    assert smoke_request(for_app(d)) == smoke_request(old_view)  # the old playground.json's route and first example
    r = run(no_aws, "plan", "--dir", str(d), "--region", "us-east-1", "--json")
    assert r.exit_code == 10, r.stdout
    assert json.loads(r.stdout)["error"]["code"] == "no-credentials"

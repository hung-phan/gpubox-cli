"""Merge review C1 and I1 with the real Hugging Face Hub: what a project's playground.json says (an agent can write
it) reaches `gpubox plan` and `gpubox deploy` on the person's terminal. A route a terminal would act on stops the plan
(bad-config, escaped) before any plan exists, so no card shows it; a backtracking pattern in its input_schema is never
run, so the plan never holds the GIL. No AWS: the AWS config points at nothing, so a plan that goes on stops at the
session (no-credentials)."""

import json
import os
import select
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gpubox import state
from gpubox.cli import app
from gpubox.config import APP_FILE, load_app
from tests.harness.helpers import NO_AWS, PLANTS, SLOW_VIEW, printable, use_gliner2_fixture

pytestmark = pytest.mark.network

runner = CliRunner()
REPO = Path(__file__).resolve().parents[3]
HERO = "fastino/gliner2-base-v1"
PLANTED = {"v": 1, "route": "/predict" + "".join(PLANTS.values()), "examples": [{"text": "Ada", "labels": ["x"]}]}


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


def _hero(home: Path, d: Path, view: dict) -> str:
    """The GLiNER2 fixture, deployed as the user's own code after a real init (the Hub read), with `view` as the
    playground.json beside it, as an agent in the project can write it."""
    r = run(home, "init", HERO, "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stdout
    use_gliner2_fixture(d)
    (d / "playground.json").write_text(json.dumps(view), encoding="utf-8")
    return load_app(d / APP_FILE).deployment


def _on_a_pty(home: Path, argv: list[str]) -> tuple[int, bytes]:
    """`argv` on a real pty with output processing off (no ONLCR), so each byte read is one gpubox wrote, and no
    styles (TERM=dumb, --no-color): any escape in it is a planted one."""
    master, slave = os.openpty()
    attrs = termios.tcgetattr(slave)
    attrs[1] &= ~termios.ONLCR
    termios.tcsetattr(slave, termios.TCSANOW, attrs)
    p = subprocess.Popen(
        argv,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        cwd=REPO,
        env={**os.environ, "HOME": str(home), "TERM": "dumb"},
        close_fds=True,
    )
    os.close(slave)
    buf, deadline = b"", time.time() + 120
    while time.time() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # EIO once the child has exited
                break
            if not chunk:
                break
            buf += chunk
        elif p.poll() is not None:
            break
    os.close(master)
    return p.wait(10), buf


def test_plan_and_deploy_refuse_a_planted_route_before_any_plan(no_aws, tmp_path):
    """C1: cursor-up and erase, a bare CR, OSC 52, a bidi override and a C1 CSI in the project's route. gpubox plan
    stops with bad-config before the plan exists (not at the AWS session), and gpubox deploy on a person's terminal
    stops the same way before any plan is filed: there is no card to rewrite, and the terminal gets printable ASCII
    only."""
    d = tmp_path / "hero"
    _hero(no_aws, d, PLANTED)
    r = run(no_aws, "plan", "--dir", str(d), "--region", "us-east-1", "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "bad-config" and "playground.json" in err["cause"]
    assert printable(err["cause"], newlines=False) and printable(err["fix"], newlines=False)
    code, out = _on_a_pty(
        no_aws, [sys.executable, "-m", "gpubox", "deploy", "--dir", str(d), "--region", "us-east-1", "--no-color"]
    )
    text = out.decode("utf-8", errors="replace")
    assert code == 10 and "bad-config" in text and "Needs approval" not in text, text
    assert printable(text), text
    assert not list((state.ensure_root() / "deployments").glob("*/pending/*.json"))  # nothing filed


def test_gpubox_plan_never_runs_a_project_written_pattern_and_refuses_a_planted_route(no_aws, tmp_path):
    """I1 and C1 on `gpubox plan` (the real Hub read): a backtracking pattern in the project's input_schema, which
    its example fails, is never run (on a longer input it would hold the GIL, and freeze gpubox ui and the applies
    with it): the plan goes on to the AWS session. With a planted route, it fails bad-config, and the failure it
    reports is printable ASCII. It writes no events (audit core.0)."""
    hero = tmp_path / "hero"
    dep = _hero(no_aws, hero, SLOW_VIEW)

    def plan() -> dict:
        r = run(no_aws, "plan", "--dir", str(hero), "--region", "us-east-1", "--json")
        assert r.exit_code != 0, r.stdout
        return json.loads(r.stdout)["error"]

    assert plan()["code"] == "no-credentials"  # past the smoke request: the example was never checked
    (hero / "playground.json").write_text(json.dumps(PLANTED), encoding="utf-8")
    err = plan()
    assert err["code"] == "bad-config" and printable(json.dumps(err, ensure_ascii=False), newlines=False), err
    assert not state.events_path(dep).exists()

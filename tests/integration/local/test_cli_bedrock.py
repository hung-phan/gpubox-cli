"""A Bedrock deployment through the CLI (M2a Tasks 6 and 8): init --on bedrock, then deploy files its plan for
approval (B1), the card shows per-token spend, the endpoint commands are refused, invoke checks its body first, and
the done lines read a Bedrock result. The BedrockStandIn plans offline: no AWS call."""

import json
import shutil

import pytest
from typer.testing import CliRunner

from gpubox import consent, state, targets
from gpubox.card import view as card_view
from gpubox.cli import app
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done, _plan_lines
from gpubox.config import APP_FILE, load_app
from gpubox.invoke import bedrock
from gpubox.ledger import Ledger
from gpubox.targets.bedrock import target as bt
from gpubox.targets.bedrock.view import BedrockView
from tests.harness.stand_in import BedrockStandIn

runner = CliRunner()
MODEL, ACCT = "vendor.model-a-v1:0", "123456789012"
ARN = f"arn:aws:bedrock:us-east-1:{ACCT}:application-inference-profile/abc123"
CHAT = {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16}


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


@pytest.fixture
def bedrock_stand_in():
    targets.register(BedrockStandIn())
    yield
    targets.unregister("bedrock")


def init(home, app_dir) -> str:
    out = run(home, "init", MODEL, "--on", "bedrock", "--dir", str(app_dir), "--json")
    assert out.exit_code == 0, out.output
    return json.loads(out.stdout)["deployment"]


def test_a_bedrock_deploy_files_a_plan_and_its_card_shows_tokens(gpubox_home, tmp_path, bedrock_stand_in):
    dep = init(gpubox_home, tmp_path / "app")
    filed = run(gpubox_home, "deploy", "--dir", str(tmp_path / "app"), "--json")
    last = json.loads(filed.stdout.splitlines()[-1])
    assert filed.exit_code == 3 and last["status"] == "needs-approval", filed.output  # B1: approval required
    (rec,) = [r for r in consent.list_pending() if r["deployment"] == dep]
    lines, recap = card_view.card_lines(rec["plan"], None)
    assert any("per-token spend, no cap" in x for x in lines) and "Bedrock on demand" in recap
    assert any("inference-profile" in x and "gpubox-" in x for x in lines)


def test_init_on_bedrock_refuses_a_hub_id_before_any_call(gpubox_home, tmp_path):
    out = run(gpubox_home, "init", "org/name", "--on", "bedrock", "--dir", str(tmp_path / "a"), "--json")
    assert out.exit_code == 2 and "Bedrock model ID" in out.output
    assert not (tmp_path / "a").exists()
    out = run(
        gpubox_home,
        "init",
        MODEL,
        "--on",
        "bedrock",
        "--instance-type",
        "ml.c6i.xlarge",
        "--dir",
        str(tmp_path / "b"),
        "--json",
    )
    assert out.exit_code == 2 and not (tmp_path / "b").exists(), out.output  # --instance-type is SageMaker's (P9)


def test_init_on_bedrock_writes_the_toml_and_the_chat_example_only(gpubox_home, tmp_path):
    out = run(gpubox_home, "init", MODEL, "--on", "bedrock", "--dir", str(tmp_path / "a"), "--json")
    assert out.exit_code == 0, out.output
    doc = json.loads(out.stdout)
    assert (doc["target"], doc["engine"], doc["routes"], doc["accelerator"]) == (
        "bedrock",
        "bedrock",
        ["/v1/chat/completions"],
        None,
    )
    cfg = load_app(tmp_path / "a" / APP_FILE)
    assert (cfg.target, cfg.model, cfg.task) == ("bedrock", MODEL, "chat")
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["examples", APP_FILE]  # no app/
    assert json.loads((tmp_path / "a" / "examples" / "chat.json").read_text())["max_tokens"] <= 16
    text = run(gpubox_home, "init", MODEL, "--on", "bedrock", "--dir", str(tmp_path / "b"))
    assert text.exit_code == 0 and "Nothing to edit: bedrock serves" in text.output, text.output
    again = run(gpubox_home, "init", MODEL, "--on", "bedrock", "--dir", str(tmp_path / "a"), "--json")
    assert again.exit_code == 10 and json.loads(again.stdout)["error"]["code"] == "app-dir-exists", again.output


def test_deploy_of_a_bedrock_model_id_reuses_the_app_it_made(gpubox_home, tmp_path, monkeypatch, bedrock_stand_in):
    """deploy <id> --on bedrock with no --dir: init's folder is the whole ID with ":" as "-" (no org/name), found again."""
    monkeypatch.chdir(tmp_path)
    deps = []
    for _ in range(2):
        out = run(gpubox_home, "deploy", MODEL, "--on", "bedrock", "--json")
        assert out.exit_code == 3, out.output
        deps.append(json.loads(out.stdout.splitlines()[-1])["deployment"])
    assert deps[0] == deps[1] and load_app(tmp_path / "vendor.model-a-v1-0" / APP_FILE).deployment == deps[0]


def test_endpoint_commands_on_a_bedrock_deployment_are_refused(gpubox_home, tmp_path):
    dep = init(gpubox_home, tmp_path / "a")
    for args in (
        ("stop",),
        ("start",),
        ("idle", "on"),
        ("logs",),
        ("recommend",),
        ("recommend", "--benchmark"),
        ("train", "plan"),
        ("train", "run"),
    ):
        out = run(gpubox_home, *args, "--dir", str(tmp_path / "a"), "--json")
        err = json.loads(out.stdout.splitlines()[-1])
        err = err.get("error") or err["detail"]["error"]  # a gated command's terminal line or a read's document
        assert err["code"] == "not-for-bedrock" and "gpubox invoke" in err["fix"], (args, err)
        assert not list(state.pending_dir(dep).glob("*.json"))  # nothing filed


def test_logs_of_a_call_to_a_bedrock_deployment_are_refused(gpubox_home, tmp_path):
    """logs --request-id finds the deployment in gpubox ui's access log, then refuses it as plain logs does."""
    dep, rid = init(gpubox_home, tmp_path / "a"), "gbx-0123456789abcdef"
    call = {
        "t": 1791974887.392,
        "deployment": dep,
        "route": "/v1/chat/completions",
        "request_id": rid,
        "status": 200,
        "ms": 900,
        "bytes_in": 2,
        "bytes_out": 232,
    }
    (gpubox_home / ".gpubox" / "proxy-access.log").write_text(json.dumps(call) + "\n")
    out = run(gpubox_home, "logs", "--request-id", rid, "--json")
    assert out.exit_code == 10 and json.loads(out.stdout)["error"]["code"] == "not-for-bedrock", out.output


def test_invoke_on_bedrock_checks_the_body_before_any_call(gpubox_home, tmp_path, bedrock_stand_in):
    """A deployed record (ledger header and created profile, written as Task 4's test does), no credentials: a body
    with tools is refused bad-request; a good body stops at no-credentials, never at a SageMaker check."""
    d = tmp_path / "a"
    dep = init(gpubox_home, d)
    assert run(gpubox_home, "deploy", "--dir", str(d), "--json").exit_code == 3
    (rec,) = [r for r in consent.list_pending() if r["deployment"] == dep]
    state.atomic_write_json(state.plan_path(dep), rec["plan"])  # what an approved deploy leaves
    state.update_deployment(dep, account=ACCT, region="us-east-1", state="serving")
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="bedrock", account=ACCT, region="us-east-1", plan_hash=rec["plan"]["plan_hash"]
    )
    led.append("intent", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep))
    led.append("created", resource_kind=bedrock.KIND, name=bedrock.profile_name(dep), arn=ARN)
    tools = run(gpubox_home, "invoke", "--dir", str(d), "--data", json.dumps({**CHAT, "tools": []}), "--json")
    assert tools.exit_code == 15 and json.loads(tools.stdout)["error"]["code"] == "bad-request", tools.output
    for body in (("--data", json.dumps(CHAT)), ("--file", str(d / "examples" / "chat.json"))):  # init's example too
        good = run(gpubox_home, "invoke", "--dir", str(d), *body, "--json")
        assert good.exit_code == 10 and json.loads(good.stdout)["error"]["code"] == "no-credentials", good.output
    copy = shutil.copytree(d, tmp_path / "copy")  # a copy the index doesn't record is a project too (M1, case C)
    (copy / "examples" / "link.json").symlink_to(copy / "examples" / "chat.json")  # never followed in a project
    out = run(gpubox_home, "invoke", "--dir", str(copy), "--file", str(copy / "examples" / "link.json"), "--json")
    assert json.loads(out.stdout)["error"]["code"] == "bundle-symlink", out.output
    out = run(gpubox_home, "invoke", "--dir", str(d), "--data", json.dumps(CHAT), "--route", "/v1/chat/completions")
    assert out.exit_code == 2 and "OpenAI chat body" in out.output, out.output  # SageMaker's flag
    for body, flags, said in (
        (CHAT, ("--json",), "drop --json"),
        (CHAT, (), '"stream": true'),
    ):  # --stream's checks, as a vLLM route's, before any credential
        out = run(gpubox_home, "invoke", "--dir", str(d), "--data", json.dumps(body), "--stream", *flags)
        assert out.exit_code == 2 and said in out.output, out.output
    out = run(gpubox_home, "invoke", "--dir", str(d), "--data", json.dumps({**CHAT, "stream": True}), "--stream")
    assert out.exit_code == 10 and "no-credentials" in out.output, out.output


def test_plan_prints_a_bedrock_plans_token_rates(gpubox_home, tmp_path, bedrock_stand_in):
    """Carried 1: no instance and no $/h; the plan's per-1K rates, or per-token spend when there is no one rate."""
    init(gpubox_home, tmp_path / "a")
    out = run(gpubox_home, "plan", "--dir", str(tmp_path / "a"))
    assert out.exit_code == 0, out.output
    head = next(x for x in out.output.splitlines() if x.startswith("plan "))  # after the plan events' lines
    assert "$0.00007/1K input, $0.0003/1K output tokens" in head and "$/h" not in head, head
    doc = json.loads(run(gpubox_home, "plan", "--dir", str(tmp_path / "a"), "--json").stdout)
    head = _plan_lines({**doc, "token_price": "unknown"})[0]
    assert head.endswith("no instance, per-token spend, no cap"), head


def test_a_bedrock_deploy_prints_its_done_line(capsys):
    """Carried 2: a Bedrock deploy result has no copies or instance type."""
    dep = "vendor-model-a1b2c3"
    _done(
        Globals(),
        BedrockView(),
        {
            "command": "deploy",
            "deployment": dep,
            "target": "bedrock",
            "model": MODEL,
            "profile": bedrock.profile_name(dep),
        },
    )
    out = capsys.readouterr().out
    assert out.startswith(f"{dep} serves {MODEL} on Bedrock (per-token spend, no cap).") and "gpubox down" in out


def test_a_bedrock_down_prints_its_tokens_and_cost(capsys):
    """Carried 3: a Bedrock receipt (targets.bedrock's receipt()) has no endpoint_hours or usd_upper_bound."""
    dep = "vendor-model-a1b2c3"
    plan = {
        "model": MODEL,
        "requests": [{"name": bedrock.profile_name(dep)}],
        "token_price": {"input_per_1k": 0.00007, "output_per_1k": 0.0003},
    }
    priced = bt.receipt(dep, plan, tokens=(9000, 1000), start="t0", end="t1", left=[], warnings=[])
    unread = bt.receipt(
        dep,
        plan,
        tokens=None,
        start="t0",
        end="t1",
        left=[],
        warnings=[{"code": "bedrock-tokens-unread", "message": "denied"}],
    )
    for rec, words in (
        (
            priced,
            "1 removed; 9000 input and 1000 output tokens, at most $0.0010 at the plan's rates, rounded up, the deploy's test call included (CloudWatch's count",
        ),
        (unread, "1 removed; tokens unknown, cost unknown (CloudWatch's count"),
    ):
        _done(Globals(), BedrockView(), {"command": "down", "deployment": dep, "target": "bedrock", "receipt": rec})
        out = capsys.readouterr().out.splitlines()
        assert out[0].startswith(f"{dep} is down: {words}"), out
        assert out[1:] == [f"warning {w['code']}: {w['message']}" for w in rec["warnings"]]

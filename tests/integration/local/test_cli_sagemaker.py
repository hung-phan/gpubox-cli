"""The SageMaker commands' local paths: everything here stops before any AWS call (T0)."""

import base64
import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from gpubox import consent, state, targets
from gpubox.card import view as card_view
from gpubox.cli import app
from gpubox.cli.base import Globals, handle
from gpubox.cli.invoke import _print_reply
from gpubox.cli.lifecycle import _done, _plan_lines
from gpubox.cli.observe import _print_log_entry, _print_status
from gpubox.cli.ui import _playground_links
from gpubox.config import APP_FILE, UserConfig, load_app, write_app
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events, validate_doc, validate_event
from gpubox.invoke import MAX_BODY
from gpubox.invoke.reply import Reply
from gpubox.ledger import Ledger
from gpubox.plan import public_view
from gpubox.targets.sagemaker import lifecycle, receipt
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.teardown import lineage_warning
from gpubox.targets.sagemaker.view import SageMakerView
from gpubox.terminal import end_failed, internal, interrupted
from tests.harness.helpers import (
    HERO,
    NO_AWS,
    PLANTS,
    PRICE,
    SLOW_VIEW,
    UNCHECKED_SCHEMAS,
    deployed,
    printable,
    sample_doc,
    use_gliner2_fixture,
)

runner = CliRunner()
REPO = Path(__file__).resolve().parents[3]
GLINER2_BODY = '{"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}'


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def blank(home, tmp_path, name="my-app"):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / name), "--json")
    assert r.exit_code == 0, r.stderr
    return json.loads(r.stdout)["deployment"], tmp_path / name


def rewrite_app(app_dir, cfg) -> None:
    """An edited gpubox.toml: write_app makes only a new file (R2), so the edit replaces the one init wrote."""
    (app_dir / APP_FILE).unlink(missing_ok=True)
    write_app(app_dir / APP_FILE, cfg)


@pytest.fixture
def offline(gpubox_home, tmp_path, monkeypatch):
    """No AWS credentials or config anywhere (empty config files, instance metadata off), so a stray AWS call fails
    locally with no-credentials."""
    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    for name, var in (("aws-config", "AWS_CONFIG_FILE"), ("aws-credentials", "AWS_SHARED_CREDENTIALS_FILE")):
        (tmp_path / name).write_text("")
        monkeypatch.setenv(var, str(tmp_path / name))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    (gpubox_home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    return gpubox_home


def lines_of(stdout):
    return [json.loads(x) for x in stdout.splitlines()]


def test_status_before_any_deploy_needs_no_aws(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "status", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert (doc["deployment"], doc["state"]) == (dep, "initialized")


def test_status_serving_is_opt_in_and_makes_no_request_without_a_copy(gpubox_home, tmp_path):
    """Task 20: `gpubox status` makes no InvokeEndpoint and shows no serving key; `--serving` adds one, here
    serving_skipped (nothing deployed, so no copy serving), in --json and in the plain line alike, with no AWS call."""
    _, d = blank(gpubox_home, tmp_path)
    plain = json.loads(run(gpubox_home, "status", "--dir", str(d), "--json").stdout)
    assert not {"serving", "serving_error", "serving_skipped", "serving_fix"} & set(plain)
    r = run(gpubox_home, "status", "--dir", str(d), "--serving", "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("status", doc)
    assert doc == {**plain, "serving_skipped": "no copy serving"}
    text = run(gpubox_home, "status", "--dir", str(d), "--serving")
    assert text.exit_code == 0 and text.stdout.splitlines()[-1] == "serving: not read: no copy serving"


def test_down_plan_before_any_deploy_is_not_deployed(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "down", "--plan", "--dir", str(d), "--json")
    assert r.exit_code == 10
    doc = json.loads(r.stdout)
    validate_doc("error", doc)
    assert (doc["command"], doc["deployment"], doc["error"]["code"]) == ("down --plan", dep, "not-deployed")


def test_down_plan_works_from_the_ledger_after_the_app_dir_is_gone(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    ledger = Ledger(state.ledger_path(dep))  # written the way apply writes it
    ledger.append(
        "header",
        deployment=dep,
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    ledger.append("intent", resource_kind="endpoint", name=f"gpubox-{dep}")
    ledger.append("created", resource_kind="endpoint", name=f"gpubox-{dep}")
    shutil.rmtree(d)  # the user moved or deleted the app dir
    r = run(gpubox_home, "down", "--plan", "-d", dep, "--json")
    assert r.exit_code == 0, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert (doc["command"], doc["deployment"], doc["account"], doc["region"]) == (
        "down",
        dep,
        "123456789012",
        "us-east-1",
    )
    assert [(x["kind"], x["action"]) for x in doc["resources"]] == [
        ("endpoint", "delete"),
        ("log-group", "delete"),
        ("log-group", "delete"),
    ]


def test_stop_before_any_deploy_is_not_deployed_and_ends_with_a_result(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "stop", "--dir", str(d), "--json")
    assert r.exit_code == 10
    lines = lines_of(r.stdout)
    for e in lines:
        validate_event(e)
    assert [(e["phase"], e["status"]) for e in lines] == [("plan", "started"), ("plan", "failed"), ("result", "failed")]
    assert lines[-1]["error"]["code"] == "not-deployed"
    assert [e["detail"]["command"] for e in read_events(state.events_path(dep))] == ["stop", "stop"]


def test_deploy_of_a_blank_app_stops_in_plan(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "deploy", "--dir", str(d), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout.splitlines()[-1])["error"]["code"] == "app-not-written"


def test_gated_commands_report_a_running_apply(gpubox_home, tmp_path):
    dep, d = blank(gpubox_home, tmp_path)
    with consent.ApplyLock(dep):  # as if gpubox ui were applying this deployment's plan
        r = run(gpubox_home, "stop", "--dir", str(d), "--json")
    assert r.exit_code == 10
    last = json.loads(r.stdout.splitlines()[-1])
    assert last["error"]["code"] == "applying" and "events --follow" in last["error"]["fix"]
    assert read_events(state.events_path(dep)) == []  # nothing lands in the running apply's events


def test_invoke_checks_its_body_before_any_aws_call(offline, tmp_path):
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    assert run(offline, "invoke", "--dir", str(d)).exit_code == 2
    assert run(offline, "invoke", "--dir", str(d), "--data", "{}", "--file", str(d / "gpubox.toml")).exit_code == 2
    r = run(offline, "invoke", "--dir", str(d), "--data", "{nope", "--json")  # [invoke] says JSON: not JSON
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body"
    r = run(offline, "invoke", "--dir", str(d), "--data", "[1, 2]", "--json")  # no input_schema: any JSON goes on
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials"
    use_gliner2_fixture(d)  # an app with its own view: its input_schema is the app's to check (re-review N1, N2)
    r = run(offline, "invoke", "--dir", str(d), "--data", "[1, 2]", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials"


def test_invoke_stream_checks_the_route_and_the_body_before_any_aws_call(offline, tmp_path):
    """Task 11: --stream is for a route that streams on the deployed engine (vLLM's), with "stream": true in the body;
    it prints events as they come, so it takes neither --json nor --output. All of it is checked before any AWS call;
    a request that passes goes on to the session (no credentials here)."""
    from gpubox.contracts import catalog

    dep, d = blank(offline, tmp_path)
    cfg = load_app(d / APP_FILE)
    assert cfg.invoke is not None
    cfg.invoke = dataclasses.replace(cfg.invoke, custom_attributes="")  # TEI takes no route=
    rewrite_app(d, cfg)
    cat = catalog.load()
    deployed(dep, contract=cat.contract("embeddings", "tei", deployment=dep).to_dict())
    r = run(offline, "invoke", "--dir", str(d), "--stream", "--data", '{"inputs": "x", "stream": true}')
    assert r.exit_code == 15 and "invoke/no-stream" in r.output and "/embed" in r.output, r.output
    plan = json.loads(state.plan_path(dep).read_text())  # redeployed as a vLLM chat model
    chat_contract = cat.contract("chat", "vllm", deployment=dep, models=(dep,)).to_dict()
    state.atomic_write_json(state.plan_path(dep), {**plan, "contract": chat_contract})
    chat = ("invoke", "--dir", str(d), "--stream", "--route", "/v1/chat/completions")
    r = run(offline, *chat, "--data", '{"messages": []}')
    assert r.exit_code == 2 and '"stream": true' in r.output, r.output
    r = run(offline, *chat, "--data", "[1]")
    assert r.exit_code == 2 and '"stream": true' in r.output, r.output
    good = '{"messages": [], "stream": true}'
    r = run(offline, *chat, "--data", good, "--json")
    assert r.exit_code == 2 and "drop --json" in r.output, r.output
    r = run(offline, *chat, "--data", good, "--output", str(tmp_path / "events.txt"))
    assert r.exit_code == 2 and "drop --output" in r.output and not (tmp_path / "events.txt").exists(), r.output
    r = run(offline, *chat, "--data", good)
    assert r.exit_code == 10 and "no-credentials" in r.output, r.output
    r = run(offline, "invoke", "--dir", str(d), "--stream", "--data", good)  # [invoke] names no route: the primary
    assert r.exit_code == 10 and "no-credentials" in r.output, r.output
    cfg.invoke = dataclasses.replace(cfg.invoke, content_type="text/plain")  # a body that isn't JSON: no stream asked
    rewrite_app(d, cfg)
    r = run(offline, *chat, "--data", "not json")
    assert r.exit_code == 2 and '"stream": true' in r.output, r.output


def test_invoke_job_checks_everything_before_any_aws_call(offline, tmp_path):
    """Plan Task 5: --job needs --output; --image, --video and --audio need --job, take at most 16 files together,
    each of its kind by its first bytes, 4.4 MiB together, and never on a resume; an existing --output needs --force (today's rule); a deployment that isn't SGLang's
    takes no --job. Each is refused before any AWS call, and a job that passes goes on to the session (no
    credentials here), with nothing written."""
    from gpubox.contracts import catalog

    dep, d = blank(offline, tmp_path)
    deployed(dep)  # a Ray app
    out = tmp_path / "video.mp4"
    job = ("invoke", "--dir", str(d), "--job", "--data", '{"prompt": "a fox in the snow"}')
    r = run(offline, *job, "--output", str(out), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "no-jobs", r.output
    plan = json.loads(state.plan_path(dep).read_text())
    jobs = catalog.load().contract("image-to-video", "sglang", deployment=dep).to_dict()
    state.atomic_write_json(state.plan_path(dep), {**plan, "contract": jobs})
    png = REPO / "src/gpubox/contracts/examples/image.png"
    r = run(offline, *job)
    assert r.exit_code == 2 and "pass --output" in " ".join(r.output.split()), r.output
    for extra in (("--stream",), ("--route", "/jobs")):  # review M7: --job sends its own calls
        r = run(offline, *job, "--output", str(out), *extra)
        assert r.exit_code == 2 and "drop --stream and --route" in " ".join(r.output.split()), r.output
    r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--image", str(png))
    assert r.exit_code == 2 and "pass --job too" in " ".join(r.output.split()), r.output
    resume = ("invoke", "--dir", str(d), "--job", "--output", str(out), "--data", '{"id": "j1"}')
    r = run(offline, *resume, "--image", str(png))  # final review #7: a resume keeps its images, never drops --image
    assert r.exit_code == 2 and "resumes that job" in " ".join(r.output.split()), r.output
    r = run(offline, "invoke", "--dir", str(d), "--job", "--output", str(out), "--data", "[1]", "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body", r.output  # not an object
    text = tmp_path / "photo.txt"
    text.write_text("not an image")
    r = run(offline, *job, "--output", str(out), "--image", str(text), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body", r.output
    (d / "linked.png").symlink_to(png)  # in the project: read through no link, and named as --image (review M5)
    r = run(offline, *job, "--output", str(out), "--image", str(d / "linked.png"), "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "bundle-symlink" and err["cause"].startswith("--image "), r.output
    r = run(offline, *job, "--output", str(out), *(["--image", str(png)] * 9), *(["--video", str(png)] * 8))
    assert r.exit_code == 2 and "at most 16 files together" in " ".join(r.output.split()), r.output
    r = run(offline, *job, "--output", str(out), "--video", str(png), "--json")  # a PNG isn't a video
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 15 and err["code"] == "bad-body" and "isn't mp4, webm" in err["cause"], r.output
    r = run(offline, *job, "--output", str(out), "--audio", str(text), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-body", r.output
    r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--audio", str(png))
    assert r.exit_code == 2 and "pass --job too" in " ".join(r.output.split()), r.output
    halves = [tmp_path / f"half-{i}.png" for i in range(2)]
    for h in halves:
        h.write_bytes(png.read_bytes()[:8].ljust(5 * 2**19, b"\0"))  # 2.5 MiB each: 5 MiB together
    r = run(offline, *job, "--output", str(out), "--image", str(halves[0]), "--image", str(halves[1]), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "body-too-large", r.output
    out.write_bytes(b"an older video")
    r = run(offline, *job, "--output", str(out), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "file-exists", r.output
    out.unlink()
    r = run(offline, *job, "--output", str(out), "--image", str(png), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.output
    clip, sound = tmp_path / "clip.mp4", tmp_path / "sound.wav"
    clip.write_bytes(b"\0\0\0\x20ftypisom" + b"\0" * 64)
    sound.write_bytes(b"RIFF\0\0\0\0WAVEfmt " + b"\0" * 64)
    r = run(offline, *job, "--output", str(out), "--video", str(clip), "--audio", str(sound), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.output  # checks passed
    assert not out.exists()


@pytest.mark.parametrize(("ran_s", "code"), [(470.0, "stream-time-limit"), (10.0, "stream-broken")])
def test_invoke_stream_names_sagemakers_8_minute_limit_with_its_own_fix(capsysbinary, ran_s, code):
    """Fix round 1, M4: a stream that broke at SageMaker's 8-minute limit fails with a fix that asks for less (a
    retry would break the same way); one that broke early says retry. Spike V's recorded stream, its connection
    reset part way (the clock passed in)."""
    from gpubox.cli.invoke import _print_stream
    from gpubox.invoke.stream import Stream
    from tests.harness.helpers import Replay, event_stream, stream_chunks

    times = [0.0, ran_s]
    body = Replay(stream_chunks(), held=4, fail=ConnectionResetError("Connection reset by peer"))
    body.gate.set()
    stream = Stream(event_stream(body), "openai", now=lambda: times.pop(0) if len(times) > 1 else times[0])
    with pytest.raises(GpuboxError) as e:
        _print_stream(stream)
    printed = capsysbinary.readouterr().out.split(b"\n\n")[:-1]
    assert e.value.code == code and body.closed and json.loads(printed[-1][6:])["error"]["code"] == code
    if code == "stream-time-limit":
        assert "8-minute" in e.value.cause and "max_tokens" in e.value.fix and "retry" not in e.value.fix
    else:
        assert e.value.fix.startswith("retry")


def test_invoke_stream_says_on_stderr_when_its_first_event_and_its_end_came(capsysbinary):
    """Trial 3: a streamed call's own timing, from the call (as SageMaker's clock counts it), and gpubox's setup
    before it, on stderr: stdout carries spike V's recorded events exactly as they came."""
    from gpubox.cli.invoke import _print_stream
    from gpubox.invoke.stream import Stream
    from tests.harness.helpers import Replay, event_stream, stream_chunks

    clock = iter([0.84, 1.2])
    stream = Stream(event_stream(Replay(stream_chunks())), "openai", started=0.0)
    _print_stream(stream, since=-2.1, now=lambda: next(clock))
    printed = capsysbinary.readouterr()
    assert printed.out.endswith(b"data: [DONE]\n\n") and b"first event" not in printed.out
    assert printed.err == b"first event 0.84 s, done 1.20 s after the call (gpubox's setup before it: 2.10 s)\n"


def test_invoke_never_runs_a_project_written_pattern(offline, tmp_path):
    """I1: gpubox invoke reads the app's playground.json (the project writes it) for its defaults, and never runs its
    input_schema's backtracking pattern (re-review N1: no body is checked against the schema at all): the project's
    own example fails it (as the body the page's request editor fills in), and the call goes on to the session (no
    credentials here)."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    (d / "playground.json").write_text(json.dumps(SLOW_VIEW))
    r = run(offline, "invoke", "--dir", str(d), "--data", json.dumps(SLOW_VIEW["examples"][0]), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.stdout


@pytest.mark.parametrize("name", UNCHECKED_SCHEMAS)
def test_invoke_never_checks_a_body_against_the_apps_input_schema(offline, tmp_path, name):
    """Merge re-review N1, N2 (controller: drop the check; the app validates its own input). The project writes
    input_schema, and no jsonschema evaluation of it is left in gpubox: a nested $schema or a $ref to the
    metaschema can't bring the stock validator's regexes and uniqueItems back, and allOf x N can't make N copies of
    the body. The short body each would refuse goes on to the session (no credentials here)."""
    schema, body = UNCHECKED_SCHEMAS[name]
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    (d / "playground.json").write_text(json.dumps({"v": 1, "input_schema": schema}))
    r = run(offline, "invoke", "--dir", str(d), "--data", json.dumps(body), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.stdout


def test_ls_shows_a_project_s_app_dir_as_text_never_as_markup(gpubox_home, tmp_path):
    """Merge re-review N4: an app dir's name is the project's choice (an agent's init picks it; printable ASCII);
    gpubox ls prints it as it is, never as Rich markup (an OSC 8 link, concealed text)."""
    where = str(tmp_path / "x[link=https:evil.example]ok[/link][conceal]hidden[/conceal]")
    state.put_deployment("init-app-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": where})
    r = runner.invoke(app, ["ls"], env={"HOME": str(gpubox_home), "COLUMNS": "400"})  # no column cut short
    assert r.exit_code == 0 and where in r.stdout, r.stdout


def test_ls_shows_two_app_dirs_that_printable_would_merge_apart(gpubox_home, tmp_path):
    """Merge re-review 2, nit b: ls escapes its cells with shown(), which is injective: an app dir holding a real BEL
    and one whose name a project typed as the text \\u{0007} print differently."""
    real, typed = str(tmp_path / "a\x07"), str(tmp_path / "a\\u{0007}")
    state.put_deployment("init-app-0a1b2c", {"target": "sagemaker", "state": "initialized", "app_dir": real})
    state.put_deployment("init-app-1b2c3d", {"target": "sagemaker", "state": "initialized", "app_dir": typed})
    r = runner.invoke(app, ["ls"], env={"HOME": str(gpubox_home), "COLUMNS": "400"})
    rows = {x.split()[0]: x.split()[-1] for x in r.stdout.splitlines() if x.strip().startswith("init-app-")}
    assert rows["init-app-0a1b2c"] != rows["init-app-1b2c3d"], r.stdout
    assert rows["init-app-1b2c3d"].endswith("a\\\\u{0007}") and rows["init-app-0a1b2c"].endswith("a\\u{0007}"), rows


def test_the_plan_names_a_left_out_file_escaped_once(capsys, tmp_path):
    """Merge re-review N6: bundle.excluded_from escapes each path (escape.shown) and the plan prints it as it is: a
    non-ASCII name is shown once, as \\u{00E9}, never escaped twice."""
    from pathlib import PurePosixPath

    from gpubox.ship.bundle import excluded_from

    excluded = excluded_from([(PurePosixPath("caf\u00e9.pem"), False)])
    assert excluded == [{"path": "app/caf\\u{00E9}.pem", "pattern": "*.pem"}]
    Globals().say(*_plan_lines(public_view(sample_doc(excluded=excluded))))
    out = [x for x in capsys.readouterr().out.splitlines() if x.startswith("excluded")]
    assert out == [
        "excluded from the code bundle: app/caf\\u{00E9}.pem (matches *.pem); rename a file you need to include it"
    ]


def test_invoke_sends_the_apps_invoke_defaults(offline, tmp_path):
    """A non-JSON [invoke] content type: the body is sent as it is (cap only), with [invoke]'s CustomAttributes, and
    --route replaces them; bad headers in gpubox.toml stop it before any AWS call."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    cfg = load_app(d / APP_FILE)
    assert cfg.invoke is not None
    cfg.invoke = dataclasses.replace(cfg.invoke, content_type="text/plain", custom_attributes="a=1")
    rewrite_app(d, cfg)
    r = run(offline, "invoke", "--dir", str(d), "--data", "not json", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials"
    big = tmp_path / "big.txt"
    with big.open("wb") as fh:  # sparse: refused from its size (test_invoke_reads_at_most_the_cap_from_a_file)
        fh.truncate(MAX_BODY + 1)
    r = run(offline, "invoke", "--dir", str(d), "--file", str(big), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "body-too-large"
    r = run(offline, "invoke", "--dir", str(d), "--data", "x" * (MAX_BODY + 1), "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "body-too-large"
    r = run(offline, "invoke", "--dir", str(d), "--data", "x", "--route", "/" + "r" * 1100, "--json")
    assert r.exit_code == 15 and json.loads(r.stdout)["error"]["code"] == "bad-request"


def test_invoke_calls_what_is_deployed_when_gpubox_toml_is_mid_edit_and_says_why(offline, tmp_path):
    """M5: gpubox.toml broken while the next version is being written doesn't block a call to the deployed app. invoke
    uses what is left (here the generic defaults: no playground.json) and says why: on stderr, and with --json in the
    document's warnings (the error document here: the call reaches the missing credentials)."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    (d / APP_FILE).write_text("v = [broken\n")
    r = run(offline, "invoke", "-d", dep, "--data", "{}")
    assert r.exit_code == 10 and "no-credentials" in r.stderr, r.stderr
    warned = [ln for ln in r.stderr.splitlines() if ln.startswith("warning invoke-defaults: ")]
    assert len(warned) == 1 and str(d / APP_FILE) in warned[0] and "[invoke] defaults aren't used" in warned[0]
    r = run(offline, "invoke", "-d", dep, "--data", "{}", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials"
    assert "warning" not in r.stderr  # --json: one JSON document, no stray lines


def test_gated_commands_take_the_profile_from_config_only(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "stop", "--dir", str(d), "--profile", "other")
    assert r.exit_code == 2 and "--profile" in r.stderr


# ---- controller rulings for Task 11 ------------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["stop", "start", "down"])
def test_stop_start_and_down_plan_what_is_deployed_not_gpubox_toml(offline, tmp_path, command):
    """Ruling 1: gpubox.toml says a blank custom app, the ledger and plan.json say the hero is deployed. The plan is
    the deployed one, with the hash the approval's re-render (config_for) makes, and a broken gpubox.toml or a
    deleted app dir blocks none of them."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    want = targets.make_plan(command, targets.config_for(command, dep), UserConfig.load(), region="us-east-1")[
        "plan_hash"
    ]

    def needs_approval() -> dict:
        r = run(offline, command, "-d", dep, "--json")
        assert r.exit_code == 3, r.stdout
        last = lines_of(r.stdout)[-1]
        assert (last["phase"], last["status"], last["detail"]["plan_hash"]) == ("result", "needs-approval", want)
        return consent.PendingPlan(dep, want).load()["plan"]

    doc = needs_approval()
    assert (doc["model"], doc["template"], doc["instance_type"]) == (HERO, "gliner2", "ml.c6i.xlarge")
    (d / APP_FILE).write_text("deployment = [not toml\n")  # a malformed gpubox.toml
    needs_approval()
    shutil.rmtree(d)  # the app dir is gone
    needs_approval()


def test_the_same_plan_run_again_ends_a_dead_apply_of_it(offline, tmp_path):
    """Audit core.1: gpubox approve claims the plan, then dies with no follow running (SIGKILL: no terminal event, its
    record `applying`). The same command run again ends that apply (its one `failed interrupted`) and files the plan
    afresh, never handing back the dead claim, which nothing would end and nobody could approve."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    first = run(offline, "stop", "-d", dep, "--json")
    assert first.exit_code == 3, first.stdout
    h = lines_of(first.stdout)[-1]["detail"]["plan_hash"]
    with consent.ApplyLock(dep):  # the claim, then the kill: the lock goes with the process
        consent.PendingPlan(dep, h).begin_apply(via="approve")
    again = run(offline, "stop", "-d", dep, "--json")
    assert again.exit_code == 3, again.stdout
    assert consent.PendingPlan(dep, h).load()["status"] == "pending"
    failed = [e for e in read_events(state.events_path(dep)) if e["status"] == "failed"]
    assert [e["error"]["code"] for e in failed] == ["interrupted"]


def test_plan_and_deploy_refuse_a_copied_app_dir_before_any_network_call(gpubox_home, tmp_path):
    """Ruling 2: the CLI plans with the directory it found gpubox.toml in, so a copy of the app dir is refused
    (app-dir-moved) before the Hub or AWS: the bundle would hash the indexed copy's app/, not this one."""
    dep, d = blank(gpubox_home, tmp_path)
    copy = tmp_path / "copy"
    shutil.copytree(d, copy)
    p = run(gpubox_home, "plan", "--dir", str(copy), "--json")
    assert p.exit_code == 10
    doc = json.loads(p.stdout)
    validate_doc("plan", doc)
    assert (doc["deployment"], doc["error"]["code"]) == (dep, "app-dir-moved") and str(copy) in doc["error"]["cause"]
    r = run(gpubox_home, "deploy", "--dir", str(copy), "--json")
    assert r.exit_code == 10
    lines = lines_of(r.stdout)
    assert [(e["phase"], e["status"]) for e in lines] == [("plan", "started"), ("plan", "failed"), ("result", "failed")]
    assert lines[-1]["error"]["code"] == "app-dir-moved"
    assert run(gpubox_home, "plan", "--dir", str(d), "--json").exit_code == 10  # the indexed dir plans on
    assert json.loads(run(gpubox_home, "plan", "--dir", str(d), "--json").stdout)["error"]["code"] == "app-not-written"


def test_down_says_the_most_instances_its_bound_priced(capsys):
    """Task 17A (review R2-8, Minor 11 (d)): a receipt priced at more than one instance says so on down's cost line;
    one at one instance, or one from before receipts counted them, says what it said before."""
    dep = "my-app-0a1b2c"
    ep = {"resource_kind": "endpoint"}
    hour = [
        {**ep, "kind": "created", "ts": "2026-10-01T09:00:00.000Z"},
        {**ep, "kind": "deleted", "ts": "2026-10-01T10:00:00.000Z"},
    ]
    surged = receipt.compute(
        dep,
        [hour[0], {"kind": "setting", "key": "instance_ceiling", "value": 2}, hour[1]],
        PRICE,
        instance_type="ml.c6i.xlarge",
    )
    split = receipt.compute(
        dep,
        [
            hour[0],
            {"kind": "setting", "key": "instance_ceiling", "value": 2, "ts": "2026-10-01T09:00:01.000Z"},
            {"kind": "setting", "key": "instance_base", "value": 1, "ts": "2026-10-01T09:00:01.000Z"},
            {"kind": "setting", "key": "scale_hold", "value": "held-update", "ts": "2026-10-01T09:30:00.000Z"},
            hour[1],
        ],
        PRICE,
        instance_type="ml.c6i.xlarge",
    )
    for rec, words in (
        (surged, "(upper bound, 1.0 endpoint hours priced at most 2 instances (a ceiling))."),
        (split, "(upper bound, 1.0 endpoint hours, plus 1 more for the 0.5 hours an update could run)."),
        (receipt.compute(dep, hour, PRICE, instance_type="ml.c6i.xlarge"), "(upper bound, 1.0 endpoint hours)."),
        ({k: v for k, v in surged.items() if k != "instances"}, "(upper bound, 1.0 endpoint hours)."),  # pre-17A
    ):
        _done(Globals(), SageMakerView(), {"command": "down", "deployment": dep, "receipt": rec})
        assert capsys.readouterr().out.splitlines()[0].endswith(words), rec


def test_down_prints_the_lineage_warning_once_on_one_line(capsys):
    """Ruling 3: SageMaker's lineage entities are one receipt warning with a count, printed as one line (no wrap)."""
    dep = "my-app-0a1b2c"
    warning = lineage_warning(12)
    rec = receipt.compute(
        dep,
        [],
        PRICE,
        instance_type="ml.c6i.xlarge",
        deleted=[{"kind": "endpoint", "name": f"gpubox-{dep}"}],
        warnings=[warning],
    )
    _done(Globals(), SageMakerView(), {"command": "down", "deployment": dep, "receipt": rec})
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"{dep} is down: 1 removed, 0 kept (shared), 0 left.")
    assert [x for x in out if "lineage" in x] == [f"warning sagemaker-lineage: {warning['message']}"]


def test_the_plan_output_lists_the_files_the_bundle_left_out(capsys):
    excluded = [{"path": "app/id_utils.py", "pattern": "id_*"}, {"path": "app/.git/", "pattern": ".git"}]
    Globals().say(*_plan_lines(public_view(sample_doc(excluded=excluded))))
    Globals().say(*_plan_lines(public_view(sample_doc())))
    out = capsys.readouterr().out.splitlines()
    expected = (
        "excluded from the code bundle: app/id_utils.py (matches id_*), app/.git/ (matches .git); "
        "rename a file you need to include it"
    )
    assert [x for x in out if "excluded" in x] == [expected]
    # Task 17 re-review N-2: past its cap the list ends with how many more there are, which matches no pattern
    Globals().say(
        *_plan_lines(public_view(sample_doc(excluded=[*excluded, {"path": "(3 more not shown)", "pattern": ""}]))),
    )
    (more,) = [x for x in capsys.readouterr().out.splitlines() if "excluded" in x]
    assert more.endswith("app/.git/ (matches .git), (3 more not shown); rename a file you need to include it"), more


def test_the_plan_text_prints_only_printable_ascii_whatever_a_plan_carries(capsys):
    """C1, defence in depth: gpubox plan's text escapes every field it prints (escape.shown), so a plant in the smoke
    headers, a warning, a name or a left-out file's path never reaches the terminal (Rich drops a CR, but passes ESC,
    OSC 52, bidi overrides and C1 controls through)."""
    plant = "".join(PLANTS.values())
    smoke = {"content_type": f"application/json{plant}", "custom_attributes": f"route={plant}", "body_base64": ""}
    excluded = [{"path": f"app/id{plant}.py", "pattern": f"id_*{plant}"}]
    doc = public_view(sample_doc(smoke=smoke, excluded=excluded, warnings=[{"code": f"c{plant}", "message": plant}]))
    doc.update(
        deployment=f"dep{plant}",
        target=f"sagemaker{plant}",
        instance_type=f"ml.c7i.xlarge{plant}",
        price_per_hour={"usd": f"0.2{plant}", "source": "s", "as_of": "d"},
        resources=[{"action": f"create{plant}", "kind": f"endpoint{plant}", "name": f"gpubox-x{plant}"}],
        plan_hash=f"{plant}{'0' * 64}",
    )
    Globals().say(*_plan_lines(doc))
    out = capsys.readouterr().out
    assert printable(out) and plant not in out, out
    assert len(out.splitlines()) == 5  # the header, the one resource, the smoke, the warning and the left-out files


def test_plans_and_a_stop_say_when_billing_stops(capsys):
    """Ruling 8: the measured idle tail in the plan output and the consent card, and the stop result's
    instance_release_s: when the instance, and its billing, goes."""
    deploy_doc, stop_doc = ({**sample_doc(command=c), "idle_tail": IDLE_TAIL_CPU} for c in ("deploy", "stop"))
    deploy, stop = public_view(deploy_doc), public_view(stop_doc)
    Globals().say(*_plan_lines(deploy))
    Globals().say(*_plan_lines(stop))
    Globals().say(*_plan_lines(public_view(sample_doc(command="down"))))  # "unknown": no line
    out = capsys.readouterr().out.splitlines()
    assert [x for x in out if "min" in x] == [
        # counted from when the deploy is done (human, 2026-10-17: a serving deploy holds its copy until then)
        (
            f"idle tail: with no calls, billing stops {IDLE_TAIL_CPU['to_zero_instances_s'] / 60:.0f} min after "
            f"the deploy is done (the copy goes at {IDLE_TAIL_CPU['to_zero_copies_s'] / 60:.0f} min, then its "
            "instance)"
        ),
        (
            f"billing stops: the copy goes now, and its instance about "
            f"{(IDLE_TAIL_CPU['to_zero_instances_s'] - IDLE_TAIL_CPU['to_zero_copies_s']) / 60:.0f} min later "
            "(managed instance scaling)"
        ),
    ]

    def card(doc: dict) -> str:
        lines, recap = card_view.card_lines(doc, None)
        return "\n".join([*lines, recap])

    to_instances_min = IDLE_TAIL_CPU["to_zero_instances_s"] / 60
    after_copies_min = (IDLE_TAIL_CPU["to_zero_instances_s"] - IDLE_TAIL_CPU["to_zero_copies_s"]) / 60
    assert f"{to_instances_min:.0f} min" in card(deploy_doc) and f"{after_copies_min:.0f} min" in card(stop_doc)
    assert " min" not in card(sample_doc())  # no tail, no minutes
    dep = "my-app-0a1b2c"
    for command, tail in (("stop", IDLE_TAIL_CPU), ("start", IDLE_TAIL_CPU), ("start", "unknown")):
        _done(
            Globals(),
            SageMakerView(),
            lifecycle.outcome({"command": command, "deployment": dep, "idle_tail": tail}, 9.0),
        )
    assert capsys.readouterr().out.splitlines() == [
        f"{dep}: stop done; 0 copies now.",
        f"billing stops: its instance goes in about {after_copies_min:.0f} min (managed instance scaling)",
        f"{dep}: start done; 1 copy now.",
        # counted from when the start is done (human, 2026-10-17: a serving start holds its copy until then)
        (
            f"idle tail: with no calls, billing stops {to_instances_min:.0f} min after the start is done (the copy "
            f"goes at {IDLE_TAIL_CPU['to_zero_copies_s'] / 60:.0f} min, then its instance)"
        ),
        f"{dep}: start done; 1 copy now.",
    ]


def test_invoke_without_a_terminal_goes_on_to_the_session(offline, tmp_path):
    """R9: one role and no second factor, so nothing stops a non-TTY invoke before its AWS session (which has no
    credentials offline)."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    r = run(offline, "invoke", "--dir", str(d), "--data", GLINER2_BODY, "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials"


def test_an_apply_failure_ends_with_one_terminal_event_and_one_traceback_id(gpubox_home, capsys):
    dep = "my-app-0a1b2c"
    em = Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)
    carried = GpuboxError("capacity", "placement", "no capacity")
    carried.emitted = True  # a phase event carries it already
    end_failed(em, "ready", carried)
    fresh = GpuboxError("preflight", "wrong-plan", "teardown got a deploy plan")
    end_failed(em, "receipt", fresh)
    bug = RuntimeError("boom")
    end_failed(em, "stop", bug)
    end_failed(em, "stop", bug)  # once per failure, however often it's reported
    ctrl_c = KeyboardInterrupt()
    end_failed(em, "smoke", ctrl_c)
    end_failed(em, "plan", ValueError("a bug while planning"), {"command": "deploy"})  # plan's detail keeps command
    end_failed(em, "plan", KeyboardInterrupt(), {"command": "deploy"})
    events = read_events(state.events_path(dep))
    assert [(e["phase"], e["status"], e["error"]["code"]) for e in events] == [
        ("receipt", "failed", "wrong-plan"),
        ("stop", "failed", "internal-error"),
        ("smoke", "failed", "interrupted"),
        ("plan", "failed", "internal-error"),
        ("plan", "failed", "interrupted"),
    ]
    assert events[3]["detail"]["command"] == "deploy" and "traceback_id" in events[3]["detail"]
    # Item 4: the interrupted text says what the interrupted step leaves behind.
    assert events[2]["error"]["cause"] == interrupted("smoke")["cause"] == "the apply was interrupted"
    assert "nothing was created" in events[4]["error"]["cause"]
    assert "nothing was applied" in interrupted("before-approval")["cause"]
    assert "gpubox down" in interrupted("receipt")["fix"]
    tb_id = internal(bug)[0]  # the ID end_failed made for it
    assert fresh.emitted and events[1]["detail"]["traceback_id"] == tb_id
    with pytest.raises(typer.Exit) as raised, handle(Globals(json_out=True), "stop") as r:
        r.deployment = dep
        raise bug
    out = capsys.readouterr()
    result = json.loads(out.out.splitlines()[-1])
    assert raised.value.exit_code == 1 and tb_id in result["error"]["fix"]
    assert f"internal error {tb_id}" in out.err  # the ID in the event is the one on stderr
    # Item 3: Ctrl-C ends a mutating command's --json output with a result line (its terminal event's error).
    with pytest.raises(typer.Exit) as raised, handle(Globals(json_out=True), "stop") as r:
        r.deployment = dep
        raise ctrl_c
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert raised.value.exit_code == 1
    assert (result["phase"], result["status"], result["error"]) == ("result", "failed", events[2]["error"])
    with pytest.raises(KeyboardInterrupt), handle(Globals(json_out=True), "status"):  # read-only: as it was
        raise KeyboardInterrupt


def test_deploy_of_a_model_reuses_the_app_dir_init_wrote(gpubox_home, tmp_path, monkeypatch):
    """`deploy <model-id>` re-run (after needs-approval) plans the app dir `init <model-id>` wrote, not a second one."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "fastino--gliner2-base-v1"
    r = run(gpubox_home, "init", "--blank", "--dir", str(d), "--json")
    dep = json.loads(r.stdout)["deployment"]
    cfg = load_app(d / APP_FILE)
    cfg.model, cfg.revision = HERO, "main"  # what `init fastino/gliner2-base-v1` writes, without the Hub
    rewrite_app(d, cfg)
    r = run(gpubox_home, "deploy", HERO, "--instance-type", "ml.inf2.xlarge", "--json")  # a type the catalog leaves out
    assert r.exit_code == 10
    last = lines_of(r.stdout)[-1]
    assert (last["deployment"], last["error"]["code"]) == (dep, "instance-not-allowed")
    assert sorted(state.load_index()["deployments"]) == [dep]


def test_logs_before_any_deploy_is_not_deployed(gpubox_home, tmp_path):
    _, d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "logs", "--dir", str(d), "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "not-deployed"


@pytest.mark.parametrize("command", ["status", "logs"])
def test_read_only_commands_read_with_the_profile_given(offline, tmp_path, command):
    """--profile reaches the AWS session: a profile that isn't configured stops locally as no-profile."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    r = run(offline, command, "-d", dep, "--profile", "nosuch", "--json")
    assert r.exit_code == 10, r.stdout
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "no-profile" and "nosuch" in err["cause"]


def test_bootstrap_checks_the_region_before_any_aws_call(gpubox_home):
    for sub in ("print", "status"):
        r = run(gpubox_home, "bootstrap", sub, "--region", "mars-north-1", "--json")
        assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "region-unsupported"
    r = run(gpubox_home, "bootstrap", "print", "--eks", "--json")  # an EKS deployment's: there is none
    assert r.exit_code == 2 and json.loads(r.stdout)["error"]["code"] == "bad-arguments"


# ---- a gated run's edges (R10: it never prompts, on a TTY or not; test_consent_tty runs one on a real pty) -------


# A gpubox run that gets a real signal as one event is written: in the gap between that step and the next one, where
# no prompt waits. `python -c GAP_CHILD <phase> <status> <signal> <gpubox args...>`.
GAP_CHILD = """
import signal, sys
from gpubox import cli
from gpubox.events import Emitter

phase, status, sig = sys.argv[1], sys.argv[2], signal.Signals(int(sys.argv[3]))
emit = Emitter.emit


def emit_then_signal(self, *args, **kwargs):
    e = emit(self, *args, **kwargs)
    if (e["phase"], e["status"]) == (phase, status):
        signal.raise_signal(sig)  # handled as this call returns: after the event, before the run's next step
    return e


Emitter.emit = emit_then_signal
sys.argv = ["gpubox", *sys.argv[4:]]
cli.main()
"""


@pytest.mark.parametrize(
    ("after", "want"),
    [
        (("plan", "started"), [("plan", "started"), ("plan", "failed")]),
        (("plan", "succeeded"), [("plan", "started"), ("plan", "succeeded"), ("consent", "failed")]),
        (("consent", "needs-approval"), [("plan", "started"), ("plan", "succeeded"), ("consent", "needs-approval")]),
    ],
    ids=["after-plan-started", "after-plan-succeeded", "after-needs-approval"],
)
def test_a_signal_at_the_edges_of_a_gated_run(offline, tmp_path, after, want):
    """Task 11 (the flakes report's open gaps): _gated's one try over the whole run. A SIGTERM right after `plan
    started`, before the plan step's own handler, ends the plan step. One right after `plan succeeded` ends the
    consent step in words that name no prompt and no approval (none is shown: R10). One right after
    `needs-approval` adds nothing: that line is the run's outcome, and the pending plan still waits for the person, so
    a follow from it keeps waiting."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    r = subprocess.run(
        [sys.executable, "-c", GAP_CHILD, *after, str(int(signal.SIGTERM)), "stop", "-d", dep, "--json"],
        cwd=REPO,
        env={**os.environ, "HOME": str(offline)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
    )
    assert r.returncode == 1, r.stderr
    events = read_events(state.events_path(dep))
    assert [(e["phase"], e["status"]) for e in events] == want, events
    if want[-1] == ("plan", "failed"):
        assert "the plan step was interrupted" in events[-1]["error"]["cause"]
    elif want[-1] == ("consent", "failed"):
        err = events[-1]["error"]
        assert (
            err["cause"]
            == "the run was interrupted before the apply, with the plan not yet approved; nothing was applied"
        )
        assert err["fix"] == "run the command again" and "prompt" not in err["cause"]
    else:
        assert [p["status"] for p in consent.list_pending()] == ["pending"]
    consent.ApplyLock(dep).acquire().release()


def test_invoke_file_inside_the_project_is_read_as_the_invoke_example_is(offline, tmp_path):
    """Main-sec review M3: --file inside the project (the app dir the command resolved, the git work tree around it,
    or a recorded one) is read as the [invoke] example is: no link on the way or at the file (one could send a file
    of the person's to the project's app), a regular file with one link, never a FIFO (refused at once). Each is
    refused before any AWS call; a plain file there reaches the session (no credentials here). The FIFO case runs as
    its own process with a timeout, so a read that blocks fails instead of hanging."""
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    victim = tmp_path / "victim.json"
    victim.write_text('{"the person": "s own file"}')
    ex = d / "examples"
    ex.mkdir(exist_ok=True)
    (ex / "link.json").symlink_to(victim)
    os.link(victim, ex / "hard.json")
    (d / "elsewhere").symlink_to(tmp_path)
    (ex / "plain.json").write_text("{}")
    (d / "shut").mkdir()
    (d / "shut" / "x.json").write_text("{}")
    (d / "shut").chmod(0o100)  # searchable, so the file is there, but the no-follow walk can't open the folder
    try:
        r = run(offline, "invoke", "--dir", str(d), "--file", str(d / "shut" / "x.json"), "--json")
    finally:
        (d / "shut").chmod(0o700)
    assert r.exit_code == 2 and "can't read --file" in r.stderr, (r.stdout, r.stderr)  # a usage error, as before
    for path, code in [
        (ex / "link.json", "bundle-symlink"),
        (d / "elsewhere" / "victim.json", "bundle-symlink"),  # a link on the way
        (ex / "hard.json", "hardlinked-file"),
        (ex / "plain.json", "no-credentials"),
    ]:
        r = run(offline, "invoke", "--dir", str(d), "--file", str(path), "--json")
        assert json.loads(r.stdout)["error"]["code"] == code, (path, r.stdout)
    os.mkfifo(ex / "fifo.json")
    argv = [sys.executable, "-m", "gpubox", "invoke", "--dir", str(d), "--file", str(ex / "fifo.json"), "--json"]
    t0 = time.monotonic()
    try:
        p = subprocess.run(argv, env={**os.environ, "HOME": str(offline)}, capture_output=True, timeout=20, check=False)
    except subprocess.TimeoutExpired:
        pytest.fail("--file blocked on a FIFO in the project")
    assert json.loads(p.stdout)["error"]["code"] == "not-regular-file" and time.monotonic() - t0 < 15, p.stdout


def test_invoke_file_in_the_project_over_the_cap_or_gone_is_refused_unread(offline, tmp_path):
    """Main-sec review M3 (main's invoke.output.read_in_project): a --file in the project over MAX_BODY is
    body-too-large (exit 15), as it is outside a project, from its size alone (a sparse file: nothing is read); one
    gone since click checked it is a usage error."""
    from gpubox.errors import UsageError
    from gpubox.invoke.output import read_in_project

    dep, d = blank(offline, tmp_path)
    deployed(dep)
    big = d / "big.json"
    with big.open("wb") as fh:
        fh.truncate(MAX_BODY + 1)
    assert big.stat().st_blocks == 0
    r = run(offline, "invoke", "--dir", str(d), "--file", str(big), "--json")
    err = json.loads(r.stdout)["error"]
    assert (r.exit_code, err["code"], str(MAX_BODY) in err["cause"]) == (15, "body-too-large", True), r.stdout
    with pytest.raises(UsageError):
        read_in_project(d / "gone.json", d, cap=MAX_BODY)


def _bytes_read() -> int:
    """This process's bytes read so far, by every read call (Linux's /proc/self/io rchar)."""
    return int(
        next(
            line for line in Path("/proc/self/io").read_text(encoding="ascii").splitlines() if line.startswith("rchar:")
        )[6:]
    )


def test_invoke_reads_at_most_the_cap_from_a_file(offline, tmp_path):
    """Item 5: --file reads at most MAX_BODY + 1 bytes, so an endless file (/dev/zero) stops at once. A regular file
    over the cap is refused from its size, unread (sparse here: nothing like 6 MiB is written or read, nit d)."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    big = tmp_path / "big.json"
    with big.open("wb") as fh:
        fh.truncate(MAX_BODY + 1)
    for path in ("/dev/zero", str(big)):
        before = _bytes_read()
        r = run(offline, "invoke", "-d", dep, "--file", path, "--json")
        assert r.exit_code == 15, r.stdout
        err = json.loads(r.stdout)["error"]
        assert err["code"] == "body-too-large" and str(MAX_BODY) in err["cause"]
        if path == str(big):
            assert _bytes_read() - before < 2**20, "the file over the cap was read"


def test_a_json_reply_is_pretty_printed_only_while_small_and_shallow(capsys):
    """Main-sec review I3: indent's output grows with the reply's size times its depth (2 x depth**2 for nested
    brackets), so a JSON reply is pretty-printed only within PRETTY_MAX_BYTES and PRETTY_MAX_DEPTH, and printed
    compact past either: the real _print_reply, with its bounds lowered for small inputs (no blow-up is measured)."""
    from gpubox.cli.invoke import PRETTY_MAX_DEPTH
    from gpubox.invoke.reply import Reply

    def shown(body: bytes, **bounds) -> str:
        _print_reply(Globals(), "d", Reply(200, body, "application/json"), **bounds)
        return capsys.readouterr().out

    deep, flat = b"[" * 50 + b"1" + b"]" * 50, json.dumps({"k": list(range(40))}).encode()
    assert PRETTY_MAX_DEPTH < 50 and shown(deep) == deep.decode() + "\n"  # the default depth bound: compact
    assert shown(b"[[[1]]]", pretty_max_depth=2) == "[[[1]]]\n"  # one level over a lowered bound: compact
    assert shown(b"[[[1]]]", pretty_max_depth=3).count("\n") == 7  # within it: indented, one value a line
    assert shown(flat, pretty_max_bytes=len(flat) - 1) == flat.decode().replace(", ", ",").replace(": ", ":") + "\n"
    assert shown(flat).count("\n") > 40  # small and shallow: indented


def test_invoke_prints_json_replies_as_they_are_and_others_as_base64_under_json(capsysbinary):
    """Item 5: under --json every reply is one `invoke` document; a non-JSON one (an image, audio, a mislabelled
    body) goes in as base64 with its content type, never raw on stdout."""
    dep = "my-app-0a1b2c"
    png = Reply(200, b"\x89PNG\r\n\x1a\n\x00\xff", "image/png")
    _print_reply(Globals(json_out=True), dep, png)
    doc = json.loads(capsysbinary.readouterr().out)
    validate_doc("invoke", doc)
    assert (doc["content_type"], base64.b64decode(doc["body_base64"])) == ("image/png", png.body) and "body" not in doc
    _print_reply(Globals(), dep, png)
    assert capsysbinary.readouterr().out == png.body  # without --json: the bytes as they came
    _print_reply(Globals(json_out=True), dep, Reply(200, b'{"entities": []}', "application/json"))
    doc = json.loads(capsysbinary.readouterr().out)
    validate_doc("invoke", doc)
    assert doc["body"] == {"entities": []} and "body_base64" not in doc
    _print_reply(Globals(json_out=True), dep, Reply(200, b"not json", "application/json"))  # mislabelled
    assert base64.b64decode(json.loads(capsysbinary.readouterr().out)["body_base64"]) == b"not json"


def test_invoke_uses_the_deployed_state_and_refuses_locally_when_it_cannot_succeed(offline, tmp_path):
    """Item 6: invoke's account comes from what is deployed, and it refuses before any AWS session when it can't
    succeed: never deployed, taken down, or no account to pin. Its defaults come from the app dir ([invoke], then the
    app's own playground.json); with the app dir gone they are the generic ones, and the call still goes."""
    dep, d = blank(offline, tmp_path)

    def invoke(body=GLINER2_BODY):
        r = run(offline, "invoke", "-d", dep, "--data", body, "--json")
        return r.exit_code, json.loads(r.stdout)["error"]["code"]

    assert invoke() == (10, "not-deployed")
    deployed(dep)
    use_gliner2_fixture(d)
    assert invoke("{}") == (10, "no-credentials")  # the app's own input_schema is the app's to check (N1, N2)
    shutil.rmtree(d)
    assert invoke("{}") == (10, "no-credentials")  # no app dir: generic defaults
    assert invoke() == (10, "no-credentials")  # past every local check: the AWS session is next (and fails here)
    entry = state.get_deployment(dep) or {}
    entry.pop("account")
    state.put_deployment(dep, entry)
    assert invoke() == (10, "unpinned")
    state.update_deployment(dep, account="123456789012", state="deleted")
    assert invoke() == (10, "not-deployed")


def _events_file(dep: str, n: int) -> None:
    line = json.dumps(Emitter(dep, path=None, json_out=False, echo=False).emit("plan", "started", {"command": "stop"}))
    state.events_path(dep).write_text((line + "\n") * n)


def test_a_reader_that_goes_away_ends_a_read_only_command_quietly(offline, tmp_path):
    """Item 10: `gpubox events --json | head -1` (or logs --follow): the closed pipe ends gpubox quietly, exit 0,
    with nothing on stderr."""
    dep, _ = blank(offline, tmp_path)
    _events_file(dep, 3000)  # more --json than a pipe holds, so a write meets the closed pipe
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "events", "-d", dep, "--json"],
        cwd=REPO,
        env={**os.environ, "HOME": str(offline)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p.stdout is not None and p.stderr is not None
    assert json.loads(p.stdout.readline())["phase"] == "plan"
    p.stdout.close()
    err = p.stderr.read()
    assert p.wait(60) == 0 and err == b""


def test_a_gated_command_goes_on_when_its_reader_goes_away(offline, tmp_path):
    """Item 10: a mutating command whose stdout reader is gone keeps going (events.ndjson stays the record), rather
    than stopping mid-way on a broken pipe: here the plan still ends as a pending plan, exit 3."""
    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "stop", "-d", dep, "--json"],
        cwd=REPO,
        env={**os.environ, "HOME": str(offline)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert p.stdout is not None and p.stderr is not None
    p.stdout.close()  # gone before gpubox writes its first line
    err = p.stderr.read()
    assert p.wait(60) == 3, err.decode(errors="replace")
    assert b"Traceback" not in err and b"Exception ignored" not in err
    assert [(e["phase"], e["status"]) for e in read_events(state.events_path(dep))] == [
        ("plan", "started"),
        ("plan", "succeeded"),
        ("consent", "needs-approval"),
    ]
    assert len(consent.list_pending()) == 1


def test_ui_links_only_deployments_that_can_serve():
    """Item 12: no playground link for a deployment that can't serve (failed, half or fully taken down, never
    deployed), nor for a target the UI can't call yet. A Bedrock deployment's page calls Converse (M2a), an EKS one
    its port-forward (M4b Task 6)."""
    states = ["serving", "scaled-to-zero", "waking", "updating", "creating", "deploying", "failed", "down-incomplete"]
    states += ["deleted", "initialized", "not-deployed"]
    idx = {"v": 1, "deployments": {f"{s}-0a1b2c": {"target": "sagemaker", "state": s} for s in states}}
    idx["deployments"]["eks-app-0a1b2c"] = {"target": "eks", "state": "serving"}
    idx["deployments"]["bedrock-app-0a1b2c"] = {"target": "bedrock", "state": "serving"}
    idx["deployments"]["bedrock-gone-0a1b2c"] = {"target": "bedrock", "state": "deleted"}
    can = sorted(["bedrock-app-0a1b2c", "eks-app-0a1b2c", *(f"{s}-0a1b2c" for s in states[:6])])
    assert _playground_links(idx, "http://127.0.0.1:8123") == [
        f"playground for {d}: http://127.0.0.1:8123/d/{d}/playground" for d in can
    ]


@pytest.mark.parametrize("route", ["/a,b", "/a;x=1", "/a/../b"])
def test_invoke_refuses_a_bad_playground_route_before_any_aws_call(offline, tmp_path, route):
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    (d / "playground.json").write_text(json.dumps({"v": 1, "route": route}))
    r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--json")
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "bad-config" and "route" in err["cause"] and "playground.json" in err["fix"]


def test_invoke_route_flag_refuses_a_path_that_could_mean_another(offline, tmp_path):
    dep, d = blank(offline, tmp_path)
    deployed(dep)
    r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--route", "/a/../b", "--json")
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "bad-request" and "--route" in err["fix"]


def _chat_contract(dep: str) -> dict:
    from gpubox.contracts import catalog

    return catalog.load().contract("chat", "vllm", deployment=dep, models=(dep,)).to_dict()


def test_invoke_refuses_a_route_outside_the_deployed_contract(offline, tmp_path):
    """Review Focus 5: what is deployed decides the route. A deployed chat contract and --route /v1/embeddings (or
    vLLM's own /metrics, R60): unknown-route, exit 15, with the deployed routes listed, before any AWS call (there are
    no credentials here: a call would have stopped at no-credentials instead)."""
    dep, d = blank(offline, tmp_path)
    deployed(dep, contract=_chat_contract(dep))
    for route in ("/v1/embeddings", "/metrics"):
        r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--route", route, "--json")
        err = json.loads(r.stdout)["error"]
        assert (r.exit_code, err["code"]) == (15, "unknown-route"), r.stdout
        assert (
            err["cause"]
            == f"{route} isn't a route of what is deployed; its routes: /v1/chat/completions, /v1/completions"
        )
    r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--route", "/v1/chat/completions", "--json")
    assert (r.exit_code, json.loads(r.stdout)["error"]["code"]) == (10, "no-credentials")  # a deployed route goes on


def test_invoke_refuses_custom_attributes_the_route_readers_read_apart(offline, tmp_path):
    """I2: [invoke] custom_attributes that AWS's vLLM reader (route= anywhere) and gpubox's (route= at a token) would
    read as different routes is bad-request before any AWS call, with no --route: else `xroute=/metrics` would reach
    vLLM's /metrics past the deployed contract (R60)."""
    dep, d = blank(offline, tmp_path)
    deployed(dep, contract=_chat_contract(dep))
    cfg = load_app(d / APP_FILE)
    assert cfg.invoke is not None
    for attrs, code, exit_code in (
        ("xroute=/metrics", "bad-request", 15),
        ("xroute=/metrics,route=/v1/chat/completions", "bad-request", 15),
        ("trace=1,route=/v1/chat/completions", "no-credentials", 10),  # one route=, at a token: it goes on
    ):
        cfg.invoke = dataclasses.replace(cfg.invoke, custom_attributes=attrs)
        rewrite_app(d, cfg)
        r = run(offline, "invoke", "--dir", str(d), "--data", "{}", "--json")
        assert (r.exit_code, json.loads(r.stdout)["error"]["code"]) == (exit_code, code), (attrs, r.stdout)


CALL_ID = "gbx-0123456789abcdef"


def _access_log(home: Path, *calls: dict, name: str = "proxy-access.log") -> None:
    """gpubox ui's access log as UiServer writes it: one JSON line per /r/ call."""
    root = home / ".gpubox"
    root.mkdir(mode=0o700, exist_ok=True)
    (root / name).write_text("".join(json.dumps(c) + "\n" for c in calls))


def test_logs_request_id_finds_the_call_and_its_window(offline, tmp_path):
    """gpubox logs --request-id reads gpubox ui's access log for the call (its deployment and time), says what it was,
    then reads that deployment's CloudWatch lines from 5 s before the call to 5 s after it ended. The read itself is T2
    (Task 12): here it stops at the missing credentials, after the call is printed. An ID that isn't one, isn't in
    the log, or names another deployment than -d stops before any AWS call."""
    from datetime import datetime, timezone

    from gpubox.events import now_ts

    dep, _ = blank(offline, tmp_path)
    deployed(dep)
    call = {
        "t": 1791974887.392,
        "deployment": dep,
        "route": "/v1/chat/completions",
        "request_id": CALL_ID,
        "status": 502,
        "ms": 1500,
        "bytes_in": 2,
        "bytes_out": 232,
    }
    _access_log(offline, {**call, "request_id": "gbx-ffffffffffffffff", "deployment": "other-app-000000"}, call)

    def ts(t: float) -> str:
        return now_ts(datetime.fromtimestamp(t, tz=timezone.utc))

    r = run(offline, "logs", "--request-id", CALL_ID, "--json")
    first, last = (json.loads(x) for x in r.stdout.splitlines())
    assert first == {
        "v": 1,
        "request_id": CALL_ID,
        "deployment": dep,
        "route": "/v1/chat/completions",
        "status": 502,
        "ms": 1500,
        "at": ts(call["t"]),
        "from": ts(call["t"] - 1.5 - 5),
        "to": ts(call["t"] + 5),
    }
    assert (r.exit_code, last["deployment"], last["error"]["code"]) == (10, dep, "no-credentials")
    plain = run(offline, "logs", "--request-id", CALL_ID, "-d", dep)
    assert plain.exit_code == 10 and plain.stdout == ""
    assert f"{CALL_ID}: /v1/chat/completions on {dep} answered 502 in 1500 ms at {ts(call['t'])}" in plain.stderr
    _access_log(offline, call, name="proxy-access.log.2")  # rotated away: still found, newest file first
    _access_log(offline)
    assert run(offline, "logs", "--request-id", CALL_ID, "--json").exit_code == 10
    for args, want in (
        (("--request-id", "gbx-1111111111111111"), 10),  # not in the log
        (("--request-id", "gbx-nope"), 2),  # not an ID gpubox makes: never searched for
        (("--request-id", CALL_ID, "--follow"), 2),
        (("--request-id", CALL_ID, "--since", "1h"), 2),
        (("--request-id", CALL_ID, "-d", "other-app-000000"), 2),
    ):
        r = run(offline, "logs", *args, "--json")
        assert r.exit_code == want, (args, r.stdout, r.stderr)
    r = run(offline, "logs", "--request-id", "gbx-1111111111111111", "--json")
    assert json.loads(r.stdout)["error"]["code"] == "unknown-request-id"


def test_a_call_whose_line_names_no_deployment_id_is_not_followed(offline):
    _access_log(offline, {"t": 1.0, "deployment": "../x", "route": "/", "request_id": CALL_ID, "status": 404, "ms": 0})
    r = run(offline, "logs", "--request-id", CALL_ID, "--json")
    assert (r.exit_code, json.loads(r.stdout)["error"]["code"]) == (10, "unknown-request-id")


def test_logs_request_id_marks_the_lines_that_hold_the_id(capsys):
    """A Ray app can log the InferenceId it receives (spike R: it reaches the container); the line that holds it gets
    a `*`, the others a space, and with --json carries_request_id. Plain gpubox logs marks nothing."""
    from gpubox.cli.observe import _print_log_entry

    entry = {"ts": "2026-10-14T00:00:00.000Z", "source": "ic", "message": f"request {CALL_ID} done"}
    _print_log_entry(Globals(), entry, marked=True)
    _print_log_entry(Globals(), {**entry, "message": "other"}, marked=False)
    _print_log_entry(Globals(), entry)
    assert capsys.readouterr().out.splitlines() == [
        f"* 2026-10-14T00:00:00.000Z  ic       request {CALL_ID} done",
        "  2026-10-14T00:00:00.000Z  ic       other",
        f"2026-10-14T00:00:00.000Z  ic       request {CALL_ID} done",
    ]
    _print_log_entry(Globals(json_out=True), entry, marked=True)
    assert json.loads(capsys.readouterr().out)["carries_request_id"] is True


def test_ui_links_print_an_index_key_escaped():
    """Review S5: index.json sits in ~/.gpubox, beside what an agent's gpubox writes, and gpubox ui prints its keys:
    one edited to hold a terminal control (OSC 52 here) prints escaped, in printable ASCII, as gpubox ls prints it."""
    from gpubox.escape import shown

    planted = "evil\x1b]52;c;cHduZWQ=\x07-0a1b2c"
    idx = {"v": 1, "deployments": {planted: {"target": "sagemaker", "state": "serving"}}}
    (line,) = _playground_links(idx, "http://127.0.0.1:8123")
    assert printable(line) and "\x1b" not in line and "\x07" not in line, line
    assert line == f"playground for {shown(planted)}: http://127.0.0.1:8123/d/{shown(planted)}/playground"


def test_plain_status_prints_its_state_line(capsys):
    """`gpubox status` without --json: the state line first, and no banner (P6 salvage: a stack of any version reads,
    with no boundary-off warning)."""
    from gpubox.targets.sagemaker import status

    dep = "chat-a1b2c3"
    head = {"v": 1, "deployment": dep, "target": "sagemaker", "state": "serving"}
    where = {"account": "123456789012", "region": "us-east-1"}
    doc = status.report(head, where, {"instance_type": "ml.c6i.xlarge"}, None, None, False)
    validate_doc("status", doc)
    _print_status(Globals(), doc)
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"{dep}: not-deployed, 0 of 0 copies")
    assert not any(x.startswith("warning") for x in out), out


def test_logs_print_each_line_in_text_and_json(capsys):
    """`gpubox logs` prints each line to stdout as logged, and with --json as a {v, ...} line."""
    line = {"ts": "2026-10-12T10:00:00.000Z", "source": "ic", "message": "hello"}
    _print_log_entry(Globals(), line)
    got = capsys.readouterr()
    assert got.err == "" and got.out.splitlines() == ["2026-10-12T10:00:00.000Z  ic       hello"]
    _print_log_entry(Globals(json_out=True), line)
    assert [json.loads(x) for x in capsys.readouterr().out.splitlines()] == [{"v": 1, **line}]

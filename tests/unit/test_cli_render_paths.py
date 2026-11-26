"""The CLI's pure renderers, in-process: what a finished deploy prints, that --json prints no summary line, and a JSON
reply pretty-printed for a terminal. Their CLI paths need a real deploy or invoke (integration/aws)."""

import json

import pytest

from gpubox.card import lines as card_text
from gpubox.cli.base import Globals
from gpubox.cli.invoke import _print_job, _print_reply
from gpubox.cli.lifecycle import _done
from gpubox.invoke.reply import Reply
from gpubox.targets.sagemaker.view import SageMakerView

DEP = "my-app-0a1b2c"


def test_a_finished_deploy_says_where_it_serves_and_what_to_try(capsys):
    _done(Globals(), SageMakerView(), {"command": "deploy", "deployment": DEP, "instance_type": "ml.c6i.xlarge"})
    want = (
        f"{DEP} is serving on ml.c6i.xlarge. Try: gpubox invoke -d {DEP} --data '<json>', or open gpubox ui. It "
        "scales to zero when idle; gpubox down removes it."
    )
    assert capsys.readouterr().out.splitlines() == [want]


@pytest.mark.parametrize(
    ("bounds", "words"),
    [
        ((1, 1), "the copy stays up and bills around the clock until `gpubox idle on` (scale to zero again) or "),
        ((2, 2), "2 copies stay up and bill around the clock until `gpubox stop`; gpubox down removes it."),
    ],
)
def test_a_finished_always_on_deploy_says_its_copies_stay_up(capsys, bounds, words):
    """Final review surface.1: warm, fixed and auto with min 1 or more keep copies up around the clock, so the line
    says so in the preset's words (phases.warm_note), never that it scales to zero."""
    from gpubox.targets.sagemaker import apply, render
    from tests.unit.test_sagemaker_render import inputs

    lo, hi = bounds
    reqs = render.deploy_requests(inputs(min_copies=lo, max_copies=hi))
    plan = {"deployment": DEP, "requests": reqs, "instance_type": "ml.c6i.xlarge", "price_per_hour": "unknown"}
    result = apply.outcome(plan, 1.0, [])  # the deploy's result carries the bounds
    assert (result["min_copies"], result["max_copies"], "warnings" in result) == (lo, hi, False)
    _done(Globals(), SageMakerView(), result)
    out = capsys.readouterr().out
    assert words in out and "scales to zero" not in out, out


@pytest.mark.parametrize(
    "result",
    [
        {"command": "deploy", "deployment": DEP, "instance_type": "ml.c6i.xlarge"},
        {"command": "stop", "deployment": DEP, "copies": 0},
    ],
)
def test_with_json_the_result_line_is_all_and_no_summary_is_printed(capsys, result):
    """With --json the Emitter's `result` line is the whole report: _done prints nothing next to it."""
    _done(Globals(json_out=True), SageMakerView(), result)
    out = capsys.readouterr()
    assert (out.out, out.err) == ("", "")


def test_a_json_reply_prints_indented_for_a_terminal(capsys):
    """Without --json, a JSON reply prints as indented JSON, non-ASCII text as it is (no \\u escapes)."""
    body = {"entities": [{"label": "person", "text": "Zoë", "score": 0.97}]}
    _print_reply(Globals(), DEP, Reply(200, json.dumps(body).encode(), "application/json; charset=utf-8"))
    out = capsys.readouterr().out
    assert out == json.dumps(body, indent=2, ensure_ascii=False) + "\n"
    assert "Zoë" in out


@pytest.mark.parametrize(
    ("task", "engine", "accelerator", "want"),
    [
        (
            "chat",
            "vllm",
            "gpu",
            (
                "Hint: task chat on vllm; plan picks a GPU instance (ml.g6.xlarge, $1.1267/h while a copy runs) "
                "for it. Set instance_type, or [scale] goal, in gpubox.toml to choose another."
            ),
        ),
        (
            None,
            "",
            "cpu",
            (
                "Hint: task unknown (the Hub gives this model no pipeline_tag) on Ray; plan picks a CPU instance "
                "(ml.c6i.xlarge, $0.204/h while a copy runs) for it. Set instance_type, or [scale] goal, in "
                "gpubox.toml to choose another."
            ),
        ),
    ],
)
def test_the_init_hint_names_the_task_the_type_plan_picks_and_its_rate(task, engine, accelerator, want):
    """I4 and I6: init's hint line, the engine init chose, the SageMaker type plan picks first for it and its static
    rate (Task 10: `engine`, "" when selection refused, reads "on Ray")."""
    from gpubox import instances
    from gpubox.scaffold.lines import hint

    assert hint({"task": task, "engine": engine, "accelerator": accelerator}) == want
    first = instances.picks(accelerator)[0]
    assert f"${instances.price(first, instances.HINT_REGION)['usd']}/h" in want


def test_now_ms_is_epoch_milliseconds_as_cloudwatch_logs_counts_them():
    """I6: the IC wait's log cursor starts at now_ms(), compared with CloudWatch Logs' creationTime."""
    import time

    from gpubox.targets.sagemaker.apply import now_ms

    before = int(time.time() * 1000)
    got = now_ms()
    assert isinstance(got, int) and before <= got <= int(time.time() * 1000)


def test_init_lists_the_files_plan_stages_for_load_to_read():
    """M8: init's `files` are ship.weights' selection: configs, tokenizers and one weights format, no exports."""
    from gpubox.scaffold.initializers import init_weight_names

    files = (
        ("config.json", 1),
        ("model.safetensors", 100),
        ("pytorch_model.bin", 90),
        ("onnx/model.onnx", 80),
        ("tokenizer.json", 2),
        ("README.md", 3),
    )
    got = init_weight_names(files)
    assert "model.safetensors" in got and "config.json" in got and "tokenizer.json" in got
    assert "pytorch_model.bin" not in got and "onnx/model.onnx" not in got


def test_the_plan_text_shows_the_smoke_summary_and_every_warning(capsys):
    """I4 and I5: `gpubox plan` prints the smoke request as its summary, never the body, and each warning."""
    from gpubox.cli.lifecycle import _plan_lines
    from tests.harness.helpers import HERO_SMOKE, sample_doc

    warnings = [
        {"code": "generic-app-on-gpu", "message": "text-generation runs as the Ray app"},
        {"code": "engine-pending", "message": "a production engine (vLLM) for this task lands next"},
    ]
    doc = {**sample_doc(smoke=HERO_SMOKE), "warnings": warnings}
    Globals().say(*_plan_lines(doc))
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(f"plan {doc['plan_hash'][:12]} for {doc['deployment']} (sagemaker, deploy): ")
    assert card_text.smoke_line(doc) in out and HERO_SMOKE["body_base64"] not in "\n".join(out)
    assert out[-2:] == [card_text.warning_line(w) for w in warnings]


def test_the_plan_text_shows_a_from_run_plans_gate_after_its_head_escaped(capsys):
    """M1c Task 12a: `gpubox plan` prints a deploy --from-run plan's eval gate (plan --json carries it) as gate.line
    says it, right after the head line, escaped (the metric name is the run's own); a plan without one prints none."""
    from gpubox import gate
    from gpubox.cli.lifecycle import _plan_lines
    from gpubox.escape import shown
    from tests.harness.helpers import sample_doc

    g = {
        "verdict": "failed",
        "job": "gpubox-r-0a0a0a-1234abcd",
        "metric": "f1\x1b[2J",
        "higher_is_better": True,
        "n": 60,
        "base": 0.5,
        "tuned": 0.51,
        "delta": 0.01,
        "lower": -0.02,
        "why": "the 95% lower bound -0.0200 <= +0.00",
    }
    Globals().say(*_plan_lines({**sample_doc(), "gate": g}))
    out = capsys.readouterr().out.splitlines()
    assert out[1] == f"  eval gate: {shown(gate.line(g))}" and "\x1b" not in out[1], out
    Globals().say(*_plan_lines(sample_doc()))
    assert "eval gate" not in capsys.readouterr().out


def test_a_body_from_neither_data_nor_file_is_a_usage_error():
    """invoke checks for exactly one of them first; _read_body refuses the case on its own too."""
    from gpubox.cli.invoke import _read_body
    from gpubox.errors import UsageError

    with pytest.raises(UsageError, match="exactly one of --data"):
        _read_body(None, None)
    assert _read_body("{}", None) == b"{}"


def test_an_invoke_warning_goes_into_the_json_document(capsys):
    """M5: with --json, a lenient read's warning rides in the invoke document; it stays one JSON line."""
    from gpubox.events import validate_doc

    warnings = [
        {"code": "invoke-defaults", "message": "gpubox.toml: not valid TOML, so its [invoke] defaults aren't used"}
    ]
    _print_reply(Globals(json_out=True), DEP, Reply(200, b'{"ok": true}', "application/json"), warnings)
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    doc = json.loads(out[0])
    validate_doc("invoke", doc)
    assert (doc["warnings"], doc["body"]) == (warnings, {"ok": True})


def test_a_json_reply_has_a_summary_beside_its_body(capsys):
    """Trial 17: an agent called again to learn the shape of an embeddings reply. The summary says it: vectors by count
    and length, anything else by its top-level type, keys or count, and size. The body stays."""
    from gpubox.events import validate_doc

    cases = [
        ([[0.1, 0.2, 0.3], [1, 2, 3]], {"type": "vectors", "count": 2, "length": 3}),
        ([[0.1], [1, 2]], {"type": "array", "count": 2}),  # lengths differ: no vectors
        ([[]], {"type": "array", "count": 1}),
        ([["a"]], {"type": "array", "count": 1}),
        (
            {"data": [1], **{f"k{i}": i for i in range(12)}},
            {"type": "object", "keys": ["data", *(f"k{i}" for i in range(9))]},
        ),
        ("hi", {"type": "string"}),
        (7, {"type": "number"}),
        (True, {"type": "boolean"}),
        (None, {"type": "null"}),
    ]
    for body, want in cases:
        raw = json.dumps(body).encode()
        _print_reply(Globals(json_out=True), DEP, Reply(200, raw, "application/json"))
        doc = json.loads(capsys.readouterr().out)
        validate_doc("invoke", doc)
        assert doc["body"] == body and doc["summary"] == {**want, "bytes": len(raw)}
    _print_reply(Globals(json_out=True), DEP, Reply(200, b"x", "x/y"))
    assert "summary" not in json.loads(capsys.readouterr().out)  # not JSON: base64 only


def test_the_invoke_document_carries_the_calls_own_milliseconds(capsys):
    """Task 18 concern 5: `ms` is the InvokeEndpoint call and its body read (Reply.ms, invoke.sagemaker.call), without
    the CLI's start-up, so the skill's before-and-after timings compare the deployment, not the client. A reply gpubox
    didn't time (a container's error restored, a page call) carries none."""
    from gpubox.events import SchemaError, validate_doc

    for reply, want in ((Reply(200, b'{"ok": true}', "application/json", ms=42), 42), (Reply(200, b"x", "x/y"), None)):
        _print_reply(Globals(json_out=True), DEP, reply)
        doc = json.loads(capsys.readouterr().out)
        validate_doc("invoke", doc)
        assert doc.get("ms") == want and ("ms" in doc) == (want is not None)
    with pytest.raises(SchemaError, match="ms"):
        validate_doc("invoke", {"v": 1, "deployment": DEP, "content_type": "x/y", "body_base64": "", "ms": -1})


def test_the_needs_approval_hint_names_gpubox_approve_never_a_re_run_with_the_risk_flag(capsys):
    """Final re-review RR-4 (docs I1's CLI half), on P6's flow: the person never re-runs the gated command, so a plan
    that took a quality risk asks for the same approval as any other (`gpubox approve`, whose fresh render takes the
    recorded risk: targets.rerender), and the line names no flag and no plan hash (R65)."""
    import typer

    from gpubox.cli.base import handle
    from gpubox.errors import NeedsApproval

    rec = {
        "command": "deploy",
        "deployment": DEP,
        "plan_hash": "a" * 64,
        "expires_at": "2026-10-15T12:00:00Z",
        "approve_at": ["gpubox ui", "gpubox approve"],
        "approve_line": f"gpubox approve -d {DEP} --command deploy",
    }
    with pytest.raises(typer.Exit) as e, handle(Globals(), "deploy"):
        raise NeedsApproval(rec)
    assert e.value.exit_code == NeedsApproval.exit_code
    err = capsys.readouterr().err
    assert f"Needs approval: the deploy of {DEP}" in err and f"`gpubox approve -d {DEP} --command deploy`" in err, err
    assert "--accept-quality-risk" not in err and "a" * 12 not in err and "or in `gpubox ui`." in err
    with pytest.raises(typer.Exit), handle(Globals(), "deploy"):  # final review 7: a failed eval gate's plan
        raise NeedsApproval({**rec, "approve_at": ["gpubox approve"]})
    err = capsys.readouterr().err
    # trial 15: the line names -d and --command, as Deploy step 5 of the skill does
    assert err.endswith(f"Approve it with `gpubox approve -d {DEP} --command deploy` in your own terminal.\n"), err
    assert "gpubox ui" not in err


def test_the_replys_custom_attributes_reach_the_agent_escaped(capsys):
    """Final re-review RT4-A: the reply's CustomAttributes (a Ray app's gpubox-cut=max_time when the deadline cut the
    answer) are in the invoke document and on stderr, escaped as the container's text; a reply with none adds
    nothing."""
    from gpubox.events import validate_doc

    cut = Reply(200, b'{"ok": true}', "application/json", custom_attributes="gpubox-cut=max_time\x1b[2J")
    _print_reply(Globals(json_out=True), DEP, cut)
    doc = json.loads(capsys.readouterr().out)
    validate_doc("invoke", doc)
    assert doc["custom_attributes"] == "gpubox-cut=max_time\\u{001B}[2J"
    _print_reply(Globals(), DEP, cut)
    got = capsys.readouterr()
    assert "custom attributes: gpubox-cut=max_time\\u{001B}[2J" in got.err and "\x1b" not in got.err
    _print_reply(Globals(json_out=True), DEP, Reply(200, b'{"ok": true}', "application/json"))
    assert "custom_attributes" not in json.loads(capsys.readouterr().out)


def test_a_job_says_what_it_wrote_and_its_json_document_carries_the_result(capsys):
    """Plan Task 5: gpubox invoke --job's result (run_job's) on stderr, and with --json in the invoke document's `job`."""
    from gpubox.events import validate_doc

    result = {
        "id": "v1",
        "status": "done",
        "bytes": 9,
        "output": "/w/video.mp4",
        "media_type": "video/mp4",
        "job_s": 312.4,
    }
    _print_job(Globals(), DEP, result)
    said = capsys.readouterr()
    assert said.out == "" and said.err == "wrote 9 bytes (video/mp4) to /w/video.mp4 in 312.4 s (job v1)\n"
    _print_job(Globals(json_out=True), DEP, result)
    doc = json.loads(capsys.readouterr().out)
    validate_doc("invoke", doc)
    assert (doc["job"], doc["content_type"]) == (result, "video/mp4")
    warned = {**result, "warnings": [{"code": "job-not-deleted", "message": "job v1 is written; its copy removes it"}]}
    _print_job(Globals(), DEP, warned)
    assert "job-not-deleted" in capsys.readouterr().err
    _print_job(Globals(json_out=True), DEP, warned)
    doc = json.loads(capsys.readouterr().out)
    validate_doc("invoke", doc)
    assert (doc["job"], doc["warnings"]) == (result, warned["warnings"])


def test_a_training_runs_down_plan_names_no_hourly_rate():
    """First-user trial 6: a run's jobs have ended, so its down stops no hourly rate; an endpoint's down still does."""
    from gpubox.cli.lifecycle import _plan_lines
    from tests.harness.helpers import sample_doc

    run = {**sample_doc(), "target": "sagemaker-training", "command": "down"}
    assert _plan_lines(run)[0].endswith(", nothing bills by the hour")
    assert "stops $" in _plan_lines({**sample_doc(), "command": "down"})[0]


def test_invoke_output_json_leaves_the_reply_out_of_the_document(capsys, tmp_path):
    """Trial 14: `invoke --output pic.png --json` printed the whole PNG again as body_base64 (about 490 KB). With
    --output the document keeps the content type, the byte count and the path, and the bytes are in the file."""
    from gpubox.events import SchemaError, validate_doc
    from gpubox.invoke.output import open_output

    png = b"\x89PNG" + bytes(2000)
    for body, ctype in ((png, "image/png"), (b'{"ok": true}', "application/json")):
        target = tmp_path / ctype.replace("/", "-")
        out = open_output(target, force=False)
        try:
            _print_reply(Globals(json_out=True), DEP, Reply(200, body, ctype), output=out)
        finally:
            out.close()
        doc = json.loads(capsys.readouterr().out)
        validate_doc("invoke", doc)
        assert (doc["content_type"], doc["bytes"], doc["output"]) == (ctype, len(body), str(target))
        assert "body" not in doc and "body_base64" not in doc and target.read_bytes() == body
    with pytest.raises(SchemaError):  # the file's size and path come together
        validate_doc("invoke", {"v": 1, "deployment": DEP, "content_type": "x/y", "bytes": 3})
